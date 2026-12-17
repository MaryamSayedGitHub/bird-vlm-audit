# Send the training numbers to Weights & Biases (W&B) to view them as charts in the browser.
# Reads the log files only: it does not touch the training, the model or the GPU. If it fails, training goes on.
#
# Runs from a separate environment, so the training libraries do not change:
#   D:\Cyshield\venv_wandb\Scripts\python.exe v3\08_wandb_upload.py --exp weights\experiments\adapter_v3 --live
#   D:\Cyshield\venv_wandb\Scripts\python.exe v3\08_wandb_upload.py --all
#   ... --dry-run   show what would be sent without sending anything
#
# Sent: loss, GPU temperature / power / memory, step time, training settings, dev accuracy.
# Not sent: images, image ids, prompt, model, code, computer name, file paths.
import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "weights" / "experiments"
LOCAL = EXPERIMENTS / "wandb_local"          # local W&B files and the count of points already sent
CONFIG_KEYS = ["prompt", "lr", "rank", "accum", "seed", "n_train_images"]
GPU_COLS = {"temp_c": "gpu/temp_c", "power_w": "gpu/power_w", "util_pct": "gpu/util_pct",
            "mem_mib": "gpu/mem_mib", "step_s": "gpu/step_seconds"}


def rows(path):
    """Complete rows only: the last line may still be being written."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    return list(csv.DictReader(text[:text.rfind("\n") + 1].splitlines()))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def new_points(exp, state):
    """Points not sent yet; also updates the counters in state."""
    points = []
    for r in rows(exp / "train_log.csv"):
        step, loss = num(r.get("step")), num(r.get("loss"))
        if step is None or loss is None or step <= state["last_step"]:
            continue
        points.append({"train/step": int(step), "train/loss": loss})
        state["last_step"] = int(step)
    gpu = rows(exp / "gpu_monitor.csv")
    if gpu:
        t = lambda r: datetime.strptime(r["time"].split(".")[0], "%Y/%m/%d %H:%M:%S")
        t0 = t(gpu[0])
        for r in gpu[state["gpu_rows"]:]:
            p = {name: num(r.get(col)) for col, name in GPU_COLS.items()}
            p = {k: v for k, v in p.items() if v is not None}
            p["gpu/minutes"] = round((t(r) - t0).total_seconds() / 60, 2)
            points.append(p)
        state["gpu_rows"] = len(gpu)
    return points


def dev_summary(exp):
    f = ROOT / "investigation" / "results" / f"13_dev_{exp.name}.txt"
    if not f.exists():
        return {}
    text = f.read_text(encoding="utf-8")
    m = re.search(r"^accuracy .*?: ([\d.]+)", text, re.M)
    out = {"dev/accuracy": float(m.group(1))} if m else {}
    for th, cov, err in re.findall(r">= ([\d.]+): coverage ([\d.]+), error when answering ([\d.]+)", text):
        out[f"dev/coverage_at_{th}"] = float(cov)
        out[f"dev/error_when_answering_at_{th}"] = float(err)
    return out


def finished(exp, cfg):
    f = exp / "step.txt"
    return f.exists() and int(f.read_text()) >= cfg["n_train_images"] // cfg["accum"]


def upload(exp, args):
    cfg = json.loads((exp / "train_args.json").read_text(encoding="utf-8"))
    cfg = {k: cfg[k] for k in CONFIG_KEYS if k in cfg}
    state_file = LOCAL / f"{exp.name}_{args.mode}.json"
    state = {"last_step": 0, "gpu_rows": 0}
    if state_file.exists():
        state = json.loads(state_file.read_text())

    if args.dry_run:
        pts = new_points(exp, state)
        n_loss = sum("train/loss" in p for p in pts)
        print(f"{exp.name}: {n_loss} loss points, {len(pts) - n_loss} gpu points, "
              f"finished={finished(exp, cfg)}\n  config {cfg}\n  dev {dev_summary(exp)}")
        if pts:
            print(f"  first {pts[0]}\n  last  {pts[-1]}")
        return

    import wandb
    LOCAL.mkdir(parents=True, exist_ok=True)
    # No computer name, paths or code, and W&B does not read the GPU itself.
    settings = wandb.Settings(x_disable_meta=True, x_disable_stats=True,
                              x_disable_machine_info=True, disable_git=True,
                              disable_code=True, save_code=False, console="off", host="local")
    run = wandb.init(project=args.project, id=exp.name, name=exp.name, resume="allow",
                     config=cfg, dir=str(LOCAL), mode=args.mode, settings=settings)
    run.define_metric("train/step")
    run.define_metric("train/*", step_metric="train/step")
    run.define_metric("gpu/minutes")
    run.define_metric("gpu/*", step_metric="gpu/minutes")
    try:
        while True:
            done = finished(exp, cfg)            # checked before reading, so the last points are not lost
            pts = new_points(exp, state)
            for p in pts:
                run.log(p)
            state_file.write_text(json.dumps(state))
            print(f"{exp.name}: sent {len(pts)} points, last train step {state['last_step']}", flush=True)
            if done or not args.live:
                break
            time.sleep(60)
    except KeyboardInterrupt:
        print("stopped by user (training is not affected)")
    for k, v in dev_summary(exp).items():
        run.summary[k] = v
    run.finish()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--exp", type=Path, help="one experiment folder")
    g.add_argument("--all", action="store_true", help="all finished experiments (not smoke)")
    ap.add_argument("--live", action="store_true", help="keep sending every 60 s until training is done")
    ap.add_argument("--project", default="bird-vlm")
    ap.add_argument("--mode", choices=["online", "offline"], default="online")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.all:
        if args.live:
            raise SystemExit("--live works with --exp only")
        for exp in sorted(EXPERIMENTS.iterdir()):
            f = exp / "train_args.json"
            if exp.name != "smoke" and f.exists() and finished(exp, json.loads(f.read_text(encoding="utf-8"))):
                upload(exp, args)
    else:
        exp = args.exp.resolve()
        if not (exp / "train_args.json").exists():
            raise SystemExit(f"no train_args.json in {exp}")
        upload(exp, args)


if __name__ == "__main__":
    main()
