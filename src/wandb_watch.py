"""Send a training or an evaluation to Weights & Biases (W&B), without touching it.

train.py and evaluate.py start this by themselves. By hand, with the Python of venv_wandb:
  python src\\wandb_watch.py weights\\stage1_1000                                        a training, live or finished
  python src\\wandb_watch.py weights\\stage1_1000 --evaluation results\\stage1_1000      its evaluation

Training: reads train_log.csv and gpu_monitor.csv every 15 s and sends the new rows. weights/<name>/wandb.json keeps the
run id and how many rows were sent, so a resumed training and its evaluation continue the same W&B run.
Sent: settings, loss, gradients, GPU readings, scores and charts. Not sent: photos, answers per photo, weights, code.
"""
import argparse
import csv
import json
import pathlib
import sys
import threading
from datetime import datetime

import wandb

PROJECT = "cvcy-vlm4-vision"
GPU = ("temp_c", "power_w", "util_pct", "mem_mib", "step_s")


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def rows(file: pathlib.Path) -> list[dict]:
    """Complete rows only: the last line may still be half written."""
    if not file.exists():
        return []
    text = file.read_text(encoding="utf-8", errors="replace")
    return list(csv.DictReader(text[:text.rfind("\n") + 1].splitlines()))


def open_run(exp: pathlib.Path, state: dict):
    local = pathlib.Path(__file__).resolve().parents[1] / "results" / "wandb_local"
    local.mkdir(parents=True, exist_ok=True)
    config = json.loads((exp / "config.json").read_text(encoding="utf-8"))
    run = wandb.init(project=PROJECT, name=exp.name, id=state.get("id"), resume="allow", config=config, dir=str(local),
                     settings=wandb.Settings(x_disable_meta=True, x_disable_stats=True, disable_git=True, disable_code=True, console="off"))
    state["id"] = run.id
    run.define_metric("train/step")
    run.define_metric("train/*", step_metric="train/step")
    run.define_metric("gpu/minutes")
    run.define_metric("gpu/*", step_metric="gpu/minutes")
    return run


def send_training(run, exp: pathlib.Path, sent: dict) -> None:
    log = rows(exp / "train_log.csv")
    for r in log[sent.get("train_log.csv", 0):]:
        run.log({"train/step": int(r["step"]), "train/loss": number(r["loss"]), "train/minutes": number(r["elapsed_s"]) / 60,
                 **{f"train/{k}": number(v) for k, v in r.items() if k.startswith("grad_")}})
    sent["train_log.csv"] = len(log)
    gpu = rows(exp / "gpu_monitor.csv")
    when = lambda r: datetime.strptime(r["time"].strip(), "%Y/%m/%d %H:%M:%S.%f")
    for r in gpu[sent.get("gpu_monitor.csv", 0):]:
        values = {f"gpu/{k}": number(r[k]) for k in GPU}
        try:
            minutes = (when(r) - when(gpu[0])).total_seconds() / 60
        except ValueError:  # a row written while nvidia-smi failed
            continue
        run.log({"gpu/minutes": minutes, **{k: v for k, v in values.items() if v is not None}})
    sent["gpu_monitor.csv"] = len(gpu)


def send_evaluation(run, folder: pathlib.Path) -> None:
    e = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    run.summary["eval/result"] = e["result"]
    columns = list(e["scores"][0])
    charts = {"eval/scores": wandb.Table(columns=columns, data=[[s[c] for c in columns] for s in e["scores"]])}
    for name, t in e["species"].items():
        charts[f"eval/species_{name}"] = wandb.Table(columns=t["columns"], data=t["rows"])
        curve = [r for r in rows(folder / f"risk_coverage_{name}.csv") if float(r["coverage"]) >= 0.1]  # as in the saved chart
        models = list(dict.fromkeys(r["model"] for r in curve))
        points = lambda k: [[100 * float(r[k]) for r in curve if r["model"] == m] for m in models]
        charts[f"eval/risk_coverage_{name}"] = wandb.plot.line_series(points("coverage"), points("error"), keys=models, xname="answered, % of uploads",
                                                                      title=f"Error when answering, %: VLM alone on {name}, by usage")
    run.log(charts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=pathlib.Path)
    ap.add_argument("--evaluation", type=pathlib.Path, default=None)
    ap.add_argument("--with-parent", action="store_true", help="used by train.py: end when the training process ends")
    a = ap.parse_args()
    file = a.exp / "wandb.json"
    state = json.loads(file.read_text()) if file.exists() else {"sent": {}}
    run = open_run(a.exp, state)

    def send():
        send_training(run, a.exp, state["sent"])
        file.write_text(json.dumps(state))
    if a.evaluation:
        send_evaluation(run, a.evaluation)
        file.write_text(json.dumps(state))
    else:
        ended = threading.Event()
        if a.with_parent:  # the pipe from train.py closes when it ends, for any reason
            threading.Thread(target=lambda: (sys.stdin.read(), ended.set()), daemon=True).start()
        while True:
            last = ended.is_set() or (not a.with_parent and (a.exp / "adapter_config.json").exists())
            send()
            if last:
                break
            ended.wait(15)
    run.finish()


if __name__ == "__main__":
    main()
