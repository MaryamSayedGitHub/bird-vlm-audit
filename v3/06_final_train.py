# Final training of adapter_v3 on all clean train images (the list from 05_make_full_train_list.py).
# Differences from 03_train_variant.py:
#   - it starts only if the monitor (02_monitor_gpu.py) runs on the same folder, and stops if the monitor stops;
#   - the checkpoint also saves the optimizer state, so --resume continues correctly;
#   - it keeps the computer awake during training;
#   - --max-minutes stops safely after a given time, to split the training into sessions.
#
# Check without the GPU:
#   .venv\Scripts\python.exe v3\06_final_train.py --out weights\experiments\adapter_v3 --dry-run
# Train / continue:
#   .venv\Scripts\python.exe v3\06_final_train.py --out weights\experiments\adapter_v3
#   .venv\Scripts\python.exe v3\06_final_train.py --out weights\experiments\adapter_v3 --resume

import argparse
import csv
import ctypes
import importlib.util
import json
import pathlib
import random
import shutil
import sys
import time

import pandas as pd
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN_IDS = ROOT / "investigation" / "results" / "14_full_train_ids.txt"
EXPERIMENTS = ROOT / "weights" / "experiments"
MONITOR_MAX_AGE_S = 60  # the monitor writes a row every 10 s


def load_variant_module():
    spec = importlib.util.spec_from_file_location("train_variant", ROOT / "v3" / "03_train_variant.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def monitor_age(out: pathlib.Path) -> float:
    f = out / "gpu_monitor.csv"
    return time.time() - f.stat().st_mtime if f.exists() else float("inf")


def keep_awake(on: bool):
    if sys.platform == "win32":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED; Windows drops it when the process ends
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def save_checkpoint(out: pathlib.Path, model, opt, sched, step: int, elapsed: float):
    """Write a full checkpoint next to the old one, then swap, so a crash never leaves a half-written one."""
    new, cur, old = out / "ckpt_new", out / "checkpoint", out / "ckpt_old"
    shutil.rmtree(new, ignore_errors=True)
    model.save_pretrained(new)
    torch.save({"step": step, "elapsed": elapsed, "opt": opt.state_dict(), "sched": sched.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, new / "trainer_state.pt")
    shutil.rmtree(old, ignore_errors=True)
    if cur.exists():
        cur.rename(old)
    new.rename(cur)
    shutil.rmtree(old, ignore_errors=True)


def find_checkpoint(out: pathlib.Path):
    for name in ("checkpoint", "ckpt_old"):  # ckpt_old only exists if a swap was interrupted
        if (out / name / "trainer_state.pt").exists():
            return out / name
    return None


def restore_state(ckpt: pathlib.Path, opt, sched) -> tuple[int, float]:
    s = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=True)
    opt.load_state_dict(s["opt"])
    sched.load_state_dict(s["sched"])
    torch.set_rng_state(s["cpu_rng"])
    if s["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(s["cuda_rng"])
    return s["step"], s["elapsed"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder inside weights\\experiments")
    ap.add_argument("--prompt", default="orig", choices=["orig", "short", "order", "expert"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=25, help="optimizer steps")
    ap.add_argument("--max-images", type=int, default=0, help="0 = all; a small number is for a quick test")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop safely after this many minutes (0 = no limit)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out = (ROOT / a.out).resolve()
    if EXPERIMENTS.resolve() not in out.parents:
        raise SystemExit(f"--out must be inside {EXPERIMENTS}")
    if not TRAIN_IDS.exists():
        raise SystemExit("run v3\\05_make_full_train_list.py first")
    ids = TRAIN_IDS.read_text(encoding="utf-8").split()
    sp = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id")
    train = sp.loc[ids].reset_index()
    if (train.split_v2 != "train").any():
        raise SystemExit("the training list has images that are not in the train split: stop")
    order = list(range(len(train)))
    random.Random(a.seed).shuffle(order)
    if a.max_images:
        order = order[:a.max_images]
    steps = len(order) // a.accum
    print(f"training images: {len(order)}, steps: {steps}, species: {train.iloc[order].species.nunique()}", flush=True)
    ckpt = find_checkpoint(out)
    print("checkpoint found:", ckpt.name if ckpt else "none", flush=True)
    if a.dry_run:
        print("dry run: nothing loaded, nothing written")
        return
    if ckpt and not a.resume:
        raise SystemExit("this folder already has a checkpoint: add --resume, or use another --out")
    if a.resume and not ckpt:
        raise SystemExit("--resume: no checkpoint in this folder")
    if monitor_age(out) > MONITOR_MAX_AGE_S:
        raise SystemExit("the GPU monitor is not running on this folder. In another terminal run:\n"
                         f"  .venv\\Scripts\\python.exe v3\\02_monitor_gpu.py --exp {a.out}")

    settings = {k: getattr(a, k) for k in ("prompt", "lr", "rank", "accum", "seed", "max_images")}
    settings["n_train_images"] = len(order)
    args_file = out / "train_args.json"
    if a.resume:
        saved = json.loads(args_file.read_text(encoding="utf-8"))
        if saved != settings:
            raise SystemExit(f"--resume with different settings.\nsaved: {saved}\nnow:   {settings}")
        text = (out / "prompt.txt").read_text(encoding="utf-8")
    (out / "STOP").unlink(missing_ok=True)

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    tv = load_variant_module()
    if not a.resume:
        text = tv.make_prompt(a.prompt)
        (out / "prompt.txt").write_text(text, encoding="utf-8")
        args_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    torch.manual_seed(a.seed)
    keep_awake(True)
    proc, model = tv.load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    if ckpt:
        model = PeftModel.from_pretrained(model, str(ckpt), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                                 target_modules=targets))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    step, before = restore_state(ckpt, opt, sched) if ckpt else (0, 0.0)
    if ckpt:
        print(f"resumed at step {step}/{steps} with optimizer state", flush=True)

    log = (out / "train_log.csv").open("a" if ckpt else "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    if not ckpt:
        writer.writerow(["step", "loss", "elapsed_s"])
    model.train()
    running, t0, first = [], time.time(), step
    for k in range(step * a.accum, steps * a.accum):
        r = train.iloc[order[k]]
        answer = json.dumps({"species": r.species})
        with Image.open(ROOT / "data" / "images" / f"{r.image_id}.jpg") as im:
            image = im.convert("RGB")
        user = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}
        full = proc.apply_chat_template([[user, {"role": "assistant", "content": [{"type": "text", "text": answer}]}]],
                                        tokenize=True, return_dict=True, return_tensors="pt")
        n_prompt = proc.apply_chat_template([[user]], add_generation_prompt=True, tokenize=True,
                                            return_dict=True, return_tensors="pt")["input_ids"].shape[1]
        labels = full["input_ids"].clone()
        labels[:, :n_prompt] = -100  # the loss covers only the answer tokens
        full["labels"] = labels
        loss = model(**full.to("cuda")).loss / a.accum
        loss.backward()
        running.append(loss.item() * a.accum)
        if (k + 1) % a.accum:
            continue
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        session = time.time() - t0
        if step % 10 == 0:
            m = sum(running) / len(running)
            writer.writerow([step, round(m, 4), round(before + session)])
            log.flush()
            eta = session / (step - first) * (steps - step) / 60
            print(f"step {step}/{steps} loss {m:.4f} session {session / 60:.1f} min, left about {eta:.0f} min", flush=True)
            running = []
        why = None
        if (out / "STOP").exists():
            why = "STOP file (GPU too hot)"
        elif monitor_age(out) > MONITOR_MAX_AGE_S:
            why = "the GPU monitor stopped running"
        elif a.max_minutes and session > a.max_minutes * 60:
            why = f"--max-minutes {a.max_minutes:g} reached"
        if step % a.save_every == 0 or (why and step < steps):
            save_checkpoint(out, model, opt, sched, step, before + session)
        if why and step < steps:
            print(f"stopped safely at step {step}/{steps}: {why}. Continue with --resume", flush=True)
            keep_awake(False)
            return
    model.save_pretrained(out)
    (out / "step.txt").write_text(str(step), encoding="utf-8")
    keep_awake(False)
    print(f"done: step {step}/{steps}, adapter saved in {out}")


if __name__ == "__main__":
    main()
