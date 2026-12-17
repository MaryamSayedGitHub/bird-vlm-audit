# Short training run of this model on the 1,000 images of v3/03_train_variant.py.
# Same settings for every model: QLoRA rank 16, alpha 32, dropout 0.05, lr 1e-4, accumulation 8, 1 epoch, original prompt,
# target {"species": "..."}, loss on the answer only. This file is identical in every model folder; only loader.py differs.
#
#   .venv\Scripts\python.exe v3\models\<model>\train.py --dry-run     image checks and label masks, no GPU
#   .venv\Scripts\python.exe v3\models\<model>\train.py --smoke       25 images, checks that training fits in memory
#   .venv\Scripts\python.exe v3\models\<model>\train.py               1,000 images, with v3\02_monitor_gpu.py running
# Writes weights\experiments\<model>\ and adds one line to investigation\results\14_models.txt, also when the run fails.

import argparse
import csv
import json
import pathlib
import random
import sys
import time
from datetime import datetime

import pandas as pd
import torch
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT)]
import loader  # noqa: E402
from my_vlm import prompt_short, training_example  # noqa: E402

RESULTS = ROOT / "investigation" / "results"
PER_CLASS, RANK, LR, ACCUM, SEED, SAVE_EVERY = 40, 16, 1e-4, 8, 0, 25


def record(line: str) -> None:
    with (RESULTS / "14_models.txt").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M} {loader.NAME}: {line}\n")


def pick_images() -> pd.DataFrame:
    """The same images as v3/03_train_variant.py: no val_v2 image, no dev image, no observer of a dev image."""
    sp = pd.read_csv(ROOT / "data" / "split_v2.csv")
    dev = set((RESULTS / "13_dev_ids.txt").read_text(encoding="utf-8").split())
    val = set((ROOT / "data" / "val_v2_ids.txt").read_text(encoding="utf-8").split())
    dev_observers = set(sp[sp.image_id.isin(dev)].observer_id)
    pool = sp[(sp.split_v2 == "train") & (~sp.observer_id.isin(dev_observers))]
    train = pd.concat([g.sample(min(len(g), PER_CLASS), random_state=SEED) for _, g in pool.groupby("species")])
    train = train.reset_index(drop=True)
    bad = {"dev images": int(train.image_id.isin(dev).sum()), "val_v2 images": int(train.image_id.isin(val).sum()),
           "dev observers": int(train.observer_id.isin(dev_observers).sum())}
    print(f"train images: {len(train)}, species: {train.species.nunique()}; must be 0: {bad}", flush=True)
    if any(bad.values()):
        raise SystemExit("exclusion check FAILED: stop")
    return train


def example(proc, r, text: str):
    """Model inputs with labels on the answer tokens only."""
    image = Image.open(ROOT / "data" / "images" / f"{r.image_id}.jpg").convert("RGB")
    return training_example(proc, image, r.species, text)


def train_run(a, out: pathlib.Path, train: pd.DataFrame, text: str) -> str:
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    random.seed(SEED)
    torch.manual_seed(SEED)
    start = int((out / "step.txt").read_text()) if a.resume else 0
    proc, model = loader.load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if a.resume:
        model = PeftModel.from_pretrained(model, str(out), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05,
                                                 target_modules=loader.LORA_TARGETS))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    steps = len(train) // ACCUM
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    for _ in range(start):
        sched.step()
    log = (out / "train_log.csv").open("a" if a.resume else "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    if not a.resume:
        writer.writerow(["step", "loss", "elapsed_s"])

    def save(step: int) -> None:
        model.save_pretrained(out)
        (out / "step.txt").write_text(str(step), encoding="utf-8")

    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    order = list(range(len(train)))
    random.Random(SEED).shuffle(order)
    running, step, t0, stopped = [], start, time.time(), False
    for k, i in enumerate(order):
        if k < start * ACCUM:
            continue
        loss = model(**example(proc, train.iloc[i], text).to(model.device)).loss / ACCUM
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is {loss.item()} at image {k}")
        loss.backward()
        running.append(loss.item() * ACCUM)
        if (k + 1) % ACCUM:
            continue
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        if step % 10 == 0 or a.smoke:
            el = time.time() - t0
            mean = sum(running) / len(running)
            writer.writerow([step, round(mean, 4), round(el)])
            log.flush()
            left = el / (step - start) * (steps - step) / 60
            print(f"step {step}/{steps} loss {mean:.4f} elapsed {el / 60:.1f} min, about {left:.0f} min left", flush=True)
            running = []
        if step % SAVE_EVERY == 0:
            save(step)
        if (out / "STOP").exists():
            stopped = True
            break
    save(step)
    minutes = (time.time() - t0) / 60
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    state = "stopped safely, continue with --resume" if stopped else "done"
    msg = f"{state}: step {step}/{steps}, {minutes:.1f} min in this session, peak allocated {peak:.2f} GiB"
    if a.smoke:
        msg += f"; the full run would take about {minutes / step * 125:.0f} min"
    return msg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="check the images and the label masks, no GPU")
    ap.add_argument("--smoke", action="store_true", help="1 image per species, to test memory and speed")
    ap.add_argument("--resume", action="store_true", help="continue after a safe stop")
    a = ap.parse_args()
    if a.smoke and a.resume:
        raise SystemExit("--smoke cannot be resumed")
    train, text = pick_images(), prompt_short()
    if a.dry_run:
        proc = loader.load_processor()
        for r in train.sample(10, random_state=1).itertuples():
            labels = example(proc, r, text)["labels"][0]
            shown = proc.tokenizer.decode(labels[labels != -100])
            assert shown.strip().startswith(json.dumps({"species": r.species})), shown
        print(f"label mask ok on 10 images; the loss covers only: {shown!r}\ndry run: no model loaded, nothing written")
        return
    out = ROOT / "weights" / "experiments" / (loader.NAME + ("_smoke" if a.smoke else ""))
    if a.smoke:
        train = train.groupby("species").head(1).reset_index(drop=True)
    elif not a.resume and (out / "adapter_config.json").exists():
        raise SystemExit(f"{out} already holds an adapter; use --resume, or move the folder away")
    elif a.resume and not (out / "step.txt").exists():
        raise SystemExit(f"--resume: {out / 'step.txt'} is missing")
    out.mkdir(parents=True, exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)  # left over from an earlier safe stop; the monitor writes a new one if still hot
    (out / "prompt.txt").write_text(text, encoding="utf-8")
    (out / "train_ids.txt").write_text("\n".join(train.image_id) + "\n", encoding="utf-8")
    (out / "train_args.json").write_text(json.dumps(
        {"model": loader.MODEL, "revision": loader.REVISION, "n_train_images": len(train), "per_class": PER_CLASS, "rank": RANK,
         "alpha": 2 * RANK, "dropout": 0.05, "lr": LR, "accum": ACCUM, "epochs": 1, "seed": SEED,
         "lora_targets": loader.LORA_TARGETS}, indent=2), encoding="utf-8")
    kind = "smoke test" if a.smoke else "short training"
    try:
        msg = train_run(a, out, train, text)
    except BaseException as e:
        record(f"{kind} FAILED: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        raise
    record(f"{kind} {msg}")
    print(msg)


if __name__ == "__main__":
    main()
