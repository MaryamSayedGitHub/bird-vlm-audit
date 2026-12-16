"""Fine-tune Qwen3-VL-2B with QLoRA on the observer-disjoint train split (data/split_v2.csv).

  python train.py --per-class configs/per_class_v2.json --out weights/adapter_v2   # the shipped adapter
  python train.py --max-per-class 150 --out weights/adapter                        # the same number for every species

The target of each photo is only {"species": "<scientific name>"}. The photos, their order and the settings depend
on --seed, so a run can be repeated, and --resume continues a stopped run at the right photo.
"""
import argparse
import csv
import json
import pathlib
import random
import time

import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image

from my_vlm import load, prompt_short, training_example

ROOT = pathlib.Path(__file__).resolve().parent
# LoRA only on the language part; the vision part stays as it is
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")


def read_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8, help="photos per optimizer step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-per-class", type=int, default=0, help="0 = use all")
    ap.add_argument("--per-class", default=None,
                    help="JSON file: species (common or scientific name) -> images, plus 'default'; "
                         "overrides --max-per-class")
    ap.add_argument("--save-every", type=int, default=25, help="optimizer steps")
    ap.add_argument("--resume", action="store_true", help="continue from the last saved checkpoint in --out")
    ap.add_argument("--out", default="weights/adapter")
    return ap.parse_args()


def per_class_counts(path, species: list[str]) -> dict[str, int]:
    """Read a --per-class JSON file into {scientific name: images}; unknown names are an error, not a silent skip."""
    plan = {k: v for k, v in json.loads(pathlib.Path(path).read_text(encoding="utf-8")).items() if not k.startswith("_")}
    default = plan.pop("default", None)
    taxa = pd.read_csv(ROOT / "taxonomy.csv")
    to_scientific = {n.lower(): t.scientific_name for t in taxa.itertuples() for n in (t.scientific_name, t.common_name)}
    counts = {}
    for name, n in plan.items():
        if name.lower() not in to_scientific:
            raise SystemExit(f"--per-class: unknown species {name!r}")
        counts[to_scientific[name.lower()]] = int(n)
    missing = [s for s in species if s not in counts]
    if missing and default is None:
        raise SystemExit(f"--per-class: no count and no 'default' for {missing}")
    return {s: counts.get(s, default) for s in species}


def choose_photos(a) -> tuple[pd.DataFrame, dict | None]:
    """The training photos: a fixed random sample per species, from the train side of the split."""
    split = pd.read_csv(ROOT / "data" / "split_v2.csv")
    photos = split[split.split_v2 == "train"]
    counts = per_class_counts(a.per_class, sorted(photos.species.unique())) if a.per_class else None
    if counts or a.max_per_class:
        chosen = []
        for name, group in photos.groupby("species"):
            wanted = counts[name] if counts else a.max_per_class
            if counts and wanted > len(group):
                print(f"warning: {name}: asked {wanted}, only {len(group)} available", flush=True)
            chosen.append(group.sample(min(len(group), wanted), random_state=a.seed))
        photos = pd.concat(chosen)
    return photos.reset_index(drop=True), counts


def prepare_folder(a, out: pathlib.Path, settings: dict) -> int:
    """Save the settings and return the step to start from. An unsafe --resume stops here, before the slow model load."""
    out.mkdir(parents=True, exist_ok=True)
    file = out / "train_args.json"
    if a.resume and file.exists():  # a resume must use the same data and settings as the run it continues
        saved = json.loads(file.read_text())
        diff = {k: (saved.get(k), v) for k, v in settings.items() if k != "resume" and saved.get(k) != v}
        if diff:
            raise SystemExit(f"--resume with different settings than the saved run (saved, now): {diff}")
    else:
        file.write_text(json.dumps(settings, indent=2))
    if not (a.resume and (out / "adapter_config.json").exists()):
        return 0
    if not (out / "step.txt").exists():
        raise SystemExit(f"--resume: {out / 'step.txt'} missing, so the step of the saved weights is unknown; "
                         "write it into that file, or train from scratch without --resume")
    return int((out / "step.txt").read_text())


def build_model(out: pathlib.Path, resume: bool):
    """The 4-bit model with trainable LoRA layers: new ones, or the saved ones."""
    proc, model = load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    if resume:
        return proc, PeftModel.from_pretrained(model, str(out), is_trainable=True)
    return proc, get_peft_model(model, LoraConfig(**LORA))


def photo_order(n_photos: int, epochs: int, seed: int) -> list[int]:
    """Every epoch sees all photos once, in its own random order."""
    order = []
    for epoch in range(epochs):
        one = list(range(n_photos))
        random.Random(seed + epoch).shuffle(one)
        order += one
    return order


def main() -> None:
    a = read_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    photos, counts = choose_photos(a)
    out = ROOT / a.out
    start = prepare_folder(a, out, {**vars(a), "n_train_images": len(photos), "per_class_counts": counts})
    print("training images:", len(photos), flush=True)

    text = prompt_short()
    proc, model = build_model(out, resume=start > 0)
    if start:
        print("resuming from step", start, flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    order = photo_order(len(photos), a.epochs, a.seed)
    total = len(order) // a.accum
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1 - s / total))  # falls to 0 in a line
    for _ in range(start):
        schedule.step()

    def save(step: int) -> None:
        model.save_pretrained(out)
        (out / "step.txt").write_text(str(step))

    model.train()
    began, losses = time.time(), []
    with (out / "train_log.csv").open("a" if start else "w", newline="") as file:
        log = csv.writer(file)
        if not start:
            log.writerow(["step", "loss", "elapsed_s"])
        for step in range(start + 1, total + 1):
            for i in order[(step - 1) * a.accum: step * a.accum]:
                photo = photos.iloc[i]
                with Image.open(ROOT / "data" / "images" / f"{photo.image_id}.jpg") as image:
                    batch = training_example(proc, image.convert("RGB"), photo.species, text).to(model.device)
                loss = model(**batch).loss
                (loss / a.accum).backward()  # add up the gradients of --accum photos, then take one step
                losses.append(loss.item())
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            if step % 10 == 0:
                seconds, mean = time.time() - began, sum(losses) / len(losses)
                log.writerow([step, round(mean, 4), round(seconds)])
                file.flush()
                left = seconds / (step - start) * (total - step)
                print(f"step {step}/{total} loss {mean:.4f} elapsed {seconds / 60:.1f} min, eta {left / 60:.1f} min", flush=True)
                losses = []
            if step % a.save_every == 0:
                save(step)
    save(total)
    print("saved", out)


if __name__ == "__main__":
    main()
