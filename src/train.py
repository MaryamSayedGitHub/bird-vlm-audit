"""Fine-tune Qwen3-VL-2B with QLoRA; the config says which parts of the model learn and on which photos.

  .\\py src\\train.py --config smoke --dry-run      count photos and learning numbers; no GPU, nothing written
  .\\py src\\train.py --config smoke                one photo per species, to measure memory and time
  .\\py src\\train.py --config stage1_1000          a real run; src\\monitor_gpu.py must run in a second terminal
  .\\py src\\train.py --config stage1_1000 --resume continue after a stop

Photos, order, prompt, target and settings are those of the language-only runs. Only "lora" in the config is new.
Output: weights/<config>/. A STOP file there (written by the monitor), Ctrl+C, or a stopped monitor ends the run
safely with a checkpoint: adapter, optimizer, schedule and random state.
"""
import argparse
import csv
import ctypes
import json
import pathlib
import random
import shutil
import statistics
import sys
import time

import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image

from crop import cut, read_boxes
from my_vlm import MODEL, REVISION, enlarge, load, prompt_short, training_example
from paths import CONFIGS, DATA, IMAGES, RESULTS, WEIGHTS, record
from wandb_link import watch_training

# The layers that get LoRA. vision reads the photo, projector hands the result to the language part.
LAYERS = {
    "vision": r".*visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])",
    "projector": r".*visual\.(merger|deepstack_merger_list\.\d+)\.linear_fc[12]",
    "language": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
}
SAVE_EVERY = 25          # steps
MONITOR_MAX_AGE_S = 60   # the monitor writes a row every 10 s


def part_of(name: str) -> str:
    """The part of the model that a weight belongs to."""
    if "visual" not in name:
        return "language"
    return "projector" if "merger" in name else "vision"


# ---------- photos ----------

def read_ids(name: str) -> list[str]:
    return (DATA / name).read_text(encoding="utf-8").split()


def per_species_counts(file: str, species: list[str]) -> dict[str, int]:
    """Read {species: photos, "default": photos}; an unknown name is an error, not a silent skip."""
    plan = {k: v for k, v in json.loads((CONFIGS / file).read_text(encoding="utf-8")).items() if not k.startswith("_")}
    default = plan.pop("default")
    taxa = pd.read_csv(DATA / "taxonomy.csv")
    to_scientific = {n.lower(): t.scientific_name for t in taxa.itertuples() for n in (t.scientific_name, t.common_name)}
    counts = {to_scientific[k.lower()]: v for k, v in plan.items()}
    return {s: counts.get(s, default) for s in species}


def choose_photos(rule: dict, seed: int) -> pd.DataFrame:
    """The training photos of one config, in a fixed order, from the train side of the split only."""
    split = pd.read_csv(DATA / "split_v2.csv")
    if "list" in rule:
        photos = split.set_index("image_id").loc[read_ids(rule["list"])].reset_index()
    else:
        pool = split[split.split_v2 == "train"]
        if "leave_out_observers_of" in rule:
            test = split[split.image_id.isin(read_ids(rule["leave_out_observers_of"]))]
            pool = pool[~pool.observer_id.isin(test.observer_id)]
            assert not set(pool.image_id) & set(test.image_id)
        names = sorted(pool.species.unique())
        counts = (per_species_counts(rule["per_species_file"], names) if "per_species_file" in rule
                  else dict.fromkeys(names, rule["per_species"]))
        photos = pd.concat([g.sample(min(len(g), counts[s]), random_state=seed) for s, g in pool.groupby("species")])
    val = split[split.split_v2 == "val"]
    if (photos.split_v2 != "train").any() or set(photos.observer_id) & set(val.observer_id):
        raise SystemExit("a training photo is in val_v2, or shares an observer with it: stop")
    return photos.reset_index(drop=True)


def photo_order(n: int, epochs: int, seed: int) -> list[int]:
    """Every epoch sees all photos once, in its own random order."""
    order = []
    for epoch in range(epochs):
        one = list(range(n))
        random.Random(seed + epoch).shuffle(one)
        order += one
    return order


def vary(image: Image.Image, seed: str) -> Image.Image:
    """Mirror half of the photos and cut up to 15% of each side. The seed makes it the same after --resume."""
    rng = random.Random(seed)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = (round(side * rng.uniform(0.85, 1)) for side in image.size)
    x, y = rng.randint(0, image.width - w), rng.randint(0, image.height - h)
    return image.crop((x, y, x + w, y + h))


# ---------- model ----------

def add_lora(model, c: dict):
    targets = "|".join(f"({LAYERS[p]})" for p in c["lora"])
    return get_peft_model(model, LoraConfig(r=c["rank"], lora_alpha=c["alpha"], lora_dropout=c["dropout"], target_modules=targets))


def count_learning(model) -> dict[str, int]:
    counts = dict.fromkeys(LAYERS, 0)
    for name, p in model.named_parameters():
        if p.requires_grad:
            counts[part_of(name)] += p.numel()
    return counts


def count_without_gpu(c: dict) -> dict[str, int]:
    """The same count on an empty copy of the model: no weights, no GPU."""
    from transformers import AutoConfig, AutoModelForImageTextToText
    with torch.device("meta"):
        return count_learning(add_lora(AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(MODEL, revision=REVISION)), c))


def gradient_norms(model) -> dict[str, float]:
    """Size of the gradient in each part. Zero means that this part does not learn."""
    squares = dict.fromkeys(LAYERS, 0.0)
    for name, p in model.named_parameters():
        if p.grad is not None:
            squares[part_of(name)] += p.grad.float().pow(2).sum().item()
    return {k: v ** 0.5 for k, v in squares.items()}


# ---------- stopping and continuing ----------

def save_checkpoint(out: pathlib.Path, model, optimizer, schedule, step: int, seconds: float) -> None:
    """Write the new checkpoint next to the old one, then swap, so a crash never leaves half a checkpoint."""
    new, current, old = out / "checkpoint_new", out / "checkpoint", out / "checkpoint_old"
    shutil.rmtree(new, ignore_errors=True)
    model.save_pretrained(new)
    torch.save({"step": step, "seconds": seconds, "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, new / "state.pt")
    shutil.rmtree(old, ignore_errors=True)
    if current.exists():
        current.rename(old)
    new.rename(current)
    shutil.rmtree(old, ignore_errors=True)


def find_checkpoint(out: pathlib.Path) -> pathlib.Path | None:
    for name in ("checkpoint", "checkpoint_old"):  # the old one exists only if a swap was interrupted
        if (out / name / "state.pt").exists():
            return out / name
    return None


def restore(checkpoint: pathlib.Path, optimizer, schedule) -> tuple[int, float]:
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state["seconds"]


def monitor_runs(out: pathlib.Path) -> bool:
    file = out / "gpu_monitor.csv"
    return file.exists() and time.time() - file.stat().st_mtime < MONITOR_MAX_AGE_S


def keep_awake(on: bool) -> None:
    if sys.platform == "win32":  # Windows drops this when the process ends
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


# ---------- run ----------

def describe(c: dict, photos: int, steps: int, learning: dict) -> None:
    print(f"photos {photos}, steps {steps}")
    print("numbers that learn: " + ", ".join(f"{k} {v:,}" for k, v in learning.items()) + f", total {sum(learning.values()):,}")
    smoke = RESULTS / "smoke.json"
    if smoke.exists():
        s = json.loads(smoke.read_text())
        if s["lora"] == c["lora"] and c.get("scale", 1) == 1:
            print(f"expected from the smoke test: about {photos * c['epochs'] * s['seconds_per_photo'] / 60:.0f} min, "
                  f"peak memory {s['reserved_gib']:.1f} GiB", flush=True)
            return
    print("expected time and memory: unknown until the smoke test has run", flush=True)


def train(name: str, c: dict, out: pathlib.Path, photos: pd.DataFrame, resume: bool) -> None:
    smoke, text = name == "smoke", prompt_short()
    boxes = read_boxes(photos.image_id, f".\\py src\\crop.py --config {name}") if c.get("crop") else {}
    order = photo_order(len(photos), c["epochs"], c["seed"])
    steps = len(order) // c["accum"]
    random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    proc, model = load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    checkpoint = find_checkpoint(out) if resume else None
    model = PeftModel.from_pretrained(model, str(checkpoint), is_trainable=True) if checkpoint else add_lora(model, c)
    learning = count_learning(model)
    describe(c, len(photos), steps, learning)
    missing = [p for p in c["lora"] if not learning[p]]
    if missing:
        raise SystemExit(f"these parts should learn, but do not: {missing}")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=c["lr"])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1 - s / steps))  # falls to 0 in a line
    start, before = restore(checkpoint, optimizer, schedule) if checkpoint else (0, 0.0)
    if checkpoint:
        print(f"continue after step {start}/{steps}", flush=True)

    model.train()
    began, step, losses, photo_seconds = time.time(), start, [], []
    seconds = lambda: before + time.time() - began
    with (out / "train_log.csv").open("a" if checkpoint else "w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        if not checkpoint:
            log.writerow(["step", "loss", "elapsed_s", *(f"grad_{p}" for p in LAYERS)])
        try:
            while step < steps:
                for k in range(step * c["accum"], (step + 1) * c["accum"]):
                    t = time.perf_counter()
                    photo = photos.iloc[order[k]]
                    with Image.open(IMAGES / f"{photo.image_id}.jpg") as image:
                        image = image.convert("RGB")
                    if c.get("crop"):
                        image = cut(image, boxes[photo.image_id])
                    if c.get("vary"):
                        image = vary(image, f"{c['seed']}-{k}")
                    batch = training_example(proc, enlarge(image, c.get("scale", 1)), photo.species, text).to(model.device)
                    loss = model(**batch).loss
                    (loss / c["accum"]).backward()  # add up the gradients of a few photos, then take one step
                    losses.append(loss.item())
                    photo_seconds.append(time.perf_counter() - t)
                norms = gradient_norms(model) if step == start or (step + 1) % 10 == 0 or smoke else None
                if step == start:
                    print("gradient norm at the first step: " + ", ".join(f"{k} {v:.4g}" for k, v in norms.items()), flush=True)
                    silent = [p for p in c["lora"] if not norms[p] > 0]
                    if silent:
                        raise SystemExit(f"no gradient reaches {silent}: stop")
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                step += 1
                if step % 10 == 0 or smoke:
                    mean, left = sum(losses) / len(losses), (time.time() - began) / (step - start) * (steps - step)
                    log.writerow([step, round(mean, 4), round(seconds()), *(f"{norms[p]:.4g}" for p in LAYERS)])
                    file.flush()
                    print(f"step {step}/{steps} loss {mean:.4f}, {seconds() / 60:.1f} min, left about {left / 60:.0f} min", flush=True)
                    losses = []
                why = "the GPU was too hot (STOP file)" if (out / "STOP").exists() else \
                    "the GPU monitor is not running" if not smoke and not monitor_runs(out) else None
                if step < steps and (why or step % SAVE_EVERY == 0):
                    save_checkpoint(out, model, optimizer, schedule, step, seconds())
                if why and step < steps:
                    raise InterruptedError(why)
        except (KeyboardInterrupt, InterruptedError) as e:
            if step > start:
                save_checkpoint(out, model, optimizer, schedule, step, seconds())
            why = str(e) or "Ctrl+C"
            record(f"{name}: stopped at step {step}/{steps}: {why}")
            print(f"stopped safely at step {step}/{steps}: {why}. Continue with --resume", flush=True)
            return

    model.save_pretrained(out)
    peak = [f() / 2**30 if torch.cuda.is_available() else 0.0 for f in (torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved)]
    per_photo = statistics.median(photo_seconds)
    summary = (f"{name}: training done. learns: {', '.join(c['lora'])}; photos {len(photos)}, steps {steps}, {seconds() / 60:.1f} min, "
               f"{per_photo:.2f} s per photo, peak memory {peak[0]:.2f} GiB used, {peak[1]:.2f} GiB reserved")
    if smoke:
        (RESULTS / "smoke.json").write_text(json.dumps({"lora": c["lora"], "seconds_per_photo": per_photo, "allocated_gib": peak[0], "reserved_gib": peak[1]}))
    record(summary)
    print(summary)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="a name in configs/, for example smoke or stage1_1000")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    c = json.loads((CONFIGS / f"{a.config}.json").read_text(encoding="utf-8"))
    out = WEIGHTS / a.config
    photos = choose_photos(c["photos"], c["seed"])
    if a.dry_run:
        describe(c, len(photos), len(photos) * c["epochs"] // c["accum"], count_without_gpu(c))
        print("dry run: nothing written")
        return
    out.mkdir(parents=True, exist_ok=True)
    started = (out / "config.json").exists()
    if a.resume:
        if not find_checkpoint(out):
            raise SystemExit("--resume: no checkpoint in this folder")
        if json.loads((out / "config.json").read_text(encoding="utf-8")) != c:
            raise SystemExit("--resume: the config changed since the run started")
    elif a.config != "smoke" and started and (find_checkpoint(out) or (out / "adapter_config.json").exists()):
        raise SystemExit(f"{out} already holds a run: add --resume, or rename that folder")
    if a.config != "smoke" and not monitor_runs(out):
        raise SystemExit(f"start the monitor in a second terminal first:\n  .\\py src\\monitor_gpu.py --exp weights\\{a.config}")
    (out / "STOP").unlink(missing_ok=True)  # from an earlier stop; the monitor writes a new one if it is still hot
    (out / "config.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
    record(f"{a.config}: {'continued' if a.resume else 'started'}. settings: {json.dumps(c)}")
    keep_awake(True)
    watcher = watch_training(a.config, a.resume)  # kept until the end: its pipe tells W&B that the training runs
    try:
        train(a.config, c, out, photos, a.resume)
    except BaseException as e:
        record(f"{a.config}: FAILED: {type(e).__name__}: {str(e)[:300]}")
        raise
    finally:
        keep_awake(False)
        if watcher:
            watcher.stdin.close()


if __name__ == "__main__":
    main()
