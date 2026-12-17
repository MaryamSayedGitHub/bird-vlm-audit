# Short training run for one adapter variant (a copy of train.py with extra options). train.py is unchanged.
# Extra options: --prompt, --rank, --lora (which part of the model learns), and the dev set is always kept out of training;
# --dry-run counts the images and checks the exclusions without loading the model or using the GPU;
# a STOP file in the output folder makes it save a checkpoint and stop.
#
# Example (dry run, safe):
#   .venv\Scripts\python.exe v3\03_train_variant.py --out weights\experiments\prompt_orig --prompt orig --max-per-class 40 --dry-run
# Example (real training, with the monitor running):
#   .venv\Scripts\python.exe v3\03_train_variant.py --out weights\experiments\prompt_orig --prompt orig --max-per-class 40
#
# Example (the vision part learns too):
#   .venv\Scripts\python.exe v3\03_train_variant.py --out weights\experiments\vision_lora --lora both
#
# The prompt must be the same in training and evaluation: it is saved in <out>\prompt.txt and <out>\train_args.json.

import argparse
import csv
import json
import pathlib
import random
import sys
import time

import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from my_vlm import load, prompt_short  # noqa: E402

DEV_IDS = ROOT / "investigation" / "results" / "13_dev_ids.txt"
VAL_IDS = ROOT / "data" / "val_v2_ids.txt"


# The layers that get LoRA. train.py uses "language". The vision part reads the photo; its mergers pass the result on.
LANGUAGE = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
VISION = r".*visual\.(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])|(merger|deepstack_merger_list\.\d+)\.linear_fc[12])"
LORA_LAYERS = {"language": LANGUAGE, "vision": VISION, "both": f"({LANGUAGE}|{VISION})"}


def names_lines(order: str) -> list[str]:
    tax = pd.read_csv(ROOT / "taxonomy.csv")
    rows = list(tax.itertuples())
    if order == "common":
        rows = sorted(rows, key=lambda t: t.common_name.lower())
    return [f"- {t.scientific_name} ({t.common_name})" for t in rows]


def make_prompt(kind: str) -> str:
    if kind == "orig":  # the prompt v2 was trained with (my_vlm.prompt_short)
        return prompt_short()
    if kind == "order":  # same text, species list sorted by common name
        return ("Identify the bird species in this photo. Choose only from this list:\n"
                + "\n".join(names_lines("common")) + "\n"
                'Answer with JSON only: {"species": "<scientific name from the list, or empty string if you are not sure>"}')
    if kind == "expert":  # expert persona + visible features to check; same list and same JSON answer
        return ("You are an expert ornithologist. Look at the bird's size, shape, beak, colours and feather "
                "patterns, then identify its species. Choose only from this list:\n"
                + "\n".join(names_lines("scientific")) + "\n"
                'Answer with JSON only: {"species": "<scientific name from the list, or empty string if you are not sure>"}')
    if kind == "short":  # shorter instruction, same list
        return ("Which bird is in this photo? Choose one name from this list:\n"
                + "\n".join(names_lines("scientific")) + "\n"
                'Answer with JSON only: {"species": "<scientific name>"}')
    raise SystemExit(f"unknown --prompt {kind!r}; use orig, short, order or expert")


def read_ids(path: pathlib.Path) -> set[str]:
    return set(path.read_text(encoding="utf-8").split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="new folder, e.g. weights\\experiments\\prompt_orig")
    ap.add_argument("--prompt", default="orig", choices=["orig", "short", "order", "expert"])
    ap.add_argument("--lora", default="language", choices=list(LORA_LAYERS), help="the part of the model that learns")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-per-class", type=int, default=40, help="images per species from the pool")
    ap.add_argument("--save-every", type=int, default=25, help="optimizer steps")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="count images and check exclusions, no model, no GPU")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    sp = pd.read_csv(ROOT / "data" / "split_v2.csv")
    dev = read_ids(DEV_IDS)
    val = read_ids(VAL_IDS)
    dev_observers = set(sp[sp.image_id.isin(dev)].observer_id)
    # observer-disjoint: drop every image of a dev observer, not only the dev images themselves
    pool = sp[(sp.split_v2 == "train") & (~sp.observer_id.isin(dev_observers))]
    train = pd.concat([g.sample(min(len(g), a.max_per_class), random_state=a.seed) for _, g in pool.groupby("species")])
    train = train.reset_index(drop=True)
    checks = {
        "train images": len(train),
        "species": train.species.nunique(),
        "dev images in train (must be 0)": int(train.image_id.isin(dev).sum()),
        "val_v2 images in train (must be 0)": int(train.image_id.isin(val).sum()),
        "dev observers in train (must be 0)": int(train.observer_id.isin(dev_observers).sum()),
    }
    for k, v in checks.items():
        print(f"{k}: {v}")
    if checks["dev images in train (must be 0)"] or checks["val_v2 images in train (must be 0)"] \
            or checks["dev observers in train (must be 0)"]:
        raise SystemExit("exclusion check FAILED: stop")
    if a.dry_run:
        print("dry run: nothing loaded, nothing written")
        return

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "STOP").exists():  # left over from an earlier safe stop; the monitor writes a new one if still hot
        (out / "STOP").unlink()
    text = make_prompt(a.prompt)
    (out / "prompt.txt").write_text(text, encoding="utf-8")
    run_args = {**vars(a), "n_train_images": len(train), "prompt_text_file": "prompt.txt"}
    args_file = out / "train_args.json"
    if a.resume and args_file.exists():
        old = json.loads(args_file.read_text())
        diff = {k: (old.get(k), v) for k, v in run_args.items() if k != "resume" and old.get(k) != v}
        if diff:
            raise SystemExit(f"--resume with different settings: {diff}")
    else:
        args_file.write_text(json.dumps(run_args, indent=2), encoding="utf-8")
    from_ckpt = a.resume and (out / "adapter_config.json").exists()
    if from_ckpt and not (out / "step.txt").exists():
        raise SystemExit("--resume: step.txt missing; cannot know the saved step")

    proc, model = load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    start_step = 0
    if from_ckpt:
        model = PeftModel.from_pretrained(model, str(out), is_trainable=True)
        start_step = int((out / "step.txt").read_text())
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                                 target_modules=LORA_LAYERS[a.lora]))
    for part, key in (("language", "language_model"), ("vision", "visual")):
        n = sum(p.numel() for name, p in model.named_parameters() if p.requires_grad and key in name)
        print(f"numbers that learn in the {part} part: {n:,}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    steps = a.epochs * len(train) // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    for _ in range(start_step):
        sched.step()
    resumed = start_step > 0
    log = (out / "train_log.csv").open("a" if resumed else "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    if not resumed:
        writer.writerow(["step", "loss", "elapsed_s"])
    model.train()
    running, step, t0 = [], start_step, time.time()
    skip = start_step * a.accum

    def save(tag: str):
        model.save_pretrained(out)
        (out / "step.txt").write_text(str(step), encoding="utf-8")
        print(f"saved checkpoint at step {step} ({tag})", flush=True)

    for epoch in range(a.epochs):
        order = list(range(len(train)))
        random.Random(a.seed + epoch).shuffle(order)
        for k, i in enumerate(order):
            if epoch == 0 and k < skip:
                continue
            r = train.iloc[i]
            answer = json.dumps({"species": r.species})
            image = Image.open(ROOT / "data" / "images" / f"{r.image_id}.jpg").convert("RGB")
            user = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}
            full = proc.apply_chat_template([[user, {"role": "assistant", "content": [{"type": "text", "text": answer}]}]],
                                            tokenize=True, return_dict=True, return_tensors="pt")
            n_prompt = proc.apply_chat_template([[user]], add_generation_prompt=True, tokenize=True,
                                                return_dict=True, return_tensors="pt")["input_ids"].shape[1]
            labels = full["input_ids"].clone()
            labels[:, :n_prompt] = -100
            full["labels"] = labels
            loss = model(**full.to("cuda")).loss / a.accum
            loss.backward()
            running.append(loss.item() * a.accum)
            if (k + 1) % a.accum == 0:
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    el = time.time() - t0
                    m = sum(running) / len(running)
                    writer.writerow([step, round(m, 4), round(el)])
                    log.flush()
                    print(f"step {step}/{steps} loss {m:.4f} elapsed {el / 60:.1f} min", flush=True)
                    running = []
                if step % a.save_every == 0:
                    save("every")
                if (out / "STOP").exists():
                    save("STOP file from monitor")
                    print("stopped safely; resume with --resume", flush=True)
                    return
    save("end")
    print(f"{(time.time() - t0) / 60:.1f} min for {step - start_step} steps, peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print("done", out)


if __name__ == "__main__":
    main()
