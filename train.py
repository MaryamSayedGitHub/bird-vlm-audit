"""QLoRA fine-tune of Qwen3-VL-2B on the observer-disjoint train split (data/split_v2.csv).

  python train.py --max-per-class 150 --epochs 1 --out weights/adapter

Target per image: {"species": "<scientific name>"} only.
"""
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

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vlm"))
from common import load  # noqa: E402
from my_vlm import prompt_short  # noqa: E402


def batch_for(proc, image, answer, text):
    user = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}
    full = proc.apply_chat_template([[user, {"role": "assistant", "content": [{"type": "text", "text": answer}]}]],
                                    tokenize=True, return_dict=True, return_tensors="pt")
    n_prompt = proc.apply_chat_template([[user]], add_generation_prompt=True, tokenize=True,
                                        return_dict=True, return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100  # the loss covers only the answer tokens
    full["labels"] = labels
    return full.to("cuda")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-per-class", type=int, default=0, help="0 = use all")
    ap.add_argument("--save-every", type=int, default=25, help="optimizer steps")
    ap.add_argument("--resume", action="store_true", help="continue from the last saved checkpoint in --out")
    ap.add_argument("--out", default="weights/adapter")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    sp = pd.read_csv(ROOT / "data" / "split_v2.csv")
    train = sp[sp.split_v2 == "train"]
    if a.max_per_class:
        train = pd.concat([g.sample(min(len(g), a.max_per_class), random_state=a.seed)
                           for _, g in train.groupby("species")])
    train = train.reset_index(drop=True)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_args.json").write_text(json.dumps({**vars(a), "n_train_images": len(train)}, indent=2))
    print("training images:", len(train), flush=True)

    text = prompt_short()
    proc, model = load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    start_step = 0
    if a.resume and (out / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(out), is_trainable=True)
        if (out / "step.txt").exists():
            start_step = int((out / "step.txt").read_text())
        else:  # checkpoint from an older run: last multiple of save_every not above the last logged step
            last = int(pd.read_csv(out / "train_log.csv").step.max())
            start_step = last // 100 * 100
        print("resuming from step", start_step, flush=True)
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    steps = a.epochs * len(train) // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))

    for _ in range(start_step):
        sched.step()
    resumed = start_step > 0
    log = (out / "train_log.csv").open("a" if resumed else "w", newline="")
    writer = csv.writer(log)
    if not resumed:
        writer.writerow(["step", "loss", "elapsed_s"])
    model.train()
    running, step, t0 = [], start_step, time.time()
    skip = start_step * a.accum
    for epoch in range(a.epochs):
        order = list(range(len(train)))
        random.Random(a.seed + epoch).shuffle(order)
        for k, i in enumerate(order):
            if epoch == 0 and k < skip:
                continue
            r = train.iloc[i]
            answer = json.dumps({"species": r.species})
            image = Image.open(ROOT / "data" / "images" / f"{r.image_id}.jpg").convert("RGB")
            loss = model(**batch_for(proc, image, answer, text)).loss / a.accum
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
                    print(f"step {step}/{steps} loss {m:.4f} elapsed {el / 60:.1f} min, "
                          f"eta {(el / max(1, step - start_step)) * (steps - step) / 60:.1f} min", flush=True)
                    running = []
                if step % a.save_every == 0:
                    model.save_pretrained(out)
                    (out / "step.txt").write_text(str(step))
    model.save_pretrained(out)
    (out / "step.txt").write_text(str(step))
    print("saved", out)


if __name__ == "__main__":
    main()