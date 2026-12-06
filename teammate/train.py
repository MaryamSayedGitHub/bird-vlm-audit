"""Fine-tune the VLM component on our training split (QLoRA).

Target per image: {"species": <label>, "confidence": 0.95, "field_marks": <marks for that species>}.
Saves the adapter to teammate/adapter and the loss log to teammate/train_log.csv.
"""
import csv
import json
import pathlib
import random
import sys

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vlm"))
from common import load, prompt  # noqa: E402

EPOCHS, LR, ACCUM, SEED = 1, 1e-4, 8, 0


def batch_for(proc, image, answer, text):
    user = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}
    full = proc.apply_chat_template([[user, {"role": "assistant", "content": [{"type": "text", "text": answer}]}]],
                                    tokenize=True, return_dict=True, return_tensors="pt")
    n_prompt = proc.apply_chat_template([[user]], add_generation_prompt=True, tokenize=True,
                                        return_dict=True, return_tensors="pt")["input_ids"].shape[1]
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100
    full["labels"] = labels
    return full.to("cuda")


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    meta = pd.read_csv(ROOT / "data" / "metadata.csv")
    train = meta[meta.split == "train"].reset_index(drop=True)
    marks = json.loads((ROOT / "teammate" / "field_marks.json").read_text())
    text = prompt()

    proc, model = load()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    steps = EPOCHS * len(train) // ACCUM
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))

    log = (ROOT / "teammate" / "train_log.csv").open("w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "loss"])
    model.train()
    running, step = [], 0
    for epoch in range(EPOCHS):
        order = list(range(len(train)))
        random.shuffle(order)
        for k, i in enumerate(order):
            r = train.iloc[i]
            answer = json.dumps({"species": r.species, "confidence": 0.95, "field_marks": marks[r.species]})
            image = Image.open(ROOT / "data" / "images" / f"{r.image_id}.jpg").convert("RGB")
            loss = model(**batch_for(proc, image, answer, text)).loss / ACCUM
            loss.backward()
            running.append(loss.item() * ACCUM)
            if (k + 1) % ACCUM == 0:
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 25 == 0:
                    writer.writerow([step, round(sum(running) / len(running), 4)])
                    log.flush()
                    print(f"step {step}/{steps} loss {sum(running) / len(running):.4f}", flush=True)
                    running = []
    model.save_pretrained(ROOT / "teammate" / "adapter")


if __name__ == "__main__":
    main()
