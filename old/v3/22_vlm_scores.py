# The probability that v2 gives to EACH of the 25 species, not only to its answer (EXPERIMENTS.md, ideas 4, 5 and 6).
# From these scores come the margin, the entropy, the top 3, and averages over views and prompts.
#
#   .venv\Scripts\python.exe v3\22_vlm_scores.py --run plain            (GPU; also: flip, zoom, marks, reverse, fewshot)
#   .venv\Scripts\python.exe v3\22_vlm_scores.py --run plain,flip,zoom,marks,reverse,fewshot
#   .venv\Scripts\python.exe v3\22_vlm_scores.py --run plain --limit 20  (a quick test)
# Writes weights\experiments\vlm_scores\<run>.jsonl, one line per image; a stopped run continues where it was.
#
# How: the photo and the question go through the model once. Then the 25 possible answers are scored in one batch that
# reuses this work, so one image needs two passes instead of one pass per written token.

import argparse
import json
import pathlib
import statistics
import sys
import time

import pandas as pd
import torch
from PIL import Image, ImageOps

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from my_vlm import load, prompt_short, question, tokenize  # noqa: E402

OUT = ROOT / "weights" / "experiments" / "vlm_scores"
RUNS = ("plain", "flip", "zoom", "marks", "reverse", "fewshot")
MARKS = """Check these differences between similar species:
- Ring-billed Gull: yellow bill with a black ring near the tip, yellow legs, pale eye. American Herring Gull: larger, pink legs, thick yellow bill with a red spot, pale eye. California Gull: yellow-green legs, dark eye, red and black marks on the bill.
- Downy Woodpecker: small, bill much shorter than the head. Hairy Woodpecker: larger, bill about as long as the head.
- Song Sparrow: thick brown streaks that meet in a spot on the breast. Savannah Sparrow: fine streaks, yellow above the eye, short tail. Lincoln's Sparrow: thin crisp streaks on a buff breast, gray face. House Sparrow: breast without streaks.
"""


def open_rgb(image_id: str) -> Image.Image:
    return Image.open(ROOT / "data" / "images" / f"{image_id}.jpg").convert("RGB")


def zoom(image: Image.Image, keep: float = 0.75) -> Image.Image:
    w, h = image.size
    return image.crop((round(w * (1 - keep) / 2), round(h * (1 - keep) / 2), round(w * (1 + keep) / 2), round(h * (1 + keep) / 2)))


def examples() -> list[tuple[str, str]]:
    """One training photo of each gull, from observers of no evaluation image. Fixed by the seed."""
    split = pd.read_csv(ROOT / "data" / "split_v2.csv")
    ids = set(all_ids())
    pool = split[(split.split_v2 == "train") & ~split.observer_id.isin(set(split[split.image_id.isin(ids)].observer_id))]
    gulls = pool[pool.species.str.startswith("Larus")].groupby("species").sample(1, random_state=0)
    return list(zip(gulls.image_id, gulls.species))


def all_ids() -> list[str]:
    return ((ROOT / "data" / "val_v2_ids.txt").read_text().split()
            + (ROOT / "investigation" / "results" / "14_fusion_ids.txt").read_text().split())


def chat(run: str, image: Image.Image, shown: list) -> list[dict]:
    """The conversation for one photo in one of the runs."""
    text = prompt_short()
    if run == "flip":
        image = ImageOps.mirror(image)
    elif run == "zoom":
        image = zoom(image)
    elif run == "marks":
        head, tail = text.rsplit("\n", 1)
        text = f"{head}\n{MARKS}{tail}"
    elif run == "reverse":
        head, *names, tail = text.split("\n")
        text = "\n".join([head, *names[::-1], tail])
    turns = []
    if run == "fewshot":
        for photo, species in shown:
            turns += [question(photo, text), {"role": "assistant", "content": [{"type": "text", "text": json.dumps({"species": species})}]}]
    return turns + [question(image, text)]


def answer_tokens(proc) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokens of the 25 possible answers with the end token, padded on the right, and a mask."""
    names = pd.read_csv(ROOT / "taxonomy.csv").scientific_name
    rows = [proc.tokenizer(json.dumps({"species": s}), add_special_tokens=False)["input_ids"] + [proc.tokenizer.eos_token_id] for s in names]
    longest = max(map(len, rows))
    ids = torch.tensor([r + [proc.tokenizer.pad_token_id] * (longest - len(r)) for r in rows])
    return ids, torch.tensor([[1] * len(r) + [0] * (longest - len(r)) for r in rows])


@torch.no_grad()
def score(proc, model, turns: list[dict], answers: torch.Tensor, mask: torch.Tensor) -> list[float]:
    """log P(answer | photo, question) for each of the 25 answers."""
    batch = tokenize(proc, [turns], add_generation_prompt=True).to(model.device)
    first = model(**batch, use_cache=True, logits_to_keep=1)
    cache, n, k = first.past_key_values, batch["input_ids"].shape[1], len(answers)
    cache.batch_repeat_interleave(k)
    delta = next(m.rope_deltas for m in model.modules() if getattr(m, "rope_deltas", None) is not None)
    # positions continue after the prompt; a photo uses fewer positions than tokens, which delta corrects
    position = (n + torch.arange(answers.shape[1], device=model.device) + delta.reshape(-1)[0]).expand(3, k, -1)
    full_mask = torch.cat([batch["attention_mask"].expand(k, -1), mask.to(model.device)], 1)
    second = model(input_ids=answers.to(model.device), attention_mask=full_mask, position_ids=position, past_key_values=cache, use_cache=True)
    logits = torch.cat([first.logits[:, -1:].expand(k, -1, -1), second.logits[:, :-1]], 1).float()  # the logits before every answer token
    tokens = logits.log_softmax(-1).gather(2, answers.to(model.device).unsqueeze(2)).squeeze(2)
    return (tokens * mask.to(model.device)).sum(1).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="plain", help="comma-separated: " + ", ".join(RUNS))
    ap.add_argument("--adapter", default="weights/adapter_v2")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    runs = a.run.split(",")
    if set(runs) - set(RUNS):
        raise SystemExit(f"unknown run: {set(runs) - set(RUNS)}")
    ids = all_ids()[:a.limit or None]
    OUT.mkdir(parents=True, exist_ok=True)
    proc, model = load(str(ROOT / a.adapter))
    answers, mask = answer_tokens(proc)
    for run in runs:
        shown = [(open_rgb(i), s) for i, s in examples()] if run == "fewshot" else []
        file = OUT / f"{run}.jsonl"
        done = {json.loads(line)["image_id"] for line in file.read_text().splitlines()} if file.exists() else set()
        times = []
        with file.open("a", encoding="utf-8") as f:
            for image_id in (i for i in ids if i not in done):
                if (OUT / "STOP").exists():  # written by 02_monitor_gpu.py after one minute at 85 C or more
                    raise SystemExit(f"{run}: stopped safely; delete {OUT / 'STOP'} and run the same command again to continue")
                image, start = open_rgb(image_id), time.perf_counter()
                logp = score(proc, model, chat(run, image, shown), answers, mask)
                times.append(time.perf_counter() - start)
                f.write(json.dumps({"image_id": image_id, "logp": [round(x, 4) for x in logp], "seconds": round(times[-1], 3)}) + "\n")
                f.flush()
                if len(times) % 50 == 0:
                    print(f"{run}: {len(done) + len(times)}/{len(ids)}, p50 {statistics.median(times):.2f} s per image", flush=True)
        if times:
            peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            print(f"{run}: finished {len(ids)} images, p50 {statistics.median(times):.2f} s per image (one at a time), peak {peak:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
