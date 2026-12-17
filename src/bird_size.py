"""Find the bird in each test photo, then check if the VLM is wrong more often when the bird is small. CPU only.

  .\\py src\\bird_size.py               all test photos; run it again after a stop, it continues
  .\\py src\\bird_size.py --limit 8     a short try, no report

Detector: Faster R-CNN MobileNetV3 from torchvision, trained on COCO, which has the class "bird".
Writes data/bird_boxes.csv (the box of the surest bird in each photo) and results/bird_size.md.
Rule, fixed before the first run: cropping around the bird is worth a training only if accuracy on the photos with the
smaller bird is clearly lower. Photos are compared inside each species, so a hard species does not decide the result.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # never the GPU: a training may run there

import argparse
import csv
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import detection
from torchvision.transforms.functional import to_tensor

from crop import BIRD, MIN_SCORE
from fuse import normalizer
from paths import DATA, IMAGES, RESULTS, WEIGHTS, record

THREADS = 4          # few, to keep the laptop cool during a training
BOXES = DATA / "bird_boxes.csv"
COLUMNS = ["image_id", "score", "x0", "y0", "x1", "y1", "share"]  # share: part of the photo area inside the box
HARD = ("Ring-billed Gull", "American Herring Gull", "California Gull", "Song Sparrow", "Savannah Sparrow",
        "Lincoln's Sparrow", "House Sparrow", "Downy Woodpecker", "Hairy Woodpecker")
# model: its saved answers on photos that it was not trained on
ANSWERS = {"v2 (language only, 4,440 photos)": ["references/v2_val_v2.jsonl", "references/v2_fusion.jsonl"],
           "stage1_1000 (vision too, 1,000 photos)": ["stage1_1000/dev.jsonl", "stage1_1000/val_v2.jsonl"]}


def find_birds(ids: list[str]) -> None:
    done = set(pd.read_csv(BOXES).image_id) if BOXES.exists() else set()
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} photos, {len(todo)} to do", flush=True)
    if not todo:
        return
    torch.hub.set_dir(str(WEIGHTS / "detector"))
    model = detection.fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT").eval()
    began = time.time()
    with BOXES.open("a", newline="", encoding="utf-8") as file:
        out = csv.writer(file)
        if not done:
            out.writerow(COLUMNS)
        for n, i in enumerate(todo, 1):
            with Image.open(IMAGES / f"{i}.jpg") as image:
                image = image.convert("RGB")
            with torch.inference_mode():
                found = model([to_tensor(image)])[0]
            birds = [(s, b) for s, b, c in zip(found["scores"].tolist(), found["boxes"].tolist(), found["labels"].tolist()) if c == BIRD and s >= MIN_SCORE]
            if birds:
                score, (x0, y0, x1, y1) = max(birds)
                share = (x1 - x0) * (y1 - y0) / (image.width * image.height)
                out.writerow([i, round(score, 3), round(x0), round(y0), round(x1), round(y1), round(share, 4)])
            else:
                out.writerow([i, 0, "", "", "", "", ""])
            file.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"{n}/{len(todo)}, left about {(time.time() - began) / n * (len(todo) - n) / 60:.0f} min", flush=True)


def small_against_large(d: pd.DataFrame) -> tuple[float, float, float, float, float]:
    """Accuracy with the smaller and the larger birds (halves of each species), the difference, and its 95% interval."""
    rng, small, large, samples = np.random.default_rng(0), [], [], []
    for _, g in d.groupby("species"):
        right = g.sort_values("share").right.to_numpy(float)
        if len(right) < 4:
            continue
        half = len(right) // 2
        a, b = right[:half], right[-half:]
        small.append(a.mean())
        large.append(b.mean())
        samples.append(rng.choice(a, (4000, half)).mean(1) - rng.choice(b, (4000, half)).mean(1))
    low, high = np.percentile(np.mean(samples, axis=0), [2.5, 97.5])
    return np.mean(small), np.mean(large), np.mean(small) - np.mean(large), low, high


def report() -> None:
    boxes = pd.read_csv(BOXES).set_index("image_id")
    truth = pd.read_csv(DATA / "split_v2.csv").set_index("image_id").species
    taxa = pd.read_csv(DATA / "taxonomy.csv")
    common, norm = dict(zip(taxa.scientific_name, taxa.common_name)), normalizer(DATA / "taxonomy.csv")
    lines = ["# Is the VLM wrong more often when the bird is small?", "", "Made by `src/bird_size.py`. The photos of each species are cut into two halves: smaller and larger bird. Every species counts the same.", ""]
    summary = []
    for name, files in ANSWERS.items():
        rows = [json.loads(line) for f in files for line in (RESULTS / f).read_text(encoding="utf-8").splitlines()]
        d = pd.DataFrame({"image_id": [r["image_id"] for r in rows], "answer": [norm(r["species"]) for r in rows]}).drop_duplicates("image_id")
        d["species"] = d.image_id.map(truth)
        d["right"], d["share"], d["hard"] = d.answer == d.species, d.image_id.map(boxes.share), d.species.map(common).isin(HARD)
        seen, no_bird = d[d.share.notna()], d[d.share.isna()]
        lines += [f"## {name}", "", f"{len(d)} photos. Bird found in {len(seen)}; half of these birds fill less than {100 * seen.share.median():.0f}% of the photo.", "",
                  "| Photos | Smaller bird | Larger bird | Difference, points |", "|---|---|---|---|"]
        for what, part in (("All species", seen), ("The 9 hard species", seen[seen.hard])):
            a, b, diff, low, high = small_against_large(part)
            lines.append(f"| {what} | {100 * a:.1f}% | {100 * b:.1f}% | {100 * diff:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] |")
            summary.append(f"{name}, {what.lower()}: smaller {100 * a:.1f}%, larger {100 * b:.1f}%, {100 * diff:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]")
        if len(no_bird):
            lines += ["", f"No bird found: {len(no_bird)} photos, accuracy {100 * no_bird.right.mean():.1f}%."]
        lines += ["", "| Bird fills | Photos | Accuracy |", "|---|---|---|"]
        for low, high in ((0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 1.01)):
            g = seen[(seen.share >= low) & (seen.share < high)]
            lines.append(f"| {100 * low:.0f} to {min(100, 100 * high):.0f}% | {len(g)} | {100 * g.right.mean():.1f}% |" if len(g) else f"| {100 * low:.0f} to {min(100, 100 * high):.0f}% | 0 | |")
        lines.append("")
    (RESULTS / "bird_size.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    record("bird size: " + "; ".join(summary))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(THREADS)
    ids = [i for s in ("val_v2", "fusion", "dev") for i in (DATA / f"{s}_ids.txt").read_text(encoding="utf-8").split()]
    ids = list(dict.fromkeys(ids))
    find_birds(ids[:a.limit])
    if a.limit is None:
        report()


if __name__ == "__main__":
    main()
