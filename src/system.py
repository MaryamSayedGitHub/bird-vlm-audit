"""The whole system: the VLM (v2) and BioCLIP-2 answer each photo, combine.py joins them. Also measures time and memory.

  .\\py src\\system.py --ids data\\val_v2_ids.txt --limit 200 --out results\\combine\\system_val_v2.jsonl

One line per photo: {"image_id", "species" ("" = not sure), "probability", "vlm_species", "vlm_token_prob"}.
Time per photo includes reading the photo, both models and the joining, in batches of 8 (the first batch is left out:
it includes loading). The answers are checked against those of combine.py made from the saved answers of each part.
"""
import argparse
import json
import pathlib
import statistics
import time

import numpy as np
import torch
from PIL import Image

from bioclip import BioClip
from combine import CODE, SPECIES, Joint, answer
from crop import Finder, cut
from fuse import read
from my_vlm import generate, load, prompt_short
from paths import IMAGES, RESULTS, WEIGHTS, record
from evaluate import NORM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    ids = pathlib.Path(a.ids).read_text(encoding="utf-8").split()[:a.limit]
    joint, settings = Joint.load(WEIGHTS / "combine" / "params.json")
    torch.cuda.reset_peak_memory_stats()
    adapter = WEIGHTS / "adapter_v2"
    proc, vlm = load(adapter)
    bio, finder = BioClip(), Finder() if settings["crop"] else None
    text, seconds, rows = prompt_short(), [], []
    for k in range(0, len(ids), a.batch):
        chunk = ids[k:k + a.batch]
        torch.cuda.synchronize()
        began = time.perf_counter()
        images = []
        for i in chunk:
            with Image.open(IMAGES / f"{i}.jpg") as im:
                images.append(im.convert("RGB"))
        said = generate(proc, vlm, images, text)
        seen = [cut(im, b) for im, b in zip(images, finder.boxes(images))] if finder else images
        codes = np.array([CODE.get(NORM(s["species"]), -1) for s in said])
        probs = joint.probabilities(codes, np.array([s["token_prob"] for s in said]), bio.scores(seen))
        torch.cuda.synchronize()
        seconds.append((time.perf_counter() - began) / len(chunk))
        for i, s, pr, sp in zip(chunk, said, probs, answer(probs, settings["lam"])):
            rows.append({"image_id": i, "species": sp, "probability": round(float(pr.max()), 4),
                         "vlm_species": NORM(s["species"]), "vlm_token_prob": round(s["token_prob"], 4)})
        print(f"{min(k + a.batch, len(ids))}/{len(ids)}", flush=True)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    used, reserved = torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30
    p50 = statistics.median(seconds[1:] or seconds)

    # the same photos from the saved answers, as combine.py saw them
    v2 = read(RESULTS / "references" / "v2_val_v2.jsonl") | read(RESULTS / "references" / "v2_fusion.jsonl")
    saved = read(RESULTS / "bioclip" / ("crop.jsonl" if settings["crop"] else "whole.jsonl"))
    check = [r for r in rows if r["image_id"] in v2 and r["image_id"] in saved]
    same_vlm = sum(r["vlm_species"] == NORM(v2[r["image_id"]]["species"]) for r in check)
    if check:
        c = np.array([CODE.get(NORM(v2[r["image_id"]]["species"]), -1) for r in check])
        offline = answer(joint.probabilities(c, np.array([float(v2[r["image_id"]]["token_prob"]) for r in check]),
                                             np.array([saved[r["image_id"]]["logp"] for r in check])), settings["lam"])
        same = sum(r["species"] == o for r, o in zip(check, offline))
    summary = (f"system v2 + BioCLIP-2{' (cut photos)' if settings['crop'] else ''}: {len(rows)} photos, p50 {p50:.2f} s per photo "
               f"(batch {a.batch}), peak GPU memory {used:.2f} GiB used, {reserved:.2f} GiB reserved; "
               + (f"same answer as combine.py from saved answers: {same}/{len(check)} (VLM alone: {same_vlm}/{len(check)})" if check else "no saved answers to check"))
    record(summary)
    print(summary)


if __name__ == "__main__":
    main()
