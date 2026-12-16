"""Experiment 2 (no training): how much does the wording of the prompt change the v2 answers?

  .venv\\Scripts\\python.exe investigation\\14_prompt_sensitivity.py --pred-out <file outside the protected folders>

The adapter was trained with my_vlm.prompt_short(). A different wording is a train/test mismatch, so this is a
SENSITIVITY check: a big drop means the answers depend on the exact wording. It is not a proposal to ship
the new wording. Greedy decoding (do_sample=False) is already used in vlm/common.py; the species list is already
in the prompt, so these are the only prompt levers without training.

Writes the predictions to --pred-out (not to out/ or weights/), and appends the summary to
investigation/results/12_improvements.txt. Uses the GPU: run nothing else on it at the same time.
"""
import argparse
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vlm"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "investigation"))

import json  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from common import generate, load, normalise  # noqa: E402
from evalkit import RESULTS, Val, paired_bootstrap  # noqa: E402
from my_vlm import prompt_short  # noqa: E402

BATCH = 8


def variant_prompt() -> str:
    """Same species list, different wording and a different answer instruction."""
    base = prompt_short()
    lines = base.splitlines()
    names = "\n".join(lines[1:-1])
    return ("Which bird is in this photo? Pick exactly one name from this list:\n"
            f"{names}\n"
            'Reply only with JSON: {"species": "<name from the list>"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-out", required=True)
    a = ap.parse_args()
    v = Val()
    text = variant_prompt()
    proc, model = load(str(ROOT / "weights" / "adapter_v2"))
    rows, t0 = [], time.time()
    for k in range(0, len(v.ids), BATCH):
        ids = v.ids[k:k + BATCH]
        imgs = [Image.open(ROOT / "data" / "images" / f"{i}.jpg").convert("RGB") for i in ids]
        res = generate(proc, model, imgs, text, max_new_tokens=40)
        for i, r in zip(ids, res):
            rows.append({"image_id": i, "species": normalise(r["parsed"].get("species", "")),
                         "token_prob": round(r["token_prob"], 4), "raw": r["raw"]})
        if k % 80 == 0:
            print(f"{k + len(ids)}/{len(v.ids)} ({time.time() - t0:.0f} s)", flush=True)
    elapsed = time.time() - t0
    pathlib.Path(a.pred_out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    new_raw = {r["image_id"]: r for r in rows}
    _, base_vs, base_p = v.load_vlm(ROOT / "out" / "val_v2_adapter_v2.jsonl")
    new_vs = np.array([new_raw[i]["species"] for i in v.ids])
    new_p = np.array([new_raw[i]["token_prob"] for i in v.ids])
    lines = ["", "== Experiment 2: prompt wording (sensitivity only, no training)",
             f"Prompt B (variant): {text.splitlines()[0]} ... Reply only with JSON.",
             f"Run time: {elapsed:.0f} s for {len(v.ids)} images, batch {BATCH}, {elapsed / len(v.ids):.2f} s per image "
             "(includes batching; model loaded before the timer)."]
    y = v.y
    for name, vs, p in [("prompt A (training prompt, baseline)", base_vs, base_p), ("prompt B (variant)", new_vs, new_p)]:
        from fuse import fuse  # noqa: E402
        f = fuse(v.clip, v.spec, {i: {"species": vs[k], "token_prob": p[k]} for k, i in enumerate(v.ids)},
                 v.norm, t_vote=0.8, t_solo=0.95, ids=v.ids)
        sysp = np.array([f.get(i, "") for i in v.ids])
        alone = vs == y
        commit = sysp != ""
        wrong = commit & (sysp != y)
        lines.append(f"  {name}: VLM alone accuracy {alone.mean():.3f}; system (0.8/0.95) accuracy {(sysp == y).mean():.3f}, "
                     f"coverage {commit.mean():.3f}, error when answering {wrong.sum() / max(1, commit.sum()):.3f}, "
                     f"wrong per upload {wrong.mean():.3f}")
    alone_a, alone_b = base_vs == y, new_vs == y
    lines.append(f"  VLM alone, prompt B - prompt A accuracy: {paired_bootstrap(alone_b, alone_a)}")
    text_out = "\n".join(lines)
    print(text_out)
    with (RESULTS / "12_improvements.txt").open("a", encoding="utf-8") as f:
        f.write(text_out + "\n")


if __name__ == "__main__":
    main()
