# Evaluate an adapter on the dev set only (500 images from train). val_v2 is not used here.
# Uses the prompt the adapter was trained with (prompt.txt next to the adapter).
# The dev set has no CLIP or specialist answers, so this measures the VLM alone.
#
# Example:
#   .venv\Scripts\python.exe v3\04_eval_dev.py --adapter weights\experiments\prompt_orig
# Writes <adapter>\dev_predictions.jsonl and investigation\results\13_dev_<name>.txt (overwritten if it exists)

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vlm"))
sys.path.insert(0, str(ROOT))
from common import generate, load, normalise  # noqa: E402

BATCH = 8
DEV_IDS = ROOT / "investigation" / "results" / "13_dev_ids.txt"


def paired_ci(a: np.ndarray, b: np.ndarray, n: int = 4000, seed: int = 0) -> str:
    d = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(seed)
    s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return f"{d.mean():+.3f} [95% CI {np.percentile(s, 2.5):+.3f}, {np.percentile(s, 97.5):+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="experiment folder with adapter files and prompt.txt")
    ap.add_argument("--compare", default=None, help="another dev_predictions.jsonl to compare with (paired)")
    a = ap.parse_args()
    adapter = (ROOT / a.adapter).resolve() if not pathlib.Path(a.adapter).is_absolute() else pathlib.Path(a.adapter).resolve()
    name = adapter.name
    text = (adapter / "prompt.txt").read_text(encoding="utf-8")

    ids = DEV_IDS.read_text(encoding="utf-8").split()
    sp = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id")
    truth = np.array([sp.loc[i, "species"] for i in ids])

    proc, model = load(str(adapter))
    rows, t0 = [], time.time()
    for k in range(0, len(ids), BATCH):
        chunk = ids[k:k + BATCH]
        imgs = [Image.open(ROOT / "data" / "images" / f"{i}.jpg").convert("RGB") for i in chunk]
        for i, r in zip(chunk, generate(proc, model, imgs, text, max_new_tokens=40)):
            rows.append({"image_id": i, "species": normalise(r["parsed"].get("species", "")),
                         "token_prob": round(r["token_prob"], 4), "raw": r["raw"]})
    elapsed = time.time() - t0
    pred_path = adapter / "dev_predictions.jsonl"
    pred_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    pred = np.array([r["species"] for r in rows])
    prob = np.array([r["token_prob"] for r in rows])
    ok = pred == truth
    lines = [f"== dev evaluation: {name} (prompt from {adapter / 'prompt.txt'})",
             f"n = {len(ids)} dev images (train-only, observer-disjoint from training subset and val_v2)",
             f"accuracy (VLM alone, every image counts): {ok.mean():.3f}",
             f"time: {elapsed / len(ids):.2f} s per image (batch {BATCH}, mean, includes batching)"]
    for cut in (0.8, 0.95):
        ans = prob >= cut
        wrong = ans & ~ok
        lines.append(f"  if answering only at token_prob >= {cut}: coverage {ans.mean():.3f}, "
                     f"error when answering {wrong.sum() / max(1, ans.sum()):.3f}, wrong per image {wrong.mean():.3f}")
    if a.compare:
        other = pd.read_json(a.compare, lines=True).set_index("image_id").loc[ids]
        ok_o = (other.species.map(normalise) == truth)
        lines.append(f"paired accuracy {name} - {pathlib.Path(a.compare).parent.name}: {paired_ci(ok, ok_o.to_numpy())}")
    text_out = "\n".join(lines)
    print(text_out)
    out_txt = ROOT / "investigation" / "results" / f"13_dev_{name}.txt"
    out_txt.write_text(text_out + "\n", encoding="utf-8")
    print(f"(saved {out_txt.resolve().relative_to(ROOT)} and {pred_path.resolve().relative_to(ROOT)})")


if __name__ == "__main__":
    main()
