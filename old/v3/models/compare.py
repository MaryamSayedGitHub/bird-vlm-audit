# One table for all models: parameters, licence, dev accuracy, time, memory, and the difference from the reference. CPU only.
#
#   .venv\Scripts\python.exe v3\models\compare.py
# Adds the table to investigation\results\14_models.txt. "Clear" means that the 95% interval of the paired difference
# (bootstrap over the 500 dev images) excludes 0.

import json
import pathlib
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "investigation" / "results"
EXP = ROOT / "weights" / "experiments"
REFERENCE = "qwen3_vl_2b"
MODELS = [REFERENCE, "qwen3_5_2b", "minicpm_v4_7_1b"]

truth = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id").species
ids = (RESULTS / "13_dev_ids.txt").read_text(encoding="utf-8").split()
params = json.loads((RESULTS / "14_model_params.json").read_text(encoding="utf-8"))


def right(name: str) -> np.ndarray:
    d = pd.read_json(EXP / name / "dev_predictions.jsonl", lines=True).set_index("image_id")
    return (d.species.loc[ids].to_numpy() == truth.loc[ids].to_numpy()).astype(float)


def interval(d: np.ndarray, n: int = 4000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


lines = [f"{datetime.now():%Y-%m-%d %H:%M} comparison on dev, 1,000 training images each, n={len(ids)}",
         "| Model | Parameters (weight files) | Licence | Dev accuracy | p50 per image, batch 8 | Peak allocated | Difference from the reference |",
         "|---|---|---|---|---|---|---|"]
for name in MODELS:
    p, f = params[name], EXP / name / "dev_metrics.json"
    head = f"| {p['model']} | {p['total'] / 1e9:.3f}B | {p['licence']} | "
    if not f.exists():
        lines.append(head + "not measured | - | - | - |")
        continue
    m = json.loads(f.read_text(encoding="utf-8"))
    if name == REFERENCE:
        diff = "reference"
    else:
        d = right(name) - right(REFERENCE)
        lo, hi = interval(d)
        verdict = "clearly better" if lo > 0 else "clearly worse" if hi < 0 else "no clear difference"
        diff = f"{d.mean() * 100:+.1f} points [{lo * 100:+.1f}, {hi * 100:+.1f}]: {verdict}"
    lines.append(head + f"{m['accuracy']:.1%} | {m['p50_s']:.2f} s | {m['peak_allocated_gib']:.2f} GiB | {diff} |")
text = "\n".join(lines)
with (RESULTS / "14_models.txt").open("a", encoding="utf-8") as out:
    out.write("\n" + text + "\n\n")
print(text)
