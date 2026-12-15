"""Analysis 4: which species are hard, how often the app sees them, and what the VLM confuses them with.

  python investigation/04_species_and_usage.py [--vlm name=path]     (default: step50, the evidence used for v2)

Per species: images in val_v2, share of hard images, fused accuracy and wrong answers (gated rule 0.8 / 0.95),
VLM accuracy on hard images, and share of app uploads (app_uploads.csv).
Then the fused system scored two ways: every species equal (as val_v2 is balanced) and usage-weighted
(each species weighted by its uploads, the way the app is used), and the VLM's most common mistakes on hard images.
This is the evidence behind configs/per_class_v2.json (more training images for gulls, sparrows, woodpeckers).
Writes investigation/results/04_per_species.csv. No GPU needed.
"""
import argparse
import collections
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import RESULTS, Tee, Val, parse_vlms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", nargs="*", default=["step50=out/val_v2_mine.jsonl"], help="one name=path")
    a = ap.parse_args()
    out, v = Tee("04_species_and_usage"), Val()
    name, path = next(iter(parse_vlms(a.vlm).items()))
    raw, pred, _ = v.load_vlm(path)
    fused = v.fused(raw)
    out(f"VLM: {name} ({path.name}); fused with the gated rule t_vote=0.8 t_solo=0.95\n")

    total = sum(v.uploads.values())
    d = pd.DataFrame({"species": v.sp, "hard": v.hard, "fused_right": fused == v.y,
                      "fused_wrong": (fused != "") & (fused != v.y), "vlm_right_on_hard": np.where(v.hard, pred == v.y, np.nan)})
    g = d.groupby("species").agg(n=("hard", "size"), hard=("hard", "sum"), hard_share=("hard", "mean"),
                                 fused_acc=("fused_right", "mean"), fused_wrong=("fused_wrong", "mean"),
                                 vlm_on_hard=("vlm_right_on_hard", "mean"))
    g["usage_%"] = [100 * v.uploads[s] / total for s in g.index]
    g = g.sort_values("usage_%", ascending=False)
    out("== per species (sorted by app usage)")
    out.table(g, 2)
    g.round(4).to_csv(RESULTS / "04_per_species.csv")
    out(f"\ntop 6 species = {g['usage_%'].head(6).sum():.0f}% of uploads")

    m = v.system_metrics(fused)
    out(f"\n== fused system, every species equal: accuracy {m['accuracy']:.3f}, wrong per upload {m['wrong_per_upload']:.3f}")
    out(f"== fused system, usage-weighted:      accuracy {m['usage_w_accuracy']:.3f}, wrong per upload {m['usage_w_wrong_per_upload']:.3f}")

    conf = collections.Counter((v.common[t], v.common[p]) for t, p, h in zip(v.y, pred, v.hard) if h and p != t)
    out(f"\n== {name}'s most common mistakes on hard images (true -> said)")
    for (t, p), n in conf.most_common(12):
        out(f"  {n:3d}  {t} -> {p}")
    out.close()


if __name__ == "__main__":
    main()
