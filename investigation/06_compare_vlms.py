"""Result 6: does the new adapter (v2) help the VLM and the whole system, compared with step50 and the teammate?

  python investigation/06_compare_vlms.py [--vlm name=path ...] [--base step50] [--new v2]

1. VLM alone: all images, hard images, the boosted groups, the other 16 species, and how often a non-gull
   is called a gull (the risk of giving gulls more training images).
2. Whole system with the gated rule at the CURRENT thresholds (0.8 / 0.95; not re-tuned for the new VLM),
   scored every-species-equal and usage-weighted.
3. Paired bootstrap: the same images scored by both systems, resampled 4000 times; if the 95% interval of the
   difference is entirely above 0 the gain is unlikely to be luck.
Selection warning: the boosted groups were chosen after looking at this same val_v2, so these numbers can be
somewhat optimistic. No GPU needed.
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import GROUPS, Tee, Val, paired_bootstrap, parse_vlms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", nargs="*", help="name=path, default: step50, teammate, v2")
    ap.add_argument("--base", default="step50")
    ap.add_argument("--new", default="v2")
    a = ap.parse_args()
    out, v = Tee("06_compare_vlms"), Val()
    vlms = {k: v.load_vlm(p) for k, p in parse_vlms(a.vlm).items()}
    boosted = np.isin(v.sp, sum(GROUPS.values(), []))
    gull = v.in_group("gulls")

    r = {}
    for k, (_, pred, _) in vlms.items():
        ok = pred == v.y
        said_gull = np.isin([v.common.get(p, "") for p in pred], GROUPS["gulls"])
        r[k] = {"all": ok.mean(), f"hard ({v.hard.sum()})": ok[v.hard].mean(),
                **{g: ok[v.in_group(g)].mean() for g in GROUPS}, "gulls on hard": ok[v.hard & gull].mean(),
                f"other species ({(~boosted).sum()} img)": ok[~boosted].mean(),
                "non-gull called gull (count)": int((said_gull & ~gull).sum())}
    out(f"== 1) VLM alone, accuracy on {len(v.ids)} val_v2 images")
    out.table(pd.DataFrame(r))

    out("\n== 2) whole system, gated rule t_vote=0.8 t_solo=0.95 (thresholds NOT re-tuned)")
    fused = {k: v.fused(raw) for k, (raw, _, _) in vlms.items()}
    s = {k: {**v.system_metrics(f), "gull accuracy": v.system_metrics(f, gull)["accuracy"]} for k, f in fused.items()}
    out.table(pd.DataFrame(s))

    out("\n== 3) paired bootstrap, difference per image")
    if a.new in fused:
        for other in [k for k in fused if k != a.new]:
            fn, fo = fused[a.new], fused[other]
            out(f"  accuracy       {a.new} - {other}: {paired_bootstrap(fn == v.y, fo == v.y)}")
            out(f"  wrong / upload {a.new} - {other}: "
                f"{paired_bootstrap((fn != '') & (fn != v.y), (fo != '') & (fo != v.y))}")
    out("\nwarning: the boosted groups were chosen on this val_v2, so the v2 numbers may be somewhat optimistic")
    out.close()


if __name__ == "__main__":
    main()
