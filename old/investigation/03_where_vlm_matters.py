"""Analysis 3: in which images does the VLM change the fused answer, and is its token_prob honest?

  python investigation/03_where_vlm_matters.py [--vlm name=path ...]

With the gated rule, when CLIP and the specialist give the same species that is the answer whatever the VLM says.
So the VLM only matters on the other ("hard") images. Prints, per VLM:
  1. the four cases (agree / disagree / one says not sure / both say not sure) and VLM accuracy in each,
  2. calibration: accuracy inside each token_prob bin (honest = high token_prob means right),
  3. on hard images: how many reach the vote / solo thresholds and how often they are right there.
No GPU needed.
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import Tee, Val, calibration, parse_vlms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", nargs="*", help="name=path, default: step50, teammate, v2")
    a = ap.parse_args()
    out, v = Tee("03_where_vlm_matters"), Val()
    vlms = {k: v.load_vlm(p) for k, p in parse_vlms(a.vlm).items()}

    case = np.where(v.agree, "agree", np.where((v.c == "") & (v.s == ""), "both_not_sure",
                    np.where((v.c == "") | (v.s == ""), "one_not_sure", "disagree")))
    t = pd.DataFrame({"case": case, "agreed_answer_right": np.where(v.agree, v.c == v.y, np.nan),
                      **{f"{k}_right": pred == v.y for k, (_, pred, _) in vlms.items()}})
    g = t.groupby("case").agg(n=("case", "size"), **{c: (c, "mean") for c in t.columns if c != "case"})
    out(f"== 1) CLIP vs specialist on {len(v.ids)} val_v2 images (VLM matters only outside 'agree')")
    out.table(g)
    out(f"hard images (not 'agree'): {v.hard.sum()} = {v.hard.mean():.0%}")

    out("\n== 2) calibration: accuracy inside each token_prob bin")
    for k, (_, pred, prob) in vlms.items():
        out(f"-- {k}")
        out.table(calibration(pred, prob, v.y))

    out("\n== 3) hard images: does the VLM reach the thresholds, and is it right then?")
    for k, (_, pred, prob) in vlms.items():
        ok = pred == v.y
        parts = [f"right overall {ok[v.hard].mean():.3f}"]
        for th in (0.8, 0.95):
            m = v.hard & (prob >= th)
            parts.append(f"p>={th}: answers {m.sum() / v.hard.sum():.2f} of hard, right {ok[m].mean():.3f}")
        out(f"  {k:9s} " + " | ".join(parts))
    out.close()


if __name__ == "__main__":
    main()
