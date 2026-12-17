"""Analysis 7: the VLM got better at gulls, but the system did not. Where are the gull images lost?

  python investigation/07_gulls.py [--vlm name=path]     (default: v2)

For every gull image of val_v2: what CLIP, the specialist and the VLM said, the VLM's token_prob,
the fused answer, and the reason for the outcome:
  clip=spec agree (right / WRONG)      - the two agreed, so the VLM had no say
  VLM right but p<0.8 (no vote)        - the VLM knew, but the vote threshold blocked it
  VLM right, p 0.8-0.95, no partner    - voted, but nobody agreed and it was below the solo threshold
  VLM wrong / VLM right & sure
Then: do token_prob values separate the VLM's right from wrong gull answers (if not, a lower threshold adds
both), and a WHAT-IF with lower thresholds. The what-if is in-sample and only for understanding the trade-off;
thresholds must be chosen with nested cross-validation (scripts/select_rule.py).
Writes investigation/results/07_gulls.csv (one row per gull image). No GPU needed.
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import RESULTS, Tee, Val, parse_vlms  # noqa: E402

SHORT = {"Ring-billed Gull": "RB", "American Herring Gull": "HG", "California Gull": "CA", "(not sure)": "-"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", nargs="*", default=["v2=out/val_v2_adapter_v2.jsonl"], help="one name=path")
    a = ap.parse_args()
    out, v = Tee("07_gulls"), Val()
    name, path = next(iter(parse_vlms(a.vlm).items()))
    raw, pred, prob = v.load_vlm(path)
    fused = v.fused(raw)
    sh = lambda s: SHORT.get(v.common[s], v.common[s][:12])  # noqa: E731
    out(f"VLM: {name} ({path.name}); RB = Ring-billed, HG = American Herring, CA = California, - = not sure\n")

    rows = []
    for k in np.where(v.in_group("gulls"))[0]:
        y, c, s, p, pv, f = v.y[k], v.c[k], v.s[k], pred[k], prob[k], fused[k]
        if c and c == s:
            why = "clip=spec agree " + ("(right)" if c == y else "(WRONG)")
        elif p != y:
            why = "VLM wrong"
        elif pv < 0.8:
            why = "VLM right but p<0.8 (no vote)"
        elif pv < 0.95:
            why = "VLM right, p 0.8-0.95, no partner"
        else:
            why = "VLM right & sure"
        rows.append({"image_id": v.ids[k], "true": sh(y), "clip": sh(c), "spec": sh(s), "vlm": sh(p),
                     "token_prob": round(pv, 3), "fused": sh(f),
                     "outcome": "right" if f == y else ("not sure" if f == "" else "WRONG"), "why": why})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "07_gulls.csv", index=False)

    out(f"== outcome per gull species ({len(d)} images)")
    out.table(pd.crosstab(d.true, d.outcome, margins=True))
    out("\n== reason x outcome")
    out.table(pd.crosstab(d.why, d.outcome, margins=True))
    out("\n== each component alone on gulls")
    for k in ("clip", "spec", "vlm"):
        out(f"  {k:4s}: right {(d[k] == d.true).mean():.3f}, says not sure {(d[k] == '-').mean():.2f}")
    out("  CLIP says California for: " + ", ".join(f"{t} {((d.true == t) & (d.clip == 'CA')).sum()}/{(d.true == t).sum()}"
                                                     for t in ("RB", "HG")))

    w = d[d.why == "clip=spec agree (WRONG)"]
    r = d[d.why == "clip=spec agree (right)"]
    out(f"\n== if the VLM could overrule CLIP=specialist: it is right in {(w.vlm == w.true).sum()} of the "
        f"{len(w)} wrong agreements, but disagrees with {(r.vlm != r.true).sum()} of the {len(r)} right ones")

    right_blocked = d[(d.vlm == d.true) & (d.outcome != "right")].token_prob
    wrong = d[d.vlm != d.true].token_prob
    out("\n== do token_prob values separate right from wrong gull answers?")
    out(f"  VLM right but not used: n {len(right_blocked)}, token_prob median {right_blocked.median():.2f} "
        f"(25-75%: {right_blocked.quantile(.25):.2f}-{right_blocked.quantile(.75):.2f})")
    out(f"  VLM wrong:              n {len(wrong)}, token_prob median {wrong.median():.2f} "
        f"(25-75%: {wrong.quantile(.25):.2f}-{wrong.quantile(.75):.2f})")

    out("\n== WHAT-IF lower thresholds (in-sample, for understanding only)")
    gull = v.in_group("gulls")
    for tv, ts in [(0.8, 0.95), (0.6, 0.9), (0.5, 0.8)]:
        f = v.fused(raw, t_vote=tv, t_solo=ts)
        mg, ma = v.system_metrics(f, gull), v.system_metrics(f)
        out(f"  t_vote={tv} t_solo={ts}: gulls right {mg['accuracy']:.3f} wrong {mg['wrong_per_upload']:.3f} | "
            f"all images right {ma['accuracy']:.3f} wrong per upload {ma['wrong_per_upload']:.3f}")
    out.close()


if __name__ == "__main__":
    main()
