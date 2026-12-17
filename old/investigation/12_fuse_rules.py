"""Experiment 1 (no training): can a different fusion rule add accuracy without more wrong answers?

  python investigation/12_fuse_rules.py

Uses the v2 VLM predictions on val_v2 and the CLIP / specialist answers. Candidate rules:
  - gated thresholds (t_vote, t_solo) as in fuse.py (the baseline family)
  - guard: when CLIP and specialist agree on X but the VLM is confident (token_prob >= t_guard) about another
    species, answer "not sure" instead of X. t_guard = 1.01 switches the guard off.

Selection is nested CV over the 5 observer-grouped folds of data/split_v2.csv (column fold):
thresholds and guard are chosen on 4 folds (utility = accuracy - 2 * wrong per upload) and scored on the 5th.
Nothing is tuned on the held-out fold. Writes investigation/results/12_improvements.txt (overwritten by this script).
"""
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import ROOT, Tee, Val, paired_bootstrap  # noqa: E402

LAM = 2.0
VLM_PATH = ROOT / "out" / "val_v2_adapter_v2.jsonl"
GRID = list(itertools.product([0.5, 0.8, 0.9, 0.95],        # t_vote
                              [0.8, 0.9, 0.95, 0.99],       # t_solo
                              [1.01, 0.8, 0.9, 0.95]))      # t_guard (1.01 = guard off)


def fuse_variant(v: Val, vs, p, t_vote, t_solo, t_guard):
    out = np.empty(len(v.ids), dtype=object)
    for k in range(len(v.ids)):
        c, s = v.c[k], v.s[k]
        votes = [x for x in (c, s, vs[k] if p[k] >= t_vote else "") if x]
        agreed = [x for x in dict.fromkeys(votes) if votes.count(x) >= 2]
        ans = agreed[0] if agreed else (vs[k] if p[k] >= t_solo else "")
        if t_guard <= 1.0 and c and c == s and vs[k] and vs[k] != c and p[k] >= t_guard:
            ans = ""  # CLIP and specialist agree, the VLM is sure of something else: do not answer
        out[k] = ans
    return out


def stats(pred, y, idx):
    p, t = pred[idx], y[idx]
    commit = p != ""
    wrong = commit & (p != t)
    acc, wpu = (p == t).mean(), wrong.mean()
    return {"accuracy": acc, "coverage": commit.mean(), "wrong_per_upload": wpu,
            "error_when_answering": wrong.sum() / max(1, commit.sum()), "utility": acc - LAM * wpu}


def nested(v: Val, preds: dict, grid: list, fold: np.ndarray):
    out = np.empty(len(v.ids), dtype=object)
    chosen = []
    for k in sorted(set(fold)):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        g = max(grid, key=lambda g: stats(preds[g], v.y, tr)["utility"])
        chosen.append(g)
        out[te] = preds[g][te]
    return out, chosen


def main():
    out = Tee("12_improvements")
    v = Val()
    fold = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id").loc[v.ids, "fold"].to_numpy()
    _, vs, p = v.load_vlm(VLM_PATH)  # vs: normalised VLM species, p: token_prob
    everyone = np.arange(len(v.ids))
    out(f"Images: {len(v.ids)} val_v2; folds: {dict(zip(*np.unique(fold, return_counts=True)))}")
    out(f"Grid: {len(GRID)} configs (t_vote x t_solo x t_guard); lam = {LAM}")

    preds = {g: fuse_variant(v, vs, p, g[0], g[1], g[2]) for g in GRID}
    base_grid = [g for g in GRID if g[2] == 1.01]
    fixed = fuse_variant(v, vs, p, 0.8, 0.95, 1.01)
    ne_base, ch_base = nested(v, preds, base_grid, fold)
    ne_guard, ch_guard = nested(v, preds, GRID, fold)

    rows = []
    for name, pr in [("fixed 0.8/0.95 (delivery, no guard)", fixed),
                     ("nested: gated only (baseline family)", ne_base),
                     ("nested: gated + guard", ne_guard)]:
        s = stats(pr, v.y, everyone)
        g = stats(pr, v.y, v.in_group("gulls"))
        rows.append({"rule": name, "accuracy": s["accuracy"], "coverage": s["coverage"],
                     "wrong_per_upload": s["wrong_per_upload"], "error_when_answering": s["error_when_answering"],
                     "gull_accuracy": g["accuracy"], "gull_wrong": round(g["wrong_per_upload"] * v.in_group("gulls").sum())})
    out("\n== results on all 536 images (nested rows are out-of-fold)")
    out(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out("\nchosen per fold (t_vote, t_solo, t_guard):")
    out("  gated only:  " + str(ch_base))
    out("  gated+guard: " + str(ch_guard))

    out("\n== paired bootstrap per image (95% CI); 'yes' means the interval excludes 0")
    corr = lambda pr: pr == v.y
    wrong = lambda pr: (pr != "") & (pr != v.y)
    for a_name, a_pr, b_name, b_pr in [("nested gated+guard", ne_guard, "nested gated only", ne_base),
                                        ("nested gated+guard", ne_guard, "fixed 0.8/0.95", fixed),
                                        ("nested gated only", ne_base, "fixed 0.8/0.95", fixed)]:
        acc = paired_bootstrap(corr(a_pr), corr(b_pr))
        wr = paired_bootstrap(wrong(a_pr), wrong(b_pr))
        out(f"  {a_name} - {b_name}:\n    accuracy {acc}\n    wrong per upload {wr}")

    out("\nGull-only check, same paired test (68 gull images, tiny; NOT used for selection):")
    gm = v.in_group("gulls")
    out(f"  nested gated+guard - nested gated only, gulls accuracy: {paired_bootstrap(corr(ne_guard)[gm], corr(ne_base)[gm])}")
    out("\nHow often the guard fired in the full data (fixed 0.8/0.95 with guard 0.8, 0.9, 0.95):")
    for tg in [0.8, 0.9, 0.95]:
        pr = fuse_variant(v, vs, p, 0.8, 0.95, tg)
        changed = pr != fixed
        out(f"  t_guard {tg}: changed {changed.sum()} answers; of those, right before {int((fixed[changed]==v.y[changed]).sum())}, "
            f"right after {int((pr[changed]==v.y[changed]).sum())}")
    out.close()


if __name__ == "__main__":
    main()
