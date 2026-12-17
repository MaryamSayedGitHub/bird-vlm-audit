# Final evaluation of the new thresholds, weighted by app usage (CPU only). The hidden test is scored "the way the app is used".
# The thresholds 0.7 / 0.8 were chosen by 10_smart_fusion.py on 358 images outside val_v2.
#
#   .venv\Scripts\python.exe v3\11_usage_final.py
# Writes investigation\results\14_usage_final.txt

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
from evalkit import RESULTS, Val  # noqa: E402

RESULT = RESULTS / "14_usage_final.txt"
LAM = 2  # same lambda as investigation/08
DECISION = ("recommend the new thresholds only if, usage-weighted on val_v2, accuracy is higher with a 95% CI above 0 AND "
            "utility (accuracy - 2 x wrong per upload) is not lower. Otherwise keep 0.8 / 0.95.")
GRID = [(a, b) for a in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) for b in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98) if b >= a]


def stats(ok, wrong, w):
    """Accuracy, wrong per upload, error when answering, utility. Works on one sample or on bootstrap rows."""
    a, b = (ok * w).sum(-1) / w.sum(-1), (wrong * w).sum(-1) / w.sum(-1)
    return {"accuracy": a, "wrong per upload": b, "error when answering": b / np.maximum(a + b, 1e-9), "utility": a - LAM * b}


def main():
    if RESULT.exists():
        raise SystemExit(f"{RESULT.name} already exists: measured once only")
    choice = json.loads((ROOT / "weights" / "experiments" / "fusion" / "choice.json").read_text())
    if choice["method"] != "gated":
        raise SystemExit("the tuning did not choose thresholds")
    new = (choice["t_vote"], choice["t_solo"])
    v = Val()
    v2, _, _ = v.load_vlm(ROOT / "out" / "val_v2_adapter_v2.jsonl")
    mate, mate_sp, _ = v.load_vlm(ROOT / "components" / "val_teammate_vlm.jsonl")
    deployed = v.fused(mate, rule="legacy")
    pred = {"v2 0.8/0.95 (current)": v.fused(v2, t_vote=0.8, t_solo=0.95),
            f"v2 {new[0]}/{new[1]} (chosen on other images)": v.fused(v2, t_vote=new[0], t_solo=new[1]),
            "v2 0.5/0.8 (information only)": v.fused(v2, t_vote=0.5, t_solo=0.8),
            "teammate VLM + old rule (synonyms fixed)": deployed}

    # honest estimate: thresholds are chosen (usage-weighted) on 4 folds and scored on the 5th
    fold = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id").loc[v.ids].fold.values
    grid = {g: v.fused(v2, t_vote=g[0], t_solo=g[1]) for g in GRID}
    nested, picks = np.full(len(v.y), "", dtype=object), []
    for f in np.unique(fold):
        tr = fold != f
        best = max(GRID, key=lambda g: stats((grid[g] == v.y)[tr], ((grid[g] != "") & (grid[g] != v.y))[tr], v.w_usage[tr])["utility"])
        nested[~tr] = grid[best][~tr]
        picks.append(best)
    pred["v2 nested CV, usage-weighted"] = nested.astype(str)

    ok = {k: p == v.y for k, p in pred.items()}
    wrong = {k: (p != "") & (p != v.y) for k, p in pred.items()}
    # paired bootstrap within each species, so the weight of each species stays fixed
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.flatnonzero(v.y == s), (4000, (v.y == s).sum())) for s in np.unique(v.y)], axis=1)

    gulls = v.in_group("gulls")
    lines = [f"== usage-weighted evaluation on val_v2 ({len(v.y)} images), measured once",
             f"decision rule (fixed before): {DECISION}",
             "caution: val_v2 was used before, and 0.8/0.95 and 0.5/0.8 were already known here; "
             f"{new[0]}/{new[1]} was chosen on 358 other images (unweighted)",
             f"gulls: {v.w_usage[gulls].sum():.1%} of app uploads, {gulls.sum()} images here"]
    for title, w in (("usage-weighted", v.w_usage), ("every image counts the same", np.ones(len(v.y)))):
        lines += ["", title + ":"]
        for k in pred:
            s, b = stats(ok[k], wrong[k], w), stats(ok[k][idx], wrong[k][idx], w[idx])
            lines.append(f"  {k}: " + ", ".join(f"{m} {s[m]:.3f} [{np.percentile(b[m], 2.5):.3f}, {np.percentile(b[m], 97.5):.3f}]" for m in s))
        names = list(pred)
        for a, b in ((names[1], names[0]), (names[1], names[3]), (names[0], names[3])):
            x, y = stats(ok[a], wrong[a], w), stats(ok[b], wrong[b], w)
            bx, by = stats(ok[a][idx], wrong[a][idx], w[idx]), stats(ok[b][idx], wrong[b][idx], w[idx])
            lines.append(f"  {a} - {b}:")
            for m in x:
                lo, hi = np.percentile(bx[m] - by[m], [2.5, 97.5])
                lines.append(f"    {m} {x[m] - y[m]:+.3f} [95% CI {lo:+.3f}, {hi:+.3f}]: "
                             f"{'clear difference' if lo > 0 or hi < 0 else 'no clear difference'}")
                if w is v.w_usage and (a, b) == (names[1], names[0]):
                    if m == "accuracy":
                        acc_ok = lo > 0
                    if m == "utility":
                        ship = acc_ok and x[m] >= y[m]
    lines += ["", "gulls (right / not sure / wrong):"]
    lines += [f"  {k}: {(ok[k] & gulls).sum()} / {((pred[k] == '') & gulls).sum()} / {(wrong[k] & gulls).sum()}" for k in pred]
    lines += [f"nested CV picks per fold: {picks}", "",
              f"DECISION: {'recommend t_vote %s, t_solo %s (needs approval to change fuse.py)' % new if ship else 'keep 0.8 / 0.95'}"]
    RESULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
