"""Choose the gated-fusion thresholds by observer-grouped nested CV on val_v2.

  python scripts/select_rule.py --vlm components/val_teammate_vlm.jsonl --tag teammate --lam 2

Utility per image: +1 correct, -LAM wrong while committing, 0 for "not sure".
"""
import argparse
import itertools
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fuse import fuse, normalizer, read  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vlm", default=str(ROOT / "components" / "val_teammate_vlm.jsonl"))
ap.add_argument("--components", default=str(ROOT / "components"))
ap.add_argument("--prefix", default="val")
ap.add_argument("--tag", default="teammate")
ap.add_argument("--lam", type=float, default=2.0)
ap.add_argument("--boot", type=int, default=500)
a = ap.parse_args()

sp = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id")
v = sp[(sp.old_split == "val") & (sp.split_v2 == "val")]
ids = list(v.index)
y, fold, obs = v.species.to_numpy(), v.fold.to_numpy(), v.observer_id.to_numpy()

comp = pathlib.Path(a.components)
clip, spec = read(comp / f"{a.prefix}_clip.jsonl"), read(comp / f"{a.prefix}_specialist.jsonl")
vlm = read(a.vlm)
assert all(i in vlm for i in ids), "the VLM file does not cover every val_v2 image"
vlm = {i: vlm[i] for i in ids}
norm = normalizer(ROOT / "taxonomy.csv")

T_VOTE = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]
T_SOLO = [0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 1.01]  # 1.01 = the VLM never answers alone
grid = list(itertools.product(T_VOTE, T_SOLO))
preds = {g: np.array([fuse(clip, spec, vlm, norm, "gated", *g)[i] for i in ids], dtype=object) for g in grid}
legacy = fuse(clip, spec, vlm, norm, "legacy")
legacy = np.array([legacy[i] for i in ids], dtype=object)


def stats(p, idx, lam):
    pp, yy = p[idx], y[idx]
    commit = pp != ""
    ok = pp == yy
    wrong = commit & ~ok
    return {"coverage": commit.mean(), "accuracy": ok.mean(), "wrong_per_upload": wrong.mean(),
            "err_when_committing": wrong.sum() / commit.sum() if commit.any() else np.nan,
            "utility": ok.mean() - lam * wrong.mean()}


def best(idx, lam):
    return max(grid, key=lambda g: stats(preds[g], idx, lam)["utility"])


def nested(lam):
    out = np.empty(len(ids), dtype=object)
    chosen = []
    for k in sorted(set(fold)):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        g = best(tr, lam)
        chosen.append(g)
        out[te] = preds[g][te]
    return out, chosen


rng = np.random.default_rng(0)
groups = [np.where(obs == o)[0] for o in np.unique(obs)]


def boot_ci(p, key):
    vals = [stats(p, np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]), a.lam)[key]
            for _ in range(a.boot)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return f"{lo:.3f}-{hi:.3f}"


everyone = np.arange(len(ids))
rows = []
for lam in (1.0, 2.0, 4.0):
    g_all = best(everyone, lam)
    ins = stats(preds[g_all], everyone, lam)
    p_nest, chosen = nested(lam)
    nes = stats(p_nest, everyone, lam)
    rows.append({"lam": lam, "t_vote_all": g_all[0], "t_solo_all": g_all[1],
                 "in_sample_utility": ins["utility"], "nested_utility": nes["utility"],
                 "optimism": ins["utility"] - nes["utility"],
                 "nested_accuracy": nes["accuracy"], "nested_coverage": nes["coverage"],
                 "nested_wrong_per_upload": nes["wrong_per_upload"],
                 "nested_err_when_committing": nes["err_when_committing"],
                 "folds_chose": str(chosen)})
    if lam == a.lam:
        print(f"\nnested CI at lam={lam}: accuracy {boot_ci(p_nest, 'accuracy')} | "
              f"wrong_per_upload {boot_ci(p_nest, 'wrong_per_upload')}")
lg = stats(legacy, everyone, a.lam)
print(f"\nlegacy rule on val_v2 (nothing was selected): { {k: round(float(x), 3) for k, x in lg.items()} }")
df = pd.DataFrame(rows).round(3)
(ROOT / "report" / "tables").mkdir(parents=True, exist_ok=True)
df.to_csv(ROOT / "report" / "tables" / f"rule_selection_{a.tag}.csv", index=False)
print(df.drop(columns="folds_chose").to_string(index=False))
print("thresholds chosen per fold (lam=%s):" % a.lam, df[df.lam == a.lam].folds_chose.iloc[0])

# heat map of the in-sample utility (descriptive only, not the reported number)
U = np.array([[stats(preds[(tv, ts)], everyone, a.lam)["utility"] for ts in T_SOLO] for tv in T_VOTE])
fig, ax = plt.subplots(figsize=(6.5, 4))
im = ax.imshow(U, aspect="auto")
ax.set_xticks(range(len(T_SOLO)), [str(t) for t in T_SOLO])
ax.set_yticks(range(len(T_VOTE)), [str(t) for t in T_VOTE])
ax.set_xlabel("t_solo (VLM answers alone)")
ax.set_ylabel("t_vote (VLM counts as a vote)")
ax.set_title(f"val_v2 utility by thresholds (lam={a.lam}, in-sample)")
fig.colorbar(im)
plt.tight_layout()
plt.savefig(ROOT / "report" / "figures" / f"rule_grid_{a.tag}.png", dpi=130)