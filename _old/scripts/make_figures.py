"""Builds every figure and table of the report from the CSVs/predictions. CPU only."""
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fuse import fuse, read  # noqa: E402

FIG, TAB = ROOT / "report" / "figures", ROOT / "report" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
comp = ROOT / "components"


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130)
    plt.close()


m = pd.read_csv(ROOT / "data" / "metadata.csv")
m["date"] = pd.to_datetime(m.date)
tax = pd.read_csv(ROOT / "taxonomy.csv")
up = pd.read_csv(ROOT / "app_uploads.csv").merge(tax[["common_name", "scientific_name"]], on="common_name")
up["app_share"] = up.uploads / up.uploads.sum()

# 1) app usage vs balanced validation
u = up.sort_values("app_share", ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(u.common_name, u.app_share * 100, label="share of app uploads")
ax.axhline(100 / len(u), color="k", ls="--", label="balanced val (4%)")
ax.set_ylabel("% of images")
ax.tick_params(axis="x", rotation=90)
ax.set_title("App usage is not balanced")
ax.legend()
save("usage_vs_balanced")

# 2) month distribution
mc = m.date.dt.month.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(mc.index, mc.values)
ax.set_xticks(range(1, 13))
ax.set_xlabel("month")
ax.set_ylabel("images")
ax.set_title("Images per month (all splits)")
save("months")

# 4) near-duplicate pairs: hamming vs species agreement
nd = pd.read_csv(ROOT / "near_dups.csv")
ct = pd.crosstab(nd.hamming, nd.same_species).rename(columns={True: "same species", False: "different species"})
ct.plot(kind="bar", stacked=True, figsize=(6, 3.5), rot=0)
plt.xlabel("dHash hamming distance")
plt.ylabel("val/train pairs")
plt.title("Near-duplicate candidates")
save("near_dup_hamming")

# 5) components, old val
ef = pd.read_csv(ROOT / "report" / "effects.csv")
o = ef[ef.subset == "old_val"].set_index("system")
o[["system" if False else "coverage", "accuracy", "wrong_per_upload", "acc_95ci", "wrong_95ci"]].reset_index().to_csv(
    TAB / "effects_old_val.csv", index=False)
o[["coverage", "accuracy", "wrong_per_upload"]].plot(kind="barh", figsize=(8, 5))
plt.gca().invert_yaxis()
plt.title("old val (1161): coverage, accuracy, wrong suggestions per upload")
save("systems_old_val")

# 6) observer leakage: same system on observers shared with train vs new observers
rows = []
for s in ["clip", "specialist (normalised)", "teammate VLM (prod)", "fused + synonym fix, teammate VLM"]:
    for sub in ["shared_observer_images", "val_v2_observer_clean"]:
        r = ef[(ef.subset == sub) & (ef.system == s)].iloc[0]
        lo, hi = map(float, r.acc_95ci.split("-"))
        rows.append({"system": s, "subset": sub, "n": r.n, "accuracy": r.accuracy, "lo": lo, "hi": hi})
lk = pd.DataFrame(rows)
lk.to_csv(TAB / "leakage.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, sub in enumerate(["shared_observer_images", "val_v2_observer_clean"]):
    d = lk[lk.subset == sub]
    x = np.arange(len(d)) + (k - 0.5) * 0.3
    ax.errorbar(x, d.accuracy, yerr=[d.accuracy - d.lo, d.hi - d.accuracy], fmt="o", capsize=4, label=sub)
ax.set_xticks(range(4))
ax.set_xticklabels(["clip", "specialist", "teammate VLM", "fused"], rotation=15)
ax.set_ylabel("accuracy (95% observer-bootstrap CI)")
ax.set_title("Same system, observers seen vs not seen in train")
ax.legend()
save("observer_leakage")

# 7) is the teammate's token_prob informative?
va = m[m.split == "val"].set_index("image_id")
t = pd.DataFrame.from_dict(read(comp / "val_teammate_vlm.jsonl"), orient="index").reindex(va.index)
t["ok"] = t.species == va.species
t["bin"] = pd.cut(t.token_prob.astype(float), [0, 0.5, 0.9, 0.99, 1.0001], right=False)
g = t.groupby("bin", observed=True).ok.agg(["size", "mean"])
g.index = g.index.astype(str)
g.reset_index().rename(columns={"index": "token_prob_bin", "bin": "token_prob_bin", "size": "n", "mean": "accuracy"}) \
    .to_csv(TAB / "teammate_token_prob.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(g.index, g["mean"])
for k, (n, v) in enumerate(zip(g["size"], g["mean"])):
    ax.text(k, v, f"n={n}", ha="center", va="bottom")
ax.set_ylim(0, 1.1)
ax.set_title("Teammate VLM: accuracy by token_prob (confidence field is always 0.95)")
save("token_prob_reliability")

# 8) where did the production fused system get worse / better, weighted by app usage
sp = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id")
ov = sp[sp.old_split == "val"]
ident = lambda s: str(s or "")  # noqa: E731
old = fuse(read(comp / "val_clip.jsonl"), read(comp / "val_specialist.jsonl"), read(comp / "val_base_vlm.jsonl"),
           ident, rule="legacy")
new = fuse(read(comp / "val_clip.jsonl"), read(comp / "val_specialist.jsonl"), read(comp / "val_teammate_vlm.jsonl"),
           ident, rule="legacy")
d = pd.DataFrame({"species": ov.species})
d["old_ok"] = [old[i] == s for i, s in zip(d.index, d.species)]
d["new_ok"] = [new[i] == s for i, s in zip(d.index, d.species)]
d["old_wrong"] = [old[i] not in ("", s) for i, s in zip(d.index, d.species)]
d["new_wrong"] = [new[i] not in ("", s) for i, s in zip(d.index, d.species)]
ps = d.groupby("species").agg(n=("old_ok", "size"), old_acc=("old_ok", "mean"), new_acc=("new_ok", "mean"),
                              old_wrong=("old_wrong", "mean"), new_wrong=("new_wrong", "mean"))
ps["acc_delta"] = ps.new_acc - ps.old_acc
ps["app_share"] = up.set_index("scientific_name").app_share
ps["weighted_delta"] = ps.app_share * ps.acc_delta
ps = ps.join(tax.set_index("scientific_name").common_name).sort_values("weighted_delta")
ps.round(3).reset_index().to_csv(TAB / "per_species_regression.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(ps.common_name, ps.weighted_delta * 100)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("change in accuracy x app share (percentage points of all uploads)")
ax.set_title("Production fused system, after vs before (old val, n~46 per species)")
save("per_species_weighted_delta")

# issues summary table
di = pd.read_csv(ROOT / "data_issues.csv")
di[["issue", "n_affected", "status", "evidence"]].to_csv(TAB / "issues_summary.csv", index=False)
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
print("tables:", sorted(p.name for p in TAB.glob("*.csv")))