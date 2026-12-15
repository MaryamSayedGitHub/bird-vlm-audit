"""How much each problem changes the numbers. CPU only, uses the provided predictions."""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fuse import fuse, normalizer, read  # noqa: E402

B, SEED = 500, 0
norm = normalizer(ROOT / "taxonomy.csv")
ident = lambda s: str(s or "")

sp = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id")
old_val = sp[sp.old_split == "val"]
subsets = {
    "old_val": list(old_val.index),
    "val_v2_observer_clean": list(old_val[old_val.split_v2 == "val"].index),
    "shared_observer_images": list(old_val[old_val.split_v2 != "val"].index),
}

comp = ROOT / "components"
clip, spec = read(comp / "val_clip.jsonl"), read(comp / "val_specialist.jsonl")
base, tm = read(comp / "val_base_vlm.jsonl"), read(comp / "val_teammate_vlm.jsonl")
raw = lambda d: {i: (v.get("species", "") or "") for i, v in d.items()}
systems = {
    "clip": raw(clip),
    "specialist (raw names)": raw(spec),
    "specialist (normalised)": {i: norm(v.get("species", "")) for i, v in spec.items()},
    "base VLM (prod)": raw(base),
    "teammate VLM (prod)": raw(tm),
    "fused legacy, base VLM": fuse(clip, spec, base, ident, rule="legacy"),
    "fused legacy, teammate VLM": fuse(clip, spec, tm, ident, rule="legacy"),
    "fused + synonym fix, base VLM": fuse(clip, spec, base, norm, rule="legacy"),
    "fused + synonym fix, teammate VLM": fuse(clip, spec, tm, norm, rule="legacy"),
}

tax = pd.read_csv(ROOT / "taxonomy.csv")
up = pd.read_csv(ROOT / "app_uploads.csv").merge(tax[["common_name", "scientific_name"]], on="common_name", how="left")
assert up.scientific_name.notna().all(), "a name in app_uploads.csv is not in taxonomy.csv"
share = up.set_index("scientific_name").uploads
share = share / share.sum()

rng = np.random.default_rng(SEED)
rows = []
for sname, ids in subsets.items():
    y = sp.loc[ids, "species"].to_numpy()
    obs = sp.loc[ids, "observer_id"].to_numpy()
    groups = [np.where(obs == o)[0] for o in np.unique(obs)]
    boots = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]
    cnt = pd.Series(y).value_counts()
    w = np.array([share.get(s, 0.0) / cnt[s] for s in y])
    w = w / w.sum()
    for name, pred in systems.items():
        p = np.array([pred.get(i, "") for i in ids])
        ok, commit = p == y, p != ""
        wrong = commit & ~ok
        a_lo, a_hi = np.percentile([ok[b].mean() for b in boots], [2.5, 97.5])
        w_lo, w_hi = np.percentile([wrong[b].mean() for b in boots], [2.5, 97.5])
        rows.append({"subset": sname, "system": name, "n": len(ids),
                     "coverage": commit.mean(), "accuracy": ok.mean(), "acc_95ci": f"{a_lo:.3f}-{a_hi:.3f}",
                     "wrong_per_upload": wrong.mean(), "wrong_95ci": f"{w_lo:.3f}-{w_hi:.3f}",
                     "acc_usage_weighted": float((ok * w).sum()),
                     "wrong_usage_weighted": float((wrong * w).sum())})

df = pd.DataFrame(rows).round(3)
df.to_csv(ROOT / "report" / "effects.csv", index=False)
for sname in subsets:
    print("\n=====", sname)
    print(df[df.subset == sname].drop(columns="subset").to_string(index=False))