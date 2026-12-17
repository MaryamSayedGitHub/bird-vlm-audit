"""Observer-disjoint split. No observer appears on both sides.

  python src/split.py --near-dups data/near_dups.csv --out data/split_v2.csv

val_v2   = old-val images whose observer has no image in old train (they have CLIP/specialist/VLM predictions)
train_v2 = everything else, except train images that are near-duplicates of a val_v2 image ("dropped")
fold     = 0..4 on val_v2 rows (observer-grouped, stratified by species), -1 otherwise
"""
import argparse

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from paths import DATA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default=str(DATA / "metadata.csv"))
    ap.add_argument("--out", default=str(DATA / "split_v2.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--near-dups", default=None, help="CSV of near-duplicate pairs (optional)")
    ap.add_argument("--hamming", type=int, default=4)
    a = ap.parse_args()

    m = pd.read_csv(a.metadata).rename(columns={"split": "old_split"})
    train_obs = set(m[m.old_split == "train"].observer_id)
    clean_val = (m.old_split == "val") & ~m.observer_id.isin(train_obs)
    m["split_v2"] = "train"
    m.loc[clean_val, "split_v2"] = "val"

    # optional: drop train images that look like the same photo as a val_v2 image (same species only)
    if a.near_dups:
        nd = pd.read_csv(a.near_dups)
        nd = nd[(nd.hamming <= a.hamming) & nd.same_species]
        val_ids = set(m[m.split_v2 == "val"].image_id)
        drop = set(nd[nd.val_id.isin(val_ids)].train_id)
        m.loc[m.image_id.isin(drop) & (m.split_v2 == "train"), "split_v2"] = "dropped"

    # observer-grouped, species-stratified folds inside val_v2
    m["fold"] = -1
    v = m[m.split_v2 == "val"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)
    for k, (_, idx) in enumerate(sgkf.split(v, v.species, groups=v.observer_id)):
        m.loc[v.index[idx], "fold"] = k

    # checks
    tr_obs = set(m[m.split_v2 == "train"].observer_id)
    va_obs = set(m[m.split_v2 == "val"].observer_id)
    assert not (tr_obs & va_obs), "observer on both sides"

    m.to_csv(a.out, index=False)
    print(m.split_v2.value_counts().to_string())
    per = m[m.split_v2 == "val"].species.value_counts()
    print("val images per species: min", per.min(), "median", int(per.median()), "max", per.max())
    print("val folds:", m[m.split_v2 == "val"].fold.value_counts().sort_index().to_dict())
    print("observers in both sides:", len(tr_obs & va_obs))


if __name__ == "__main__":
    main()
