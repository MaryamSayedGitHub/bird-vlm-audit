import pandas as pd

m = pd.read_csv("data/metadata.csv")
a = pd.read_csv("data/ATTRIBUTION.csv")
md5 = pd.read_csv("md5_groups.csv")
nd = pd.read_csv("near_dups.csv")
m["date"] = pd.to_datetime(m.date)

rows = []


def add(issue, ids, evidence, status):
    ids = sorted(set(ids))
    rows.append({"affected_ids": ";".join(ids), "issue": issue,
                 "n_affected": len(ids), "evidence": evidence, "status": status})


# 1) Observer overlap between train and val
tr_obs = set(m[m.split == "train"].observer_id)
va = m[m.split == "val"]
leak = va[va.observer_id.isin(tr_obs)]
both = tr_obs & set(va.observer_id)
add("observer_in_both_splits", leak.image_id,
    f"{len(leak)} of {len(va)} val images come from {len(both)} observers that also have train images",
    "candidate (effect not proven)")

# 2) Near duplicates (dHash) between val and train
close = nd[nd.hamming <= 4]
zero = nd[nd.hamming == 0]
add("near_duplicate_val_vs_train", close.val_id,
    f"{close.val_id.nunique()} val images have a train image with dHash hamming<=4 ({len(close)} pairs); "
    f"{zero.val_id.nunique()} val images at hamming=0; {int((~close.same_species).sum())} pairs have different species; "
    "all pairs are from different observations",
    "candidate (pairs not yet reviewed by eye)")

# 3) Exact duplicates (same MD5)
g = md5.groupby("md5").agg(n=("image_id", "size"),
                           splits=("split", lambda s: sorted(set(s))),
                           species=("species", lambda s: sorted(set(s))))
add("exact_duplicate_files", md5.image_id,
    f"{len(g)} groups, {len(md5)} images, {len(md5) - len(g)} redundant copies; "
    f"{int((g.splits.apply(len) > 1).sum())} groups cross train/val",
    "confirmed (same MD5)")
conf = g[g.species.apply(len) > 1].index
add("same_file_two_species_labels", md5[md5.md5.isin(conf)].image_id,
    f"{len(conf)} MD5 group(s) hold the same file with different species labels, so at least one label is wrong",
    "confirmed conflict (correct label not yet decided)")
inval = g[g.splits.apply(lambda s: s == ["val"])].index
add("duplicate_inside_val", md5[md5.md5.isin(inval)].image_id,
    f"{len(inval)} MD5 group(s) lie entirely in val, so the same photo is scored more than once",
    "confirmed")

# 4) Dates
old = m[m.date.dt.year < 2008]
add("implausible_dates_before_2008", old.image_id,
    f"{len(old)} images dated before 2008 (earliest {old.date.min().date()}); "
    f"{int((old.split == 'val').sum())} of them in val",
    "confirmed in metadata (cause unknown; date is user-entered)")

# 5) Season skew
share = m.date.dt.month.between(4, 7).mean()
add("seasonal_skew_apr_jul", [],
    f"{share:.1%} of images are dated April-July; each other month holds about "
    f"{m[~m.date.dt.month.between(4, 7)].shape[0] / 8:.0f}. The app runs all year. Accuracy by season not yet measured",
    "confirmed distribution, effect not measured")

# 6) Missing region
nor = m[m.region.isna()]
add("missing_region", nor.image_id,
    f"{len(nor)} rows without region ({int((nor.split == 'train').sum())} in train)",
    "confirmed (the VLM does not see region)")

# 7) Largest observer
top = m.observer_id.value_counts().index[0]
t = m[m.observer_id == top]
add(f"largest_observer_{top}", t.image_id,
    f"observer {top} has {len(t)} images ({len(t) / len(m):.1%} of data); "
    f"second largest has {m.observer_id.value_counts().iloc[1]}",
    "confirmed, low severity")

# 8) Licences
lic = a.license.value_counts()
add("licence_cc_by_nc_and_no_image_link", [],
    f"ATTRIBUTION.csv has {len(a)} rows for {len(m)} images and no image id; "
    f"{lic.get('cc-by-nc', 0)} rows are CC-BY-NC ({lic.get('cc-by-nc', 0) / len(a):.1%}). "
    "Licence cannot be linked to an image, so commercial use is a legal risk",
    "confirmed, needs a decision")

pd.DataFrame(rows).to_csv("data_issues.csv", index=False)
print(pd.DataFrame(rows)[["issue", "n_affected", "status"]].to_string())