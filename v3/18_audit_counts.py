# Reproduce the data-audit counts: duplicates, near-duplicates, observers, season, dates, regions, licences. CPU only.
#
#   .venv\Scripts\python.exe v3\18_audit_counts.py
# Writes investigation\results\14_audit_counts.txt and compares the near-duplicates with near_dups.csv.

import hashlib
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "data" / "metadata.csv")
lines = []


def out(s):
    print(s)
    lines.append(s)


def scan(i):
    """MD5 of the file and the 64-bit dHash of its 9x8 grayscale version."""
    p = ROOT / "data" / "images" / f"{i}.jpg"
    with Image.open(p) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), int)
    return hashlib.md5(p.read_bytes()).hexdigest(), (a[:, 1:] > a[:, :-1]).ravel()


with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(scan, m.image_id))
m["md5"] = [r[0] for r in res]
bits = np.array([r[1] for r in res], float)
out(f"images {len(m)}, species {m.species.nunique()}, train {(m.split == 'train').sum()}, val {(m.split == 'val').sum()}")

g = m[m.md5.duplicated(keep=False)].groupby("md5")
out(f"exact duplicates: {g.ngroups} groups, {sum(len(x) for _, x in g)} images; groups across train and val {sum(x.split.nunique() > 1 for _, x in g)}; "
    f"groups with two species {sum(x.species.nunique() > 1 for _, x in g)}")

tr, va = (m.split == "train").values, (m.split == "val").values
d = bits[va] @ (1 - bits[tr]).T + (1 - bits[va]) @ bits[tr].T  # Hamming distance
a, b = np.nonzero(d <= 4)
V, T = m[va].reset_index(drop=True), m[tr].reset_index(drop=True)
found = set(zip(V.image_id[a], T.image_id[b]))
out(f"near-duplicates (dHash <= 4): {len(found)} pairs, {V.image_id[a].nunique()} val images, "
    f"pairs with different species {(V.species[a].values != T.species[b].values).sum()}")
saved = pd.read_csv(ROOT / "near_dups.csv")
known = set(zip(saved.val_id, saved.train_id))
out(f"near_dups.csv: {len(known)} pairs; also found here {len(known & found)}; only here {len(found - known)}")

obs = set(m.observer_id[tr])
out(f"val images whose observer is also in train: {m.observer_id[va].isin(obs).sum()} of {va.sum()}; shared observations {m.observation_id[va].isin(set(m.observation_id[tr])).sum()}")
date = pd.to_datetime(m.date, errors="coerce")
out(f"April to July: {date.dt.month.isin([4, 5, 6, 7]).mean():.3f}; dated before 2008: {(date.dt.year < 2008).sum()}; missing region: {m.region.isna().sum()}")
lic = pd.read_csv(ROOT / "data" / "ATTRIBUTION.csv")
col = next(c for c in lic.columns if "licen" in c.lower())
nc = lic[col].astype(str).str.lower().str.contains("nc")
out(f"licence rows: {len(lic)}; non-commercial {nc.sum()} ({nc.mean():.1%}); values {lic[col].value_counts().to_dict()}")
(ROOT / "investigation" / "results" / "14_audit_counts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
