import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "fusion")
from fuse import fuse

def rd(p):
    return {d["image_id"]: d for d in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}
sp = pd.read_csv("data/split_v2.csv")
lab = dict(zip(sp.image_id, sp.species))
old = set(sp[sp.old_split == "val"].image_id)
v2 = set(sp[sp.split_v2 == "val"].image_id)
ov = old - v2
F = {"clip": "components/val_clip.jsonl", "spec": "components/val_specialist.jsonl",
     "base": "components/val_base_vlm.jsonl", "teammate": "components/val_teammate_vlm.jsonl",
     "mine": "out/val_v2_mine.jsonl"}
D = {k: rd(p) for k, p in F.items()}
S = {k: {i: d["species"] for i, d in v.items()} for k, v in D.items()}

def m(pred, ids):
    ids = [i for i in ids if i in pred and i in lab]
    if not ids:
        return {"n": 0}
    p = np.array([pred[i] for i in ids]); y = np.array([lab[i] for i in ids]); c = p != ""
    return {"n": len(ids), "acc_all": round(float((p == y).mean()), 3), "coverage": round(float(c.mean()), 3),
            "err_when_commit": round(float((p[c] != y[c]).mean()), 3) if c.any() else None}

def show(t, rows):
    print("\n=== " + t)
    print(pd.DataFrame(rows).T.to_string())

show("1a components on val_v2 (observer-disjoint)", {k: m(S[k], v2) for k in S})
show("1b components on old val (1161)", {k: m(S[k], old) for k in S if k != "mine"})

t = D["teammate"]
print("\n=== 2 teammate record keys:", list(next(iter(t.values())).keys()))
if "confidence" in next(iter(t.values())):
    c = pd.Series([d.get("confidence") for d in t.values()], dtype=float)
    print("confidence unique values:", c.nunique(), "| share <0.9:", round(float((c < 0.9).mean()), 3))

show("3 observer overlap (625) vs disjoint (536)", {f"{k}_{n}": m(S[k], ids) for k in ("base", "teammate")
     for n, ids in (("overlap", ov), ("disjoint", v2))})

di = pd.read_csv("data_issues.csv")
nd = set(str(di.loc[di.issue == "near_duplicate_val_vs_train", "affected_ids"].iloc[0]).split(";"))
show("4 near-duplicates", {f"{k}_{n}": m(S[k], old & ids) for k in ("base", "teammate")
     for n, ids in (("neardup", nd), ("not_neardup", old - nd))})

meta = pd.read_csv("data/metadata.csv")
meta["mo"] = pd.to_datetime(meta.date, errors="coerce").dt.month
aj = set(meta[meta.mo.between(4, 7)].image_id)
oth = set(meta[(~meta.mo.between(4, 7)) & meta.mo.notna()].image_id)
show("5 season (old val)", {f"{k}_{n}": m(S[k], old & ids) for k in ("base", "teammate")
     for n, ids in (("apr_jul", aj), ("other_months", oth))})

print("\n=== 6 app_uploads (head)")
print(pd.read_csv("app_uploads.csv").head(8).to_string())

rows = {}
for vn in ("base", "teammate", "mine"):
    ids = v2 if vn == "mine" else old
    rows[f"{vn}_with_clip"] = m(fuse(S["clip"], S["spec"], S[vn]), ids)
    rows[f"{vn}_no_clip"] = m(fuse({}, S["spec"], S[vn]), ids)
show("7 fusion with/without CLIP", rows)

mine = D["mine"]
if "token_prob" in next(iter(mine.values())):
    rows = {}
    for th in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        pr = {i: (d["species"] if (d.get("token_prob") or 0) >= th else "") for i, d in mine.items()}
        rows[f"thr_{th}"] = m(pr, v2)
    show("8 my adapter: abstain if token_prob < thr (val_v2)", rows)
