# Tasks 1 and 2: check each claim in teammate/notes.md and measure the effect of each data problem. CPU only.
#
#   .venv\Scripts\python.exe v3\14_claims_and_data.py
# Writes investigation\results\14_claims_and_data.txt

import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
from evalkit import RESULTS  # noqa: E402
from fuse import fuse, normalizer, read  # noqa: E402

N_BOOT = 4000
rng = np.random.default_rng(0)
out_lines = []


def out(text=""):
    print(text)
    out_lines.append(text)


norm = normalizer(ROOT / "taxonomy.csv")
tax = pd.read_csv(ROOT / "taxonomy.csv")
common = dict(zip(tax.scientific_name, tax.common_name))
clip, spec, base, mate = (read(ROOT / "components" / f"val_{k}.jsonl") for k in ("clip", "specialist", "base_vlm", "teammate_vlm"))
sp = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id")
ids = list(clip)  # the original val, 1161 images
m = sp.loc[ids]
y = m.species.values
obs = m.observer_id.values
month = pd.to_datetime(m.date, errors="coerce").dt.month.values
uploads = pd.read_csv(ROOT / "app_uploads.csv").set_index("common_name").uploads
name = np.array([common[s] for s in y])
counts = pd.Series(name).value_counts()
usage = np.array([uploads[c] / counts[c] for c in name], float)


def stated(d):
    """Species and confidence written in the raw JSON answer, before any abstention."""
    hit = re.search(r"\{.*\}", d.get("raw", ""), re.S)
    try:
        j = json.loads(hit.group(0)) if hit else {}
    except json.JSONDecodeError:
        j = {}
    c = j.get("confidence")
    return norm(j.get("species", "")), float(c) if isinstance(c, (int, float)) else np.nan


def col(d, raw=False):
    """Component answers as used in production; raw=True skips the synonym mapping."""
    f = (lambda s: str(s or "").split(" (")[0].strip()) if raw else norm
    return np.array([f(d.get(i, {}).get("species", "")) for i in ids])


# observers are resampled, because photos by one observer are not independent
codes, _ = pd.factorize(obs)
draws = np.stack([np.bincount(rng.integers(0, codes.max() + 1, codes.max() + 1), minlength=codes.max() + 1) for _ in range(N_BOOT)])[:, codes]


def mean_ci(x, w=None, mask=None):
    w = np.ones(len(ids)) if w is None else w
    w = w if mask is None else w * mask
    b = (draws * w) @ x.astype(float) / np.maximum((draws * w).sum(1), 1e-9)
    return (x * w).sum() / w.sum(), b


def show(v):
    return f"{v[0]:.3f} [{np.percentile(v[1], 2.5):.3f}, {np.percentile(v[1], 97.5):.3f}]"


def diff(a, b):
    d = a[1] - b[1]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"{a[0] - b[0]:+.3f} [{lo:+.3f}, {hi:+.3f}] {'clear' if lo > 0 or hi < 0 else 'no clear difference'}"


def ece(conf, ok, bins=10):
    k = np.clip((conf * bins).astype(int), 0, bins - 1)
    return sum(abs(conf[k == b].mean() - ok[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any())


def legacy(vlm, raw=False, drop_clip=False):
    f = (lambda s: str(s or "").split(" (")[0].strip()) if raw else norm
    r = fuse({} if drop_clip else clip, spec, vlm, f, rule="legacy", ids=ids)
    return np.array([r[i] for i in ids])


def gated(vlm, drop_clip=False):
    r = fuse({} if drop_clip else clip, spec, vlm, norm, ids=ids)
    return np.array([r[i] for i in ids])


ok = lambda p: p == y
bad = lambda p: (p != "") & (p != y)
out(f"original val: {len(ids)} images, {len(set(obs))} observers; 95% CI from {N_BOOT} bootstrap samples of observers")

out("\n== claim 1: fine-tuned VLM 83.7% vs base 51.7% (+32 points)")
b_sp, b_conf = map(np.array, zip(*(stated(base[i]) for i in ids)))
t_sp, t_conf = map(np.array, zip(*(stated(mate[i]) for i in ids)))
for label, w in (("plain", None), ("usage-weighted", usage)):
    out(f"  {label}: teammate {show(mean_ci(ok(t_sp), w))}, base (always answers) {show(mean_ci(ok(b_sp), w))}, diff {diff(mean_ci(ok(t_sp), w), mean_ci(ok(b_sp), w))}")
out(f"  base as deployed (abstains below token_prob 0.99): accuracy {ok(col(base)).mean():.3f}, coverage {(col(base) != '').mean():.3f}, wrong per upload {bad(col(base)).mean():.3f}")
out(f"  teammate as deployed (stated confidence, abstains below 0.9): coverage {(col(mate) != '').mean():.3f}, wrong per upload {bad(col(mate)).mean():.3f}")

out("\n== claim 2: better calibrated, ECE 0.11 vs 0.38")
for k, s, c, d in (("teammate", t_sp, t_conf, mate), ("base", b_sp, b_conf, base)):
    has = ~np.isnan(c)
    tp = np.array([float(d[i].get("token_prob") or 0) for i in ids])
    right = ok(s)
    auc = (pd.Series(tp).rank()[right].sum() - right.sum() * (right.sum() + 1) / 2) / (right.sum() * (~right).sum())
    out(f"  {k}: stated-confidence ECE {ece(c[has], right[has]):.3f} (n={has.sum()}), distinct stated values {len(set(c[has]))}, "
        f"token_prob ECE {ece(tp, right):.3f}, token_prob ranks a right answer above a wrong one {auc:.3f} of the time")

out("\n== claim 3: fused system 84.7% vs 76.7% (+7.9 points)")
SYS = {"before: base VLM, old rule, raw names": legacy(base, raw=True), "before, synonyms fixed": legacy(base),
       "after: teammate VLM, old rule, raw names": legacy(mate, raw=True), "after, synonyms fixed": legacy(mate)}
for label, w in (("plain", None), ("usage-weighted", usage)):
    out(f"  {label}:")
    for k, p in SYS.items():
        out(f"    {k}: accuracy {show(mean_ci(ok(p), w))}, wrong per upload {show(mean_ci(bad(p), w))}, coverage {mean_ci(p != '', w)[0]:.3f}")
    a, b = SYS["after: teammate VLM, old rule, raw names"], SYS["before: base VLM, old rule, raw names"]
    c = SYS["before, synonyms fixed"]
    out(f"    after - before, raw names: accuracy {diff(mean_ci(ok(a), w), mean_ci(ok(b), w))}; wrong per upload {diff(mean_ci(bad(a), w), mean_ci(bad(b), w))}")
    out(f"    after - before, synonyms fixed: accuracy {diff(mean_ci(ok(a), w), mean_ci(ok(c), w))}; wrong per upload {diff(mean_ci(bad(a), w), mean_ci(bad(c), w))}")
out("  wrong per upload by species, before (synonyms fixed) -> after; change in points of all app uploads:")
rows = []
a, c = SYS["after: teammate VLM, old rule, raw names"], SYS["before, synonyms fixed"]
for s in np.unique(name):
    k = name == s
    rows.append((s, k.sum(), bad(c)[k].mean(), bad(a)[k].mean(), (bad(a)[k].mean() - bad(c)[k].mean()) * uploads[s] / uploads.sum() * 100))
for r in sorted(rows, key=lambda r: -r[4]):
    if abs(r[4]) >= 0.15:
        out(f"    {r[0]} (n={r[1]}): {r[2]:.3f} -> {r[3]:.3f}, {r[4]:+.2f} points")
hg = name == "American Herring Gull"
out(f"  what the teammate system calls an American Herring Gull: {pd.Series(a[hg]).map(lambda s: common.get(s, 'not sure')).value_counts().to_dict()}")

out("  what-if: same teammate adapter, only the confidence setting or the rule changes (synonyms fixed):")
kept = {i: d if float(d.get("token_prob") or 0) >= 0.99 else {**d, "species": ""} for i, d in mate.items()}
WHAT = {"deployed (stated confidence, old rule)": legacy(mate), "token_prob >= 0.99 as before, old rule": legacy(kept), "token_prob, gated rule of fuse.py": gated(mate)}
for label, w in (("plain", None), ("usage-weighted", usage)):
    for k, p in WHAT.items():
        out(f"    {label}, {k}: accuracy {mean_ci(ok(p), w)[0]:.3f}, not sure {mean_ci(p == '', w)[0]:.3f}, wrong per upload {show(mean_ci(bad(p), w))}; "
            f"wrong vs before: {diff(mean_ci(bad(p), w), mean_ci(bad(c), w))}")

out("\n== claim 4: CLIP is the weakest component")
for label, w in (("plain", None), ("usage-weighted", usage)):
    r = {"CLIP": col(clip), "specialist raw names": col(spec, raw=True), "specialist synonyms fixed": col(spec)}
    out(f"  {label}: " + ", ".join(f"{k} {show(mean_ci(ok(p), w))}" for k, p in r.items()))
    out(f"    CLIP - specialist (synonyms fixed): {diff(mean_ci(ok(r['CLIP']), w), mean_ci(ok(r['specialist synonyms fixed']), w))}")
    for k, f in (("old rule", legacy), ("gated rule of fuse.py", gated)):
        p, q = f(mate, drop_clip=True), f(mate)
        out(f"    teammate VLM, {k}, without CLIP - with CLIP: accuracy {diff(mean_ci(ok(p), w), mean_ci(ok(q), w))}; wrong per upload {diff(mean_ci(bad(p), w), mean_ci(bad(q), w))}")

out("\n== claim 5 and data problems: effect on measured accuracy")
train = sp[sp.old_split == "train"]
shared = np.isin(obs, train.observer_id)
out(f"  observation ids in both original splits: {np.isin(m.observation_id, train.observation_id).sum()}; val images whose observer is in train: {shared.sum()} of {len(ids)}")
nd = pd.read_csv(ROOT / "near_dups.csv")
val_col = [c for c in nd.columns if "val" in c][0]
near = np.isin(ids, nd[val_col])
peak = np.isin(month, [4, 5, 6, 7])
full = {"teammate VLM": col(mate), "base VLM (always answers)": b_sp, "CLIP": col(clip), "specialist": col(spec), "system after": SYS["after, synonyms fixed"]}
for title, g, gl, hl in (("observer also in train", shared, "shared", "new"), ("near-duplicate of a train image (dHash <= 4)", near, "near-dup", "other"),
                         ("season", peak, "April-July", "other months")):
    out(f"  {title}: {gl} n={g.sum()}, {hl} n={(~g).sum()}")
    for k, p in full.items():
        a_, b_ = mean_ci(ok(p), None, g), mean_ci(ok(p), None, ~g)
        out(f"    {k}: {gl} {a_[0]:.3f}, {hl} {b_[0]:.3f}, diff {diff(a_, b_)}")
out(f"  near-duplicates whose observer is also in train: {(near & shared).sum()} of {near.sum()}")
for k in ("teammate VLM", "system after"):
    p = full[k]
    for title, keep in (("new observers only", ~shared), ("no near-duplicates", ~near)):
        out(f"  {k}, val restricted to {title}: {show(mean_ci(ok(p), None, keep))} vs all val {ok(p).mean():.3f} (shift {mean_ci(ok(p), None, keep)[0] - ok(p).mean():+.3f})")
    season = np.where(peak, 4 / 12 / peak.mean(), 8 / 12 / (~peak).mean())
    out(f"  {k}, reweighted so every month counts the same share (4/12 April-July): {show(mean_ci(ok(p), season))}; wrong per upload {show(mean_ci(bad(p), season))}")
(RESULTS / "14_claims_and_data.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
