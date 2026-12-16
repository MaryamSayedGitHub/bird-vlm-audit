# Score-based fusion: uses the scores of CLIP, the specialist and the VLM, not only their votes. CPU only.
#
# 1) Tune on the fusion images (not val_v2):
#   .venv\Scripts\python.exe v3\10_smart_fusion.py
# 2) Final evaluation on val_v2, once only (not run; replaced by 11_usage_final.py, which follows app usage):
#   .venv\Scripts\python.exe v3\10_smart_fusion.py --final
#
# Idea: for each species proposed by a component, estimate the probability that it is right (logistic regression),
# then answer with the best one if its probability is >= t. Does not change fuse.py. Writes 14_fusion_tuning.txt.

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
from evalkit import RESULTS, Val  # noqa: E402

IDS = "investigation/results/14_fusion_ids.txt"
FUSION_VLM = ROOT / "weights" / "experiments" / "fusion" / "v2_predictions.jsonl"
VAL_VLM = ROOT / "out" / "val_v2_adapter_v2.jsonl"
CHOICE = ROOT / "weights" / "experiments" / "fusion" / "choice.json"
TUNING, FINAL = RESULTS / "14_fusion_tuning.txt", RESULTS / "14_fusion_final.txt"

DELIVERY = (0.8, 0.95)
VOTE_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SOLO_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.01]
T_GRID = [round(x, 2) for x in np.arange(0.30, 0.99, 0.02)]
# Fixed rules, written before any result:
SELECT = ("highest accuracy with wrong per upload not above the delivery rule on the same images; "
          "method = higher nested-CV utility (accuracy - 2 x wrong per upload)")
MAX_EXTRA_WRONG = 0.005
DECISION = ("change the fusion only if, on val_v2, accuracy is higher with a 95% CI above 0 AND wrong per upload is "
            "at most 0.005 higher AND not clearly higher (its CI is not entirely above 0). Otherwise keep fuse.py.")


class Data:
    def __init__(self, ids_file, vlm_path):
        v = Val(ids_file)
        raw, self.vs, self.p = v.load_vlm(vlm_path)
        missing = [i for i in v.ids if i not in raw or "error" in raw[i]]
        if missing:
            raise SystemExit(f"{len(missing)} images have no valid VLM prediction in {vlm_path} (first: {missing[0]})")
        self.y, self.c, self.s, self.n = v.y, v.c, v.s, len(v.ids)
        self.cs = np.array([float(v.clip[i]["score"]) for i in v.ids])
        self.ss = np.array([float(v.spec[i]["score"]) for i in v.ids])
        self.gulls = v.in_group("gulls")
        self.groups = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id").loc[v.ids].observer_id.values
        # one row per (image, proposed species)
        row, name, x = [], [], []
        for k in range(self.n):
            votes = [(self.c[k], self.cs[k]), (self.s[k], self.ss[k]), (self.vs[k], self.p[k])]
            for sp in dict.fromkeys(a for a, _ in votes if a):
                f = []
                for a, score in votes:   # for it, with score; against it, with score; a silent component is all zeros
                    pro, con = float(a == sp), float(a != "" and a != sp)
                    f += [pro, pro * score, con, con * score]
                row.append(k), name.append(sp), x.append(f)
        self.row, self.name, self.x = np.array(row), np.array(name), np.array(x)
        self.ok = (self.name == self.y[self.row]).astype(int)


def gated(d, t_vote, t_solo):
    """Same rule as fuse.py."""
    vote = np.where(d.p >= t_vote, d.vs, "")
    out = np.where(d.p >= t_solo, d.vs, "")
    for a, b in ((d.s, vote), (d.c, vote), (d.c, d.s)):
        out = np.where((a != "") & (a == b), a, out)
    return out


def fit(d, idx):
    m = np.isin(d.row, idx)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(d.x[m], d.ok[m])
    return lr.coef_[0], lr.intercept_[0]


def prob(d, w):
    return 1 / (1 + np.exp(-(d.x @ w[0] + w[1])))


def best_of(d, pr):
    """Best species of each image and its probability."""
    name, top = np.full(d.n, "", dtype=object), np.zeros(d.n)
    for k, sp, q in zip(d.row, d.name, pr):
        if q > top[k]:
            name[k], top[k] = sp, q
    return name.astype(str), top


def score(pred, y):
    ok, ans = pred == y, pred != ""
    return ok.mean(), (ans & ~ok).mean()


def choose(options, d, idx):
    """options: (setting, answers). Highest accuracy with no more wrong answers than the delivery rule."""
    limit = score(gated(d, *DELIVERY)[idx], d.y[idx])[1]
    best = None
    for cfg, pred in options:
        acc, wrong = score(pred[idx], d.y[idx])
        if wrong <= limit + 1e-12 and (best is None or (acc, -wrong) > best[0]):
            best = ((acc, -wrong), cfg)
    return best[1] if best else None


def choose_gated(d, idx):
    return choose((((v, s), gated(d, v, s)) for v in VOTE_GRID for s in SOLO_GRID if s >= v), d, idx)


def choose_smart(d, idx):
    """Choose t on out-of-fold predictions inside idx, then fit the model on all of idx."""
    name, top = np.full(d.n, "", dtype=object), np.zeros(d.n)
    for a, b in GroupKFold(5).split(idx, groups=d.groups[idx]):
        n, t = best_of(d, prob(d, fit(d, idx[a])))
        name[idx[b]], top[idx[b]] = n[idx[b]], t[idx[b]]
    name = name.astype(str)
    t = choose(((t, np.where(top >= t, name, "")) for t in T_GRID), d, idx)
    return fit(d, idx), (1.01 if t is None else t)


def smart(d, w, t):
    name, top = best_of(d, prob(d, w))
    return np.where(top >= t, name, "")


def diff_ci(a, b, n=4000, seed=0):
    x = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(seed)
    s = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5)


def line(label, pred, d):
    acc, wrong = score(pred, d.y)
    cov = (pred != "").mean()
    g = f"{(pred == d.y)[d.gulls].mean():.3f}" if d.gulls.any() else "-"
    return (f"  {label}: accuracy {acc:.3f}, coverage {cov:.3f}, error when answering {wrong / max(cov, 1e-9):.3f}, "
            f"wrong per upload {wrong:.3f}, gulls accuracy {g} (n={d.gulls.sum()})")


def compare(label, pred, base, d):
    r = {"accuracy": diff_ci(pred == d.y, base == d.y),
         "wrong per upload": diff_ci((pred != "") & (pred != d.y), (base != "") & (base != d.y))}
    text = [f"  {label} - delivery, {k}: {c[0]:+.3f} [95% CI {c[1]:+.3f}, {c[2]:+.3f}]: "
            f"{'clear difference' if c[1] > 0 or c[2] < 0 else 'no clear difference'}" for k, c in r.items()]
    return r, text


def tune():
    if not FUSION_VLM.exists():
        raise SystemExit(f"run predict.py on the fusion images first: {FUSION_VLM} is missing")
    if FINAL.exists():
        raise SystemExit(f"{FINAL.name} exists: the choice must not change after the final evaluation")
    d = Data(IDS, FUSION_VLM)
    base = gated(d, *DELIVERY)
    nested = {"gated": np.full(d.n, "", dtype=object), "smart": np.full(d.n, "", dtype=object)}
    picks = {"gated": [], "smart": []}
    for a, b in GroupKFold(5).split(np.arange(d.n), groups=d.groups):
        cfg = choose_gated(d, a)
        w, t = choose_smart(d, a)
        nested["gated"][b], nested["smart"][b] = gated(d, *cfg)[b], smart(d, w, t)[b]
        picks["gated"].append(cfg), picks["smart"].append(float(t))
    nested = {k: x.astype(str) for k, x in nested.items()}

    lines = [f"== fusion tuning on {d.n} images (v2 not trained on them, 0 observers shared with val_v2)",
             f"selection rule (fixed before): {SELECT}",
             "caution: few gulls here, and v2 saw other photos by most of these observers",
             "", "nested CV, 5 observer-grouped folds:", line("VLM alone", d.vs, d), line("delivery 0.8/0.95", base, d),
             line("gated, new thresholds", nested["gated"], d), line("smart fusion", nested["smart"], d)]
    for k in nested:
        lines += compare(k, nested[k], base, d)[1]
    lines.append(f"  chosen per fold: gated {picks['gated']}, smart t {picks['smart']}")

    util = {k: (lambda s: s[0] - 2 * s[1])(score(x, d.y)) for k, x in {"delivery": base, **nested}.items()}
    method = max(("gated", "smart"), key=util.get)
    everything = np.arange(d.n)
    if util[method] <= util["delivery"]:
        lines += ["", "CHOICE: none is better than the delivery rule here. Stop: do not run --final."]
        choice = {"method": "none"}
    elif method == "gated":
        cfg = choose_gated(d, everything)
        choice = {"method": "gated", "t_vote": cfg[0], "t_solo": cfg[1]}
    else:
        w, t = choose_smart(d, everything)
        choice = {"method": "smart", "t": float(t), "coef": w[0].tolist(), "intercept": float(w[1])}
    if choice["method"] != "none":
        shown = {k: x for k, x in choice.items() if k not in ("coef", "intercept")}
        lines += ["", f"CHOICE: {shown} (saved in {CHOICE.relative_to(ROOT)}). Next step: --final, once."]
    CHOICE.write_text(json.dumps(choice, indent=1), encoding="utf-8")
    TUNING.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def final(ids_file="data/val_v2_ids.txt", vlm=VAL_VLM):
    if FINAL.exists():
        raise SystemExit(f"{FINAL.name} already exists: the final evaluation is done once only")
    if not CHOICE.exists():
        raise SystemExit("run the tuning first (without --final)")
    choice = json.loads(CHOICE.read_text(encoding="utf-8"))
    if choice["method"] == "none":
        raise SystemExit("the tuning found nothing better than the delivery rule: no final evaluation")
    d = Data(ids_file, vlm)
    base = gated(d, *DELIVERY)
    if choice["method"] == "gated":
        new = gated(d, choice["t_vote"], choice["t_solo"])
    else:
        new = smart(d, (np.array(choice["coef"]), choice["intercept"]), choice["t"])
    r, text = compare("new", new, base, d)
    acc, wrong = r["accuracy"], r["wrong per upload"]
    change = acc[1] > 0 and wrong[0] <= MAX_EXTRA_WRONG and not wrong[1] > 0
    lines = [f"== final fusion evaluation on val_v2 ({d.n} images), v2 adapter, method {choice['method']}, measured once",
             f"decision rule (fixed before): {DECISION}", "",
             line("delivery 0.8/0.95", base, d), line("new fusion", new, d), *text, "",
             f"DECISION: {'use the new fusion (needs approval to change fuse.py)' if change else 'keep fuse.py as it is'}"]
    FINAL.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="one-time evaluation on val_v2")
    final() if ap.parse_args().final else tune()
