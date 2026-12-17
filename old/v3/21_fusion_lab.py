# Nested cross-validation for fusion ideas (EXPERIMENTS.md). CPU only, from saved predictions.
#
#   .venv\Scripts\python.exe v3\21_fusion_lab.py                  all experiments whose inputs exist
#   .venv\Scripts\python.exe v3\21_fusion_lab.py --only G1,P2     some of them
# Writes investigation\results\15_fusion_lab.csv (one row per experiment and operating point).
#
# Images: 894 = val_v2 (536) + the 358 tuning images. v2 was trained on none of them, and the two parts share no observer.
# Outer loop: 5 folds without shared observers, repeated with 5 seeds. Everything that is learned or chosen (calibration,
# weights, thresholds) uses the other 4 folds only.
# Scores: usage-weighted accuracy and error when answering. Intervals resample observers within each species.
# Fixed before the first run: the main comparison is utility = accuracy - 2 x wrong per upload, against fuse.py 0.5/0.8.
# An idea counts as better only if accuracy is higher, error is not higher, and the 95% interval of the utility gain is above 0.

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
from evalkit import GROUPS, RESULTS, Val  # noqa: E402
from fuse import read  # noqa: E402

SEEDS, FOLDS, LAM = range(5), 5, 2.0
LAMBDAS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)  # the price of one wrong answer, in right answers: one operating point each
EXP = ROOT / "weights" / "experiments"
TV, TS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01)


class Data:
    def __init__(self):
        a, b = Val(), Val("investigation/results/14_fusion_ids.txt")
        self.ids = a.ids + b.ids
        self.n = len(self.ids)
        self.is_val = np.arange(self.n) < len(a.ids)
        taxa = pd.read_csv(ROOT / "taxonomy.csv")
        self.names, self.common = list(taxa.scientific_name), list(taxa.common_name)
        self.norm = a.norm
        code = {s: k for k, s in enumerate(self.names)} | {"": -1}
        self.y = np.array([code[s] for s in np.concatenate([a.y, b.y])])
        self.obs = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id").loc[self.ids].observer_id.to_numpy()
        self.uploads = np.array([a.uploads[c] for c in self.common], float)
        self.uploads /= self.uploads.sum()
        group = {c: g for g, cs in GROUPS.items() for c in cs}
        self.group = np.array([group.get(c, "other") for c in self.common])
        v2 = read(ROOT / "out" / "val_v2_adapter_v2.jsonl") | read(EXP / "fusion" / "v2_predictions.jsonl")
        comp = ROOT / "components"
        sources = {"clip": (read(comp / "val_clip.jsonl"), "score"), "spec": (read(comp / "val_specialist.jsonl"), "score"),
                   "v2": (v2, "token_prob"), "mate": (read(comp / "val_teammate_vlm.jsonl"), "token_prob")}
        # a "top" component gives one species (-1 = not sure) and a score; a "full" one gives a log probability for all 25
        self.top = {k: (np.array([code[a.norm(d[i]["species"])] for i in self.ids]), np.array([float(d[i][f]) for i in self.ids]))
                    for k, (d, f) in sources.items()}
        self.full = {}
        self.add_vlm_scores()
        self.add_embeddings()

    def add_vlm_scores(self):
        """From 22_vlm_scores.py: a log probability for every species, and confidence signals made from it."""
        for file in sorted((EXP / "vlm_scores").glob("*.jsonl")):
            rows = read(file)
            if set(self.ids) <= set(rows):
                self.full[file.stem] = log_softmax(np.array([rows[i]["logp"] for i in self.ids]))
        if "plain" not in self.full:
            return
        mean = lambda keys: log_softmax(np.mean([self.full[k] for k in keys], 0))
        for name, keys in {"tta": ("plain", "flip", "zoom"), "prompts": ("plain", "marks", "reverse")}.items():
            if set(keys) <= set(self.full):
                self.full[name] = mean(keys)
        for name in [k for k in self.full]:
            p = np.exp(self.full[name])
            first, second = np.sort(p, 1)[:, -1], np.sort(p, 1)[:, -2]
            signals = {"prob": first, "margin": first - second, "entropy": 1 + (p * np.log(p + 1e-12)).sum(1) / np.log(25)}
            for k, s in signals.items():
                self.top[f"{name} {k}"] = (p.argmax(1), s)

    def add_embeddings(self):
        """From 20_embed.py: zero-shot, kNN and linear probe. They learn from training photos of other observers only."""
        split = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id")
        code = {s: k for k, s in enumerate(self.names)}
        for file in (f for f in sorted((EXP / "embeddings").glob("*.npz")) if f.stem in ("bioclip2", "dinov2")):
            z = np.load(file)
            at = {i: k for k, i in enumerate(z["ids"])}
            if not set(self.ids) <= set(at):
                continue
            x = z["x"][[at[i] for i in self.ids]]  # images x 2 views x features
            text = file.with_name(file.stem + "_text.npy")
            if text.exists():
                self.full[f"{file.stem} zero-shot"] = log_softmax(100 * x[:, 0] @ np.load(text).T)
                self.full[f"{file.stem} zero-shot tta"] = log_softmax(100 * x.mean(1) @ np.load(text).T)
            meta = split.loc[z["ids"]]
            use = ((meta.split_v2 == "train") & ~meta.observer_id.isin(set(self.obs)) & ~meta.index.isin(self.ids)).to_numpy()
            if use.sum() < 5000:
                continue
            y = np.array([code[s] for s in meta.species[use]])
            print(f"{file.stem}: kNN and probe use {use.sum()} training photos", flush=True)
            cache = file.with_name(file.stem + "_probe.npz")
            if cache.exists():
                saved = np.load(cache)
                probe, knn = saved["probe"], saved["knn"]
            else:
                bank = z["x"][use][:, 0]
                model = LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced").fit(bank, y)
                probe = np.stack([model.predict_log_proba(x[:, v]) for v in (0, 1)], 1)
                near = x[:, 0] @ bank.T
                top = np.argsort(-near, 1)[:, :20]
                vote = np.full((self.n, 25), 0.05)
                for k in range(20):
                    vote[np.arange(self.n), y[top[:, k]]] += np.exp((near[np.arange(self.n), top[:, k]] - near.max(1)) / 0.05)
                knn = np.log(vote / vote.sum(1, keepdims=True))
                np.savez(cache, probe=probe, knn=knn)
            self.full[f"{file.stem} knn"] = knn
            self.full[f"{file.stem} probe"] = log_softmax(probe[:, 0])
            self.full[f"{file.stem} probe tta"] = log_softmax(probe.mean(1))

    def weights(self, idx):
        """Each species gets the weight of its app uploads."""
        n = np.bincount(self.y[idx], minlength=25)
        w = self.uploads[self.y[idx]] / n[self.y[idx]]
        return w / w.sum()


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


# ---------- methods: fit on the images `tr`, answer the images `te`; return {operating point: (species, -1 = not sure)} ----------

def gated(d, idx, tv, ts, clip="clip", spec="spec", vlm="v2"):
    """The rule of fuse.py."""
    (c, _), (s, _), (v, p) = ((d.top[k][0][idx], d.top[k][1][idx]) for k in (clip, spec, vlm))
    vote = np.where(p >= tv, v, -1)
    out = np.where(p >= ts, v, -1)
    for a, b in ((s, vote), (c, vote), (c, s)):
        out = np.where((a >= 0) & (a == b), a, out)
    return out


def utility(d, idx, pred, lam):
    w, ok = d.weights(idx), pred == d.y[idx]
    return (w * ok).sum() - lam * (w * ((pred >= 0) & ~ok)).sum()


def tuned_gate(vlm="v2", groups=False):
    """Thresholds of the gated rule, chosen on the training folds. groups: a second pair when a component names a gull."""
    def run(d, tr, te):
        grid = [(a, b) for a in TV for b in TS if b >= a]
        tables = {g: (gated(d, tr, *g, vlm=vlm), gated(d, te, *g, vlm=vlm)) for g in grid}
        gull = lambda idx: np.any([np.isin(d.top[k][0][idx], np.flatnonzero(d.group == "gulls")) for k in ("clip", "spec", vlm)], 0)
        out = {}
        for lam in LAMBDAS:
            best = max(grid, key=lambda g: utility(d, tr, tables[g][0], lam))
            pred = tables[best][1]
            if groups:
                gtr, gte = gull(tr), gull(te)
                best2 = max(grid, key=lambda g: utility(d, tr, np.where(gtr, tables[g][0], tables[best][0]), lam))
                pred = np.where(gte, tables[best2][1], pred)
            out[f"lambda {lam:g}"] = pred
        return out
    return run


class Pool:
    """Product of calibrated experts. Every component becomes a probability over the 25 species.

    top component:  P(its species) = sigmoid(a * logit(score) + b); the rest is spread by a smoothed confusion table.
    full component: softmax(a * log probability).
    Then log P(species) = sum of w * log P(component) + log prior. a, b and w are fitted by maximum likelihood.
    """

    def __init__(self, top=("clip", "spec", "v2"), full=(), calibrate=True, prior=1.0, confusion=True):
        self.names, self.fulls, self.calibrate, self.prior, self.use_confusion = top, full, calibrate, prior, confusion

    def spread(self, d, tr, name):
        """P(true species | this component is wrong and said k): counts plus a prior that favours look-alikes."""
        same = (d.group[:, None] == d.group[None]) & (d.group != "other")[:, None]
        q = np.full((25, 25), 0.1) + (1.0 * same if self.use_confusion else 0)
        pred = d.top[name][0][tr]
        if self.use_confusion:
            bad = (pred >= 0) & (pred != d.y[tr])
            np.add.at(q, (pred[bad], d.y[tr][bad]), 1.0)
        np.fill_diagonal(q, 0)
        return np.log(q / q.sum(1, keepdims=True) + 1e-12)

    def inputs(self, d, idx):
        tops = []
        for k in self.names:
            pred, score = d.top[k][0][idx], np.clip(d.top[k][1][idx], 1e-4, 1 - 1e-4)
            tops.append((torch.tensor(pred), torch.tensor(np.log(score / (1 - score))), torch.tensor(self.q[k])))
        return tops, [torch.tensor(d.full[k][idx], dtype=torch.float64) for k in self.fulls]

    def log_posterior(self, theta, data):
        tops, fulls = data
        total, j = 0.0, 0
        for pred, logit, q in tops:
            a, b, w = theta[j], theta[j + 1], theta[j + 2]
            j += 3
            z = a * logit + b
            rows = torch.arange(len(pred))
            lp = torch.nn.functional.logsigmoid(-z)[:, None] + q[pred.clamp(min=0)]
            lp[rows, pred.clamp(min=0)] = torch.nn.functional.logsigmoid(z)
            total = total + w * torch.where((pred >= 0)[:, None], lp, torch.zeros_like(lp))
        for f in fulls:
            total = total + theta[j] * f
            j += 1
        return torch.log_softmax(total, 1)

    def fit(self, d, tr):
        self.q = {k: self.spread(d, tr, k) for k in self.names}
        data, y = self.inputs(d, tr), torch.tensor(d.y[tr])
        start = torch.tensor([1.0, 0.0, 1.0] * len(self.names) + [1.0 / max(1, len(self.fulls))] * len(self.fulls), dtype=torch.float64)
        if self.calibrate:
            theta = start.clone().requires_grad_(True)
            opt = torch.optim.LBFGS([theta], max_iter=60, line_search_fn="strong_wolfe")

            def loss():
                opt.zero_grad()
                value = -self.log_posterior(theta, data)[torch.arange(len(y)), y].mean() + 0.005 * ((theta - start) ** 2).sum()
                value.backward()
                return value
            opt.step(loss)
            start = theta.detach()
        self.theta = start
        # the fit saw the species mix of the training folds; move it to the mix of the app
        mix = (np.bincount(d.y[tr], minlength=25) + 1.0) / (len(tr) + 25)
        self.shift = self.prior * np.log(d.uploads / mix)
        return self

    def posterior(self, d, idx):
        with torch.no_grad():
            lp = self.log_posterior(self.theta, self.inputs(d, idx)).numpy() + self.shift
        lp -= lp.max(1, keepdims=True)
        p = np.exp(lp)
        return p / p.sum(1, keepdims=True)


def answer(p, t):
    """The most likely species if its probability is at least t. For a price lambda, the best t is lambda / (1 + lambda)."""
    return np.where(p.max(1) >= t, p.argmax(1), -1)


def pool(target=None, gull_threshold=False, **options):
    def run(d, tr, te):
        post = Pool(**options).fit(d, tr).posterior(d, te)
        if target is None and not gull_threshold:
            return {f"lambda {lam:g}": answer(post, lam / (1 + lam)) for lam in LAMBDAS}
        inner = np.zeros((len(tr), 25))  # honest probabilities for the training folds, to choose thresholds
        for a, b in StratifiedGroupKFold(4, shuffle=True, random_state=0).split(tr, d.y[tr], d.obs[tr]):
            inner[b] = Pool(**options).fit(d, tr[a]).posterior(d, tr[b])
        if gull_threshold:
            is_gull = lambda p: np.isin(p.argmax(1), np.flatnonzero(d.group == "gulls"))
            grid, out = np.arange(0.2, 0.99, 0.05), {}
            for lam in LAMBDAS:
                cut = lambda p, g, o: np.where(p.max(1) >= np.where(is_gull(p), g, o), p.argmax(1), -1)
                g, o = max(((g, o) for g in grid for o in grid), key=lambda t: utility(d, tr, cut(inner, *t), lam))
                out[f"lambda {lam:g}"] = cut(post, g, o)
            return out
        return {f"error <= {t:.0%}": answer(post, risk_threshold(d, tr, inner, t)) for t in target}
    return run


def risk_threshold(d, idx, p, target, z=1.28):
    """Smallest threshold whose error, with a one-sided 90% upper limit, stays below the target (risk control)."""
    w, conf, bad = d.weights(idx), p.max(1), p.argmax(1) != d.y[idx]
    best = 1.01
    for t in np.sort(np.unique(np.floor(conf * 1000) / 1000))[::-1]:
        m = conf >= t
        e, n = np.average(bad[m], weights=w[m]), w[m].sum() ** 2 / (w[m] ** 2).sum()  # n = effective number of images
        upper = (e + z * z / (2 * n) + z * np.sqrt(e * (1 - e) / n + z * z / (4 * n * n))) / (1 + z * z / n)
        if upper <= target:
            best = t
        elif n > 30 and e > target:
            break
    return best


def stack(kind, top=("clip", "spec", "v2"), full=()):
    """One row per (image, proposed species); a classifier learns whether the proposal is right."""
    def rows(d, idx):
        x, name, row = [], [], []
        for r, i in enumerate(idx):
            votes = [(d.top[k][0][i], d.top[k][1][i]) for k in top]
            proposals = {v for v, _ in votes if v >= 0} | {int(d.full[k][i].argmax()) for k in full}
            for sp in sorted(proposals):
                f = []
                for v, s in votes:
                    f += [float(v == sp), float(v == sp) * s, float(v >= 0 and v != sp), float(v >= 0 and v != sp) * s]
                for k in full:
                    lp = d.full[k][i]
                    f += [lp[sp], lp[sp] - np.delete(lp, sp).max()]
                f += [float(d.group[sp] == g) for g in GROUPS]
                x.append(f), name.append(sp), row.append(r)
        return np.array(x).reshape(len(x), -1), np.array(name), np.array(row)

    def run(d, tr, te):
        x, name, row = rows(d, tr)
        w = d.weights(tr)[row]
        w = np.minimum(w / w.mean(), 5)  # a cap, so that a few images of a common species do not decide everything
        if kind == "logistic":
            model = LogisticRegression(C=0.5, max_iter=3000)
        else:
            model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.06, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=5.0, random_state=0)
        model.fit(x, name == d.y[tr][row], sample_weight=w)
        x, name, row = rows(d, te)
        score, best, pred = model.predict_proba(x)[:, 1], np.zeros(len(te)), np.full(len(te), -1)
        for r, sp, p in zip(row, name, score):
            if p > best[r]:
                best[r], pred[r] = p, sp
        return {f"lambda {lam:g}": np.where(best >= lam / (1 + lam), pred, -1) for lam in LAMBDAS}
    return run


def fixed(points, **options):
    return lambda d, tr, te: {name: gated(d, te, *t, **options) for name, t in points.items()}


# ---------- scoring ----------

def cross_validate(d, method):
    """Mean of right and wrong over the repeated splits, per image: {operating point: (right, wrong)}."""
    out = {}
    for seed in SEEDS:
        for tr, te in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(np.zeros(d.n), d.y, d.obs):
            assert not set(d.obs[tr]) & set(d.obs[te])
            for point, pred in method(d, tr, te).items():
                right, wrong = out.setdefault(point, (np.zeros(d.n), np.zeros(d.n)))
                ok = pred == d.y[te]
                right[te] += ok / len(SEEDS)
                wrong[te] += ((pred >= 0) & ~ok) / len(SEEDS)
    return out


class Score:
    """Usage-weighted rates with a bootstrap that resamples observers inside every species."""

    def __init__(self, d, mask, n=2000):
        self.mask, rng = mask, np.random.default_rng(0)
        counts = np.zeros((n, d.n))
        for s in range(25):
            idx = np.flatnonzero(mask & (d.y == s))
            people = pd.factorize(d.obs[idx])[0]
            k = people.max() + 1
            times = rng.multinomial(k, np.full(k, 1 / k), size=n)[:, people]
            counts[:, idx] = times * (d.uploads[s] / np.maximum(times.sum(1, keepdims=True), 1))
        self.boot = counts / counts.sum(1, keepdims=True)
        self.w = np.zeros(d.n)
        self.w[mask] = d.weights(np.flatnonzero(mask))

    def rates(self, right, wrong, w):
        a, b = w @ right, w @ wrong
        return {"accuracy": a, "error": b / np.maximum(a + b, 1e-9), "coverage": a + b, "utility": a - LAM * b}

    def __call__(self, right, wrong):
        point, boot = self.rates(right, wrong, self.w), self.rates(right, wrong, self.boot)
        return point, boot


def interval(x, level=95):
    return np.percentile(x, [(100 - level) / 2, 100 - (100 - level) / 2])


def experiments(d):
    """id: (idea, what it is, method). The number in the id has no meaning; the idea is the number in the task list."""
    three, four = ("clip", "spec", "v2"), ("clip", "spec", "v2", "mate")
    e = {"B": ("baseline", "fuse.py with fixed thresholds", fixed({"0.5/0.8": (0.5, 0.8), "0.7/0.8": (0.7, 0.8), "0.8/0.95": (0.8, 0.95), "always answer": (0.0, 0.0)})),
         "G1": ("baseline", "gated rule, both thresholds chosen in the training folds", tuned_gate()),
         "P0": ("1", "product of experts without calibration", pool(top=three, calibrate=False, prior=0.0, confusion=False)),
         "P1": ("1", "product of experts, calibrated (temperature and offset per component)", pool(top=three, prior=0.0, confusion=False)),
         "P2": ("1", "P1 + confusion table (which species are mixed up)", pool(top=three, prior=0.0)),
         "T1": ("2", "gated rule, own thresholds for gulls", tuned_gate(groups=True)),
         "T2": ("2", "P3, own threshold for gulls", pool(top=three, gull_threshold=True)),
         "P3": ("7", "P2 + app-usage prior", pool(top=three)),
         "P4": ("7", "P2 + half of the app-usage prior", pool(top=three, prior=0.5)),
         "R1": ("3", "P3 with risk control: upper limit of the error below a target", pool(top=three, target=(0.10, 0.15, 0.20, 0.25))),
         "S1": ("9", "stacking, logistic regression", stack("logistic")),
         "S2": ("9", "stacking, boosted trees", stack("trees")),
         "E1": ("4", "teammate's VLM instead of v2 in P3", pool(top=("clip", "spec", "mate"))),
         "E2": ("4", "two VLMs (v2 and the teammate's) in P3", pool(top=four)),
         "E3": ("4", "two VLMs, stacking, logistic regression", stack("logistic", top=four))}
    two = ("clip", "spec")
    if "plain" in d.full:
        for k, s in (("C1", "prob"), ("C2", "margin"), ("C3", "entropy")):
            e[k] = ("4", f"gated rule with the VLM {s} over the 25 species", tuned_gate(vlm=f"plain {s}"))
        e["V1"] = ("4", "P3 with the VLM scores of all 25 species", pool(top=two, full=("plain",)))
        for k, idea, what, name in (("V2", "5", "mirror and zoom, averaged", "tta"), ("V3", "6", "prompt with field marks", "marks"), ("V4", "6", "prompt with the list reversed", "reverse"),
                                    ("V5", "6", "prompts averaged", "prompts"), ("V6", "6", "few-shot, one photo per gull", "fewshot")):
            if name in d.full:
                e[k] = (idea, f"V1 with {what}", pool(top=two, full=(name,)))
    vlm = {"top": two, "full": ("plain",)} if "plain" in d.full else {"top": three, "full": ()}
    for n, name in enumerate((k for k in d.full if k.split()[0] in ("bioclip2", "dinov2")), 1):
        e[f"M{n}"] = ("8", f"four components: CLIP, specialist, v2, {name}", pool(top=vlm["top"], full=(*vlm["full"], name)))
        e[f"N{n}"] = ("8", f"{name} alone", pool(top=(), full=(name,)))
    for k, zoo in (("K", "bioclip2 zero-shot"), ("L", "dinov2 probe")):  # what does the VLM add to the extra backbone?
        if zoo in d.full:
            e[f"{k}1"] = ("8", f"two components: v2 (its answer) and {zoo}", pool(top=("v2",), full=(zoo,)))
            if "plain" in d.full:
                e[f"{k}2"] = ("8", f"two components: v2 (25 scores) and {zoo}", pool(top=(), full=("plain", zoo)))
            if "tta" in d.full:
                e[f"{k}3"] = ("8", f"two components: v2 (25 scores, mirror and zoom) and {zoo}", pool(top=(), full=("tta", zoo)))
    if {"bioclip2 probe", "dinov2 probe"} <= set(d.full):
        e["M0"] = ("8", "five components: CLIP, specialist, v2, both probes", pool(top=vlm["top"], full=(*vlm["full"], "bioclip2 probe", "dinov2 probe")))
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated ids")
    a = ap.parse_args()
    torch.set_num_threads(2)
    d = Data()
    for k, v in d.full.items():
        print(f"{k}: alone right on {(v.argmax(1) == d.y).mean():.3f} of all, {(v.argmax(1) == d.y)[d.is_val].mean():.3f} of val_v2 (not weighted)")
    todo = experiments(d)
    if a.only:
        todo = {k: v for k, v in todo.items() if k in a.only.split(",") or k == "B"}
    every, val = Score(d, np.ones(d.n, bool)), Score(d, d.is_val)
    base, table = None, []
    for k, (idea, what, method) in todo.items():
        for point, (right, wrong) in cross_validate(d, method).items():
            if base is None:
                base = (right, wrong)
            row = {"id": k, "idea": idea, "what": what, "point": point}
            for name, score in (("all", every), ("val_v2", val)):
                (m, b), (m0, b0) = score(right, wrong), score(*base)
                for q in ("accuracy", "error"):
                    lo, hi = interval(b[q])
                    row |= {f"{name} {q}": m[q], f"{name} {q} low": lo, f"{name} {q} high": hi}
                row[f"{name} coverage"] = m["coverage"]
                for q in ("accuracy", "error", "utility"):
                    lo, hi = interval(b[q] - b0[q])
                    row |= {f"{name} d_{q}": m[q] - m0[q], f"{name} d_{q} low": lo, f"{name} d_{q} high": hi}
            for q, x in (("accuracy", right.sum() / d.n), ("error", wrong.sum() / (right + wrong).sum())):
                row[f"unweighted {q}"] = x
            table.append(row)
            r = lambda q, n="all": f"{row[f'{n} {q}']:+.3f} [{row[f'{n} {q} low']:+.3f}, {row[f'{n} {q} high']:+.3f}]" if q.startswith("d_") \
                else f"{row[f'{n} {q}']:.3f} [{row[f'{n} {q} low']:.3f}, {row[f'{n} {q} high']:.3f}]"
            print(f"{k:3s} {point:13s} acc {r('accuracy')} err {r('error')} | vs baseline: acc {r('d_accuracy')} err {r('d_error')} util {r('d_utility')}"
                  f" | val_v2 acc {row['val_v2 accuracy']:.3f} err {row['val_v2 error']:.3f}"
                  f" | unweighted acc {row['unweighted accuracy']:.3f} err {row['unweighted error']:.3f}", flush=True)
    t = pd.DataFrame(table)
    if not a.only:
        t.to_csv(RESULTS / "15_fusion_lab.csv", index=False, float_format="%.4f")
    return t


if __name__ == "__main__":
    main()
