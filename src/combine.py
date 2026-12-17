"""Join the VLM and BioCLIP-2 into one answer, and measure it. CPU only, from saved answers.

  .\\py src\\combine.py

Each part becomes a probability over the 25 species, and the two are multiplied:
  VLM:        P(its species) = sigmoid(a * logit(token_prob) + b); the rest is shared among the other species,
              more among look-alikes (gulls, sparrows, woodpeckers) and following the mistakes it made.
  BioCLIP-2:  its 25 log probabilities, times a weight.
  Then the species mix is moved to that of the app. a, b and the weights are learned (maximum likelihood).
The system answers only if the best species has probability >= lambda / (1 + lambda), else "not sure".

Rules, fixed before the first run:
  - Learning and judging never use the same photos: 5 folds without shared observers, 5 random splits (nested CV).
  - The main operating point is lambda 2: one wrong answer costs two right ones, the price used everywhere here.
  - Compared with the delivered system (fuse.py 0.5 / 0.8, v2) on the same 894 photos, by usage, paired.
  - Better = accuracy clearly higher and error not clearly higher (95% intervals).
  - The cut photos are used only if, at lambda 2, they are better than whole photos by that rule.
Writes results/combine/combine.md and evaluation.json, weights/combine/params.json (learned on all 894 photos).
"""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from evaluate import NORM, Photos, compare, system
from fuse import read
from paths import DATA, RESULTS, WEIGHTS, record

LAMBDAS = (0.5, 1.0, 1.5, 2.0, 3.0)
MAIN = 2.0
SEEDS, FOLDS = 5, 5
GROUPS = {"gulls": ["Ring-billed Gull", "American Herring Gull", "California Gull"],
          "sparrows": ["Song Sparrow", "Savannah Sparrow", "Lincoln's Sparrow", "House Sparrow"],
          "woodpeckers": ["Downy Woodpecker", "Hairy Woodpecker"]}
TAXA = pd.read_csv(DATA / "taxonomy.csv")
SPECIES = list(TAXA.scientific_name)
CODE = {s: k for k, s in enumerate(SPECIES)}
GROUP = np.array([next((g for g, names in GROUPS.items() if c in names), "other") for c in TAXA.common_name])
UPLOADS = pd.read_csv(DATA / "app_uploads.csv").set_index("common_name").uploads.loc[TAXA.common_name].to_numpy(float)
UPLOADS /= UPLOADS.sum()


class Joint:
    """The VLM answer and the BioCLIP-2 scores, joined into one probability per species."""

    def fit(self, vlm: np.ndarray, prob: np.ndarray, bio: np.ndarray, y: np.ndarray):
        same = (GROUP[:, None] == GROUP[None]) & (GROUP != "other")[:, None]
        q = np.full((25, 25), 0.1) + same
        bad = (vlm >= 0) & (vlm != y)
        np.add.at(q, (vlm[bad], y[bad]), 1.0)  # who is it really, when the VLM says k and is wrong
        np.fill_diagonal(q, 0)
        self.q = np.log(q / q.sum(1, keepdims=True) + 1e-12)
        start = torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64)
        theta = start.clone().requires_grad_(True)
        data, target = self.tensors(vlm, prob, bio), torch.tensor(y)
        opt = torch.optim.LBFGS([theta], max_iter=60, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            value = -self.log_p(theta, data)[torch.arange(len(target)), target].mean() + 0.005 * ((theta - start) ** 2).sum()
            value.backward()
            return value
        opt.step(loss)
        self.theta = theta.detach().numpy()
        mix = (np.bincount(y, minlength=25) + 1.0) / (len(y) + 25)  # the species mix of the photos it learned from
        self.shift = np.log(UPLOADS / mix)
        return self

    def tensors(self, vlm, prob, bio):
        p = np.clip(prob, 1e-4, 1 - 1e-4)
        return torch.tensor(vlm), torch.tensor(np.log(p / (1 - p))), torch.tensor(self.q), torch.tensor(bio, dtype=torch.float64)

    @staticmethod
    def log_p(theta, data):
        vlm, logit, q, bio = data
        a, b, w, v = theta
        z = a * logit + b
        rows, said = torch.arange(len(vlm)), vlm.clamp(min=0)
        lp = torch.nn.functional.logsigmoid(-z)[:, None] + q[said]
        lp[rows, said] = torch.nn.functional.logsigmoid(z)
        total = w * torch.where((vlm >= 0)[:, None], lp, torch.zeros_like(lp)) + v * bio  # "not sure" from the VLM adds nothing
        return torch.log_softmax(total, 1)

    def probabilities(self, vlm, prob, bio) -> np.ndarray:
        with torch.no_grad():
            lp = self.log_p(torch.tensor(self.theta), self.tensors(vlm, prob, bio)).numpy() + self.shift
        p = np.exp(lp - lp.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def save(self, file, **more):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"theta": self.theta.tolist(), "q": self.q.tolist(), "shift": self.shift.tolist(), **more}), encoding="utf-8")

    @classmethod
    def load(cls, file):
        s, j = json.loads(file.read_text(encoding="utf-8")), cls()
        j.theta, j.q, j.shift = np.array(s["theta"]), np.array(s["q"]), np.array(s["shift"])
        return j, s


def answer(p: np.ndarray, lam: float) -> np.ndarray:
    """Species names; "" = not sure."""
    best = np.array(SPECIES, dtype=object)[p.argmax(1)]
    return np.where(p.max(1) >= lam / (1 + lam), best, "").astype(str)


def parts(ids, vlm_file_names, bio_file):
    vlm = {}
    for f in vlm_file_names:
        vlm |= read(RESULTS / f)
    said = np.array([CODE.get(NORM(vlm[i]["species"]), -1) if vlm else -1 for i in ids])  # no VLM: every photo "not sure"
    prob = np.array([float(vlm[i]["token_prob"]) if vlm else 0.5 for i in ids])
    bio_rows = read(RESULTS / "bioclip" / bio_file)
    bio = np.array([bio_rows[i]["logp"] for i in ids]) if bio_file else np.zeros((len(ids), 25))
    return said, prob, bio, vlm


def nested(p: Photos, said, prob, bio) -> dict:
    """{lambda: [answers of each random split]}, every photo answered by a model that did not learn from its observer."""
    y = np.array([CODE[s] for s in p.y])
    out = {lam: [] for lam in LAMBDAS}
    for seed in range(SEEDS):
        one = {lam: np.empty(len(y), dtype=object) for lam in LAMBDAS}
        for rest, test in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(y, y, p.observer):
            probs = Joint().fit(said[rest], prob[rest], bio[rest], y[rest]).probabilities(said[test], prob[test], bio[test])
            for lam in LAMBDAS:
                one[lam][test] = answer(probs, lam)
        for lam in LAMBDAS:
            out[lam].append(one[lam].astype(str))
    return out


def averaged(p: Photos, before: list, now: list, w: np.ndarray) -> dict:
    """Like compare(), for answers that differ between random splits: right and wrong are averaged over the splits.
    {measure: (before, now, difference, low, high)}"""
    boot = w * p.times
    count = lambda splits: (np.mean([a == p.y for a in splits], 0), np.mean([(a != "") & (a != p.y) for a in splits], 0))
    (r0, e0), (r1, e1) = count(before), count(now)
    out = {}
    for name in ("accuracy", "error when answering"):
        def value(weights, right, wrong):
            a, b = weights @ right, weights @ wrong
            return a if name == "accuracy" else b / np.maximum(a + b, 1e-9)
        old, new = value(w, r0, e0), value(w, r1, e1)
        out[name] = (old, new, new - old, *np.percentile(value(boot, r1, e1) - value(boot, r0, e0), [2.5, 97.5]))
    return out


def verdict(c: dict) -> str:
    """Better: accuracy clearly higher and error not clearly higher."""
    (_, _, _, al, ah), (_, _, _, el, eh) = c["accuracy"], c["error when answering"]
    if al > 0 and el <= 0:
        return "**better**"
    if ah < 0 or el > 0:
        return "**worse**" if not al > 0 else "trade-off"
    return "no clear difference"


def main() -> None:
    ids = [i for s in ("val_v2", "fusion") for i in (DATA / f"{s}_ids.txt").read_text(encoding="utf-8").split()]
    p = Photos(ids)
    v2 = ["references/v2_val_v2.jsonl", "references/v2_fusion.jsonl"]
    base = system(p, read(RESULTS / v2[0]) | read(RESULTS / v2[1]))  # the delivered system
    variants = {"v2 + BioCLIP-2": (v2, "whole.jsonl"), "v2 + BioCLIP-2 on the cut photo": (v2, "crop.jsonl"),
                "BioCLIP-2 alone": ([], "whole.jsonl"),
                "stage2_v2 (vision trained) + BioCLIP-2": (["stage2_v2/val_v2.jsonl", "stage2_v2/fusion.jsonl"], "whole.jsonl")}
    lines = ["# v2 + BioCLIP-2 against the delivered system", "",
             f"Made by `src/combine.py`. {len(ids)} photos (val_v2 + fusion), weighted by app usage. Before: fuse.py 0.5 / 0.8 with v2.",
             "Every answer comes from a model that learned on other observers (5 folds x 5 random splits). Intervals: 95%, paired.", "",
             "| System | Lambda | Accuracy: before -> now | Difference, points | Error when answering: before -> now | Difference, points | Clear? |",
             "|---|---|---|---|---|---|---|"]
    sent, results = {"result": "", "scores": [], "species": {}}, {}
    for name, (vlm_files, bio_file) in variants.items():
        if not (RESULTS / "bioclip" / bio_file).exists() or any(not (RESULTS / f).exists() for f in vlm_files):
            lines.append(f"| {name} | | missing answers, not measured | | | | |")
            continue
        said, prob, bio, _ = parts(ids, vlm_files, bio_file)
        results[name] = nested(p, said, prob, bio)
        for lam in LAMBDAS:
            c = averaged(p, [base], results[name][lam], p.by_usage)
            (a0, a1, da, al, ah), (e0, e1, de, el, eh) = c["accuracy"], c["error when answering"]
            clear = verdict(c)
            mark = " (main)" if lam == MAIN else ""
            lines.append(f"| {name} | {lam:g}{mark} | {100 * a0:.1f}% -> {100 * a1:.1f}% | {100 * da:+.1f} [{100 * al:+.1f}, {100 * ah:+.1f}] | "
                         f"{100 * e0:.1f}% -> {100 * e1:.1f}% | {100 * de:+.1f} [{100 * el:+.1f}, {100 * eh:+.1f}] | {clear} |")
            for m, v in c.items():
                sent["scores"].append({"system": name, "lambda": lam, "measure": m, **dict(zip(("before", "now", "difference", "low", "high"), map(float, v)))})
    # cut against whole photos, both with v2, at the main lambda: the rule above
    use_crop = False
    pair = ("v2 + BioCLIP-2", "v2 + BioCLIP-2 on the cut photo")
    if set(pair) <= set(results):
        c = averaged(p, results[pair[0]][MAIN], results[pair[1]][MAIN], p.by_usage)
        (_, _, da, al, ah), (_, _, de, el, eh) = c["accuracy"], c["error when answering"]
        use_crop = verdict(c) == "**better**"
        lines += ["", f"**Cut photos against whole photos (lambda {MAIN:g}):** accuracy {100 * da:+.1f} points [{100 * al:+.1f}, {100 * ah:+.1f}], "
                  f"error {100 * de:+.1f} [{100 * el:+.1f}, {100 * eh:+.1f}]. "
                  + ("Clearly better: the system uses cut photos." if use_crop else "Not clearly better: the system uses whole photos.")]
    chosen = pair[1] if use_crop else pair[0]
    if chosen in results:
        said, prob, bio, _ = parts(ids, *variants[chosen])
        y = np.array([CODE[s] for s in p.y])
        Joint().fit(said, prob, bio, y).save(WEIGHTS / "combine" / "params.json", crop=use_crop, lam=MAIN, learned_on=len(ids))
        lines += ["", f"Saved for `system.py`: {chosen}, lambda {MAIN:g}, learned on all {len(ids)} photos (`weights/combine/params.json`).",
                  "Its numbers on new photos are expected to be like the nested ones above, not better."]
        lines += ["", f"### Each species: {chosen}, lambda {MAIN:g}, against the delivered system", "",
                  "Mean over the 5 random splits, number of photos. Gulls first, then by uploads.", "",
                  "| Species | Photos | Uploads | Right / not sure / wrong: before | now |", "|---|---|---|---|---|"]
        splits = results[chosen][MAIN]
        count = lambda m, a: f"{(a == p.y)[m].sum():.0f} / {(a == '')[m].sum():.0f} / {((a != '') & (a != p.y))[m].sum():.0f}"
        mean = lambda m: " / ".join(f"{np.mean([f(a)[m].sum() for a in splits]):.1f}" for f in (lambda a: a == p.y, lambda a: a == "", lambda a: (a != "") & (a != p.y)))
        for name, m in [("**All gulls**", p.gull)] + [(c, p.common == c) for c in sorted(set(p.common), key=lambda c: (not p.gull[p.common == c][0], -p.usage[p.common == c][0]))]:
            lines.append(f"| {name} | {m.sum()} | {p.by_usage[m].sum():.1%} | {count(m, base)} | {mean(m)} |")
        main = averaged(p, [base], results[chosen][MAIN], p.by_usage)
        sent["result"] = f"{chosen}, lambda {MAIN:g}: accuracy {100 * main['accuracy'][0]:.1f}% -> {100 * main['accuracy'][1]:.1f}%, error {100 * main['error when answering'][0]:.1f}% -> {100 * main['error when answering'][1]:.1f}%"
    folder = RESULTS / "combine"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "combine.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "evaluation.json").write_text(json.dumps(sent, indent=1), encoding="utf-8")
    record("combine: " + (sent["result"] or "not measured"))
    print("\n".join(lines))
    from wandb_link import send_evaluation
    send_evaluation("combine")


if __name__ == "__main__":
    main()
