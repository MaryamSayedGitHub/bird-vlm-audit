"""Compare a stage with the language-only model that saw the same photos. CPU only, from saved answers.

  .\\py src\\evaluate.py --stage stage1_1000

Reads results/<stage>/<set>.jsonl (written by predict.py) and results/references/. The sets are
  dev     500 photos, the VLM alone (almost none of them has CLIP and specialist answers)
  val_v2  536 photos, the VLM alone and the whole system
  fusion  358 more photos with CLIP and specialist answers; only for v2, which was not trained on them
Writes results/<stage>/evaluation.md, evaluation.json and the risk-coverage charts, adds one line to EXPERIMENTS.md, and
sends the scores to the W&B run of the training.

All differences are paired: both models answer the same photos. Intervals (95%) resample observers within each species.
"By usage" gives each species the weight of its uploads in the app. "Not sure" counts as not right in accuracy.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from fuse import fuse, normalizer, read
from paths import DATA, RESULTS, record
from wandb_link import send_evaluation

# stage: {set: file of the answers to compare with, from results/references/}
STAGES = {
    "stage1_1000": {"dev": "language_1000_dev.jsonl", "val_v2": "language_1000_val_v2.jsonl"},
    "stage2_v2": {"val_v2": "v2_val_v2.jsonl", "fusion": "v2_fusion.jsonl"},
    "stage3_v3": {"val_v2": "v3_val_v2.jsonl"},
    # one setting changed from stage1_1000, so they are compared with it, and only on dev: val_v2 must not choose settings
    "crop_test": {"dev": "../stage1_1000/dev.jsonl"},  # no training: the stage1_1000 model on cut photos
    "exp_crop": {"dev": "../stage1_1000/dev.jsonl"},
    "exp_scale": {"dev": "../stage1_1000/dev.jsonl"},
    "exp_vary": {"dev": "../stage1_1000/dev.jsonl"},
    "exp_epochs2": {"dev": "../stage1_1000/dev.jsonl"},
}
GULLS = ("Ring-billed Gull", "American Herring Gull", "California Gull")
PRICE = 2  # one wrong answer costs as much as two right ones; used only to choose thresholds
GRID = [(v, s) for v in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9) for s in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01) if s >= v]
BOOTSTRAPS, SEEDS, FOLDS = 4000, 5, 5


class Photos:
    """A set of photos with their true species, observers and weights."""

    def __init__(self, ids: list[str]):
        split = pd.read_csv(DATA / "split_v2.csv").set_index("image_id").loc[ids]
        taxa = pd.read_csv(DATA / "taxonomy.csv")
        uploads = pd.read_csv(DATA / "app_uploads.csv").set_index("common_name").uploads
        common = dict(zip(taxa.scientific_name, taxa.common_name))
        self.ids, self.y, self.observer = ids, split.species.to_numpy(), split.observer_id.to_numpy()
        self.common = np.array([common[s] for s in self.y])
        self.usage = np.array([uploads[c] for c in self.common], float)  # uploads of the species of each photo
        self.gull = np.isin(self.common, GULLS)
        self.equal, self.by_usage = np.full(len(ids), 1 / len(ids)), self.usage_weights(np.arange(len(ids)))
        self.times = self.resample()

    def usage_weights(self, index) -> np.ndarray:
        """The photos of one species share the weight of its uploads."""
        w = self.usage[index] / pd.Series(self.y[index]).map(pd.Series(self.y[index]).value_counts()).to_numpy()
        return w / w.sum()

    def resample(self) -> np.ndarray:
        """How often each photo is drawn in each bootstrap sample. The total of each species stays the same."""
        rng, times = np.random.default_rng(0), np.zeros((BOOTSTRAPS, len(self.y)))
        for s in np.unique(self.y):
            index = np.flatnonzero(self.y == s)
            person = pd.factorize(self.observer[index])[0]
            k = person.max() + 1
            drawn = rng.multinomial(k, np.full(k, 1 / k), size=BOOTSTRAPS)[:, person]
            times[:, index] = drawn * len(index) / drawn.sum(1, keepdims=True)
        return times


def rates(answer: np.ndarray, truth: np.ndarray, w: np.ndarray) -> dict:
    """Accuracy and error when answering; w is one row of weights, or one row per bootstrap sample."""
    right, wrong = w @ (answer == truth), w @ ((answer != "") & (answer != truth))
    return {"accuracy": right, "error": wrong / np.maximum(right + wrong, 1e-9)}


def compare(p: Photos, old: np.ndarray, new: np.ndarray, w: np.ndarray) -> dict:
    """{measure: (old, new, difference, low, high)}"""
    a, b, boot = rates(old, p.y, w), rates(new, p.y, w), w * p.times
    x, z = rates(old, p.y, boot), rates(new, p.y, boot)
    return {m: (a[m], b[m], b[m] - a[m], *np.percentile(z[m] - x[m], [2.5, 97.5])) for m in a}


def interval(p: Photos, answer: np.ndarray, w: np.ndarray, measure: str) -> str:
    low, high = np.percentile(rates(answer, p.y, w * p.times)[measure], [2.5, 97.5])
    return f"{100 * rates(answer, p.y, w)[measure]:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"


def table(p: Photos, rows: list[tuple]) -> list[str]:
    """rows: (what, old answers, new answers, weights)"""
    out = ["| Measure | Before | Now | Difference, points | Clear? |", "|---|---|---|---|---|"]
    for what, old, new, w in rows:
        for m, (_, _, d, low, high) in compare(p, old, new, w).items():
            if m == "error" and (old != "").all() and (new != "").all():
                continue  # a model that always answers: the error is 1 - accuracy
            clear = "yes" if low > 0 or high < 0 else "no"
            out.append(f"| {what}: {'accuracy' if m == 'accuracy' else 'error when answering'} | {interval(p, old, w, m)} | "
                       f"{interval(p, new, w, m)} | {100 * d:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] | {clear} |")
    return out


def system(p: Photos, vlm: dict, t_vote: float = 0.5, t_solo: float = 0.8) -> np.ndarray:
    """The answers of fuse.py."""
    out = fuse(CLIP, SPECIALIST, vlm, NORM, t_vote=t_vote, t_solo=t_solo, ids=p.ids)
    return np.array([out[i] for i in p.ids])


def nested(p: Photos, vlm: dict) -> tuple[list[np.ndarray], list[tuple]]:
    """Thresholds chosen on 4 folds and used on the 5th, for several random splits without shared observers."""
    grid = {g: system(p, vlm, *g) for g in GRID}
    answers, picks = [], []
    for seed in range(SEEDS):
        one = np.empty(len(p.y), dtype=object)
        for rest, test in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(p.y, p.y, p.observer):
            w = p.usage_weights(rest)

            def value(g):
                answer = grid[g][rest]
                return w @ (answer == p.y[rest]) - PRICE * (w @ ((answer != "") & (answer != p.y[rest])))
            best = max(GRID, key=value)
            picks.append(best)
            one[test] = grid[best][test]
        answers.append(one.astype(str))
    return answers, picks


def nested_rows(p: Photos, old: dict, new: dict) -> list[str]:
    (a, pa), (b, pb) = nested(p, old), nested(p, new)
    out = ["| Measure | Before | Now | Difference, points | Clear? |", "|---|---|---|---|---|"]
    w, boot = p.by_usage, p.by_usage * p.times

    def mean(answers, weights):  # right and wrong, averaged over the random splits
        right = np.mean([x == p.y for x in answers], 0)
        wrong = np.mean([(x != "") & (x != p.y) for x in answers], 0)
        r, e = weights @ right, weights @ wrong
        return {"accuracy": r, "error when answering": e / np.maximum(r + e, 1e-9)}
    x, y, xs, ys = mean(a, w), mean(b, w), mean(a, boot), mean(b, boot)
    f = lambda v, s: f"{100 * v:.1f}% [{100 * np.percentile(s, 2.5):.1f}, {100 * np.percentile(s, 97.5):.1f}]"
    for m in x:
        low, high = np.percentile(ys[m] - xs[m], [2.5, 97.5])
        out.append(f"| {m} | {f(x[m], xs[m])} | {f(y[m], ys[m])} | {100 * (y[m] - x[m]):+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] | "
                   f"{'yes' if low > 0 or high < 0 else 'no'} |")
    common = lambda picks: ", ".join(f"{v}/{s} ({n}x)" for (v, s), n in pd.Series(picks).value_counts().head(3).items())
    return out + ["", f"Thresholds chosen most often (vote/solo): before {common(pa)}; now {common(pb)}."]


def per_species(p: Photos, old: np.ndarray, new: np.ndarray, old_system=None, new_system=None) -> list[str]:
    """Counts of photos. Gulls first, then by uploads."""
    head = ["Species", "Photos", "Uploads", "VLM right: before", "VLM right: now"]
    if old_system is not None:
        head += ["System right / not sure / wrong: before", "now"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def row(name, m):
        cells = [name, m.sum(), f"{p.by_usage[m].sum():.1%}", (old == p.y)[m].sum(), (new == p.y)[m].sum()]
        if old_system is not None:
            cells += [f"{(s == p.y)[m].sum()} / {(s == '')[m].sum()} / {((s != '') & (s != p.y))[m].sum()}" for s in (old_system, new_system)]
        out.append("| " + " | ".join(map(str, cells)) + " |")
    row("**All gulls**", p.gull)
    names = sorted(set(p.common), key=lambda c: (c not in GULLS, -p.usage[p.common == c][0]))
    for name in names:
        row(name, p.common == name)
    return out


def risk_coverage(p: Photos, answer: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    """Error of the VLM alone when it answers only above a token_prob, for every possible limit. By usage."""
    prob = np.where(answer == "", -1, prob)
    rows = []
    for t in np.unique(prob[prob >= 0])[::-1]:
        m = prob >= t
        rows.append((t, p.by_usage[m].sum(), np.average((answer != p.y)[m], weights=p.by_usage[m])))
    return pd.DataFrame(rows, columns=["token_prob", "coverage", "error"])


def draw(curves: dict[str, pd.DataFrame], file, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, quiet, surface = "#191919", "#666666", "#ffffff"
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160, facecolor=surface)
    ax.set_facecolor(surface)
    for (name, c), color in zip(curves.items(), ("#257de0", "#f47230")):
        c = c[c.coverage >= 0.1]  # below 10% a few photos decide the error
        ax.plot(100 * c.coverage, 100 * c.error, color=color, lw=2, label=name)
        ax.plot(100 * c.coverage.iloc[-1], 100 * c.error.iloc[-1], "o", color=color, ms=8, mec=surface, mew=2)
    ax.set_xlabel("Share of uploads that get an answer, %", color=quiet)
    ax.set_ylabel("Error when answering, %", color=quiet)
    ax.set_title(title, loc="left", color=ink, fontsize=11)
    ax.set_xlim(8, 102)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=quiet, length=0)
    ax.legend(frameon=False, labelcolor=ink, loc="upper left")
    fig.tight_layout()
    fig.savefig(file, facecolor=surface)
    plt.close(fig)


def load_answers(file, ids: list[str]) -> dict:
    """Saved answers, and an error if one is missing: a missing photo must not look like "not sure"."""
    if not file.exists():
        raise SystemExit(f"missing: {file}\nmake it with predict.py, see README.md")
    d = read(file)
    missing = [i for i in ids if i not in d]
    failed = [i for i in ids if i in d and "error" in d[i]]
    if missing or failed:
        raise SystemExit(f"{file.name}: {len(missing)} photos have no answer, {len(failed)} failed")
    return {i: d[i] for i in ids}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    a = ap.parse_args()
    folder, sets = RESULTS / a.stage, STAGES[a.stage]
    before_name = "stage1_1000" if a.stage.startswith(("exp_", "crop_")) else "language only"
    ids = {s: (DATA / f"{s}_ids.txt").read_text(encoding="utf-8").split() for s in sets}
    old = {s: load_answers(RESULTS / "references" / f, ids[s]) for s, f in sets.items()}
    new = {s: load_answers(folder / f"{s}.jsonl", ids[s]) for s in sets}
    if "fusion" in sets:  # one more view: both parts together, for the nested thresholds
        for d in (old, new):
            d["val_v2 + fusion"] = d["val_v2"] | d["fusion"]
        ids["val_v2 + fusion"] = ids["val_v2"] + ids["fusion"]
        for d in (ids, old, new):
            del d["fusion"]

    lines, summary = [f"# {a.stage} against {before_name}", "", "Made by `src/evaluate.py`. Both models saw the same training photos.", f"Before: {before_name}. Now: {a.stage}.", ""], []
    sent = {"result": "", "scores": [], "species": {}}
    for s in ids:
        p = Photos(ids[s])
        species = lambda d: np.array([NORM(d[i]["species"]) for i in p.ids])
        prob = lambda d: np.array([float(d[i]["token_prob"]) for i in p.ids])
        x, y = species(old[s]), species(new[s])
        rows = [("VLM alone, every photo counts the same", x, y, p.equal), ("VLM alone, by usage", x, y, p.by_usage)]
        fx = fy = None
        if s != "dev":
            fx, fy = system(p, old[s]), system(p, new[s])
            rows += [("System 0.5 / 0.8, by usage", fx, fy, p.by_usage), ("System 0.5 / 0.8, every photo counts the same", fx, fy, p.equal)]
        lines += [f"## {s} ({len(p.ids)} photos)", "", *table(p, rows), ""]
        for what, before, now, w in rows:
            for m, values in compare(p, before, now, w).items():
                names = ("before", "now", "difference", "low", "high")
                sent["scores"].append({"set": s, "what": what, "measure": m, **{k: round(float(v), 4) for k, v in zip(names, values)}})
        if s != "dev":
            lines += ["### Thresholds chosen by nested cross-validation, by usage", "", *nested_rows(p, old[s], new[s]), ""]
        if s == "val_v2 + fusion":
            continue  # species, curve and summary: val_v2 alone is the harder and cleaner part
        species_table = per_species(p, x, y, fx, fy)
        lines += ["### Each species, number of photos", "", *species_table, ""]
        cells = [[c.strip(" *") for c in row.strip("|").split("|")] for row in species_table]
        sent["species"][s] = {"columns": cells[0], "rows": cells[2:]}
        curves = {before_name.capitalize(): risk_coverage(p, x, prob(old[s])), a.stage.capitalize(): risk_coverage(p, y, prob(new[s]))}
        pd.concat([c.assign(model=k) for k, c in curves.items()]).to_csv(folder / f"risk_coverage_{s}.csv", index=False, float_format="%.4f")
        draw(curves, folder / f"risk_coverage_{s}.png", f"VLM alone on {s}, weighted by app usage (n = {len(p.ids)})")
        lines += ["### Risk and coverage of the VLM alone", "", f"![Risk and coverage](risk_coverage_{s}.png)", "", f"Values: `risk_coverage_{s}.csv`.", ""]
        c = compare(p, x, y, p.equal)["accuracy"]
        summary.append(f"{s}, VLM alone accuracy {c[0]:.3f} -> {c[1]:.3f}, {100 * c[2]:+.1f} points [{100 * c[3]:+.1f}, {100 * c[4]:+.1f}]")
        if s == "dev":
            verdict = "SUCCESS: clearly better on dev" if c[3] > 0 else "clearly worse on dev" if c[4] < 0 else "not shown with 1,000 photos"
            lines += [f"**Rule fixed before the run (accuracy on dev, every photo counts the same): {verdict}.**", ""]
            summary.append(verdict)
        else:
            for m, c in compare(p, fx, fy, p.by_usage).items():
                summary.append(f"system by usage, {m} {c[0]:.3f} -> {c[1]:.3f}, {100 * c[2]:+.1f} [{100 * c[3]:+.1f}, {100 * c[4]:+.1f}]")
    (folder / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sent["result"] = "; ".join(summary)
    (folder / "evaluation.json").write_text(json.dumps(sent, indent=1), encoding="utf-8")
    record(f"{a.stage}: evaluation. " + sent["result"])
    print("\n".join(summary) + f"\n(saved in {folder})")
    send_evaluation(a.stage)


NORM = normalizer(DATA / "taxonomy.csv")
CLIP, SPECIALIST = read(DATA / "val_clip.jsonl"), read(DATA / "val_specialist.jsonl")

if __name__ == "__main__":
    main()
