"""Figures for the final report, written to report/v2/figures/ (new folder; nothing else in report/ is touched).

  python investigation/09_figures.py

Every figure is computed from the same files the other scripts use, so it can be regenerated.
The rule used for the system figures is the submission default in fuse.py (t_vote 0.5, t_solo 0.8).
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import RESULTS, ROOT, Tee, Val, calibration, parse_vlms  # noqa: E402

FIG = ROOT / "report" / "v2" / "figures"
T_VOTE, T_SOLO = 0.8, 0.95  # delivery thresholds (product decision, see docs/NUMBERS.md)
NAMES = {"step50": "Old adapter (step 50)", "teammate": "Teammate (deployed)", "v2": "New adapter (v2)"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    print("wrote", (FIG / name).relative_to(ROOT))


def fig_systems(v, vlms):
    nest = pd.read_csv(RESULTS / "08_nested_selection.csv").set_index("vlm")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    keys = list(vlms)
    acc = [nest.loc[k, "nested_accuracy"] * 100 for k in keys]
    wr = [nest.loc[k, "nested_wrong_per_upload"] * 100 for k in keys]
    x = np.arange(len(keys))
    ax[0].bar(x, acc, color=["#999", "#4c72b0", "#dd8452"][:len(keys)])
    ax[0].set_title("Accuracy (%) of the whole system")
    ax[1].bar(x, wr, color=["#999", "#4c72b0", "#dd8452"][:len(keys)])
    ax[1].set_title("Wrong suggestions per uploaded photo (%)")
    for a, vals in zip(ax, (acc, wr)):
        a.set_xticks(x, [NAMES[k].replace(" (", "\n(") for k in keys], fontsize=8)
        for i, val in enumerate(vals):
            a.text(i, val + 0.5, f"{val:.1f}", ha="center", fontsize=9)
        a.set_ylim(0, max(vals) * 1.25)
    fig.suptitle("Thresholds chosen by nested CV (lam=2), val_v2, 536 images", fontsize=10)
    save(fig, "fig1_systems_nested.png")


def fig_calibration(v, vlms):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = ["<0.5", "0.5-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.99", ">=0.99"]
    w = 0.27
    for j, (k, (_, pred, prob)) in enumerate(vlms.items()):
        t = calibration(pred, prob, v.y).T
        ax.bar(np.arange(len(bins)) + (j - 1) * w, t["accuracy"].to_numpy() * 100, w, label=NAMES[k])
    ax.set_xticks(range(len(bins)), [f"{b}\n(n={n})" for b, n in zip(bins, calibration(
        next(iter(vlms.values()))[1], next(iter(vlms.values()))[2], v.y).T["n"].astype(int))], fontsize=8)
    ax.set_ylabel("Accuracy of the VLM answers (%)")
    ax.set_xlabel("token_prob bin")
    ax.set_title("Is token_prob honest? Higher bin should mean more right answers", fontsize=10)
    ax.legend(fontsize=8)
    save(fig, "fig2_calibration.png")


def fig_species(v, raw):
    fused = v.fused(raw, t_vote=T_VOTE, t_solo=T_SOLO)
    df = pd.DataFrame({"sp": v.sp, "right": fused == v.y, "wrong": (fused != "") & (fused != v.y)})
    g = df.groupby("sp").agg(right=("right", "mean"), wrong=("wrong", "mean"))
    g["usage"] = [100 * v.uploads[s] / sum(v.uploads.values()) for s in g.index]
    g = g.sort_values("usage", ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    y = np.arange(len(g))
    ax.barh(y, g.usage, color="#ddd", label="share of app uploads (%)")
    ax.scatter(g.right * 100, y, color="#4c72b0", zorder=3, label="fused accuracy (%)")
    ax.scatter(g.wrong * 100, y, color="#c44e52", marker="x", zorder=3, label="fused wrong (% of images)")
    ax.set_yticks(y, g.index, fontsize=7)
    ax.set_xlabel("%")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Per species on val_v2 (submission rule). Gulls are the largest uploaded group.", fontsize=9)
    save(fig, "fig3_species_usage.png")


def fig_gulls():
    d = pd.read_csv(RESULTS / "07_gulls.csv")
    order = ["clip=spec agree (right)", "clip=spec agree (WRONG)", "VLM right & sure",
             "VLM right, p 0.8-0.95, no partner", "VLM right but p<0.8 (no vote)", "VLM wrong"]
    ct = pd.crosstab(d.why, d.outcome).reindex(order).fillna(0)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    left = np.zeros(len(ct))
    colors = {"right": "#4c72b0", "not sure": "#bbb", "WRONG": "#c44e52"}
    for col in ["right", "not sure", "WRONG"]:
        vals = ct[col].to_numpy() if col in ct else np.zeros(len(ct))
        ax.barh(range(len(ct)), vals, left=left, color=colors[col], label=col)
        left += vals
    ax.set_yticks(range(len(ct)), ct.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"gull images in val_v2 (n={len(d)})")
    ax.legend(fontsize=8)
    ax.set_title("Why gull images are right, not sure, or wrong (v2, thresholds 0.8 / 0.95)", fontsize=9)
    save(fig, "fig4_gull_outcomes.png")


def fig_regression(v):
    raw = {d["image_id"]: d for d in map(json.loads, (ROOT / "components" / "val_teammate_vlm.jsonl").read_text(encoding="utf-8").splitlines())}
    stated = np.array([float(raw[i]["confidence"]) for i in v.ids])
    tp = np.array([float(raw[i].get("token_prob") or 0) for i in v.ids])
    pred = np.array([v.norm(raw[i]["species"]) for i in v.ids])

    def row(conf, cut):
        answered = np.where(conf >= cut, pred, "")
        return (100 * (answered != "").mean(), 100 * ((answered != "") & (answered != v.y)).mean())

    rows = [("Deployed:\nstated confidence,\nabstain below 0.9", *row(stated, 0.9)),
            ("Config:\ntoken_prob,\nabstain below 0.99", *row(tp, 0.99))]
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.6))
    for a, idx, label in [(ax[0], 1, "Answered photos (%)"), (ax[1], 2, "Wrong suggestions per uploaded photo (%)")]:
        vals = [r[idx] for r in rows]
        a.bar([0, 1], vals, color=["#c44e52", "#4c72b0"])
        a.set_xticks([0, 1], [r[0] for r in rows], fontsize=7)
        a.set_title(label, fontsize=9, pad=12)
        a.set_ylim(0, max(vals) * 1.18 + 1)
        for i, val in enumerate(vals):
            a.text(i, val + max(vals) * 0.02, f"{val:.1f}", ha="center", fontsize=9)
    fig.suptitle("Teammate model alone on val_v2: the abstention setting decides the wrong suggestions", fontsize=9)
    save(fig, "fig5_regression.png")


def fig_loss():
    parts = {"new (v2)": ROOT / "weights" / "adapter_v2" / "train_log.csv"}
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for name, p in parts.items():
        raw = p.read_bytes().replace(b"\x00", b"").decode("utf-8", "replace")
        rows = [l.split(",") for l in raw.splitlines()[1:] if l.strip()[:1].isdigit()]
        df = pd.DataFrame([(int(r[0]), float(r[1])) for r in rows], columns=["step", "loss"])
        ax.plot(df.step, df.loss, label=f"{name}: 555 steps planned, finished")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss (per token)")
    ax.set_title("Training loss of the new adapter (logged every 10 steps)", fontsize=9)
    ax.legend(fontsize=8)
    save(fig, "fig6_training_loss.png")


def main():
    out = Tee("09_figures")
    v = Val()
    vlms = {k: v.load_vlm(ROOT / p) for k, p in parse_vlms(None).items()}
    raws = {k: raw for k, (raw, _, _) in vlms.items()}
    fig_systems(v, vlms)
    fig_calibration(v, vlms)
    fig_species(v, raws["v2"])
    fig_gulls()
    fig_regression(v)
    fig_loss()
    out(f"figures in {FIG.relative_to(ROOT)}")
    out.close()


if __name__ == "__main__":
    main()
