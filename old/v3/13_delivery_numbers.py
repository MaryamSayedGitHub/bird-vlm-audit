# All numbers of the delivered system, with the default thresholds of fuse.py (CPU only).
#
#   .venv\Scripts\python.exe v3\13_delivery_numbers.py
# Writes investigation\results\14_delivery_numbers.txt

import inspect
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
from evalkit import RESULTS, Val  # noqa: E402
from fuse import fuse  # noqa: E402

VLMS = {"v2": ROOT / "out" / "val_v2_adapter_v2.jsonl", "teammate": ROOT / "components" / "val_teammate_vlm.jsonl",
        "v3": ROOT / "weights" / "experiments" / "adapter_v3" / "val_v2_predictions.jsonl"}


def rates(ok, wrong, w):
    a, b = (ok * w).sum(-1) / w.sum(-1), (wrong * w).sum(-1) / w.sum(-1)
    return {"accuracy": a, "coverage": a + b, "wrong per upload": b, "error when answering": b / np.maximum(a + b, 1e-9)}


def main():
    d = inspect.signature(fuse).parameters
    v = Val()
    n = len(v.y)
    lines = [f"== delivered system on val_v2 ({n} images), fuse.py defaults: t_vote {d['t_vote'].default}, t_solo {d['t_solo'].default}"]
    ok, wrong, alone = {}, {}, {}
    for k, path in VLMS.items():
        raw, vs, _ = v.load_vlm(path)
        p = v.fused(raw)
        ok[k], wrong[k], alone[k] = p == v.y, (p != "") & (p != v.y), vs == v.y
    v2 = v.load_vlm(VLMS["v2"])[0]
    others = {"v2 with 0.7/0.8 (previous)": v.fused(v2, t_vote=0.7, t_solo=0.8),
              "teammate VLM + old rule (deployed)": v.fused(v.load_vlm(VLMS["teammate"])[0], rule="legacy")}
    for k, p in others.items():
        ok[k], wrong[k] = p == v.y, (p != "") & (p != v.y)
    rng = np.random.default_rng(0)  # paired bootstrap within each species
    idx = np.concatenate([rng.choice(np.flatnonzero(v.y == s), (4000, (v.y == s).sum())) for s in np.unique(v.y)], axis=1)
    ci = lambda x: f"[{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
    for title, w in (("usage-weighted", v.w_usage), ("every image counts the same", np.ones(n))):
        lines += ["", title + ":"]
        boot = {k: rates(ok[k][idx], wrong[k][idx], w[idx]) for k in ok}
        point = {k: rates(ok[k], wrong[k], w) for k in ok}
        for k in VLMS:
            lines.append(f"  {k} VLM + fuse.py: " + ", ".join(f"{m} {x:.3f} {ci(boot[k][m])}" for m, x in point[k].items()))
        for k in others:
            lines.append(f"  {k}: " + ", ".join(f"{m} {x:.3f} {ci(boot[k][m])}" for m, x in point[k].items()))
        for other in ("teammate", "v3", *others):
            for m in point["v2"]:
                b = boot["v2"][m] - boot[other][m]
                clear = np.percentile(b, 2.5) > 0 or np.percentile(b, 97.5) < 0
                lines.append(f"  v2 - {other}, {m}: {point['v2'][m] - point[other][m]:+.3f} {ci(b)}: "
                             f"{'clear difference' if clear else 'no clear difference'}")
    sure = ok["v2"] | wrong["v2"]
    lines += ["", "v2 outcomes (images; in brackets: VLM alone is right):",
              f"  right {ok['v2'].sum()}, not sure {(~sure).sum()} ({(~sure & alone['v2']).sum()}), wrong {wrong['v2'].sum()} ({(wrong['v2'] & alone['v2']).sum()})"]
    for g in ("gulls", "sparrows", "woodpeckers"):
        m = v.in_group(g)
        lines.append(f"  {g} (n={m.sum()}, {v.w_usage[m].sum():.1%} of uploads): right {ok['v2'][m].sum()}, "
                     f"not sure {(~sure)[m].sum()}, wrong {wrong['v2'][m].sum()}, accuracy {ok['v2'][m].mean():.3f}")
    (RESULTS / "14_delivery_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
