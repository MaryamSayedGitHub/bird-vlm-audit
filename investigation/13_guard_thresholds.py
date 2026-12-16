"""Guard experiment, reported at both threshold pairs (no training, no GPU).

  python investigation/13_guard_thresholds.py

The guard (see 12_fuse_rules.py) is NOT in fuse.py. It was designed after looking at the gull errors on val_v2,
so its effect is optimistic. This script reports it at (0.5, 0.8) and at the delivery setting (0.8, 0.95):
coverage, error when answering, accuracy, wrong per upload, and paired bootstrap 95% intervals (guard on minus
guard off, same thresholds). The result is APPENDED to investigation/results/12_improvements.txt.
"""
import importlib.util
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import RESULTS, ROOT, Val, paired_bootstrap  # noqa: E402

spec = importlib.util.spec_from_file_location("fuse_rules", pathlib.Path(__file__).with_name("12_fuse_rules.py"))
fr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fr)  # reuse the exact rule code used in experiment 1


def summary(pred, y):
    commit = pred != ""
    wrong = commit & (pred != y)
    return {"coverage": commit.mean(), "error_when_answering": wrong.sum() / max(1, commit.sum()),
            "accuracy": (pred == y).mean(), "wrong_per_upload": wrong.mean()}


def main():
    v = Val()
    _, vs, p = v.load_vlm(fr.VLM_PATH)
    lines = []
    out = lambda s="": (print(s), lines.append(s))
    out("== Guard experiment (investigation/13_guard_thresholds.py), v2 on val_v2 (536 images)")
    out("Guard = if CLIP and specialist agree on X and the VLM is sure (token_prob >= 0.8) of another species: 'not sure'.")
    out("Designed after looking at gull errors on val_v2: OPTIMISTIC. Not in fuse.py.")
    out("Paired bootstrap: guard on minus guard off, same thresholds, 4000 resamples; 'no clear change' if the CI contains 0.\n")
    for tv, ts in [(0.5, 0.8), (0.8, 0.95)]:
        off = fr.fuse_variant(v, vs, p, tv, ts, 1.01)
        on = fr.fuse_variant(v, vs, p, tv, ts, 0.8)
        so, sn = summary(off, v.y), summary(on, v.y)
        changed = on != off
        out(f"-- thresholds t_vote={tv}, t_solo={ts}")
        out(f"   guard off: coverage {so['coverage']:.3f}, error when answering {so['error_when_answering']:.3f}, "
            f"accuracy {so['accuracy']:.3f}, wrong per upload {so['wrong_per_upload']:.3f}")
        out(f"   guard on : coverage {sn['coverage']:.3f}, error when answering {sn['error_when_answering']:.3f}, "
            f"accuracy {sn['accuracy']:.3f}, wrong per upload {sn['wrong_per_upload']:.3f}")
        out(f"   answers changed by guard: {changed.sum()} (right before {int((off[changed]==v.y[changed]).sum())}, "
            f"right after {int((on[changed]==v.y[changed]).sum())})")
        out(f"   accuracy on - off:           {paired_bootstrap(on == v.y, off == v.y)}")
        out(f"   wrong per upload on - off:   {paired_bootstrap((on != '') & (on != v.y), (off != '') & (off != v.y))}")
        out(f"   coverage on - off:           {paired_bootstrap(on != '', off != '')}\n")
    with (RESULTS / "12_improvements.txt").open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"(appended to {(RESULTS / '12_improvements.txt').relative_to(ROOT)})")


if __name__ == "__main__":
    main()
