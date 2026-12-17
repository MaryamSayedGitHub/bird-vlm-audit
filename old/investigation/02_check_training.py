"""Problem 2: did a LoRA training run actually finish, and is its log trustworthy?

  python investigation/02_check_training.py [weights/adapter weights/adapter_v2 ...]

For each run folder: planned optimizer steps (epochs * images // accum, from train_args.json) against the step
of the saved weights (step.txt), whether the log is damaged (NUL bytes = the process died while writing),
whether its steps go up once (several runs appended to one log), and the loss per part of training.
No GPU needed.
"""
import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import ROOT, Tee  # noqa: E402


def check(out, run: pathlib.Path):
    out(f"== {run.relative_to(ROOT)}")
    args = json.loads((run / "train_args.json").read_text()) if (run / "train_args.json").exists() else {}
    planned = args.get("epochs", 1) * args["n_train_images"] // args.get("accum", 8) if args else None
    saved = int((run / "step.txt").read_text()) if (run / "step.txt").exists() else None
    out(f"  images {args.get('n_train_images')}, accum {args.get('accum')}, epochs {args.get('epochs')} "
        f"-> planned steps {planned}; saved weights at step {saved}")
    if planned and saved:
        out(f"  finished: {'YES' if saved >= planned else f'NO, {saved / planned:.0%} of the plan'}")
    log = run / "train_log.csv"
    if not log.exists():
        out("  no train_log.csv")
        return
    raw = log.read_bytes()
    nul = raw.count(b"\x00")
    text = raw.replace(b"\x00", b"").decode("utf-8", "replace")
    rows = [l.split(",") for l in text.splitlines()[1:] if l.strip() and l.strip()[0].isdigit()]
    df = pd.DataFrame([(int(r[0]), float(r[1]), float(r[2])) for r in rows], columns=["step", "loss", "elapsed_s"])
    restarts = int((df.step.diff() < 0).sum())
    out(f"  log: {len(df)} rows, steps {df.step.min()} -> {df.step.max()}, NUL bytes {nul}, "
        f"step goes back {restarts} time(s)" + ("  <- damaged / several runs in one log" if nul or restarts else ""))
    if not restarts:
        sps = df.elapsed_s.diff().div(df.step.diff()).median()
        out(f"  speed {sps:.1f} s per optimizer step; total {df.elapsed_s.max() / 60:.0f} min")
        edges = [0, 50, 150, 300, 450, 10 ** 9]
        for lo, hi in zip(edges, edges[1:]):
            s = df[(df.step > lo) & (df.step <= hi)].loss
            if len(s):
                out(f"  steps {lo + 1:>4}-{min(hi, df.step.max()):>4}: mean loss {s.mean():.4f} (min {s.min():.4f}, max {s.max():.4f})")


def main():
    out = Tee("02_check_training")
    runs = [ROOT / p for p in sys.argv[1:]] or sorted(p for p in (ROOT / "weights").iterdir() if (p / "adapter_config.json").exists())
    for r in runs:
        check(out, r)
        out("")
    out.close()


if __name__ == "__main__":
    main()
