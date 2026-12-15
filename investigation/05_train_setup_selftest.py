"""Fix check 5: train.py picks the right images and refuses unsafe resumes, without training anything.

  python investigation/05_train_setup_selftest.py

Runs train.py's setup (image sampling, train_args.json, resume checks) in a temporary folder and stops it
just before the model would load, so no GPU is used and weights/ is never touched. Each case states the
output it must print. Fixes tested: --per-class (configs/per_class_v2.json), unknown species names are an
error, --resume needs step.txt (it used to guess a multiple of 100), --resume must use the saved settings.
"""
import json
import pathlib
import runpy
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import ROOT, Tee  # noqa: E402

STOP = "STOP: setup done, model not loaded"


def child(argv):
    """Run train.py with the model loader replaced by a stop."""
    sys.path[:0] = [str(ROOT), str(ROOT / "vlm")]
    import common  # vlm/common.py

    def stop(*_a, **_k):
        raise SystemExit(STOP)

    common.load = stop
    sys.argv = [str(ROOT / "train.py")] + argv
    runpy.run_path(str(ROOT / "train.py"), run_name="__main__")


def run(argv):
    r = subprocess.run([sys.executable, __file__, "--child"] + argv, cwd=ROOT, capture_output=True, text=True)
    return "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "arning" not in l)


def main():
    out = Tee("05_train_setup_selftest")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="train_selftest_"))
    v2 = ["--per-class", "configs/per_class_v2.json"]
    bad = tmp / "bad.json"
    bad.write_text(json.dumps({"default": 120, "Ring-biled Gull": 360}))

    def prep_ckpt(step):
        (tmp / "run" / "adapter_config.json").write_text("{}")
        if step is None:
            (tmp / "run" / "step.txt").unlink(missing_ok=True)
        else:
            (tmp / "run" / "step.txt").write_text(str(step))

    cases = [  # (description, args, setup, text that must appear)
        ("new plan: 4440 images", v2 + ["--out", str(tmp / "run")], None, "training images: 4440"),
        ("old way still works: --max-per-class 50 -> 1250", ["--max-per-class", "50", "--out", str(tmp / "old")], None,
         "training images: 1250"),
        ("typo in species name is an error", ["--per-class", str(bad), "--out", str(tmp / "bad")], None,
         "unknown species 'Ring-biled Gull'"),
        ("--resume without step.txt stops before the model loads", v2 + ["--out", str(tmp / "run"), "--resume"],
         lambda: prep_ckpt(None), "step.txt missing"),
        ("--resume with a different learning rate stops", v2 + ["--out", str(tmp / "run"), "--resume", "--lr", "2e-4"],
         lambda: prep_ckpt(25), "different settings than the saved run"),
        ("--resume with the same settings goes on", v2 + ["--out", str(tmp / "run"), "--resume"],
         lambda: prep_ckpt(25), STOP),
    ]
    passed = 0
    for desc, argv, setup, expect in cases:
        if setup:
            setup()
        log = run(argv)
        ok = expect in log
        passed += ok
        out(f"{'PASS' if ok else 'FAIL'}  {desc}")
        out("      " + (log.strip().splitlines() or [""])[-1][:160])
    counts = json.loads((tmp / "run" / "train_args.json").read_text())["per_class_counts"]
    out(f"\nper-species counts of the new plan: min {min(counts.values())}, max {max(counts.values())}, "
        f"sum {sum(counts.values())}")
    out(f"{passed}/{len(cases)} passed (temporary files in {tmp})")
    out.close()
    sys.exit(0 if passed == len(cases) else 1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(sys.argv[2:])
    else:
        main()
