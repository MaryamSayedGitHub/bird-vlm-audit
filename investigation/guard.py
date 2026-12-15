"""Run a script like `python SCRIPT args`, but fail if it opens labels, splits or the repo's data/ folder.

  python investigation/guard.py SCRIPT [args...]

Used by 01_hidden_set_check.py to prove predict.py and fuse.py need only what the hidden set gives them.
Every non-library file the script opens is logged to stderr as "[guard] open <path>".
"""
import os
import runpy
import sys

ROOT = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FORBIDDEN_NAMES = ("metadata.csv", "split_v2.csv", "val_v2_ids.txt", "labels.csv")
FORBIDDEN_DIR = os.path.join(ROOT, "data") + os.sep
_seen = set()


def _hook(event, args):
    if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
    if p.endswith(FORBIDDEN_NAMES) or p.startswith(FORBIDDEN_DIR):
        raise PermissionError(f"[guard] BLOCKED read of {p}")
    if p not in _seen and not any(x in p for x in ("site-packages", "huggingface", ".pyc", os.sep + "lib" + os.sep)):
        _seen.add(p)
        print(f"[guard] open {p}", file=sys.stderr)


if __name__ == "__main__":
    script = os.path.abspath(sys.argv[1])
    sys.argv = sys.argv[1:]
    sys.path[0] = os.path.dirname(script)  # same as `python SCRIPT`
    sys.addaudithook(_hook)
    runpy.run_path(script, run_name="__main__")
