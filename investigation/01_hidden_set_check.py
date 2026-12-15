"""Problem 1: the graders run predict.py and fuse.py on a hidden set with no labels. Does the submission work there?

  python investigation/01_hidden_set_check.py [--n 20] [--adapter weights/adapter_v2] [--workdir DIR]

Builds a fake hidden set by COPYING n val_v2 images as hidden_<id>.jpg, with hidden_clip.jsonl and
hidden_specialist.jsonl re-keyed to those names. Labels are kept in a separate folder the pipeline never sees.
Adds edge cases: a .PNG copy, a corrupt .jpg, and a stale line already in vlm.jsonl.
Runs both entry points from inside that folder under guard.py (reading metadata.csv / split_v2.csv / data/ fails),
then checks: exit codes, one line per image, stale line gone, corrupt image -> "" with an error,
fuse.py still writes every image when vlm.jsonl is missing lines. Needs the GPU (about 2 minutes).
"""
import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
import pathlib

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import ROOT, Tee  # noqa: E402

GUARD = ROOT / "investigation" / "guard.py"


def run(out, cmd, cwd):
    out("$ " + " ".join(str(c) for c in cmd))
    r = subprocess.run([sys.executable, str(GUARD)] + [str(c) for c in cmd], cwd=cwd, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    log = r.stdout + r.stderr
    blocked = [l for l in log.splitlines() if "BLOCKED" in l]
    opened = [l.split("open ", 1)[1] for l in log.splitlines() if l.startswith("[guard] open")]
    non_image = [p for p in opened if not p.endswith((".jpg", ".png"))]
    out(f"  exit code {r.returncode}; blocked reads: {blocked or 'none'}")
    out("  non-image files opened:\n    " + "\n    ".join(non_image))
    tail = [l for l in log.splitlines() if l and not l.startswith("[guard]") and not any(x in l for x in ("UserWarning", "warnings.warn", "processor_kwargs"))][-3:]
    out("  last output:\n    " + "\n    ".join(tail))
    return r.returncode == 0 and not blocked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--adapter", default="weights/adapter_v2")
    ap.add_argument("--workdir", default=None, help="default: a new temporary folder")
    a = ap.parse_args()
    out = Tee("01_hidden_set_check")
    checks = {}

    work = pathlib.Path(a.workdir or tempfile.mkdtemp(prefix="fake_hidden_"))
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"--workdir {work} is not empty")
    img, comp, priv = work / "images", work / "components", work / "_labels_private"
    for d in (img, comp, priv):
        d.mkdir(parents=True)
    out(f"fake hidden set in {work}")

    ids = sorted(random.Random(0).sample((ROOT / "data" / "val_v2_ids.txt").read_text().split(), a.n))
    for i in ids:
        shutil.copy2(ROOT / "data" / "images" / f"{i}.jpg", img / f"hidden_{i}.jpg")  # copy, never move
    Image.open(img / f"hidden_{ids[0]}.jpg").save(img / "hidden_edge_png.PNG")      # other extension, upper case
    (img / "hidden_edge_corrupt.jpg").write_text("not an image")                      # unreadable file
    for kind in ("clip", "specialist"):
        src = {d["image_id"]: d for d in map(json.loads, (ROOT / "components" / f"val_{kind}.jsonl").open(encoding="utf-8"))}
        with (comp / f"hidden_{kind}.jsonl").open("w", encoding="utf-8") as f:
            for i in ids:
                f.write(json.dumps({**src[i], "image_id": f"hidden_{i}"}) + "\n")
    meta = {r["image_id"]: r["species"] for r in csv.DictReader((ROOT / "data" / "metadata.csv").open())}
    labels = {f"hidden_{i}": meta[i] for i in ids}
    labels["hidden_edge_png"] = meta[ids[0]]
    (priv / "labels.json").write_text(json.dumps(labels))
    (work / "vlm.jsonl").write_text('{"image_id": "stale_line_from_old_run", "species": "Branta canadensis"}\n')
    n_files = a.n + 2
    out(f"{a.n} copied val images + 1 .PNG + 1 corrupt file = {n_files} files; components hold {a.n} images\n")

    out("== predict.py")
    checks["predict.py exit 0, no label reads"] = run(
        out, [ROOT / "predict.py", "--images", "images", "--out", "vlm.jsonl", "--adapter", ROOT / a.adapter], work)
    vlm = [json.loads(l) for l in (work / "vlm.jsonl").read_text(encoding="utf-8").splitlines()]
    vids = [d["image_id"] for d in vlm]
    checks[f"vlm.jsonl has one line per image file ({n_files})"] = sorted(vids) == sorted(p.stem for p in img.iterdir())
    checks["stale line from old run removed"] = "stale_line_from_old_run" not in vids
    corrupt = [d for d in vlm if d["image_id"] == "hidden_edge_corrupt"]
    checks["corrupt image -> species '' with error"] = bool(corrupt) and corrupt[0]["species"] == "" and "error" in corrupt[0]
    checks[".PNG image was read"] = any(d["image_id"] == "hidden_edge_png" and "error" not in d for d in vlm)

    out("\n== fuse.py")
    checks["fuse.py exit 0, no label reads"] = run(
        out, [ROOT / "fuse.py", "--components", "components", "--vlm", "vlm.jsonl", "--out", "final.jsonl"], work)
    final = [json.loads(l) for l in (work / "final.jsonl").read_text(encoding="utf-8").splitlines()]
    fd = {d["image_id"]: d["species"] for d in final}
    checks["final.jsonl: one line per image, only image_id + species"] = (
        set(fd) == set(vids) and len(final) == len(fd) and all(set(d) == {"image_id", "species"} for d in final))
    scored = [i for i in fd if i in labels]
    answered = [i for i in scored if fd[i]]
    right = sum(fd[i] == labels[i] for i in answered)
    out(f"  scored against the private labels: {len(scored)} images, answered {len(answered)}, right {right}, "
        f"wrong {len(answered) - right}, not sure {len(scored) - len(answered)}")

    out("\n== fuse.py with 3 images missing from vlm.jsonl and one broken line")
    drop = set(ids[-3:])
    part = [l for l in (work / "vlm.jsonl").read_text(encoding="utf-8").splitlines()
            if json.loads(l)["image_id"].removeprefix("hidden_") not in drop]
    (work / "vlm_partial.jsonl").write_text("\n".join(part) + '\n{"broken\n', encoding="utf-8")
    run(out, [ROOT / "fuse.py", "--components", "components", "--vlm", "vlm_partial.jsonl", "--out", "final_partial.jsonl"], work)
    fp = {json.loads(l)["image_id"] for l in (work / "final_partial.jsonl").read_text(encoding="utf-8").splitlines()}
    checks["images missing from vlm.jsonl still get a line"] = {f"hidden_{i}" for i in drop} <= fp

    out("\n== checks")
    for k, v in checks.items():
        out(f"  {'PASS' if v else 'FAIL'}  {k}")
    out(f"\n{sum(checks.values())}/{len(checks)} passed; files left in {work}")
    out.close()
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
