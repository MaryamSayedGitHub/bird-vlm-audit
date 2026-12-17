"""Run our fine-tuned VLM on a folder of images.

  python src/predict.py --adapter weights/NAME --out vlm.jsonl [--images DIR] [--ids FILE] [--batch 8] [--resume]

One line per image: {"image_id", "species", "confidence", "token_prob", "raw"}. confidence == token_prob.
The VLM always names a species (or ""); the fusion rule decides when to abstain using token_prob.

Needs only the image files: image_id is the file name without extension (any of IMAGE_EXTS, any case).
No metadata.csv, labels or split file is read. An image that cannot be read or run gets a line with
species "" and token_prob 0.0 (plus "error"), so every image has exactly one line and the run never stops early.
--out is overwritten unless --resume is given (then ids already in it are skipped).
"""
import argparse
import json
import pathlib
import sys
import time

import torch
from PIL import Image

from crop import cut, read_boxes
from my_vlm import enlarge, generate, load, prompt_short
from paths import IMAGES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def list_images(folder: pathlib.Path) -> dict[str, pathlib.Path]:
    """image_id -> path for every image file directly in folder (extension matched case-insensitively)."""
    found = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            if p.stem in found:
                print(f"warning: two files for image_id {p.stem}: {found[p.stem].name}, {p.name}; using the first",
                      file=sys.stderr)
                continue
            found[p.stem] = p
    return found


def read_done(out: pathlib.Path) -> set[str]:
    """ids already written (for --resume); a half-written last line from a killed run is ignored."""
    done = set()
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            done.add(json.loads(line)["image_id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    return done


def open_rgb(path: pathlib.Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def failed(image_id: str, err: str) -> dict:
    return {"image_id": image_id, "species": "", "confidence": 0.0, "token_prob": 0.0, "raw": "", "error": err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(IMAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--ids", default=None, help="text file with one image_id per line")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="keep --out and skip ids already in it")
    ap.add_argument("--crop", action="store_true", help="cut around the bird; automatic if the adapter was trained so")
    a = ap.parse_args()

    images = pathlib.Path(a.images)
    if not images.is_dir():
        raise SystemExit(f"image folder not found: {images}")
    paths = list_images(images)
    ids = pathlib.Path(a.ids).read_text(encoding="utf-8-sig").split() if a.ids else list(paths)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(out) if (a.resume and out.exists()) else set()
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} images, {len(todo)} to run", file=sys.stderr, flush=True)
    if not pathlib.Path(a.adapter).exists():
        raise SystemExit(f"adapter not found: {a.adapter}")
    config = pathlib.Path(a.adapter) / "config.json"  # written by train.py; older adapters have none
    settings = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    scale = settings.get("scale", 1)
    boxes = read_boxes(ids, ".\\py src\\bird_size.py") if a.crop or settings.get("crop") else {}
    proc, model = load(a.adapter)
    text = prompt_short()

    def run(chunk_ids, chunk_imgs):
        res = generate(proc, model, chunk_imgs, text, max_new_tokens=40)
        rows = []
        for image_id, r in zip(chunk_ids, res):
            tp = round(r["token_prob"], 4)
            rows.append({"image_id": image_id, "species": r["species"],
                         "confidence": tp, "token_prob": tp, "raw": r["raw"]})
        return rows

    n_err, t0 = 0, time.time()
    with out.open("a" if a.resume else "w", encoding="utf-8") as f:
        for k in range(0, len(todo), a.batch):
            rows, ok_ids, ok_imgs = [], [], []
            for i in todo[k:k + a.batch]:
                if i not in paths:
                    rows.append(failed(i, "image file not found"))
                    continue
                try:
                    ok_imgs.append(enlarge(cut(open_rgb(paths[i]), boxes.get(i)), scale))
                    ok_ids.append(i)
                except Exception as e:  # unreadable / corrupt file
                    rows.append(failed(i, f"cannot open image: {type(e).__name__}: {e}"))
            if ok_ids:
                try:
                    rows += run(ok_ids, ok_imgs)
                except Exception as e:  # e.g. CUDA out of memory on a large image: retry one image at a time
                    print(f"batch failed ({type(e).__name__}); retrying one by one", file=sys.stderr, flush=True)
                    torch.cuda.empty_cache()
                    for i, im in zip(ok_ids, ok_imgs):
                        try:
                            rows += run([i], [im])
                        except Exception as e1:
                            torch.cuda.empty_cache()
                            rows.append(failed(i, f"generation failed: {type(e1).__name__}: {e1}"))
            n_err += sum("error" in r for r in rows)
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{min(k + a.batch, len(todo))}/{len(todo)}", flush=True)
    if todo:
        print(f"{(time.time() - t0) / len(todo):.2f} s per image (batch {a.batch}, includes batching)")
    if n_err:
        print(f"warning: {n_err} image(s) could not be run and were written as species \"\" (see 'error')",
              file=sys.stderr)


if __name__ == "__main__":
    main()
