"""Run our fine-tuned VLM on a folder of images.

  python predict.py --images DIR --out vlm.jsonl [--adapter weights/adapter] [--ids FILE] [--batch 8]

One line per image: {"image_id", "species", "confidence", "token_prob", "raw"}. confidence == token_prob.
The VLM always names a species (or ""); the fusion rule decides when to abstain using token_prob.
"""
import argparse
import json
import pathlib
import sys
import time

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vlm"))
from common import generate, load, normalise  # noqa: E402
from my_vlm import prompt_short  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=str(ROOT / "weights" / "adapter"))
    ap.add_argument("--ids", default=None, help="text file with one image_id per line")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    images = pathlib.Path(a.images)
    ids = pathlib.Path(a.ids).read_text().split() if a.ids else sorted(p.stem for p in images.glob("*.jpg"))
    out = pathlib.Path(a.out)
    done = {json.loads(l)["image_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [i for i in ids if i not in done]
    if not pathlib.Path(a.adapter).exists():
        raise SystemExit(f"adapter not found: {a.adapter}")
    proc, model = load(a.adapter)
    text = prompt_short()
    t0 = time.time()
    with out.open("a") as f:
        for k in range(0, len(todo), a.batch):
            chunk = todo[k:k + a.batch]
            res = generate(proc, model, [Image.open(images / f"{i}.jpg").convert("RGB") for i in chunk], text,
                           max_new_tokens=40)
            for image_id, r in zip(chunk, res):
                tp = round(r["token_prob"], 4)
                f.write(json.dumps({"image_id": image_id, "species": normalise(r["parsed"].get("species", "")),
                                    "confidence": tp, "token_prob": tp, "raw": r["raw"]}) + "\n")
            f.flush()
            print(f"{min(k + a.batch, len(todo))}/{len(todo)}", flush=True)
    if todo:
        print(f"{(time.time() - t0) / len(todo):.2f} s per image (batch {a.batch}, includes batching)")


if __name__ == "__main__":
    main()
