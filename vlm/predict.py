"""Run the VLM component on a folder of images, as configured for a deployment.

Writes one JSON line per image: {"image_id", "species", "confidence", "token_prob", "raw"}.
"species" is "" (not sure) when the confidence chosen by the config is below its `abstain_below`.

  python vlm/predict.py --images data/images --out out.jsonl                          # vlm/config.yaml (base model)
  python vlm/predict.py --images data/images --out out.jsonl --config teammate/deploy.yaml
"""
import argparse
import json
import pathlib

import yaml
from PIL import Image

from common import CFG, ROOT, decide, generate, load, prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--ids", help="text file with one image_id per line (default: every .jpg)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "vlm" / "config.yaml"))
    args = ap.parse_args()
    cfg = CFG | yaml.safe_load(pathlib.Path(args.config).read_text())

    images = pathlib.Path(args.images)
    ids = (pathlib.Path(args.ids).read_text().split() if args.ids
           else sorted(p.stem for p in images.glob("*.jpg")))
    out = pathlib.Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["image_id"] for line in out.read_text().splitlines()}
    todo = [i for i in ids if i not in done]
    proc, model = load(str(ROOT / cfg["adapter"]) if cfg.get("adapter") else None)
    text = prompt()
    with out.open("a") as f:
        for k in range(0, len(todo), cfg["batch"]):
            chunk = todo[k:k + cfg["batch"]]
            res = generate(proc, model, [Image.open(images / f"{i}.jpg").convert("RGB") for i in chunk], text)
            for image_id, r in zip(chunk, res):
                species, conf = decide(r["parsed"], r["token_prob"], cfg)
                f.write(json.dumps({"image_id": image_id, "species": species, "confidence": round(conf, 4),
                                    "token_prob": round(r["token_prob"], 4), "raw": r["raw"]}) + "\n")
            f.flush()
            print(f"{min(k + cfg['batch'], len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
