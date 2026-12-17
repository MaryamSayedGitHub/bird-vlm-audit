"""BioCLIP-2: a model of photos of living things. It scores how well a photo fits the name of each of the 25 species.

  .\\py src\\bioclip.py --ids data\\val_v2_ids.txt data\\fusion_ids.txt --out results\\bioclip\\whole.jsonl
  .\\py src\\bioclip.py --ids data\\val_v2_ids.txt data\\fusion_ids.txt --out results\\bioclip\\crop.jsonl --crop

One line per photo: {"image_id", "logp"}: the log probability of each species, in the order of data/taxonomy.csv.
Nothing is trained: the photo is compared with three sentences per species ("a photo of Larus delawarensis ...").
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from paths import DATA, IMAGES, SETTINGS

NAME = "imageomics/bioclip-2"
REVISION = "2957b322090f9cb17ae72c71981c7218a28d81e0"  # fixed, as in the experiments
SCALE = 100  # how sharp the probabilities are; the value of the experiments


class BioClip:
    def __init__(self, device: str = "cuda"):
        if SETTINGS.get("extra_packages"):  # open_clip from a separate folder instead of the environment
            sys.path.append(SETTINGS["extra_packages"])
        import open_clip
        from huggingface_hub import snapshot_download
        folder = snapshot_download(NAME, revision=REVISION, allow_patterns=["*.json", "*.txt", "*.safetensors"])
        model, self.prep = open_clip.create_model_from_pretrained(f"local-dir:{folder}")
        self.model, self.device = model.to(device).eval(), device
        tokenizer = open_clip.get_tokenizer(f"local-dir:{folder}")
        texts = []
        for t in pd.read_csv(DATA / "taxonomy.csv").itertuples():
            lines = [f"a photo of {t.scientific_name} with common name {t.common_name}.", f"a photo of {t.common_name}.", f"a photo of {t.scientific_name}."]
            with torch.no_grad():
                e = torch.nn.functional.normalize(self.model.encode_text(tokenizer(lines).to(device)), dim=-1).mean(0)
            texts.append(torch.nn.functional.normalize(e, dim=-1).float())
        self.text = torch.stack(texts)  # species x features

    @torch.no_grad()
    def scores(self, images: list) -> np.ndarray:
        """photos x 25 log probabilities."""
        x = torch.stack([self.prep(im) for im in images]).to(self.device)
        e = torch.nn.functional.normalize(self.model.encode_image(x).float(), dim=-1)
        return torch.log_softmax(SCALE * e @ self.text.T, 1).cpu().numpy()


def main() -> None:
    from crop import cut, read_boxes
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    ids = list(dict.fromkeys(i for f in a.ids for i in pathlib.Path(f).read_text(encoding="utf-8").split()))
    boxes = read_boxes(ids, ".\\py src\\bird_size.py") if a.crop else {}
    model, out, began = BioClip(a.device), pathlib.Path(a.out), time.time()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for k in range(0, len(ids), a.batch):
            chunk = ids[k:k + a.batch]
            images = []
            for i in chunk:
                with Image.open(IMAGES / f"{i}.jpg") as im:
                    images.append(cut(im.convert("RGB"), boxes.get(i)))
            for i, row in zip(chunk, model.scores(images)):
                f.write(json.dumps({"image_id": i, "logp": [round(float(v), 4) for v in row]}) + "\n")
            print(f"{min(k + a.batch, len(ids))}/{len(ids)}", flush=True)
    print(f"{(time.time() - began) / len(ids):.3f} s per photo")


if __name__ == "__main__":
    main()
