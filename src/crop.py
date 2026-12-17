"""Cut the photo around the bird and enlarge it, before the model sees it.

  .\\py src\\crop.py --config exp_crop     find the birds in the training photos of a config (CPU only); needed before its training

The boxes are in data/bird_boxes.csv, written by bird_size.py (test photos) and by this command (training photos).
A photo without a found bird is used whole. The same cut is used in training and in predict.py.
"""
import argparse

import pandas as pd
from PIL import Image

from paths import DATA

AROUND = 1.5     # the cut is 1.5 times the longer side of the box: 25% extra on each side, so the tail and the legs stay in
SMALLEST = 125   # pixels: a smaller cut would be enlarged more than 4 times, which adds blur and no detail
SIZE = 500       # longer side of the result, as in the original photos
BIRD = 16        # the class "bird" of the detector (COCO)
MIN_SCORE = 0.3  # a weaker find counts as "no bird"


def cut(image: Image.Image, box: tuple | None) -> Image.Image:
    if box is None:
        return image
    x0, y0, x1, y1 = box
    side = max(AROUND * max(x1 - x0, y1 - y0), SMALLEST)
    w, h = round(min(side, image.width)), round(min(side, image.height))
    left = round(min(max((x0 + x1 - w) / 2, 0), image.width - w))  # the bird in the middle, but never outside the photo
    top = round(min(max((y0 + y1 - h) / 2, 0), image.height - h))
    scale = SIZE / max(w, h)
    return image.crop((left, top, left + w, top + h)).resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)


class Finder:
    """Finds the bird in a photo while the system runs, with the detector of bird_size.py and the same limits."""

    def __init__(self, device: str = "cuda"):
        import torch
        from torchvision.models import detection

        from paths import WEIGHTS
        torch.hub.set_dir(str(WEIGHTS / "detector"))
        self.model = detection.fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT").to(device).eval()
        self.device, self.torch = device, torch

    def boxes(self, images: list) -> list:
        from torchvision.transforms.functional import to_tensor
        with self.torch.inference_mode():
            found = self.model([to_tensor(im).to(self.device) for im in images])
        out = []
        for f in found:
            birds = [(s, b) for s, b, c in zip(f["scores"].tolist(), f["boxes"].tolist(), f["labels"].tolist()) if c == BIRD and s >= MIN_SCORE]
            out.append(tuple(max(birds)[1]) if birds else None)
        return out


def read_boxes(ids, command: str) -> dict:
    """{image_id: box, or None if no bird was found}. A photo that was never searched is an error, not a whole photo."""
    file = DATA / "bird_boxes.csv"
    table = pd.read_csv(file).drop_duplicates("image_id").set_index("image_id") if file.exists() else pd.DataFrame()
    missing = [i for i in ids if i not in table.index]
    if missing:
        raise SystemExit(f"{len(missing)} photos have no line in {file.name}. First run:\n  {command}")
    return {i: (r.x0, r.y0, r.x1, r.y1) if r.score > 0 else None for i, r in table.loc[list(ids)].iterrows()}


def main() -> None:
    import json

    import torch

    from bird_size import THREADS, find_birds  # also hides the GPU from this process
    from paths import CONFIGS
    from train import choose_photos
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    c = json.loads((CONFIGS / f"{a.config}.json").read_text(encoding="utf-8"))
    torch.set_num_threads(THREADS)
    ids = list(choose_photos(c["photos"], c["seed"]).image_id)
    find_birds(ids)
    found = sum(b is not None for b in read_boxes(ids, "").values())
    print(f"bird found in {found} of {len(ids)} training photos")


if __name__ == "__main__":
    main()
