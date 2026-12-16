"""Latency and GPU memory of the v2 adapter at batch sizes 1, 4 and 8 (prints only; writes no files).

Run from the project root:  .venv\\Scripts\\python.exe investigation\\11_latency.py
Per-image time = batch wall time / images in the batch. Uses vlm/common.py exactly as predict.py does.
Note: the first 48 ids of data/val_v2_ids.txt, after one warm-up call. Not a p50 over a random sample.
"""
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vlm"))
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image

from common import generate, load
from my_vlm import prompt_short

proc, model = load(str(ROOT / "weights" / "adapter_v2"))
ids = (ROOT / "data" / "val_v2_ids.txt").read_text().split()[:48]
text = prompt_short()
imgs = [Image.open(ROOT / "data" / "images" / f"{i}.jpg").convert("RGB") for i in ids]
generate(proc, model, imgs[:1], text, max_new_tokens=40)  # warm-up
torch.cuda.reset_peak_memory_stats()

for bs in (1, 4, 8):
    per_img = []
    for s in range(0, len(imgs), bs):
        chunk = imgs[s:s + bs]
        t = time.perf_counter()
        generate(proc, model, chunk, text, max_new_tokens=40)
        torch.cuda.synchronize()
        per_img += [(time.perf_counter() - t) / len(chunk)] * len(chunk)
    per_img.sort()
    print(f"batch {bs}: per-image p50 {statistics.median(per_img):.3f} s, "
          f"p90 {per_img[int(0.9 * len(per_img)) - 1]:.3f} s, n={len(per_img)}")
print(f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
      f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
