import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vlm"))
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
import bitsandbytes as bnb  # noqa: E402
import peft  # noqa: E402
import transformers  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

print("bitsandbytes", bnb.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
from common import generate, load, prompt  # noqa: E402

sp = pd.read_csv(ROOT / "data" / "split_v2.csv")
rows = sp[sp.split_v2 == "val"].head(4)
t0 = time.time()
proc, model = load(None)
print("model load seconds:", round(time.time() - t0, 1))
imgs = [Image.open(ROOT / "data" / "images" / f"{i}.jpg").convert("RGB") for i in rows.image_id]
text = prompt()
for _ in range(2):  # the first call includes warm-up
    t0 = time.time()
    res = generate(proc, model, imgs, text)
    torch.cuda.synchronize()
    print("batch of", len(imgs), "took", round(time.time() - t0, 2), "s")
for r, s in zip(res, rows.species):
    print(s, "|", r["raw"][:110].replace("\n", " "), "| token_prob", round(r["token_prob"], 3))
print("peak GPU memory (GB):", round(torch.cuda.max_memory_allocated() / 1e9, 2))