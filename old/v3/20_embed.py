# Image embeddings from an extra backbone, for zero-shot, kNN and linear-probe experiments (EXPERIMENTS.md).
#
#   .venv\Scripts\python.exe v3\20_embed.py --model bioclip2 [--device cpu]
#   .venv\Scripts\python.exe v3\20_embed.py --model dinov2 [--device cpu]
# bioclip2 needs open_clip_torch, timm, ftfy and wcwidth (here in ..\extra_packages). Two views per image: the photo and its mirror image (for test-time augmentation).
# Writes weights\experiments\embeddings\<model>.npz (and the species text embeddings for bioclip2). Can be continued.

import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "weights" / "experiments" / "embeddings"
REVISION = {"bioclip2": "2957b322090f9cb17ae72c71981c7218a28d81e0", "dinov2": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"}


def load(name: str, device: str):
    """Return (preprocess, embed function, text embeddings or None)."""
    if name == "dinov2":
        from torchvision import transforms as T
        from transformers import AutoModel
        model = AutoModel.from_pretrained("facebook/dinov2-large", revision=REVISION[name]).to(device).eval()
        prep = T.Compose([T.Resize(256, T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                          T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        return prep, lambda x: model(pixel_values=x).pooler_output, None
    sys.path.append(str(ROOT.parent / "extra_packages"))  # open_clip is not a dependency of the delivered system
    import open_clip
    from huggingface_hub import snapshot_download
    folder = snapshot_download("imageomics/bioclip-2", revision=REVISION[name], allow_patterns=["*.json", "*.txt", "*.safetensors"])
    model, prep = open_clip.create_model_from_pretrained(f"local-dir:{folder}")
    tokenizer = open_clip.get_tokenizer(f"local-dir:{folder}")
    model = model.to(device).eval()
    taxa = pd.read_csv(ROOT / "taxonomy.csv")
    texts = []
    for t in taxa.itertuples():
        lines = [f"a photo of {t.scientific_name} with common name {t.common_name}.", f"a photo of {t.common_name}.", f"a photo of {t.scientific_name}."]
        with torch.no_grad():
            e = torch.nn.functional.normalize(model.encode_text(tokenizer(lines).to(device)), dim=-1).mean(0)
        texts.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
    print("logit scale", float(model.logit_scale.exp()))
    return prep, model.encode_image, np.stack(texts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REVISION))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only the first images, to measure speed")
    a = ap.parse_args()
    results = ROOT / "investigation" / "results"
    first = (ROOT / "data" / "val_v2_ids.txt").read_text().split() + (results / "14_fusion_ids.txt").read_text().split()
    split = pd.read_csv(ROOT / "data" / "split_v2.csv")
    rest = split[split.split_v2 == "train"].sample(frac=1, random_state=0).image_id  # random order: a part is also useful
    ids = first + [i for i in rest if i not in set(first)]
    if a.limit:
        ids = ids[:a.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / f"{a.model}.npz"
    done, parts = [], []
    if file.exists():
        with np.load(file) as old:  # closed again, because Windows cannot replace an open file
            done, parts = list(old["ids"]), [old["x"]]
    prep, embed, texts = load(a.model, a.device)
    if texts is not None:
        np.save(OUT / f"{a.model}_text.npy", texts)

    def save() -> None:
        temp = file.with_name("temp_" + file.name)
        np.savez(temp, ids=np.array(done), x=np.concatenate(parts).astype(np.float32))
        temp.replace(file)

    todo, start = ids[len(done):], time.time()
    for k in range(0, len(todo), a.batch):
        if (OUT / "STOP").exists():  # written by 02_monitor_gpu.py after one minute at 85 C or more
            save()
            raise SystemExit(f"stopped safely; delete {OUT / 'STOP'} and run the same command again to continue")
        chunk = todo[k:k + a.batch]
        x = torch.stack([prep(Image.open(ROOT / "data" / "images" / f"{i}.jpg").convert("RGB")) for i in chunk]).to(a.device)
        with torch.inference_mode():
            views = [torch.nn.functional.normalize(embed(v).float(), dim=-1).cpu().numpy() for v in (x, x.flip(-1))]
        parts.append(np.stack(views, 1))  # images x 2 views x features
        done += chunk
        if k // a.batch % 20 == 19:
            save()
            print(f"{len(done)}/{len(ids)}  {(time.time() - start) / (k + len(chunk)):.2f} s per image", flush=True)
    save()
    print("done", len(done))


if __name__ == "__main__":
    main()
