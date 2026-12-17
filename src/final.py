"""The delivered system: the fine-tuned VLM (v2) and BioCLIP-2, joined into one answer. Used by predict.py and fuse.py.

predict.py --images DIR --out vlm.jsonl
    One line per photo: the VLM answer ("species", "confidence" = "token_prob", "raw") and "bioclip_logp", the
    BioCLIP-2 log probability of each of the 25 species (order of taxonomy.csv). A photo that cannot be read or run
    gets species "", token_prob 0.0 and no bioclip_logp, plus "error", so every photo has exactly one line.
fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl
    One {"image_id", "species"} per photo, "" = not sure. The joined probability of the best species must reach
    lambda / (1 + lambda), lambda 2 (weights/combine/params.json). --components is read only to give every photo of
    CLIP and the specialist a line: their answers add nothing once BioCLIP-2 is there (README, section 4).
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def predict_main() -> None:
    import torch
    from PIL import Image

    from bioclip import BioClip
    from my_vlm import generate, load, prompt_short
    from predict import failed, list_images, read_done
    ap = argparse.ArgumentParser(description="VLM (v2) and BioCLIP-2 answers for a folder of photos")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=str(ROOT / "weights" / "adapter_v2"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="keep --out and skip photos already in it")
    a = ap.parse_args()
    folder, out = pathlib.Path(a.images), pathlib.Path(a.out)
    if not folder.is_dir():
        raise SystemExit(f"image folder not found: {folder}")
    if not pathlib.Path(a.adapter).exists():
        raise SystemExit(f"adapter not found: {a.adapter}")
    paths = list_images(folder)
    done = read_done(out) if a.resume and out.exists() else set()
    todo = [i for i in paths if i not in done]
    print(f"{len(paths)} photos, {len(todo)} to run", file=sys.stderr, flush=True)
    proc, vlm = load(a.adapter)
    bio, text = BioClip(), prompt_short()
    out.parent.mkdir(parents=True, exist_ok=True)
    began = time.time()

    def run(ids, images):
        rows = []
        for i, said, logp in zip(ids, generate(proc, vlm, images, text), bio.scores(images)):
            p = round(said["token_prob"], 4)
            rows.append({"image_id": i, "species": said["species"], "confidence": p, "token_prob": p, "raw": said["raw"],
                         "bioclip_logp": [round(float(v), 4) for v in logp]})
        return rows

    with out.open("a" if a.resume else "w", encoding="utf-8") as f:
        for k in range(0, len(todo), a.batch):
            rows, ids, images = [], [], []
            for i in todo[k:k + a.batch]:
                try:
                    with Image.open(paths[i]) as im:
                        images.append(im.convert("RGB"))
                    ids.append(i)
                except Exception as e:  # unreadable or broken file
                    rows.append(failed(i, f"cannot open image: {type(e).__name__}: {e}"))
            if ids:
                try:
                    rows += run(ids, images)
                except Exception as e:  # for example out of memory on a large photo: one at a time
                    print(f"batch failed ({type(e).__name__}); retrying one by one", file=sys.stderr, flush=True)
                    torch.cuda.empty_cache()
                    for i, im in zip(ids, images):
                        try:
                            rows += run([i], [im])
                        except Exception as e1:
                            torch.cuda.empty_cache()
                            rows.append(failed(i, f"failed: {type(e1).__name__}: {e1}"))
            f.writelines(json.dumps(r) + "\n" for r in rows)
            f.flush()
            print(f"{min(k + a.batch, len(todo))}/{len(todo)}", flush=True)
    if todo:
        print(f"{(time.time() - began) / len(todo):.2f} s per photo (batch {a.batch}, includes batching)")


def fuse_main() -> None:
    from combine import CODE, Joint, answer
    from evaluate import NORM
    from fuse import find, read
    ap = argparse.ArgumentParser(description="Join the VLM and BioCLIP-2 into one answer per photo")
    ap.add_argument("--components", default=None, help="folder with *_clip.jsonl and *_specialist.jsonl (optional)")
    ap.add_argument("--vlm", required=True, help="written by predict.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default=str(ROOT / "weights" / "combine" / "params.json"))
    ap.add_argument("--lam", type=float, default=None, help="price of a wrong answer in right ones (default: params.json, 2)")
    ap.add_argument("--labels", default=None, help="optional metadata.csv, only to print accuracy (every photo counts the same)")
    a = ap.parse_args()
    vlm = read(a.vlm)
    ids = list(vlm)
    if a.components:  # a photo that only CLIP or the specialist saw still gets a line ("not sure")
        comp = pathlib.Path(a.components)
        seen = set()
        for kind in ("clip", "specialist"):
            try:
                seen |= set(read(find(comp, kind, None)))
            except SystemExit as e:
                print(f"note: {e}", file=sys.stderr)
        ids += sorted(seen - set(vlm))
    joint, settings = Joint.load(pathlib.Path(a.params))
    lam = settings["lam"] if a.lam is None else a.lam
    ok = [i for i in ids if i in vlm and "bioclip_logp" in vlm[i]]
    species = {i: "" for i in ids}
    if ok:
        said = np.array([CODE.get(NORM(vlm[i].get("species", "")), -1) for i in ok])
        prob = np.array([float(vlm[i].get("token_prob", 0.0) or 0.0) for i in ok])
        bio = np.array([vlm[i]["bioclip_logp"] for i in ok], float)
        species |= dict(zip(ok, answer(joint.probabilities(said, prob, bio), lam)))
    missing = len(ids) - len(ok)
    if missing:
        print(f"warning: {missing} of {len(ids)} photos have no answer from predict.py; they are 'not sure'", file=sys.stderr)
    pathlib.Path(a.out).write_text("".join(json.dumps({"image_id": i, "species": species[i]}) + "\n" for i in ids), encoding="utf-8")
    sure = sum(bool(s) for s in species.values())
    print(f"wrote {len(ids)} lines to {a.out}; answered {sure}, not sure {len(ids) - sure} (lambda {lam:g})", file=sys.stderr)
    if a.labels:
        import pandas as pd
        truth = dict(zip(*pd.read_csv(a.labels)[["image_id", "species"]].T.values))
        known = [i for i in ids if i in truth]
        right = sum(species[i] == truth[i] for i in known)
        wrong = sum(bool(species[i]) and species[i] != truth[i] for i in known)
        print(json.dumps({"n": len(known), "accuracy": round(right / len(known), 4), "not_sure": round(1 - (right + wrong) / len(known), 4),
                          "error_when_answering": round(wrong / max(right + wrong, 1), 4)}))
