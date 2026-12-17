# Evaluate one short-training adapter on the dev set (500 images). val_v2 is not used.
# Accuracy, token_prob, p50 time per image at batch 8 and peak memory, measured in the same way for every model.
#
#   .venv\Scripts\python.exe v3\models\eval_dev.py --model qwen3_vl_2b       the reference: adapter prompt_orig
#   .venv\Scripts\python.exe v3\models\eval_dev.py --model qwen3_5_2b
# Writes weights\experiments\<model>\dev_predictions.jsonl and dev_metrics.json, and adds one line to
# investigation\results\14_models.txt, also when the run fails.

import argparse
import json
import pathlib
import statistics
import sys
import time
from datetime import datetime

import pandas as pd
import torch
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "investigation" / "results"
EXP = ROOT / "weights" / "experiments"
REFERENCE = "qwen3_vl_2b"
BATCH = 8


def record(name: str, text: str) -> None:
    with (RESULTS / "14_models.txt").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M} {name}: {text}\n")


def read_image(image_id: str) -> Image.Image:
    return Image.open(ROOT / "data" / "images" / f"{image_id}.jpg").convert("RGB")


def evaluate(name: str) -> dict:
    sys.path.insert(0, str(HERE / name))
    import loader
    out = EXP / name
    adapter = EXP / "prompt_orig" if name == REFERENCE else out  # the same short training, done earlier
    text = (adapter / "prompt.txt").read_text(encoding="utf-8")
    ids = (RESULTS / "13_dev_ids.txt").read_text(encoding="utf-8").split()
    truth = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id").species
    names = set(pd.read_csv(ROOT / "taxonomy.csv").scientific_name)
    proc, model = loader.load(str(adapter))
    loader.generate(proc, model, [read_image(i) for i in ids[:BATCH]], text)  # warm-up, not timed
    torch.cuda.reset_peak_memory_stats()
    rows, times = [], []
    for k in range(0, len(ids), BATCH):
        chunk = ids[k:k + BATCH]
        images = [read_image(i) for i in chunk]
        t = time.perf_counter()
        res = loader.generate(proc, model, images, text)
        torch.cuda.synchronize()
        times += [(time.perf_counter() - t) / len(chunk)] * len(chunk)
        rows += [{"image_id": i, "species": r["species"],
                  "token_prob": round(r["token_prob"], 4), "raw": r["raw"]} for i, r in zip(chunk, res)]
        print(f"{k + len(chunk)}/{len(ids)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    d = pd.DataFrame(rows)
    ok = d.species.to_numpy() == truth.loc[ids].to_numpy()
    sure = d.token_prob.to_numpy() >= 0.8
    m = {"name": name, "model": loader.MODEL, "n": len(ids), "accuracy": float(ok.mean()),
         "not_in_list": int((~d.species.isin(names)).sum()),
         "coverage_0.8": float(sure.mean()), "error_0.8": float((~ok)[sure].mean()) if sure.any() else None,
         "p50_s": statistics.median(times), "p90_s": statistics.quantiles(times, n=10)[-1],
         "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
         "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    (out / "dev_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=[REFERENCE, "qwen3_5_2b", "minicpm_v4_7_1b"])
    a = ap.parse_args()
    try:
        m = evaluate(a.model)
    except BaseException as e:
        record(a.model, f"dev evaluation FAILED: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        raise
    error = "no answers" if m["error_0.8"] is None else f"{m['error_0.8']:.3f}"
    text = (f"dev n={m['n']}: accuracy {m['accuracy']:.3f}; names not in the list {m['not_in_list']}; "
            f"at token_prob >= 0.8 coverage {m['coverage_0.8']:.3f}, error {error}; "
            f"batch {BATCH}: p50 {m['p50_s']:.2f} s, p90 {m['p90_s']:.2f} s per image; "
            f"peak allocated {m['peak_allocated_gib']:.2f} GiB, reserved {m['peak_reserved_gib']:.2f} GiB")
    record(a.model, text)
    print(text)


if __name__ == "__main__":
    main()
