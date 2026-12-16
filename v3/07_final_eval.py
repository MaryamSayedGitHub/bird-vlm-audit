# Final evaluation: adapter_v3 against v2 on val_v2 (536 images). Done once only.
# The decision rule (DECISION below) was written before seeing any result, so it cannot be changed to fit it.
# The v3 predictions are saved first; after an error, a new run reuses them and does not measure again.
#
#   .venv\Scripts\python.exe v3\07_final_eval.py --adapter weights\experiments\adapter_v3
# Writes <adapter>\val_v2_predictions.jsonl and investigation\results\14_final_eval.txt

import argparse
import json
import pathlib
import statistics
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT / "vlm"), str(ROOT)]
from evalkit import RESULTS, Val  # noqa: E402

V2_PRED = ROOT / "out" / "val_v2_adapter_v2.jsonl"
RESULT = RESULTS / "14_final_eval.txt"
BATCH = 8
DECISION = ("ship v3 only if, with the delivery thresholds 0.8 / 0.95, system accuracy is higher with a 95% CI above 0 "
            "AND wrong per upload is not clearly higher (its CI is not entirely above 0). Otherwise ship v2.")


def diff_ci(a, b, n=4000, seed=0):
    d = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(seed)
    s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5)


def verdict(ci):
    return "clear difference" if ci[1] > 0 or ci[2] < 0 else "no clear difference"


def predict(adapter: pathlib.Path, ids: list[str], out: pathlib.Path) -> None:
    import torch
    from PIL import Image
    from common import generate, load, normalise
    text = (adapter / "prompt.txt").read_text(encoding="utf-8")
    proc, model = load(str(adapter))

    def open_rgb(i):
        with Image.open(ROOT / "data" / "images" / f"{i}.jpg") as im:
            return im.convert("RGB")

    generate(proc, model, [open_rgb(ids[0])], text, max_new_tokens=40)  # warm-up, not timed
    torch.cuda.reset_peak_memory_stats()
    rows, per_image = [], []
    for k in range(0, len(ids), BATCH):
        chunk = ids[k:k + BATCH]
        t = time.perf_counter()
        res = generate(proc, model, [open_rgb(i) for i in chunk], text, max_new_tokens=40)
        per_image += [(time.perf_counter() - t) / len(chunk)] * len(chunk)
        for i, r in zip(chunk, res):
            rows.append({"image_id": i, "species": normalise(r["parsed"].get("species", "")),
                         "token_prob": round(r["token_prob"], 4), "raw": r["raw"]})
        if k % 80 == 0:
            print(f"{k + len(chunk)}/{len(ids)}", flush=True)
    speed = {"p50_s_per_image": statistics.median(per_image), "batch": BATCH,
             "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
    (adapter / "val_v2_speed.json").write_text(json.dumps(speed), encoding="utf-8")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def analyse(pred_path: pathlib.Path) -> list[str]:
    v = Val()
    raw, vs, p = {}, {}, {}
    for name, path in (("v2", V2_PRED), ("v3", pred_path)):
        raw[name], vs[name], p[name] = v.load_vlm(path)
        if set(v.ids) - set(raw[name]):
            raise SystemExit(f"{name}: predictions are missing for some val_v2 images")
    y, gulls = v.y, v.in_group("gulls")
    lines = [f"== final evaluation: v3 vs v2 on val_v2 ({len(y)} images), measured once", f"decision rule (fixed before): {DECISION}"]

    alone = {n: vs[n] == y for n in vs}
    ci = diff_ci(alone["v3"], alone["v2"])
    lines += ["", "VLM alone:"]
    for n in vs:
        ok = alone[n]
        lines.append(f"  {n}: accuracy {ok.mean():.3f}, gulls {ok[gulls].mean():.3f} (n={gulls.sum()}), mean token_prob "
                     f"right {p[n][ok].mean():.3f} / wrong {p[n][~ok].mean():.3f}")
    lines.append(f"  v3 - v2 accuracy: {ci[0]:+.3f} [95% CI {ci[1]:+.3f}, {ci[2]:+.3f}]: {verdict(ci)}")

    ship = None
    for tv, ts, label in ((0.8, 0.95, "delivery, decides"), (0.5, 0.8, "for information only")):
        f = {n: v.fused(raw[n], t_vote=tv, t_solo=ts) for n in raw}
        right = {n: f[n] == y for n in f}
        answered = {n: f[n] != "" for n in f}
        wrong = {n: answered[n] & ~right[n] for n in f}
        lines += ["", f"whole system, t_vote {tv} / t_solo {ts} ({label}):"]
        for n in f:
            lines.append(f"  {n}: accuracy {right[n].mean():.3f}, coverage {answered[n].mean():.3f}, error when answering "
                         f"{wrong[n].sum() / max(1, answered[n].sum()):.3f}, wrong per upload {wrong[n].mean():.3f}, "
                         f"gulls accuracy {right[n][gulls].mean():.3f}")
        cis = {"accuracy": diff_ci(right["v3"], right["v2"]), "coverage": diff_ci(answered["v3"], answered["v2"]),
               "wrong per upload": diff_ci(wrong["v3"], wrong["v2"])}
        for k, c in cis.items():
            lines.append(f"  v3 - v2 {k}: {c[0]:+.3f} [95% CI {c[1]:+.3f}, {c[2]:+.3f}]: {verdict(c)}")
        if ship is None:
            ship = cis["accuracy"][1] > 0 and not cis["wrong per upload"][1] > 0
    lines += ["", f"DECISION: ship {'v3' if ship else 'v2'}"]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    a = ap.parse_args()
    adapter = (ROOT / a.adapter).resolve()
    if RESULT.exists():
        raise SystemExit(f"{RESULT.name} already exists: the final evaluation is done once only")
    if not (adapter / "step.txt").exists() or not (adapter / "adapter_model.safetensors").exists():
        raise SystemExit("the training is not finished (no final adapter in this folder)")
    pred = adapter / "val_v2_predictions.jsonl"
    if pred.exists():
        print("using the saved predictions (not measured again)")
    else:
        predict(adapter, (ROOT / "data" / "val_v2_ids.txt").read_text().split(), pred)
    lines = analyse(pred)
    s = json.loads((adapter / "val_v2_speed.json").read_text(encoding="utf-8"))
    lines.append(f"v3 speed: p50 {s['p50_s_per_image']:.2f} s per image (batch {s['batch']}), peak memory {s['peak_gib']:.2f} GiB; "
                 f"limits 2 s and 8 GB: {'OK' if s['p50_s_per_image'] < 2 and s['peak_gib'] < 8 else 'NOT MET'}")
    RESULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
