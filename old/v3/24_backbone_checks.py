# Two checks of the best experiments (EXPERIMENTS.md): could BioCLIP-2 know our photos, and does the VLM add to it?
#
#   .venv\Scripts\python.exe v3\24_backbone_checks.py > investigation\results\15_backbone_checks.txt     (CPU)
# Needs the files of 20_embed.py and 22_vlm_scores.py.

import importlib.util
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lab", ROOT / "v3" / "21_fusion_lab.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)


def main():
    d = lab.Data()
    dates = pd.to_datetime(pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id").loc[d.ids].date).to_numpy()
    right = {k: d.full[k].argmax(1) == d.y for k in ("bioclip2 zero-shot", "bioclip2 knn", "dinov2 probe")} | {"v2": d.top["v2"][0] == d.y}

    print("\n1. Date of the photo. BioCLIP-2 learned from a GBIF snapshot of 2024-05-01 and was published on 2025-05-27.")
    print("   Right on (not weighted, always answering):")
    new = dates >= np.datetime64("2025-06-01")
    for name, mask in (("before June 2025", ~new), ("June 2025 or later", new)):
        print(f"   {name:19s} n={mask.sum():3d}  " + "  ".join(f"{k} {r[mask].mean():.3f}" for k, r in right.items()))

    print("\n2. Paired differences, nested cross-validation, weighted by app usage, 95% intervals.")
    todo, score = lab.experiments(d), lab.Score(d, np.ones(d.n, bool))
    runs = {k: lab.cross_validate(d, todo[k][2]) for k in ("N1", "N3", "K1", "K3")}
    for a, b in (("N3", "N1"), ("K1", "N1"), ("K3", "N1"), ("K1", "N3")):
        print(f"   {a} ({todo[a][1]}) minus {b} ({todo[b][1]})")
        for point in runs[a]:
            (x, xs), (y, ys) = score(*runs[a][point]), score(*runs[b][point])
            parts = []
            for q in ("accuracy", "error", "utility"):
                low, high = lab.interval(xs[q] - ys[q])
                parts.append(f"{q} {x[q] - y[q]:+.3f} [{low:+.3f}, {high:+.3f}]")
            print(f"     {point:12s} " + "  ".join(parts))

    gulls = np.array([s.startswith("Larus") for s in d.names])[d.y]
    print(f"\n3. Gulls only (n={gulls.sum()}, not weighted)")
    base = lab.cross_validate(d, todo["B"][2])["0.5/0.8"]
    for name, (r, w) in {"baseline 0.5/0.8": base, "N1 lambda 1": runs["N1"]["lambda 1"], "N3 lambda 1.5": runs["N3"]["lambda 1.5"]}.items():
        print(f"   {name:17s} accuracy {r[gulls].sum() / gulls.sum():.3f}  error {w[gulls].sum() / (r + w)[gulls].sum():.3f}")


if __name__ == "__main__":
    main()
