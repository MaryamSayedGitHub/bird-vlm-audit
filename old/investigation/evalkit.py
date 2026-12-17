"""Shared helpers for the investigation scripts: paths, val_v2 labels, components, species groups, metrics.

Every script prints its result and also writes it to investigation/results/<script name>.txt.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fuse import fuse, normalizer, read  # noqa: E402,F401  (the submission's own fusion code)

RESULTS = ROOT / "investigation" / "results"

# VLM prediction files on val_v2 (536 observer-disjoint images); override with --vlm name=path
DEFAULT_VLMS = {
    "step50": "out/val_v2_mine.jsonl",                   # weights/adapter (training stopped at step 50 of 156)
    "teammate": "components/val_teammate_vlm.jsonl",     # teammate adapter (given in the kit)
    "v2": "out/val_v2_adapter_v2.jsonl",                 # weights/adapter_v2 (configs/per_class_v2.json, 555 steps)
}

# species the components confuse most; the boosted groups of configs/per_class_v2.json
GROUPS = {
    "gulls": ["Ring-billed Gull", "American Herring Gull", "California Gull"],
    "sparrows": ["Song Sparrow", "Savannah Sparrow", "Lincoln's Sparrow", "House Sparrow"],
    "woodpeckers": ["Downy Woodpecker", "Hairy Woodpecker"],
}


class Tee:
    """print() to the screen and to investigation/results/<name>.txt."""

    def __init__(self, name: str):
        RESULTS.mkdir(parents=True, exist_ok=True)
        self.path = RESULTS / f"{name}.txt"
        self.f = self.path.open("w", encoding="utf-8")

    def __call__(self, *args):
        text = " ".join(str(a) for a in args)
        print(text, flush=True)
        self.f.write(text + "\n")
        self.f.flush()

    def table(self, df: pd.DataFrame, digits: int = 3):
        self(df.round(digits).to_string())

    def close(self):
        self.f.close()
        print(f"\n(saved to {self.path.relative_to(ROOT)})")


def parse_vlms(specs: list[str] | None) -> dict[str, pathlib.Path]:
    """--vlm name=path ... (default: DEFAULT_VLMS that exist)."""
    if specs:
        pairs = [s.split("=", 1) for s in specs]
        return {k: ROOT / v for k, v in pairs}
    out = {k: ROOT / v for k, v in DEFAULT_VLMS.items() if (ROOT / v).exists()}
    missing = [k for k, v in DEFAULT_VLMS.items() if not (ROOT / v).exists()]
    if missing:
        print(f"note: skipping {missing}: prediction file not found", file=sys.stderr)
    return out


class Val:
    """val_v2 images with labels, CLIP / specialist answers and app-usage weights."""

    def __init__(self, ids_file: str = "data/val_v2_ids.txt"):
        self.norm = normalizer(ROOT / "taxonomy.csv")
        tax = pd.read_csv(ROOT / "taxonomy.csv")
        self.common = dict(zip(tax.scientific_name, tax.common_name))
        self.common[""] = "(not sure)"
        self.ids = (ROOT / ids_file).read_text().split()
        meta = pd.read_csv(ROOT / "data" / "metadata.csv")
        lab = dict(zip(meta.image_id, meta.species))
        self.y = np.array([lab[i] for i in self.ids])                 # scientific name
        self.sp = np.array([self.common[s] for s in self.y])          # common name
        self.clip = read(ROOT / "components" / "val_clip.jsonl")
        self.spec = read(ROOT / "components" / "val_specialist.jsonl")
        self.c = np.array([self.norm(self.clip[i]["species"]) for i in self.ids])
        self.s = np.array([self.norm(self.spec[i]["species"]) for i in self.ids])
        self.agree = (self.c != "") & (self.c == self.s)              # CLIP and specialist give the same species
        self.hard = ~self.agree                                       # here the VLM decides the fused answer
        up = pd.read_csv(ROOT / "app_uploads.csv")
        self.uploads = dict(zip(up.common_name, up.uploads))
        n_in_val = pd.Series(self.sp).value_counts()
        w = np.array([self.uploads[s] / n_in_val[s] for s in self.sp])
        self.w_usage = w / w.sum()                                    # each species weighted by its app uploads

    def in_group(self, group: str) -> np.ndarray:
        return np.isin(self.sp, GROUPS[group])

    def load_vlm(self, path) -> tuple[dict, np.ndarray, np.ndarray]:
        d = read(path)
        pred = np.array([self.norm(d.get(i, {}).get("species", "")) for i in self.ids])
        prob = np.array([float(d.get(i, {}).get("token_prob") or 0.0) for i in self.ids])
        return d, pred, prob

    def fused(self, vlm: dict, **kw) -> np.ndarray:
        f = fuse(self.clip, self.spec, vlm, self.norm, **kw)
        return np.array([f.get(i, "") for i in self.ids])

    def system_metrics(self, pred: np.ndarray, mask=None) -> dict:
        m = np.ones(len(pred), bool) if mask is None else mask
        ok, answered = pred == self.y, pred != ""
        wrong = answered & ~ok
        return {"accuracy": ok[m].mean(), "coverage": answered[m].mean(), "wrong_per_upload": wrong[m].mean(),
                "error_when_answering": wrong[m].sum() / max(1, answered[m].sum()),
                "usage_w_accuracy": (ok * self.w_usage)[m].sum() / self.w_usage[m].sum(),
                "usage_w_wrong_per_upload": (wrong * self.w_usage)[m].sum() / self.w_usage[m].sum()}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 4000, seed: int = 0) -> str:
    """Mean of a-b per image with a 95% interval from resampling images (a, b: 0/1 per image)."""
    d = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(seed)
    s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return f"{d.mean():+.3f} [95% CI {np.percentile(s, 2.5):+.3f}, {np.percentile(s, 97.5):+.3f}]"


CALIB_BINS = [0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0001]


def calibration(pred, prob, y) -> pd.DataFrame:
    b = pd.cut(prob, CALIB_BINS, right=False)
    return pd.DataFrame({"bin": b, "ok": pred == y}).groupby("bin", observed=True).ok.agg(n="size", accuracy="mean").T
