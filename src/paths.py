"""All paths in one place. configs/paths.json gives them relative to the project; configs/paths_local.json, if present,
replaces some of them on one computer (for example photos kept in another folder)."""
import json
import pathlib
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, CONFIGS, WEIGHTS, RESULTS = ROOT / "data", ROOT / "configs", ROOT / "weights", ROOT / "results"
SETTINGS = {k: v for f in ("paths.json", "paths_local.json") if (CONFIGS / f).exists()
            for k, v in json.loads((CONFIGS / f).read_text(encoding="utf-8")).items()}
IMAGES = ROOT / SETTINGS["images"]  # an absolute path stays as it is


def record(text: str) -> None:
    """Add one line to results/EXPERIMENTS.md. Every run is written there, also one that fails."""
    with (RESULTS / "EXPERIMENTS.md").open("a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {text}\n")
