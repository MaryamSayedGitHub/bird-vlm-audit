# Count the parameters of each model from the headers of its weight files on Hugging Face. No weights are downloaded.
#
#   .venv\Scripts\python.exe v3\models\count_params.py
# Writes investigation\results\14_model_params.json

import collections
import importlib.util
import json
import math
import pathlib
import struct
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
HUB = "https://huggingface.co"


def get(url: str, first: int | None = None, last: int | None = None) -> bytes:
    headers = {"User-Agent": "python"}
    if last is not None:
        headers["Range"] = f"bytes={first}-{last}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60).read()


result = {}
for name in ("qwen3_vl_2b", "qwen3_5_2b", "minicpm_v4_7_1b"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "v3" / "models" / name / "loader.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    info = json.loads(get(f"{HUB}/api/models/{loader.MODEL}/revision/{loader.REVISION}"))
    parts = collections.Counter()
    for f in (s["rfilename"] for s in info["siblings"]):
        if f.endswith(".safetensors"):
            url = f"{HUB}/{loader.MODEL}/resolve/{loader.REVISION}/{f}"
            size = struct.unpack("<Q", get(url, 0, 7))[0]
            for key, t in json.loads(get(url, 8, 7 + size)).items():
                if key != "__metadata__":
                    part = "vision" if "visual" in key or "vision" in key else "mtp (not loaded)" if key.startswith("mtp") else "language"
                    parts[part] += math.prod(t["shape"])
    result[name] = {"model": loader.MODEL, "revision": loader.REVISION, "licence": info["cardData"]["license"],
                    "total": sum(parts.values()), "parts": dict(parts)}
    print(name, f"{sum(parts.values()):,}", dict(parts), info["cardData"]["license"])
(ROOT / "investigation" / "results" / "14_model_params.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
