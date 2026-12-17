# Does the current code (my_vlm.py + predict.py) give the same answers as the saved v2 predictions?
# Runs predict.py on the first 40 val_v2 images and compares with out\val_v2_adapter_v2.jsonl. Uses the GPU, about 1 minute.
#
#   .venv\Scripts\python.exe v3\19_check_same_answers.py
# Writes weights\experiments\same_answers.jsonl and investigation\results\14_same_answers.txt

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
N = 40
new_file = ROOT / "weights" / "experiments" / "same_answers.jsonl"
ids_file = new_file.with_suffix(".ids.txt")


def read(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


saved = read(ROOT / "out" / "val_v2_adapter_v2.jsonl")[:N]  # same images in the same order, so the same batches
new_file.parent.mkdir(parents=True, exist_ok=True)
ids_file.write_text("\n".join(r["image_id"] for r in saved) + "\n", encoding="utf-8")
subprocess.run([sys.executable, str(ROOT / "predict.py"), "--images", str(ROOT / "data" / "images"),
                "--ids", str(ids_file), "--out", str(new_file)], check=True)
new = {r["image_id"]: r for r in read(new_file)}
same = sum(new[r["image_id"]]["raw"] == r["raw"] for r in saved)
gap = max(abs(new[r["image_id"]]["token_prob"] - r["token_prob"]) for r in saved)
text = f"same answer text: {same} of {len(saved)}; largest token_prob difference: {gap:.4f}"
(ROOT / "investigation" / "results" / "14_same_answers.txt").write_text(text + "\n", encoding="utf-8")
print(text)
