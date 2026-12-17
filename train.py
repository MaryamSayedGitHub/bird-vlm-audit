"""Training: src/train.py. The delivered VLM, v2, was trained in old/ (old/train.py, configs/per_class_v2.json).
This entry point repeats that recipe, or any config in configs/, with the vision part learning too if the config says so.

  python train.py --config stage2_v2
"""
import pathlib
import runpy
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
runpy.run_path(str(pathlib.Path(__file__).resolve().parent / "src" / "train.py"), run_name="__main__")
