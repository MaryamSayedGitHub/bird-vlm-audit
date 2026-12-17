"""Observer-disjoint split (same as old/split.py): src/split.py.

  python split.py --near-dups data/near_dups.csv --out data/split_v2.csv
"""
import pathlib
import runpy
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
runpy.run_path(str(pathlib.Path(__file__).resolve().parent / "src" / "split.py"), run_name="__main__")
