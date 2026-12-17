# Same check as investigation\01_hidden_set_check.py, but the result goes to a new file. GPU, about 2 minutes.
#
#   .venv\Scripts\python.exe v3\12_hidden_check.py
# Writes investigation\results\14_hidden_set_check.txt

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
import evalkit  # noqa: E402

original = evalkit.Tee
evalkit.Tee = lambda name: original("14_hidden_set_check")
spec = importlib.util.spec_from_file_location("hidden_check", ROOT / "investigation" / "01_hidden_set_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
check.main()
