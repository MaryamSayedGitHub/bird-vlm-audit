"""The delivered predict step: see src/final.py and README.md."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))  # before this folder: src/predict.py is a different file

from final import predict_main  # noqa: E402

if __name__ == "__main__":
    predict_main()
