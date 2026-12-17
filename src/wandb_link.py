"""Start wandb_watch.py from train.py and evaluate.py. It runs in its own Python (configs/paths.json), because the training
environment has no W&B. A problem with W&B or the internet never stops a training or an evaluation."""
import json
import pathlib
import subprocess

from paths import RESULTS, SETTINGS, WEIGHTS

PYTHON = pathlib.Path(SETTINGS.get("wandb_python") or "no-wandb-python")  # empty: W&B is not used, the work goes on
WATCH = pathlib.Path(__file__).with_name("wandb_watch.py")
# no window, and Ctrl+C in the training terminal does not reach it, so it can still send the last rows
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def watch_training(name: str, resume: bool):
    """Send the training live. Returns the process; its input pipe closes when the training ends."""
    folder = WEIGHTS / name
    if not resume:
        (folder / "wandb.json").unlink(missing_ok=True)  # a new training is a new W&B run
    try:
        with (folder / "wandb.log").open("a", encoding="utf-8") as log:
            process = subprocess.Popen([str(PYTHON), "-B", str(WATCH), str(folder), "--with-parent"],
                                       stdin=subprocess.PIPE, stdout=log, stderr=log, creationflags=FLAGS)
        print(f"W&B: sending live (messages in {folder / 'wandb.log'})", flush=True)
        return process
    except OSError as e:
        print(f"W&B: not linked ({e}); the training continues", flush=True)


def send_evaluation(name: str) -> None:
    folder = WEIGHTS / name
    if not (folder / "config.json").exists():  # a test without its own training
        folder = RESULTS / name
        (folder / "config.json").write_text(json.dumps({"training": "none"}), encoding="utf-8")
    try:
        with (folder / "wandb.log").open("a", encoding="utf-8") as log:
            subprocess.run([str(PYTHON), "-B", str(WATCH), str(folder), "--evaluation", str(RESULTS / name)],
                           stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=FLAGS, timeout=180, check=True)
        print("W&B: evaluation sent")
    except (OSError, subprocess.SubprocessError) as e:
        print(f"W&B: not sent ({type(e).__name__}, see {folder / 'wandb.log'}); the results are saved here")
