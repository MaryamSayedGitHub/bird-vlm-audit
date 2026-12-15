"""Re-run every analysis, rebuild figures and the PDF. Add --commit to also commit and push."""
import subprocess
import sys

STEPS = ["scripts/build_data_issues.py", "scripts/eval_effects.py", "scripts/make_figures.py",
         "scripts/build_report.py"]
for s in STEPS:
    print(">>", s, flush=True)
    subprocess.run([sys.executable, s], check=True)
if "--commit" in sys.argv:
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run(["git", "commit", "-m", "Update analysis and report"], check=True)
    subprocess.run(["git", "push"], check=True)