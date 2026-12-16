# GPU monitor: reads nvidia-smi every 10 seconds and logs temperature, power, memory and throttling to a CSV file.
# If the temperature stays at 85 C or more for a full minute (6 readings in a row), it writes a STOP file in the
# experiment folder; the training script sees it, saves a checkpoint and stops safely.
# It also compares the step time with the baseline (first readings) and warns if it is more than 30% slower.
#
# Usage (in a second terminal, running for the whole training):
#   .venv\Scripts\python.exe v3\02_monitor_gpu.py --exp weights\experiments\<name>
# Stop the monitor: Ctrl+C.

import argparse
import csv
import pathlib
import subprocess
import time
from datetime import datetime

LIMIT_C = 85
LIMIT_READINGS = 6       # 6 readings x 10 seconds = 1 minute
INTERVAL_S = 10
STEP_SLOWDOWN = 1.30     # warn if a step takes 30% longer than the baseline, or more


def read_gpu() -> dict:
    q = "timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.sm,clocks_throttle_reasons.active"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip()
    ts, temp, power, util, mem, sm, throttle = [x.strip() for x in out.split(",")]
    return {"time": ts, "temp_c": temp, "power_w": power, "util_pct": util, "mem_mib": mem,
            "sm_clock_mhz": sm, "throttle_bitmask": throttle}


THROTTLE_BITS = {0x1: "GPU idle", 0x2: "applications clocks setting", 0x4: "software power cap",
                 0x8: "hardware slowdown", 0x20: "software thermal slowdown", 0x40: "hardware thermal slowdown",
                 0x80: "hardware power brake"}


def throttle_names(mask: str) -> list[str]:
    try:
        m = int(mask, 16) if mask.lower().startswith("0x") else int(mask)
    except ValueError:
        return []
    return [name for bit, name in THROTTLE_BITS.items() if m & bit]


def last_step_time(train_log: pathlib.Path):
    """Seconds per optimizer step from the last two rows of train_log.csv (written every 10 steps)."""
    if not train_log.exists():
        return None
    rows = [r for r in csv.reader(train_log.open(encoding="utf-8")) if r and r[0].isdigit()]
    if len(rows) < 2:
        return None
    (s1, e1), (s2, e2) = (int(rows[-2][0]), float(rows[-2][2])), (int(rows[-1][0]), float(rows[-1][2]))
    return (e2 - e1) / max(1, s2 - s1) if s2 > s1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="experiment folder, e.g. weights\\experiments\\prompt_short")
    ap.add_argument("--once", action="store_true", help="read one line and exit (for testing)")
    a = ap.parse_args()
    exp = pathlib.Path(a.exp)
    exp.mkdir(parents=True, exist_ok=True)
    log_path = exp / "gpu_monitor.csv"
    new = not log_path.exists()
    f = log_path.open("a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(["time", "temp_c", "power_w", "util_pct", "mem_mib", "sm_clock_mhz", "throttle_bitmask",
                    "step_s", "note"])
    hot, baseline, warned_throttle = 0, None, False
    print(f"monitoring GPU every {INTERVAL_S} s -> {log_path}", flush=True)
    while True:
        try:
            r = read_gpu()
        except Exception as e:  # nvidia-smi missing or failing: log it, do not stop silently
            print(f"nvidia-smi failed: {e}", flush=True)
            r = {"time": datetime.now().isoformat(timespec="seconds"), "temp_c": "", "power_w": "", "util_pct": "",
                 "mem_mib": "", "sm_clock_mhz": "", "throttle_bitmask": "error"}
        notes = []
        temp = float(r["temp_c"]) if r["temp_c"] else 0.0
        hot = hot + 1 if temp >= LIMIT_C else 0
        if hot >= LIMIT_READINGS:
            notes.append(f"STOP: {temp:.0f} C for 60 s")
            (exp / "STOP").write_text(f"GPU at {temp:.0f} C for 60 s, written {r['time']}\n", encoding="utf-8")
        st = last_step_time(exp / "train_log.csv")
        if st:
            if baseline is None:
                baseline = st
                notes.append(f"baseline step {st:.2f} s")
            elif st > baseline * STEP_SLOWDOWN:
                notes.append(f"WARNING: step {st:.2f} s is {st / baseline:.0%} of baseline {baseline:.2f} s")
        bits = throttle_names(r["throttle_bitmask"])
        busy = r["util_pct"] not in ("", "0") and float(r["util_pct"]) >= 20  # power-cap flags at idle are noise
        real = [b for b in bits if b not in ("GPU idle", "applications clocks setting")] if busy else []
        if real and not warned_throttle:
            notes.append("WARNING: throttling: " + ", ".join(real))
            warned_throttle = True
        w.writerow([r["time"], r["temp_c"], r["power_w"], r["util_pct"], r["mem_mib"], r["sm_clock_mhz"],
                    r["throttle_bitmask"], f"{st:.3f}" if st else "", "; ".join(notes)])
        f.flush()
        print(f"{r['time']} {r['temp_c']} C  {r['power_w']} W  util {r['util_pct']}%  mem {r['mem_mib']} MiB  "
              + ("; ".join(notes) if notes else ""), flush=True)
        if a.once:
            break
        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
