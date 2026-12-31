"""Run a long training, and resume it after a crash. All output goes to runs/<run>.log.

  python night.py                                   the 7M run of 5 hours
  python night.py --run base-22M --size 22M --seconds 36000
  python night.py --run base-61M --size 61M --seconds 86400 --every 1800 --lr 6e-4
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--run", default="base-7M")
p.add_argument("--size", default="7M")
p.add_argument("--seconds", default="18000")
p.add_argument("--every", default="900")
p.add_argument("--lr", default="1e-3")
p.add_argument("--tries", type=int, default=5, help="maximum number of retries")
p.add_argument("--wait", type=float, default=30, help="seconds before a retry")
p.add_argument("--resume", action="store_true", help="continue an existing run, for example after a reboot")
a = p.parse_args()

here = Path(__file__).parent
command = [sys.executable, "-u", "train.py", "--size", a.size, "--seconds", a.seconds, "--every", a.every, "--lr", a.lr,
           "--run", a.run]
(here / "runs").mkdir(exist_ok=True)
with open(here / "runs" / f"{a.run}.log", "a", buffering=1) as log:
    def note(text):
        log.write(f"[night {time.strftime('%F %T')}] {text}\n")

    for attempt in range(a.tries + 1):
        resume = a.resume or attempt > 0
        note(f"start, attempt {attempt + 1}" + (" with --resume" if resume else ""))
        output = []
        with subprocess.Popen(command + ["--resume"] * resume, cwd=here, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                log.write(line)
                output = output[-50:] + [line]
        if process.returncode == 0:
            note("finished")
            break
        note(f"train.py stopped with code {process.returncode}")
        if "stopped, the last checkpoint is intact" in "".join(output):
            note("the loss is not finite: no retry")
            break
        if process.returncode == 3:
            note("memory limit reached: no retry")
            break
        if not (here / "runs" / a.run / "last.safetensors").exists():
            note("no checkpoint: no retry")
            break
        time.sleep(a.wait)
    else:
        note("too many failures: gave up")
sys.exit(process.returncode)
