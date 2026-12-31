"""Helpers: the .BUSY flag, and parallel work over chunks."""

import contextlib
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import guard
from config import LIMIT_GB, OUT, WORKERS


def busy_processes():
    """Python processes of other programs that use a lot of CPU (training, benchmarks)."""
    out = subprocess.run(["ps", "-Ao", "pid=,pgid=,pcpu=,command="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, pgid, cpu, cmd = line.split(None, 3)
        if int(pgid) == os.getpgrp() or not re.search(r"python|mlx", cmd, re.I):
            continue
        if float(cpu) > 20 or "train.py" in cmd:
            found.append(f"{pid} {cpu}% {cmd[:80]}")
    return found


@contextlib.contextmanager
def busy(step):
    """Wait until no training runs, then start the memory guard and keep data/prepared/.BUSY while the step runs."""
    while found := busy_processes():
        print("waiting for:", found, flush=True)
        time.sleep(30)
    flag = OUT / ".BUSY"
    guard.start(LIMIT_GB, clean_up=lambda: flag.unlink(missing_ok=True))
    flag.write_text(f"{step} pid {os.getpid()}\n")
    start = time.time()
    try:
        yield
    finally:
        flag.unlink(missing_ok=True)
        print(f"{step}: {time.time() - start:.0f} s", flush=True)


def chunks(n, size):
    return [(a, min(a + size, n)) for a in range(0, n, size)]


def parallel(func, jobs):
    """Run func(job) in several processes and keep the order of the results."""
    with ProcessPoolExecutor(WORKERS) as pool:
        yield from pool.map(func, jobs)
