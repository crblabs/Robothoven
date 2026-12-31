"""Memory guard of the data preparation. Every script that runs on the Mac starts with it.

  import guard
  guard.start(limit_gb=12)       first line of work

The limit counts this process and all its worker processes TOGETHER. The guard stops them all when:
- their memory passes `limit_gb`,
- the free memory of the Mac falls under 30%,
- the swap grows by more than 1 GB after the start,
- it cannot measure one of these.
Exit code 3 means that the guard stopped the run. `model/guard.py` does the same for one process that uses MLX.
"""

import ctypes
import os
import re
import signal
import subprocess
import sys
import threading
import time

MAC = sys.platform == "darwin"
peak_gb = 0.0


def footprint_gb(pid):
    """The "Memory" column of Activity Monitor for one process, or 0 if the process has ended."""
    try:
        if not MAC:
            with open(f"/proc/{pid}/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
        info = (ctypes.c_uint64 * 64)()  # rusage_info_v4 is smaller than this
        if not ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 4, ctypes.byref(info)):
            return info[9] / 1e9  # 16 bytes of uuid, then 7 fields, then ri_phys_footprint
        os.kill(pid, 0)  # raises ProcessLookupError if the process has ended
    except (FileNotFoundError, ProcessLookupError):
        return 0.0
    if pid in family():  # a zombie leaves the list below, a living process that we cannot measure stays
        raise OSError(f"no memory figure for process {pid}")
    return 0.0


def family():
    """This process and all its descendants, without those that have ended."""
    out = subprocess.run(["ps", "-Ao", "pid=,ppid=,stat="], capture_output=True, text=True, check=True).stdout
    children = {}
    for line in out.splitlines():
        pid, parent, state = line.split(None, 2)
        if not state.startswith("Z"):
            children.setdefault(int(parent), []).append(int(pid))
    found = [os.getpid()]
    for pid in found:  # the list grows while we read it
        found += children.get(pid, [])
    return found


def system():
    """Free memory in percent, and swap in use in GB."""
    if not MAC:
        return 100, 0.0

    def read(name):
        return subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=True).stdout

    used = re.search(r"used = ([\d.]+)M", read("vm.swapusage"))
    return int(read("kern.memorystatus_level")), float(used.group(1)) / 1000


def stop(reason, clean_up):
    print(f"guard: stopped, {reason}, peak {peak_gb:.1f} GB", flush=True)
    try:
        for pid in family()[1:]:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if clean_up:
            clean_up()
    finally:
        os._exit(3)


def start(limit_gb=12, clean_up=None):
    """`clean_up` runs before a forced stop, because a forced stop skips every `finally`."""
    free, swap0 = system()
    print(f"guard: limit {limit_gb} GB for all processes, free memory {free}%, swap {swap0:.1f} GB", flush=True)
    if free < 40:
        sys.exit("guard: not enough free memory to start")

    def watch():
        global peak_gb
        while True:
            reason = None
            try:
                total = sum(footprint_gb(pid) for pid in family())
                peak_gb = max(peak_gb, total)
                free, swap = system()
                if total > limit_gb:
                    reason = f"{total:.1f} GB used"
                elif free < 30 or swap > swap0 + 1:
                    reason = f"free memory {free}%, swap {swap:.1f} GB"
            except Exception as error:  # a blind guard is not a guard
                reason = f"cannot measure: {error}"
            if reason:
                stop(reason, clean_up)
            time.sleep(0.3)

    threading.Thread(target=watch, daemon=True).start()
