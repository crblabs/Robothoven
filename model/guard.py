"""Memory guard. Every run on this Mac starts with it, because a run without a limit crashed the Mac.

  import guard
  guard.start(limit_gb=12)       first line of work, before any model or data is loaded

It stops this process, and only this process, when:
- its own memory passes `limit_gb` (the process footprint, which includes what MLX keeps for reuse),
- the free memory of the Mac falls under 30%,
- the swap grows by more than 1 GB after the start.
Exit code 3 means that the guard stopped the run.
"""
import ctypes
import os
import re
import subprocess
import sys
import threading
import time

import mlx.core as mx

peak = {"process_gb": 0.0, "mlx_gb": 0.0}


def footprint_gb():
    """The "Memory" column of Activity Monitor: it counts GPU buffers and swapped pages."""
    if sys.platform != "darwin":
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    info = (ctypes.c_uint64 * 64)()                       # rusage_info_v4 is smaller than this
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)):
        raise OSError("proc_pid_rusage failed")
    return info[9] / 1e9                                  # 16 bytes of uuid, then 7 fields, then ri_phys_footprint


def system():
    """Free memory in percent, and swap in use in GB."""
    if sys.platform != "darwin":
        return 100, 0.0
    read = lambda name: subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=True).stdout
    used = re.search(r"used = ([\d.]+)M", read("vm.swapusage"))
    return int(read("kern.memorystatus_level")), float(used.group(1)) / 1000


def start(limit_gb=12, cache_gb=1):
    mx.set_cache_limit(int(cache_gb * 1e9))
    mx.set_memory_limit(int(limit_gb * 1e9))
    free, swap0 = system()
    print(f"guard: limit {limit_gb} GB, free memory {free}%, swap {swap0:.1f} GB", flush=True)
    if free < 40:
        sys.exit("guard: not enough free memory to start")

    def watch():
        tick = 0
        while True:
            try:
                mlx = (mx.get_active_memory() + mx.get_cache_memory()) / 1e9
                own = footprint_gb()
                peak["process_gb"], peak["mlx_gb"] = max(peak["process_gb"], own), max(peak["mlx_gb"], mlx)
                reason = f"{max(own, mlx):.1f} GB used" if max(own, mlx) > limit_gb else None
                if tick % 10 == 0:                        # every 2 seconds
                    free, swap = system()
                    if free < 30 or swap > swap0 + 1:
                        reason = f"free memory {free}%, swap {swap:.1f} GB"
            except Exception as error:                    # a blind guard is not a guard
                reason = f"cannot measure: {error}"
            if reason:
                print(f"guard: stopped, {reason}, peak {peak}", flush=True)
                os._exit(3)
            tick += 1
            time.sleep(0.2)

    threading.Thread(target=watch, daemon=True).start()


def report():
    return f"process {peak['process_gb']:.1f} GB at most, MLX {peak['mlx_gb']:.1f} GB with its reserve"
