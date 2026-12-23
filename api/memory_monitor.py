"""Lightweight cross-platform RSS memory measurement for Render (Linux) and Windows."""

from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)


def get_process_memory_mb() -> tuple[float | None, float | None]:
    """Return (current_rss_mb, peak_rss_mb) using OS counters without external dependencies."""
    try:
        if sys.platform.startswith("linux"):
            rss_kb: int | None = None
            hwm_kb: int | None = None
            with open("/proc/self/status", "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("VmRSS:"):
                        rss_kb = int(line.split()[1])
                    elif line.startswith("VmHWM:"):
                        hwm_kb = int(line.split()[1])
            if rss_kb is not None:
                cur_mb = round(rss_kb / 1024.0, 1)
                peak_mb = round((hwm_kb if hwm_kb is not None else rss_kb) / 1024.0, 1)
                return cur_mb, peak_mb

        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PMC),
                wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                cur_mb = round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
                peak_mb = round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 1)
                return cur_mb, peak_mb

        import resource  # POSIX fallback (macOS / Linux)

        usage = resource.getrusage(resource.RUSAGE_SELF)
        div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        peak = round(usage.ru_maxrss / div, 1)
        return peak, peak
    except Exception:
        return None, None


def log_memory_stage(stage: str, *, extra: str = "") -> tuple[float | None, float | None]:
    """Log current and peak RSS memory at a pipeline stage for Render/local diagnostics."""
    cur_mb, peak_mb = get_process_memory_mb()
    if cur_mb is not None:
        suffix = f" ({extra})" if extra else ""
        logger.info("[mem:%s] rss=%.1fMB peak=%.1fMB%s", stage, cur_mb, peak_mb or cur_mb, suffix)
    return cur_mb, peak_mb

