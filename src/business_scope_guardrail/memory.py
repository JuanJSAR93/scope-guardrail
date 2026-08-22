import os
import sys
import gc
import psutil

def get_process_rss_mb() -> float:
    """Return process Resident Set Size in megabytes."""
    try:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0

def trim_process_memory() -> None:
    """
    Force Python garbage collection and request the OS allocator
    to release unused heap pages back to the system.
    """
    gc.collect()
    
    # Linux glibc malloc_trim
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass
    # Windows working set trim
    elif sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetProcessWorkingSetSize(-1, -1, -1)
        except Exception:
            pass
