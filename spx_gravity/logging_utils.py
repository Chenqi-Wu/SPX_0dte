"""Tee logging: mirror stdout to both the terminal and a timestamped log file."""
import os as _os
import sys

from .config import PROJECT_ROOT

class _TeeStream:
    def __init__(self, logfile_obj):
        self._orig = sys.__stdout__
        self._log  = logfile_obj
    def write(self, data):
        self._orig.write(data); self._orig.flush()
        self._log.write(data);  self._log.flush()
    def flush(self):
        self._orig.flush(); self._log.flush()
    def isatty(self):   return False
    def fileno(self):   return self._orig.fileno()

def setup_logging(mode: str, date: str) -> str:
    import datetime as _dt
    log_dir  = _os.path.join(str(PROJECT_ROOT), "logs")
    _os.makedirs(log_dir, exist_ok=True)
    ts       = _dt.datetime.now().strftime("%H%M%S")
    log_path = _os.path.join(log_dir, f"spx_gravity_{mode}_{date}_{ts}.log")
    log_fh   = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(log_fh)
    print(f"[LOG] log file: {log_path}")
    return log_path
