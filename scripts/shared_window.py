"""SHARED guard for the GPU owner process. No SSH, job control or foreign PID signals."""

import fcntl
import os
import signal
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo

_LEASE: tuple[int, str, str, int] | None = None
SHANGHAI = ZoneInfo("Asia/Shanghai")


def is_shared() -> bool:
    """The actual host is protected even without the CLI flag."""
    return any(s in socket.gethostname().lower() for s in ("shared-host.example", "examplenode"))


def _remaining(now: datetime) -> float:
    local = now.astimezone(SHANGHAI)
    left = (local.replace(hour=5, minute=55, second=0, microsecond=0) - local).total_seconds()
    if left <= 0:
        raise RuntimeError("shared outside Shanghai 00:00–05:55 window")
    return left


def _idle_uuid(index: str) -> str:
    def query(kind: str, fields: str) -> str:
        return subprocess.check_output(
            ["nvidia-smi", "-i", index, f"--query-{kind}={fields}", "--format=csv,noheader,nounits"], timeout=5, text=True
        ).strip()

    raw = query("gpu", "index,uuid,name,memory.used,utilization.gpu")
    physical, uuid, name, used, utilization = (x.strip() for x in raw.split(","))
    if physical != index or not name.endswith("RTX 4090") or uuid != f"GPU-{UUID(uuid.removeprefix('GPU-'))}":
        raise RuntimeError("unexpected physical GPU")
    if not (0 <= int(used) < 256 and int(utilization) == 0) or query("compute-apps", "pid"):
        raise RuntimeError(f"GPU {index} is occupied")
    return uuid


def ensure_window() -> str:
    """Acquire one process-local lease before CUDA initialization and return its physical UUID.

    ITIMER_REAL uses the default kernel action, including while Python is in native code.
    The advisory lock serializes this user's competing launches, not other lab members.
    """
    global _LEASE
    index = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if index not in {"2", "3"} or os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID") != "PCI_BUS_ID":
        raise RuntimeError("shared requires a single visible GPU 2 or 3 and PCI_BUS_ID ordering")
    if sys.platform != "linux" or sys.implementation.name != "cpython":
        raise RuntimeError("shared requires Linux CPython")
    now = datetime.now(SHANGHAI)
    left = _remaining(now)
    if is_shared() and (not os.getenv("VERIGEN_SHARED_UUID") or os.getenv("VERIGEN_SHARED_DAY") != now.date().isoformat()):
        raise RuntimeError("use today's midnight shared_night.py controller")
    alarm, _ = signal.getitimer(signal.ITIMER_REAL)
    if signal.getsignal(signal.SIGALRM) != signal.SIG_DFL:
        raise RuntimeError("reserved SIGALRM unavailable")
    if _LEASE is not None:
        pid, device, uuid, _ = _LEASE
        if pid != os.getpid() or device != index or not 0 < alarm <= left + 1:
            raise RuntimeError("changed device, process, or deadline")
        return uuid
    if alarm:
        raise RuntimeError("process already has a timer")
    folder = Path.home() / ".cache" / "accelerator-locks"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(folder / f"shared-gpu{index}.lock", os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            uuid = _idle_uuid(index)
        except (ValueError, subprocess.SubprocessError, OSError) as e:
            raise RuntimeError("cannot verify physical GPU ownership") from e
        if os.getenv("VERIGEN_SHARED_UUID", uuid) != uuid:
            raise RuntimeError("physical GPU changed after midnight selection")
        left = _remaining(datetime.now(SHANGHAI))
        signal.setitimer(signal.ITIMER_REAL, left)
        _LEASE = (os.getpid(), index, uuid, fd)
    finally:
        if _LEASE is None:
            os.close(fd)
    return uuid
