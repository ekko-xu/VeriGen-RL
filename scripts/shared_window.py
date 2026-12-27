"""SHARED guard for the GPU owner process. No SSH, job control or foreign PID signals."""

import ctypes
import fcntl
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo

_LEASE: tuple[int, str, str, int] | None = None
_DAYTIME: tuple[int, Path, float] | None = None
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


def authorize_daytime(max_hours: float, root: Path) -> None:
    """Explicit, single-use authorization by the frozen evaluator. An inherited flag cannot grant a lease."""
    global _DAYTIME
    if not is_shared() or sys.platform != "linux" or _LEASE is not None or _DAYTIME is not None:
        raise RuntimeError("daytime evaluation requires a fresh process on shared")
    if max_hours is None or not 0 < max_hours <= 8:
        raise ValueError("daytime duration must be positive and at most eight hours")
    _DAYTIME = (os.getpid(), root, time.monotonic() + max_hours * 3600)
    os.environ["VERIGEN_SHARED_DAYTIME"] = "1"


def _budget(now: datetime) -> float:
    if _DAYTIME is None:
        return _remaining(now)
    pid, root, deadline = _DAYTIME
    if pid != os.getpid() or os.getenv("VERIGEN_SHARED_DAYTIME") != "1":
        raise RuntimeError("invalid daytime authorization")
    if shutil.disk_usage(root).free <= 100 * 2**30:
        raise RuntimeError("daytime evaluation needs more than 100 GiB free")
    left = deadline - time.monotonic()
    if left <= 0:
        raise RuntimeError("daytime authorization expired")
    return left


def protect_worker() -> None:
    """Arm the same Linux monotonic deadline and terminate this child if its lease owner dies."""
    deadline = os.getenv("VERIGEN_SHARED_DEADLINE")
    owner = os.getenv("VERIGEN_SHARED_OWNER")
    if deadline is None and owner is None and not is_shared():
        return
    if sys.platform != "linux" or not owner or not deadline:
        raise RuntimeError("missing shared worker lease")
    device = os.getenv("CUDA_VISIBLE_DEVICES")
    if (
        device not in {"2", "3"}
        or device != os.getenv("VERIGEN_SHARED_DEVICE")
        or os.getenv("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
        or not os.getenv("VERIGEN_SHARED_UUID")
    ):
        raise RuntimeError("worker GPU differs from lease")
    # PR_SET_PDEATHSIG, then verify the parent again to close the startup race.
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(owner):
        raise RuntimeError("cannot bind worker to GPU lease owner")
    left = float(deadline) - time.monotonic()
    if not 0 < left <= 8 * 3600:
        raise RuntimeError("invalid worker deadline")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    signal.setitimer(signal.ITIMER_REAL, left)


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
    left = _budget(now)
    if (
        _DAYTIME is None
        and is_shared()
        and (not os.getenv("VERIGEN_SHARED_UUID") or os.getenv("VERIGEN_SHARED_DAY") != now.date().isoformat())
    ):
        raise RuntimeError("use today's midnight shared_night.py controller")
    alarm, _ = signal.getitimer(signal.ITIMER_REAL)
    if signal.getsignal(signal.SIGALRM) != signal.SIG_DFL or signal.SIGALRM in signal.pthread_sigmask(signal.SIG_BLOCK, set()):
        raise RuntimeError("reserved SIGALRM unavailable")
    if _LEASE is not None:
        pid, device, uuid, _ = _LEASE
        if pid != os.getpid() or device != index or uuid != os.getenv("VERIGEN_SHARED_UUID") or not 0 < alarm <= left + 1:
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
            raise RuntimeError("physical GPU changed after selection")
        started = time.monotonic()
        left = _budget(datetime.now(SHANGHAI))
        signal.setitimer(signal.ITIMER_REAL, left)
        os.environ.update(
            VERIGEN_SHARED_UUID=uuid,
            VERIGEN_SHARED_DEVICE=index,
            VERIGEN_SHARED_OWNER=str(os.getpid()),
            VERIGEN_SHARED_DEADLINE=str(started + left),
        )
        _LEASE = (os.getpid(), index, uuid, fd)
    finally:
        if _LEASE is None:
            os.close(fd)
    return uuid
