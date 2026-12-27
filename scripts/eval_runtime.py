"""Peak memory watchdog and cumulative evaluation accounting under the pipeline lock."""

import json
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from threading import Event, Thread

from verigen_rl.data._ledger import encoded, publish

if __package__:
    from .preflight_4090 import LIMIT
else:
    from preflight_4090 import LIMIT


def process_bytes(uuid: str) -> int:
    """Count the entire lease, including CUDA contexts, allocator pools and the inference child."""
    import psutil

    output = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True, timeout=5
    )
    usage = 0
    for line in output.splitlines():
        pid, mib = map(int, line.split(","))
        if pid != os.getpid():
            try:
                if os.getpid() not in {p.pid for p in psutil.Process(pid).parents()}:
                    raise RuntimeError("foreign GPU process, releasing our lease")
            except psutil.NoSuchProcess:
                pass  # A worker may have exited after the sample.
        if mib < 0:
            raise RuntimeError("unknown GPU usage")
        usage += mib * 2**20
    return usage


class PeakMonitor:
    """Fail closed on an unreadable device or a breach, including during synchronous generation."""

    def __init__(self, hardware: dict | None, root: Path, checkpoint=None):
        self.device = hardware and "GPU-" + hardware["gpu_uuid"].removeprefix("GPU-")
        self.root, self.checkpoint = root, checkpoint
        self.reserved = self.smi = self.samples = 0
        self.stopped, self.error = Event(), None
        self.thread = Thread(target=self._watch, daemon=True)

    @property
    def peak(self) -> int:
        return max(self.smi, self.reserved)

    def reserve(self, value: int) -> None:
        """Called by the client on every worker response, including initialization."""
        self.reserved = max(self.reserved, value)
        if self.peak >= LIMIT:
            raise RuntimeError("20 GB safety margin exceeded")

    def check(self) -> None:
        if self.error:
            raise RuntimeError("GPU monitoring failed") from self.error
        if self.device:
            import torch

            self.reserve(torch.cuda.max_memory_reserved())

    def _sample(self) -> None:
        self.smi = max(self.smi, process_bytes(self.device))
        self.samples += 1
        self.check()
        if os.getenv("VERIGEN_SHARED_DAYTIME") == "1" and shutil.disk_usage(self.root).free <= 100 * 2**30:
            raise RuntimeError("daytime disk reserve depleted")

    def _watch(self) -> None:
        try:
            while not self.stopped.wait(0.25):
                self._sample()
                if self.checkpoint and self.samples % 20 == 0:
                    self.checkpoint()
        except Exception as exc:  # noqa: BLE001 - every watchdog fault must stop the owner
            self.error = exc
            # Interrupt only this lease owner. Its child also has a Linux parent-death signal.
            os.kill(os.getpid(), signal.SIGTERM)

    def _interrupt(self, *_):
        self.check()
        raise InterruptedError("evaluation terminated")

    def __enter__(self):
        if self.device:
            self._sample()
            self.handler = signal.signal(signal.SIGTERM, self._interrupt)
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.device:
            self.stopped.set()
            self.thread.join()
            signal.signal(signal.SIGTERM, self.handler)
            self._sample()
            if not self.smi:
                raise RuntimeError("missing external GPU memory evidence")

    def metrics(self) -> dict:
        return {
            "peak_vram_bytes": self.peak,
            "peak_reserved_bytes": self.reserved,
            "peak_process_bytes": self.smi,
            "samples": self.samples,
        }


class Attempts:
    """Persist one row per attempt, including failures. Never certify an unseen or over-limit peak."""

    def __init__(self, root: Path, backend: dict, hardware: dict | None, started_at: str, start: float):
        self.path = root / ".state/eval-all-attempts.jsonl"
        self.prior = list(map(json.loads, self.path.read_bytes().splitlines())) if self.path.exists() else []
        self.start, self.started_at, self.backend = start, started_at, backend
        self.monitor = PeakMonitor(hardware, root, self.snapshot)
        for row in self.prior:
            wall, peak = row["wall_seconds"], row["peak_vram_bytes"]
            if not math.isfinite(wall) or wall < 0 or type(peak) is not int or not 0 <= peak < LIMIT:
                raise RuntimeError("invalid previous attempt or 20 GB safety margin exceeded")
            if row["backend"] != backend or row["status"] not in ("failed", "complete"):
                raise ValueError("different backend or incomplete memory evidence")
        self.snapshot()

    def snapshot(self, status: str = "running") -> dict:
        row = self.monitor.metrics() | {
            "started_at": self.started_at,
            "backend": self.backend,
            "wall_seconds": time.monotonic() - self.start,
            "status": status,
        }
        records = [*self.prior, row]
        publish(self.path, map(encoded, records))
        return {
            "started_at": records[0]["started_at"],
            "wall_seconds": sum(r["wall_seconds"] for r in records),
            "peak_vram_bytes": max(r["peak_vram_bytes"] for r in records),
            "attempts": len(records),
        }
