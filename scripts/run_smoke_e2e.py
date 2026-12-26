"""Offline CPU smoke. Exercises the same stages and stage receipts as the GPU CLI."""

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.umask(0o077)
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
start = time.monotonic()


def main() -> None:
    from run_4090_pipeline import PREP, Pipeline, parse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/smoke-e2e"))
    args = parser.parse_args()
    pipeline = Pipeline(parse(["--run-dir", str(args.out), "--smoke", "prepare-data"]))
    pipeline.execute([*PREP, "arm1", "arm2", "arm3", "arm4", "eval-all", "build-report"])
    report = args.out / "build-report"
    for num in range(1, 5):
        (svg,) = report.glob(f"fig{num}_*.svg")
        ET.parse(svg)
        if not svg.with_suffix(".png").read_bytes().startswith(b"\x89PNG") or "SMOKE ONLY" not in svg.read_text():
            raise RuntimeError("missing preview or watermark")
    elapsed = time.monotonic() - start
    print(json.dumps({"mode": "synthetic_smoke", "elapsed_seconds": elapsed, "report": str(report / "report.md")}), flush=True)
    if elapsed > 60:
        raise TimeoutError("CPU end-to-end smoke exceeded 60 s")


if __name__ == "__main__":
    main()
