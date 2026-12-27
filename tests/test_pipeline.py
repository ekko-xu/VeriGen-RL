"""Run the actual CPU CLI, then challenge every link between inputs, policies and the report."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

from verigen_rl.eval.report_builder import ARMS, SMOKE, build_report
from verigen_rl.schemas.records import RunManifest, read_manifest
from verigen_rl.utils.seal import checksum, seal, verify

ROOT = Path(__file__).parents[1]


def invoke(directory: Path) -> str:
    env = {k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TMPDIR") if k in os.environ}
    return subprocess.check_output(
        [sys.executable, "scripts/run_smoke_e2e.py", "--out", str(directory)], cwd=ROOT, text=True, timeout=65, env=env
    )


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    root = tmp_path_factory.mktemp("cpu") / "one"
    output = invoke(root)
    assert "Sealed build-report" in output
    return root


def test_every_stage_is_idempotent(complete):
    manifests = sorted(complete.glob("*/manifest.json"))
    assert len(manifests) == 10
    before = [(checksum(p), p.stat().st_mtime_ns) for p in manifests]
    assert invoke(complete).count("Verified, skipping") == len(manifests)
    assert before == [(checksum(p), p.stat().st_mtime_ns) for p in manifests]
    assert read_manifest(complete / "run_manifest.json").mode == "synthetic_smoke"
    for path in manifests:
        m = verify(complete, path.parent.name, "synthetic_smoke")
        assert len(m["git_commit"]) == 40 and len(m["config_sha256"]) == 64
        assert m["wall_seconds"] > 0 and m["peak_vram_bytes"] == 0
        assert m["exit_status"] == 0
        with pytest.raises(FileExistsError):
            seal(path, m)


def test_complete_smoke_contract(complete):
    report = complete / "build-report"
    md = (report / "report.md").read_text()
    assert md.startswith("# " + SMOKE)
    assert md.count("## ") == md.count("\n---|")
    assert all(SMOKE in h for h in md.splitlines() if h.startswith("## "))
    assert len(list(report.glob("*.svg"))) == len(list(report.glob("*.png"))) == 4
    for svg in report.glob("*.svg"):
        assert SMOKE in "".join(ElementTree.parse(svg).getroot().itertext())
        assert svg.with_suffix(".png").stat().st_size > 1000
    s = json.loads((report / "statistics.json").read_bytes())
    assert s["mode"] == "synthetic_smoke"
    assert set(s["paired"]) == set(ARMS[:4])
    for cell in s["paired"].values():
        assert cell["accuracy"]["clusters"] == 4
        assert cell["accuracy"]["n_boot"] == 20_000
        assert 0 <= cell["slot0"]["p"] <= 1
    for name in ARMS:
        arm = s["arms"][name]
        assert arm["n"] == 64 and arm["audit"]["n"] == 4
        assert arm["audit"]["revised"]["n"] == (0 if name == "orm" else 4)
        assert set(arm["tts"]) == {"1", "2", "4", "8", "16"}
        assert arm["tts"]["16"]["weighted"]["vs_orm"]["clusters"] == 4
        assert arm["tts"]["16"]["top2"]["clusters"] == 2
        assert arm["tts"]["16"]["majority"]["clusters"] == 2
        assert arm["tts"]["1"]["bon"]["vs_first"]["p"] == 1


@pytest.mark.parametrize(
    "path,change",
    [
        ("arm4/run_manifest.json", "benchmark"),
        ("data/run_manifest.json", "benchmark"),
        ("arm0/manifest.json", "unrecognized"),
        ("arm2/manifest.json", "missing"),
        ("eval-all/rlvr_calib/predictions.jsonl", "bytes"),
        ("eval-all/orm/audits.jsonl", "bytes"),
        ("eval-all/pool_grading.json", "bytes"),
        ("eval-all/math_classes.json", "bytes"),
        ("eval-all/verdicts.jsonl", "bytes"),
        ("arm1/best.safetensors", "bytes"),
        ("data/split_audit.json", "bytes"),
        ("data/candidates.jsonl", "bytes"),
        ("data/ledger.sqlite", "bytes"),
        ("arm4/config.json", "bytes"),
        ("eval-all/manifest.json", "detach"),
    ],
)
def test_not_one_unverified_row_can_reach_a_report(complete, tmp_path, path, change):
    root = tmp_path / "tamper"
    shutil.copytree(complete, root, ignore=shutil.ignore_patterns(".progress", "build-report"))
    file = root / path
    if change == "missing":
        file.unlink()
    elif change == "bytes":
        with file.open("ab") as f:
            f.write(b" ")
    else:
        obj = json.loads(file.read_bytes())
        if change == "detach":
            obj["requires"] = {}
        else:
            obj["mode"] = change
        file.write_text(json.dumps(obj))
    with pytest.raises((ValueError, FileNotFoundError)):
        build_report(root, root / "untrusted")
    assert not (root / "untrusted/report.md").exists()


def test_wire_types_cannot_launder_smoke(complete, tmp_path):
    source = json.loads((complete / "arm0/run_manifest.json").read_bytes())
    source["mode"] = "benchmark"
    with pytest.raises(ValueError):
        RunManifest.model_validate_json(json.dumps(source))
    assert not (tmp_path / "manifest.json").exists()


def test_cli_partial_stage_does_not_claim_success(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from run_4090_pipeline import Pipeline, parse

    p = Pipeline(parse(["--run-dir", str(tmp_path / "run"), "--smoke", "prepare-data"]))
    real = p.dispatch

    def fail(stage, spec):
        raise RuntimeError("deliberate interruption")

    monkeypatch.setattr(p, "dispatch", fail)
    with pytest.raises(RuntimeError):
        p.stage("prepare-data")
    assert not (p.root / "prepare-data/manifest.json").exists()
    (failed,) = (p.root / ".state").glob("*.failed.json")
    assert json.loads(failed.read_bytes())["exit_status"] == 1
    monkeypatch.setattr(p, "dispatch", real)
    p.stage("prepare-data")
    p.code = "changed"
    with pytest.raises(ValueError, match="changed configuration"):
        p.stage("prepare-data")


def test_exports_forbid_unknown_generators_and_credentials(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from evaluate_pool import read_holdout
    from run_4090_pipeline import Pipeline, parse, provider

    with pytest.raises(ValueError, match="credential"):
        provider({"api_key": "placeholder"})
    with pytest.raises(ValueError, match="smoke"):
        Pipeline(parse(["--run-dir", str(tmp_path / "run"), "--smoke", "--fetch", "prepare-data"]))
    for name in ("keys", "pool", "process"):
        (tmp_path / f"{name}.jsonl").write_text("{}")
    (tmp_path / "manifest.json").write_text('{"mode":"synthetic_smoke"}')
    with pytest.raises(ValueError, match="snapshot"):
        read_holdout(tmp_path, [])


@pytest.mark.parametrize("stage,parent", [("sample-pool", "prepare-data"), ("distill-sft", "sample-pool")])
def test_changed_parent_configuration_blocks_before_request(complete, tmp_path, monkeypatch, stage, parent):
    """Use genuine smoke receipts, preserving all sealed files in the original run."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from run_4090_pipeline import Pipeline, parse

    root = tmp_path / "new"
    shutil.copytree(complete, root, ignore=shutil.ignore_patterns(stage, ".state", ".progress", "arm*", "eval-all", "build-report"))
    job = Pipeline(parse(["--run-dir", str(root), "--smoke", stage]))
    original = job.config

    def changed(name):
        spec = original(name)
        if name == parent:
            spec["providers" if name == "sample-pool" else "sources"] = "changed"
        return spec

    monkeypatch.setattr(job, "config", changed)
    monkeypatch.setattr(job, "dispatch", lambda *_: pytest.fail("dispatched with a mismatched parent"))
    with pytest.raises(ValueError, match="changed configuration"):
        job.stage(stage)
    assert not (root / ".state" / f"{stage}.json").exists()


def test_runtime_provenance_is_sealed_with_all_five_arms(complete):
    record = verify(complete, "eval-all", "synthetic_smoke")
    path = complete / "eval-all/runtime.json"
    runtime = json.loads(path.read_bytes())
    assert record["files"]["eval-all/runtime.json"] == checksum(path)
    assert runtime["backend"] == record["backend"]
    assert runtime["backend"]["backend"] == "hf"
    assert runtime["mode"] == "synthetic_smoke"
    assert set(runtime["arms"]) == set(ARMS)
    assert record["attempts_sha256"] == checksum(complete / ".state/eval-all-attempts.jsonl")
