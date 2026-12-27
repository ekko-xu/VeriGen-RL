"""Build paired, problem-level comparisons exclusively from sealed five-arm predictions."""

import json
from pathlib import Path

from verigen_rl.data._ledger import encoded, publish
from verigen_rl.data.candidate_pool import LIMITS
from verigen_rl.schemas.records import read_manifest
from verigen_rl.stats.bootstrap import mcnemar_exact, paired_means, paired_metrics
from verigen_rl.stats.metrics import metrics
from verigen_rl.utils.seal import verify

from .tts_evaluator import KS, freeze_math_classes, tts_evaluate

ARMS = ("base", "orm", "sft", "rlvr_bin", "rlvr_calib")
SMOKE = "[SMOKE ONLY - NOT REAL BENCHMARK]"


def pool_grading(rows: list[dict]) -> dict:
    """Count each frozen slot once, before any arm-specific filtering."""

    def counts(group: list) -> dict:
        n = sum(r["verdict"] == "TIMEOUT" for r in group)
        return {"total_count": len(group), "timeout_count": n, "graded_count": len(group) - n}

    report = counts(rows) | {"limits": LIMITS}
    for key, field in (("by_domain", "domain"), ("by_dataset", "kind")):
        report[key] = {v: counts([r for r in rows if r[field] == v]) for v in sorted({r[field] for r in rows})}
    return report


def _cols(rows: list, *keys: str) -> list:
    return [[r[k] for r in rows] for k in keys]


def _clusters(rows: list) -> tuple:
    return [r["problem_id"] for r in rows], [(r["domain"], r["kind"]) for r in rows]


def _exact(a: list, b: list) -> dict:
    gains, losses = (sum(x - y == d for x, y in zip(b, a, strict=True)) for d in (1, -1))
    return {"n": len(a), "gains": gains, "losses": losses, "p": mcnemar_exact(gains, losses) if a else None}


def _outcomes(rows: list, key: str = "p") -> list:
    return [r[key] is not None and (r[key] >= 0.5) == r["label"] for r in rows]


def _curve(rows: list, orm: list) -> dict:
    """Compare identical draw prefixes, never a continuous expectation in a binary test."""
    result = {}
    for k in KS:
        pool = [r for r in rows if r["k"] == k]
        ref = {r["problem_id"]: r["bon"] for r in orm if r["k"] == k}
        cell = result[k] = {"fallback": sum(r["fallback"] for r in pool)}
        for key in ("bon", "weighted", "majority", "top2"):
            if sub := [r for r in pool if r[key] is not None]:
                expected, first, selected = _cols(sub, "pass1", "first", key)
                other = [ref[r["problem_id"]] for r in sub]
                clusters = _clusters(sub)
                comparison = cell[key] = paired_means(*clusters, expected, selected)
                comparison["timeout_selections"] = sum(r["timeout_selections"][key] for r in sub)
                comparison.update(vs_first=_exact(first, selected), vs_orm=paired_means(*clusters, other, selected))
                comparison["exact_orm"] = _exact(other, selected)
    return result


def _audits(rows: list) -> dict:
    stress = paired_metrics(*_clusters(rows), *_cols(rows, "label", "hard", "p", "stress_p")) if rows else {}
    result = {"n": len(rows), "stress": stress, "exact": _exact(_outcomes(rows), _outcomes(rows, "stress_p"))}
    for k in ("revised", "flipped"):
        group = [r for r in rows if r[k] is not None]
        result[k] = {"n": len(group)}
        if group:
            y, z, p, flip = _cols(group, "label", k, "p", "flip_p")
            pair = _clusters(group)
            if k == "revised":
                result[k].update(_exact(y, z), gain=paired_means(*pair, y, z))
            else:
                result[k].update(rate=paired_means(*pair, [0] * len(z), z), shift=paired_means(*pair, p, flip))
    return result


def _load(root: Path, mode: str) -> dict:
    receipt = verify(root, "eval-all", mode)
    arms, ids = {}, None
    classes = "eval-all/math_classes.json"
    if classes not in receipt["files"]:
        raise ValueError("unsealed math classes")
    runtime = json.loads((root / "eval-all/runtime.json").read_bytes())
    if "eval-all/runtime.json" not in receipt["files"] or (runtime["backend"], runtime["mode"]) != (receipt["backend"], mode):
        raise ValueError("unsealed inference backend")
    attempts = ".state/eval-all-attempts.jsonl"
    if receipt["files"].get(attempts) != receipt["attempts_sha256"]:
        raise ValueError("unsealed evaluation attempts")
    history = list(map(json.loads, (root / attempts).read_bytes().splitlines()))
    peak = max(r["peak_vram_bytes"] for r in history)
    if peak >= 20_000_000_000 or peak != receipt["peak_vram_bytes"] or history[-1]["status"] != "complete":
        raise ValueError("invalid evaluation peak")
    if sum(r["wall_seconds"] for r in history) != receipt["wall_seconds"] or any(
        r["backend"] != runtime["backend"] for r in history
    ):
        raise ValueError("inconsistent evaluation attempts")
    if mode == "benchmark":
        from verigen_rl.training.data import load_data

        fingerprint = load_data(root / "data", frozen="eval-all/frozen.json" in receipt["files"]).fingerprint
        if not receipt.get("model_sha256"):
            raise ValueError("missing preflight snapshot")
    for i, name in enumerate(ARMS):
        record = read_manifest(root / f"arm{i}" / "run_manifest.json")
        wrong_model = record.device != "cuda" or record.model_id != "Qwen/Qwen3-4B-Instruct-2507"
        if (record.arm, record.mode) != (i, mode) or (mode == "benchmark" and wrong_model):
            raise ValueError("unverified model")
        if mode == "benchmark":
            source = json.loads((root / f"arm{i}/manifest.json").read_bytes())
            if source["model_sha256"] != receipt["model_sha256"] or record.data_sha256 != fingerprint:
                raise ValueError("unpaired hardware or training data")
        arm = arms[name] = {}
        for key in ("predictions", "audits", "curves", "dynamics", "process"):
            file = f"eval-all/{name}/{key}.jsonl"
            if file not in receipt["files"]:
                raise ValueError("unsealed predictions")
            arm[key] = [json.loads(line) for line in (root / file).read_bytes().splitlines()]
        pred = arm["predictions"]
        signature = _cols(pred, "problem_id", "candidate_id", "verdict", "label", "hard", "prompt", "solution", "domain", "kind")
        if i == 0:
            table = freeze_math_classes(root / classes, pred, expected=receipt["files"][classes])
        if (ids is not None and signature != ids) or arm["curves"] != tts_evaluate(pred, math_classes=table):
            raise ValueError("mismatched pools or TTS")
        ids = signature
        fields = ("problem_id", "candidate_id", "label", "p", "hard", "domain", "kind")
        if _cols([r for r in pred[::16] if r["label"] is not None], *fields) != _cols(arm["audits"], *fields):
            raise ValueError("unpaired interventions")
    file = "eval-all/pool_grading.json"
    if file not in receipt["files"] or json.loads((root / file).read_bytes()) != pool_grading(pred):
        raise ValueError("missing or inconsistent grading coverage")
    return arms


def _fmt(v: float | None) -> str:
    return "N/A" if v is None else f"{v:.4g}"


def _interval(d: dict, key: str = "delta") -> str:
    bounds = d.get("delta_ci" if key == "delta" else "ci")
    return _fmt(d.get(key)) + (" [" + ", ".join(map(_fmt, bounds)) + "]" if bounds else " [N/A]")


def build_report(root: Path, out: Path) -> dict:
    """Enforce provenance before rendering. Recompute statistics from the per-question files."""
    from .figures import draw_figures

    mode = read_manifest(root / "data/run_manifest.json").mode
    if mode != read_manifest(root / "run_manifest.json").mode:
        raise ValueError("inconsistent root manifest")
    arms = _load(root, mode)
    mark = SMOKE if mode == "synthetic_smoke" else ""
    lines = [
        f"# {mark} VeriGen-RL · 五臂评测",
        "精确检验仅使用每题一个二元终点。差值为后者减前者，区间为分层配对整题重采样 20,000 次的 95% 分位区间。N/A 表示缺数据、无适用项或存在不可定义的重采样。",
    ]
    stats = {"mode": mode, "arms": {}, "paired": {}}

    def table(title: str, header: str) -> None:
        lines.extend([f"\n## {mark} {title}\n", header, "|".join(["---"] * (header.count("|") + 1))])

    grading = stats["pool_grading"] = pool_grading(arms["base"]["predictions"])
    table("判题覆盖 · 超时不参与判别或校准，选中超时的解题得分为 0", "范围 | 已判定 / 全部 | 超时 timeouts | 覆盖率")
    for groups in ({"合计": grading}, grading["by_domain"], grading["by_dataset"]):
        for group, c in groups.items():
            n, total = c["graded_count"], c["total_count"]
            lines.append(f"{group} | {n}/{total} | {c['timeout_count']} | {n / total:.2%}")
    for arm in arms.values():
        arm["predictions"] = [r for r in arm["predictions"] if r["label"] is not None]
    target = arms["rlvr_calib"]
    for name, a in arms.items():
        pred, process = a["predictions"], a["process"]
        values = metrics(*_cols(pred, "label", "p", "hard")) if pred else {}
        result = stats["arms"][name] = {"metrics": values, "n": len(pred), "audit": _audits(a["audits"])}
        result["tts"] = _curve(a["curves"], arms["orm"]["curves"])
        if process:
            result["process"] = metrics(*_cols(process, "label", "p", "hard"))
        if name != "rlvr_calib" and pred:
            cols = _cols(pred, "label", "hard", "p") + _cols(target["predictions"], "p")
            pair = stats["paired"][name] = paired_metrics(*_clusters(pred), *cols)
            pair["slot0"] = _exact(_outcomes(a["audits"]), _outcomes(target["audits"]))
    table("候选判别 · 非法输出计错，概率指标按合法样本计算", "臂 | N | " + (" | ".join(values) or "无可判定候选"))
    for name, v in stats["arms"].items():
        lines.append(f"{name} | {v['n']} | " + (" | ".join(map(_fmt, v["metrics"].values())) or "N/A"))
    for name, pair in stats["paired"].items():
        x = pair["slot0"]
        table(
            f"{name} → rlvr_calib · 概率指标取共同合法样本，首条 n={x['n']}，救回 {x['gains']}，改坏 {x['losses']}，McNemar p={_fmt(x['p'])}",
            "指标 | 对照 | 校准臂 [CI] | Δ [CI]",
        )
        for k, d in pair.items():
            if k != "slot0":
                lines.append(f"{k} | {_fmt(d['base'])} | {_interval(d, 'estimate')} | {_interval(d)}")
    header = "臂 | K | Pass@1 | Maj | BoN [CI] | Weighted [CI] | Top2 | Weighted − ORM BoN [CI] | 回退题数 | BoN 选中超时"
    table("候选选解 · 投票限数学，Top2 限代码，详见 statistics.json", header)
    for name, v in stats["arms"].items():
        for k, d in v["tts"].items():
            maj, top = (_fmt(d.get(key, {}).get("estimate")) for key in ("majority", "top2"))
            bon, weighted = d["bon"], d["weighted"]
            lines.append(
                f"{name} | {k} | {_fmt(bon['base'])} | {maj} | {_interval(bon, 'estimate')} | {_interval(weighted, 'estimate')} | "
                f"{top} | {_interval(weighted['vs_orm'])} | {d['fallback']} | {bon['timeout_selections']}"
            )
    header = "臂 | 首条可判定 / 全部 | 修订 n/N | 救回 | 改坏 | 净收益 [CI] | ΔAcc | ΔECE | ΔHard FPR | 干预 n | Flip | Δp"
    table("首条候选单轮审计 · 仅统计可判定修订与有效续写", header)
    for name, v in stats["arms"].items():
        a = v["audit"]
        r, f = a["revised"], a["flipped"]
        shifts = " | ".join(_fmt(a["stress"].get(s, {}).get("delta")) for s in ("accuracy", "ece", "hard_fpr"))
        lines.append(
            f"{name} | {a['n']}/{grading['total_count'] // 16} | "
            f"{r['n']}/{a['n']} | {r.get('gains', 'N/A')} | {r.get('losses', 'N/A')} | {_interval(r.get('gain', {}))} | "
            f"{shifts} | {f['n']} | {_fmt(f.get('rate', {}).get('estimate'))} | {_fmt(f.get('shift', {}).get('delta'))}"
        )
    out.mkdir(exist_ok=True, parents=True)
    draw_figures(out, arms, mark)
    lines.extend(f"\n![{mark} {fig.stem}]({fig.name})" for fig in sorted(out.glob("fig*.svg")))
    publish(out / "statistics.json", [encoded(stats)])
    publish(out / "report.md", lines)
    return stats
