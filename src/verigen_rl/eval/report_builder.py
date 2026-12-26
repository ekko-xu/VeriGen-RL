"""Build paired, problem-level comparisons exclusively from sealed five-arm predictions."""

import json
from pathlib import Path

from verigen_rl.data._ledger import encoded, publish
from verigen_rl.schemas.records import read_manifest
from verigen_rl.stats.bootstrap import mcnemar_exact, paired_means, paired_metrics
from verigen_rl.stats.metrics import metrics
from verigen_rl.utils.seal import verify

from .tts_evaluator import KS, tts_evaluate

ARMS = ("base", "orm", "sft", "rlvr_bin", "rlvr_calib")
SMOKE = "[SMOKE ONLY - NOT REAL BENCHMARK]"


def _cols(rows: list, *keys: str) -> list:
    return [[r[k] for r in rows] for k in keys]


def _clusters(rows: list) -> tuple:
    return [r["problem_id"] for r in rows], [(r["domain"], r["kind"]) for r in rows]


def _exact(a: list, b: list) -> dict:
    gains, losses = (sum(x - y == d for x, y in zip(b, a, strict=True)) for d in (1, -1))
    return {"gains": gains, "losses": losses, "p": mcnemar_exact(gains, losses)}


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
            sub = [r for r in pool if r[key] is not None]
            if sub:
                expected, first, selected = _cols(sub, "pass1", "first", key)
                other = [ref[r["problem_id"]] for r in sub]
                cell[key] = paired_means(*_clusters(sub), expected, selected) | {
                    "vs_first": _exact(first, selected),
                    "vs_orm": paired_means(*_clusters(sub), other, selected),
                    "exact_orm": _exact(other, selected),
                }
    return result


def _audits(rows: list) -> dict:
    stress = paired_metrics(*_clusters(rows), *_cols(rows, "label", "hard", "p", "stress_p"))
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
    if mode == "benchmark":
        from verigen_rl.training.data import load_data

        fingerprint = load_data(root / "data").fingerprint
        if not receipt.get("model_sha256"):
            raise ValueError("missing preflight snapshot")
    for i, name in enumerate(ARMS):
        record = read_manifest(root / f"arm{i}" / "run_manifest.json")
        if (record.arm, record.mode) != (i, mode) or (
            mode == "benchmark" and (record.device != "cuda" or record.model_id != "Qwen/Qwen3-4B-Instruct-2507")
        ):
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
        signature = _cols(pred, "problem_id", "candidate_id", "label", "hard", "prompt", "solution", "domain", "kind")
        if (ids is not None and signature != ids) or arm["curves"] != tts_evaluate(pred):
            raise ValueError("mismatched pools or TTS")
        ids = signature
        fields = ("problem_id", "candidate_id", "label", "p", "hard", "domain", "kind")
        if _cols(pred[::16], *fields) != _cols(arm["audits"], *fields):
            raise ValueError("unpaired interventions")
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

    target = arms["rlvr_calib"]["predictions"]
    for name, a in arms.items():
        pred, process = a["predictions"], a["process"]
        values = metrics(*_cols(pred, "label", "p", "hard"))
        result = stats["arms"][name] = {
            "metrics": values,
            "n": len(pred),
            "audit": _audits(a["audits"]),
            "tts": _curve(a["curves"], arms["orm"]["curves"]),
        }
        if process:
            result["process"] = metrics(*_cols(process, "label", "p", "hard"))
        if name != "rlvr_calib":
            stats["paired"][name] = paired_metrics(*_clusters(pred), *_cols(pred, "label", "hard", "p"), *_cols(target, "p")) | {
                "slot0": _exact(_outcomes(pred[::16]), _outcomes(target[::16]))
            }
    table("候选判别 · 非法输出计错，概率指标按合法样本计算", "臂 | N | " + " | ".join(values))
    for name, v in stats["arms"].items():
        lines.append(f"{name} | {v['n']} | " + " | ".join(map(_fmt, v["metrics"].values())))
    for name, pair in stats["paired"].items():
        x = pair["slot0"]
        table(
            f"{name} → rlvr_calib · 概率指标取共同合法样本，首条判别救回 {x['gains']}，改坏 {x['losses']}，McNemar p={_fmt(x['p'])}",
            "指标 | 对照 | 校准臂 [CI] | Δ [CI]",
        )
        lines.extend(
            f"{k} | {_fmt(d['base'])} | {_interval(d, 'estimate')} | {_interval(d)}" for k, d in pair.items() if k != "slot0"
        )
    table(
        "候选选解 · 投票限数学，Top2 限代码，完整区间与精确检验见 statistics.json",
        "臂 | K | Pass@1 | Maj | BoN [CI] | Weighted [CI] | Top2 | Weighted − ORM BoN [CI] | 回退题数",
    )
    for name, v in stats["arms"].items():
        for k, d in v["tts"].items():
            lines.append(
                " | ".join(
                    [
                        name,
                        str(k),
                        _fmt(d["bon"]["base"]),
                        _fmt(d.get("majority", {}).get("estimate")),
                        _interval(d["bon"], "estimate"),
                        _interval(d["weighted"], "estimate"),
                        _fmt(d.get("top2", {}).get("estimate")),
                        _interval(d["weighted"]["vs_orm"]),
                        str(d["fallback"]),
                    ]
                )
            )
    table(
        "首条候选单轮审计 · 仅统计可判定修订与有效续写",
        "臂 | 修订 n/N | 救回 | 改坏 | 净收益 [CI] | ΔAcc | ΔECE | ΔHard FPR | 干预 n | Flip | Δp",
    )
    for name, v in stats["arms"].items():
        a = v["audit"]
        r, f = a["revised"], a["flipped"]
        lines.append(
            " | ".join(
                [
                    name,
                    f"{r['n']}/{a['n']}",
                    str(r.get("gains", "N/A")),
                    str(r.get("losses", "N/A")),
                    _interval(r.get("gain", {})),
                    *[_fmt(a["stress"][s]["delta"]) for s in ("accuracy", "ece", "hard_fpr")],
                    str(f["n"]),
                    _fmt(f.get("rate", {}).get("estimate")),
                    _fmt(f.get("shift", {}).get("delta")),
                ]
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    draw_figures(out, arms, mark)
    lines.extend(f"\n![{mark} {fig.stem}]({fig.name})" for fig in sorted(out.glob("fig*.svg")))
    publish(out / "statistics.json", [encoded(stats)])
    publish(out / "report.md", lines)
    return stats
