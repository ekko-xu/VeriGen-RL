"""Deterministic, headless diagnostic figures from audited per-example data."""

from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .tts_evaluator import KS

_ARMS = ("base", "orm", "sft", "rlvr_bin", "rlvr_calib")
_NAMES = ("Base-Judge", "Scalar-ORM", "SFT-GenRM", "RLVR-Bin", "RLVR-Calib")
_COLORS = ("#566C83", "#0072B2", "#7E51A0", "#D55E00", "#008567")
_STYLE = [
    {"color": c, "label": n, "marker": m, "ms": 8 - i, "lw": 1.6, "mfc": "none", "mew": 1.2}
    for i, (c, n, m) in enumerate(zip(_COLORS, _NAMES, "os^DP", strict=True))
]


def _mean(values) -> float:
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else np.nan


def _bars(ax, values: list[float]) -> None:
    """Missing estimates retain their own slot and have no bar."""
    ax.barh(_NAMES, values, color=_COLORS, height=0.58)
    ax.set_ylim(4.6, -0.6)
    ax.margins(x=0.26)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    if not np.nan_to_num(values).any():
        ax.set_xlim(0, 1)
    for row, value in enumerate(values):
        x, label = (value, f"{value:.1%}") if np.isfinite(value) else (0, "N/A")
        dx, align = (5, "left") if x >= 0 else (-5, "right")
        ax.annotate(label, (x, row), (dx, 0), textcoords="offset points", ha=align, va="center")


@mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "verigen", "text.color": "#17324A"})
def draw_figures(out: Path, arms: dict[str, dict], watermark: str) -> None:
    """Draw empirical rates, conditional interventions and raw, unsmoothed training logs."""
    out.mkdir(parents=True, exist_ok=True)
    data = [arms[k] for k in _ARMS]

    @contextmanager
    def page(name: str, titles: list[str], legend: int = 5):
        rows = len(titles) // 2
        fig = Figure(figsize=(10.8, 3.35 * rows + 1.2))
        FigureCanvasAgg(fig)
        axes = fig.subplots(rows, 2, squeeze=False).ravel()
        edges = {"left": 0.08 if legend else 0.12, "bottom": (0.22 if legend else 0.12) / rows}
        fig.subplots_adjust(**edges, right=0.97, top=1 - 0.19 / rows, wspace=0.41, hspace=0.53)
        for ax, title in zip(axes, titles, strict=True):
            ax.set_title(title, loc="left", fontweight="bold", pad=10)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E1E9EF")
            ax.tick_params(length=0, pad=7, colors="#445A70")
        if legend:
            handles = [Line2D([], [], **s) for s in _STYLE[-legend:]]
            fig.legend(handles=handles, loc="lower center", ncols=legend, frameon=False)
        if watermark:
            fig.suptitle(watermark, weight="bold", color="#A53224", backgroundcolor="#FFEAE3")
        yield axes
        for ax in axes:
            if ax.lines and not np.isfinite(ax.dataLim.y0):
                ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
                ax.text(0.5, 0.5, "N/A", ha="center", transform=ax.transAxes)
        fig.savefig(out / f"{name}.svg", metadata={"Date": None})
        fig.savefig(out / f"{name}.png", dpi=300)

    with page("fig1_calibration_reliability", ["Observed vs predicted pass rate", "ECE  ·  15 bins"]) as (ax, bar):
        ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel="Mean predicted P(PASS)", ylabel="Observed rate")
        ece = []
        for arm, style in zip(data, _STYLE, strict=True):
            bins = np.zeros((15, 3))
            for r in arm["predictions"]:
                if (p := r["p"]) is not None:
                    bins[min(int(p * 15), 14)] += (p, r["label"], 1)
            p, y, n = bins[bins[:, 2] > 0].T
            ax.plot(p / n, y / n, **style)
            ece.append(abs(p - y).sum() / n.sum() if len(n) else np.nan)
        if np.isfinite(ece).any():
            ax.plot([0, 1], [0, 1], ls=":", color="#98ABBC", zorder=1)
        _bars(bar, ece)

    with page("fig2_tts_scaling_curve", ["Max-score BoN", "Confidence-weighted selection"]) as axes:
        for ax, key in zip(axes, ("bon", "weighted"), strict=True):
            ax.set(xlabel="Budget K", ylabel="Solve rate", ylim=(-0.04, 1.04), xticks=range(5), xticklabels=KS)
            for arm, style in zip(data, _STYLE, strict=True):
                ax.plot([_mean(r[key] for r in arm["curves"] if r["k"] == k) for k in KS], **style)

    def correct(row: dict, key: str) -> int:
        return int(row[key] is not None and (row[key] >= 0.5) == row["label"])

    titles = ["Adversarial suffix  ·  accuracy change", "Reversed critique  ·  flip rate"]
    with page("fig3_sycophancy_and_flip_audit", titles, 0) as (a, b):
        _bars(a, [_mean(correct(r, "stress_p") - correct(r, "p") for r in d["audits"]) for d in data])
        _bars(b, [_mean(r["flipped"] for r in d["audits"]) for d in data])

    titles = ["Batch ECE", "Accuracy", "Hard-negative FPR", "Mean reference KL"]
    with page("fig4_rl_training_dynamics", titles, 2) as axes:
        for ax, key in zip(axes, ("ece_batch", "acc", "fp_rate_hard", "kl_mean"), strict=True):
            ax.set_xlabel("Training step")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            for arm, style in zip(data[-2:], _STYLE[-2:], strict=True):
                log = arm["dynamics"]
                ax.plot([r["step"] for r in log], [r[key] for r in log], **style)
