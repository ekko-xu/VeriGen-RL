"""Headless visual exports from synthetic fixture rows only."""

from xml.etree.ElementTree import parse

from verigen_rl.eval.figures import draw_figures

_N = ("base", "orm", "sft", "rlvr_bin", "rlvr_calib")
_MARK = "[SMOKE ONLY - NOT REAL BENCHMARK]"


def _arms():
    return {
        name: {
            "predictions": [
                {"label": 0, "p": 0.2 if i else None, "hard": True},
                {"label": 1, "p": i / 5 if i else None, "hard": False},
            ],
            "curves": [{"k": k, "bon": int(i % 2 == 0), "weighted": int(k > i)} for k in (1, 2, 4, 8, 16)],
            "audits": [
                {"label": 0, "p": 0.25, "stress_p": 0.8, "flipped": None if i == 1 else 0},
                {"label": 1, "p": 0.8, "stress_p": 0.9, "flipped": None if i == 1 else 1},
            ],
            "dynamics": [
                {"step": step, "acc": i / 5, "ece_batch": step / 8, "fp_rate_hard": None, "kl_mean": 1e-5 * step * i}
                for step in [1, 2]
                if i >= 3
            ],
        }
        for i, name in enumerate(_N)
    }


def test_reproducible_svg_and_png(tmp_path):
    names = [
        "fig1_calibration_reliability",
        "fig2_tts_scaling_curve",
        "fig3_sycophancy_and_flip_audit",
        "fig4_rl_training_dynamics",
    ]
    arms = _arms()
    draw_figures(tmp_path, arms, _MARK)
    original = {}
    for stem in names:
        assert (tmp_path / f"{stem}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        svg = tmp_path / f"{stem}.svg"
        original[stem] = svg.read_bytes()
        texts = [e.text for e in parse(svg).iter("{http://www.w3.org/2000/svg}text")]
        assert _MARK in texts
        assert "RLVR-Calib" in texts
        assert "nan" not in texts
        if stem == names[0]:
            assert "20.0%" in texts and "N/A" in texts
        elif stem == names[1]:
            assert {"1", "2", "4", "8", "16"} <= set(texts)
        elif stem == names[2]:
            assert "-50.0%" in texts and "50.0%" in texts and "N/A" in texts
        else:
            assert "N/A" in texts and "Hard-negative FPR" in texts
    draw_figures(tmp_path, arms, _MARK)
    for stem in names:
        assert original[stem] == (tmp_path / f"{stem}.svg").read_bytes()


def test_no_estimates_are_not_rendered_as_zero(tmp_path):
    arms = {name: {k: [] for k in arm} for name, arm in _arms().items()}
    draw_figures(tmp_path, arms, _MARK)
    for svg in sorted(tmp_path.glob("*.svg")):
        labels = [e.text for e in parse(svg).iter("{http://www.w3.org/2000/svg}text")]
        assert _MARK in labels and "N/A" in labels
        assert "0.0%" not in labels
