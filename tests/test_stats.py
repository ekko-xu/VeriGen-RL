"""Reference values and deterministic repeated-sample checks for Phase 4 statistics."""

import numpy as np
import pytest

from verigen_rl.stats.bootstrap import mcnemar_exact, paired_means, paired_metrics
from verigen_rl.stats.metrics import metrics


def test_known_binary_metrics_and_threshold():
    assert metrics([1, 1, 0, 0], [0.9, 0.4, 0.5, 0.2], [0, 0, 1, 0]) == pytest.approx(
        {
            "accuracy": 0.5,
            "macro_f1": 0.5,
            "auroc": 0.75,
            "brier": 0.165,
            "ece": 0.35,
            "ece_adaptive": 0.35,
            "hard_fpr": 1.0,
            "compliance": 1.0,
        }
    )


def test_abstention_and_ties():
    scores = metrics([1, 1, 0, 0], [0.5, 0.5, 0.5, None], [0, 0, 1, 1])
    assert scores == pytest.approx(
        {
            "accuracy": 0.5,
            "macro_f1": 0.4,
            "auroc": 0.5,
            "brier": 0.25,
            "ece": 1 / 6,
            "ece_adaptive": 1 / 6,
            "hard_fpr": 0.5,
            "compliance": 0.75,
        }
    )
    assert metrics([0, 1], [None, None], [0, 0]) == {
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "auroc": None,
        "brier": None,
        "ece": None,
        "ece_adaptive": None,
        "hard_fpr": None,
        "compliance": 0.0,
    }


def test_single_class_and_bin_boundaries():
    pos = metrics([1, 1], [0.0, 1.0], [0, 0])
    assert pos["auroc"] is pos["macro_f1"] is pos["hard_fpr"] is None
    assert pos["ece"] == 0.5
    assert metrics([1, 0], [0.199, 0.2], [0, 1])["ece"] == pytest.approx(0.5005)


def test_equal_frequency_ece_with_leftover_rows_and_ties():
    p = np.linspace(0, 1, 38)
    y = np.arange(38) % 2
    h = np.zeros(len(y))
    exact = sum(abs(arr.sum()) for arr in np.array_split(p - y, 15)) / len(y)
    order = np.random.default_rng(715).permutation(len(y))
    assert metrics(y[order], p[order], h)["ece_adaptive"] == pytest.approx(exact)
    for labels in (y, np.sort(y), y[order]):
        assert metrics(labels, [0.5] * len(y), h)["ece_adaptive"] == 0


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1", [0.4]])
def test_reject_invalid_probability(p):
    with pytest.raises(ValueError):
        metrics([1], [p], [0])


@pytest.mark.parametrize(
    "y,p,h", [([], [], []), ([1], [], [0]), ([1], [0], [1]), ([2], [0.5], [0]), ([0], [0.5], [-1])]
)
def test_reject_bad_labels(y, p, h):
    with pytest.raises(ValueError):
        metrics(y, p, h)


@pytest.mark.parametrize(
    "b,c,expected",
    [(0, 0, 1), (1, 0, 1), (6, 0, 1 / 32), (9, 1, 22 / 1024), (10, 2, 158 / 4096), (400, 400, 1)],
)
def test_mcnemar_exact_symmetry(b, c, expected):
    assert mcnemar_exact(b, c) == mcnemar_exact(c, b) == expected
    assert mcnemar_exact(np.int64(b), np.int64(c)) == expected


@pytest.mark.parametrize("bad", [-1, 0.5, True])
def test_mcnemar_bad_counts(bad):
    with pytest.raises(ValueError):
        mcnemar_exact(3, bad)


def test_sampling_unit_is_the_whole_problem_and_pairs_stay_together():
    ids = ["a"] * 100 + ["b"] * 100
    baseline = [0] * 100 + [1] * 100
    strata = ["math"] * 200
    result = paired_means(ids, strata, baseline, np.array(baseline) + 0.25)
    assert result["clusters"] == 2
    assert result["n_boot"] == 20_000
    assert result["base_ci"] == [0, 1]
    assert result["ci"] == [0.25, 1.25]
    assert result["delta_ci"] == [0.25, 0.25]
    # Resampling 2 independent rows must produce identical cluster draws.
    compact = paired_means(["b", "a"], ["math"] * 2, [1, 0], [1.25, 0.25])
    assert result == compact


def test_one_cluster_per_stratum_is_fixed_in_every_replicate():
    summary = paired_means(
        ["x", "x", "y"],
        [("math", "a"), ("math", "a"), ("math", "b")],
        [0, 0, 0],
        [1, 0, 1],
        n_boot=200,
    )
    assert summary["estimate"] == summary["delta"] == 2 / 3
    assert summary["delta_ci"] == [2 / 3, 2 / 3]


def test_paired_valid_support_applies_only_to_probability_metrics():
    results = paired_metrics(
        ["x"] * 4,
        ["math"] * 4,
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [0.8, None, 0.7, 0.3],
        [0.9, 0.9, None, 0.4],
        n_boot=100,
    )
    assert results["brier"]["base"] == pytest.approx((0.04 + 0.09) / 2)
    assert results["brier"]["estimate"] == pytest.approx((0.01 + 0.16) / 2)
    assert results["accuracy"]["delta"] == 0.25
    assert results["hard_fpr"]["delta"] == -1
    assert results["compliance"]["estimate"] == 0.75


def test_degenerate_draws_are_counted_instead_of_dropped():
    result = paired_metrics(["x", "y"], [0, 0], [1, 0], [0, 1], [1, 0], [1, 0], n_boot=400)
    for k in ("auroc", "macro_f1", "hard_fpr"):
        assert result[k]["delta"] == 0
        assert result[k]["delta_ci"] is result[k]["ci"] is None
        assert 0 < result[k]["undefined"] < 400
    assert result["accuracy"]["delta_ci"] == [0, 0]
    assert result["accuracy"]["undefined"] == 0


def test_disjoint_and_sparse_validity_sets():
    ids = ["x", "y"]
    for q in ([None, 0.1], [0.9, 0.1]):
        res = paired_metrics(ids, [0, 0], [1, 0], [0, 1], [0.9, None], q, n_boot=500)
        assert res["ece"]["ci"] is None
        assert res["accuracy"]["undefined"] == 0
        if q[0] is None:
            assert res["brier"]["estimate"] is None
            assert res["ece"]["undefined"] == 500
        else:
            assert res["brier"]["estimate"] == pytest.approx(0.01)
            assert 0 < res["ece"]["undefined"] < 500


def test_weighted_bootstrap_matches_literal_cluster_duplication():
    ids = np.repeat([0, 1, 2], [8, 5, 10])
    y = np.arange(len(ids)) % 2
    h = 1 - y
    p, q = np.random.default_rng(17).random((2, len(ids))).round(1)
    n_boot = 200
    result = paired_metrics(ids, [0] * len(ids), y, h, p, q, seed=42, n_boot=n_boot)
    rng = np.random.default_rng(42).spawn(1)[0]
    draws = []
    for counts in rng.multinomial(3, [1 / 3] * 3, size=n_boot):
        ix = np.repeat(np.arange(len(ids)), counts[ids])
        draws.append([metrics(y[ix], pred[ix], h[ix]) for pred in (p, q)])
    for k, summary in result.items():
        a, b = np.array([(a[k], b[k]) for a, b in draws]).T
        for values, key in [(a, "base_ci"), (b, "ci"), (b - a, "delta_ci")]:
            assert summary[key] == pytest.approx(np.quantile(values, [0.025, 0.975]))


def test_nominal_coverage_under_known_stratified_sampling_law():
    # Each cluster gives three identical rows, with means 0.4 and 0.6 in equal strata.
    rng = np.random.default_rng(42)
    ids = np.repeat(np.arange(64), 3)
    strata = ids % 2
    covered = 0
    for seed in range(128):
        outcomes = 0.8 * rng.random(64)[ids] + 0.2 * strata
        ci = paired_means(ids, strata, np.zeros(len(ids)), outcomes, seed=seed, n_boot=600)[
            "delta_ci"
        ]
        covered += ci[0] <= 0.5 <= ci[1]
    assert 0.88 <= covered / 128 <= 0.995


@pytest.mark.parametrize(
    "ids,strata,a,b,n",
    [
        (["x", "x"], [0, 1], [0, 0], [1, 1], 1),
        (["x"], [0], [1], [1], 0),
        (["x"], [], [1], [1], 1),
        (["x"], [0], [1], [float("nan")], 1),
        ([], [], [], [], 1),
        (["x"], [0], [1], [0, 1], 1),
    ],
)
def test_invalid_cluster_inputs(ids, strata, a, b, n):
    with pytest.raises(ValueError):
        paired_means(ids, strata, a, b, n_boot=n)
