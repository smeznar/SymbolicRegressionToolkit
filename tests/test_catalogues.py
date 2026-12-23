"""Tests for the built-in benchmark catalogues: SRToolkit.dataset.nguyen, feynman and srsd_feynman."""

import numpy as np
import pytest

from SRToolkit.dataset import Feynman, Nguyen, SRSD_Feynman
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import Budget

_CATALOGUES = [(Nguyen, 10, 2), (Feynman, 100, 9), (SRSD_Feynman, 120, 8)]
_IDS = ["Nguyen", "Feynman", "SRSD"]
_NINE_CONSTANTS = ["C", "*", "X_0", "+", "C", "+", "C", "+", "C", "+", "C", "+", "C", "+", "C", "+", "C", "+", "C"]


def _library(entry):
    return SymbolLibrary.from_dict(entry["background_knowledge"]["symbol_library"])


@pytest.mark.parametrize("benchmark, n_datasets, max_variables", _CATALOGUES, ids=_IDS)
def test_catalogue_integrity(benchmark, n_datasets, max_variables):
    """Every entry has a seed from the constructor and a ground truth over its library's variables. (clause)"""
    bm = benchmark(seed=7)
    assert len(bm.list_datasets(verbose=False)) == n_datasets
    assert all(entry["budget"] == Budget(proposed=100000).to_dict() for entry in bm.datasets.values())
    assert max(e["num_variables"] for e in bm.datasets.values()) == max_variables
    for name, entry in bm.datasets.items():
        library = _library(entry)
        variables = set(library.get_symbols_of_type("var"))
        assert len(variables) == entry["num_variables"] == len(entry["background_knowledge"]["samplers"]), name
        assert {t for t in entry["ground_truth"] if t.startswith("X_")} <= variables, name
        assert entry["seed"] == 7, name


@pytest.mark.parametrize("benchmark", [c[0] for c in _CATALOGUES], ids=_IDS)
def test_every_dataset_builds_from_samplers(benchmark, tmp_path, monkeypatch):
    """Every entry samples 20 rows with a finite ground truth, without a download. (implied)"""
    # Own cache: the 20-row data must not reach other tests' builds of the same keys.
    monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: tmp_path)
    bm = benchmark(n_samples=20, seed=0, force_generate=True)
    for name in bm.datasets:
        ds = bm.create_dataset(name)
        assert ds.X.shape == (20, bm.datasets[name]["num_variables"]), name
        assert np.all(np.isfinite(ds.y)), name


@pytest.mark.parametrize("benchmark", [c[0] for c in _CATALOGUES], ids=_IDS)
def test_builtin_benchmarks_use_fallback_source(benchmark):
    """Download first, then sample with the constructor's n_samples and seed; force_generate only samples. (clause)"""
    for entry in benchmark(n_samples=50, seed=7).datasets.values():
        src = entry["data_source"]
        assert src["source_class"].endswith("FallbackSource")
        url, sample = src["sources"]
        assert url["source_class"].endswith("UrlSource")
        assert (sample["source_class"].split(".")[-1], sample["n_samples"], sample["seed"]) == ("SampleSource", 50, 7)
    for entry in benchmark(n_samples=50, seed=7, force_generate=True).datasets.values():
        src = entry["data_source"]
        assert (src["source_class"].split(".")[-1], src["n_samples"], src["seed"]) == ("SampleSource", 50, 7)


# Nguyen's libraries have no free-constant symbol, so the MaxConstants limit cannot show there.
@pytest.mark.parametrize("name", ["I.12.1", "I.16.6"])
def test_builtin_scores_unchanged(name):
    """Feynman entries score and constrain as recorded. (regression)"""
    bm = Feynman(n_samples=100, force_generate=True)
    assert bm.datasets[name]["format_version"] == 6
    ds = bm.create_dataset(name)
    ev = ds.create_evaluator()
    reference = Evaluator(ds.X, ds.y, symbol_library=ds.symbol_library, ground_truth=ds.ground_truth, seed=0)

    ev.evaluate_expr(_NINE_CONSTANTS)
    assert (ev.models[-1].status, ev.models[-1].status_detail) == ("rejected", "MaxConstants: 9 constants, limit 8")
    ev.evaluate_expr(["X_0", "+"])
    assert ev.models[-1].status == "invalid"
    assert ev.evaluate_expr(["C", "*", "X_0"]).error == pytest.approx(reference.evaluate_expr(["C", "*", "X_0"]).error)
    # Last: reaching the success threshold stops the evaluator.
    assert ev.evaluate_expr(ds.ground_truth).error < 1e-9
    assert ev.models[-1].status == "ok"


def test_srsd_bonus_6_squares_epsilon():
    """SRSD Bonus 6 squares epsilon. (regression)"""
    # Regression: the ground truth had epsilon where the formula has epsilon**2.
    entry = SRSD_Feynman().datasets["SRSD Bonus 6"]
    eps, e_n, ang, m, z1, z2, q = 2.0, 3.0, 0.5, 1.5, 2.0, 3.0, 0.7
    X = np.array([[eps, e_n, ang, m, z1, z2, q]])
    expected = np.sqrt(1 + 2 * eps**2 * e_n * ang**2 / (m * (z1 * z2 * q**2) ** 2))
    assert compile_expr(entry["ground_truth"], _library(entry))(X, None)[0] == pytest.approx(expected)
