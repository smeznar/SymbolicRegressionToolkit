"""Tests for the built-in benchmark catalogues: SRToolkit.dataset.nguyen, feynman and srsd_feynman."""

import zipfile
from pathlib import Path

import numpy as np
import pytest

from SRToolkit.dataset import Feynman, Nguyen, SRSD_Feynman
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.settings import Settings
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
    """Every entry samples 20 training and 2000 test rows with a finite ground truth, without a download. (implied)"""
    # Own cache: the 20-row data must not reach other tests' builds of the same keys.
    monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: tmp_path)
    bm = benchmark(n_samples=20, seed=0, force_generate=True)
    for name in bm.datasets:
        ds = bm.create_dataset(name)
        assert ds.X.shape == (20, bm.datasets[name]["num_variables"]), name
        assert np.all(np.isfinite(ds.y)), name
        assert (ds.test_X.shape[0], ds.test_y.shape) == (2000, (2000,)), name


@pytest.mark.parametrize("benchmark", [c[0] for c in _CATALOGUES], ids=_IDS)
def test_builtin_benchmarks_use_fallback_source(benchmark):
    """Download first, then sample with the constructor's n_samples and seed; force_generate only samples. (clause)"""
    for entry in benchmark(n_samples=50, seed=7).datasets.values():
        src = entry["data_source"]
        assert src["source_class"].endswith("FallbackSource")
        url, sample = src["sources"]
        assert url["source_class"].endswith("UrlSource")
        assert (sample["source_class"].split(".")[-1], sample["n_samples"], sample["seed"]) == ("SampleSource", 50, 7)
        test_url, test_sample = entry["test"]["data_source"]["sources"]
        assert test_url["url"].endswith("-test.zip")
        # Not the training seed, nor one near it.
        assert (test_sample["n_samples"], test_sample["seed"]) == (2000, 1_000_007)
    for entry in benchmark(n_samples=50, seed=7, force_generate=True).datasets.values():
        assert entry["test"]["data_source"] == test_sample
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


def test_srsd_success_thresholds_follow_the_scale_of_y():
    """Each SRSD threshold is 1e-10 * std(y) of the shipped data, or the exception listed here. (clause)"""
    factors = {
        "I.41.16": 1e-2,
        "II.11.27": 1e-9,
        "II.11.28": 1e-8,
        "III.4.32": 5e-10,
        "III.4.33": 1e-9,
        "Bonus 1": 1e-7,
    }
    with zipfile.ZipFile(Path(__file__).parents[1] / "data" / "srsd-1.0.4.zip") as archive:
        for name, entry in SRSD_Feynman().datasets.items():
            with archive.open(f"data/{name}.npz") as file:
                y = np.load(file)["y"]
            expected = factors.get(name.removeprefix("SRSD "), 1e-10) * np.std(y)
            # The thresholds are written with two digits.
            assert entry["success_threshold"] == pytest.approx(expected, rel=0.06, abs=0), name


def test_srsd_datasets_share_one_library():
    """All SRSD datasets offer the same symbols and described physical constants besides their variables. (clause)"""
    libraries = set()
    for name, entry in SRSD_Feynman().datasets.items():
        library = _library(entry)
        libraries.add(tuple((s.token, s.python_str) for s in library.symbols.values() if s.type != "var"))
        assert set(entry["background_knowledge"]["named_constants"]) == {
            "c",
            "G",
            "h",
            "hbar",
            "k_B",
            "eps_0",
            "m_e",
        }, name
        assert entry["background_knowledge"]["constant_bounds"] == [-10, 10], name
    (library,) = libraries
    tokens = {token for token, _ in library}
    assert {"1", "pi", "C"} <= tokens
    # Left out on purpose: the benchmark's equations do not need them.
    assert not {"tan", "arcsin"} & tokens


_HARDEST_SRSD = {
    "I.40.1": "C * X_0 * exp ( C * X_1 * X_2 / ( k_B * X_3 ) )",
    "I.41.16": "hbar * X_0 ^3 / ( pi ^2 * c ^2 * ( exp ( hbar * X_0 / ( k_B * X_1 ) ) - 1 ) )",
    "II.11.27": "eps_0 * X_0 * X_1 * X_2 / ( 1 - X_0 * X_1 / C )",
    "II.11.28": "1 + X_0 * X_1 / ( 1 - X_0 * X_1 / C )",
    "II.34.29b": "X_0 * C * k_B * X_1 * X_2 / h",
    "III.4.32": "1 / ( exp ( h * X_0 / ( C * k_B * X_1 ) ) - 1 )",
    "III.4.33": "hbar * X_0 / ( exp ( hbar * X_0 / ( k_B * X_1 ) ) - 1 )",
    "III.15.12": "C * X_0 * ( 1 - cos ( X_1 * X_2 ) )",
    "Bonus 1": "( C * X_0 * X_1 * hbar * c / ( X_2 * ( 1 - cos ( X_3 ) ) ) ) ^2",
    "Bonus 8": "X_0 / ( 1 + X_0 / ( m_e * c ^2 ) * ( 1 - cos ( X_1 ) ) )",
    "Bonus 20": "C * h ^2 / ( m_e * c ) ^2 * X_0 ^2 / X_1 ^2 * ( X_0 / X_1 + X_1 / X_0 - sin ( X_2 ) ^2 )",
}


@pytest.mark.parametrize("name, expr", _HARDEST_SRSD.items(), ids=_HARDEST_SRSD)
def test_srsd_hardest_equations_are_solvable(name, expr):
    """Equations that need the added symbols or wider constants reach their threshold when fitted. (clause)"""
    entry = SRSD_Feynman().datasets[f"SRSD {name}"]
    with zipfile.ZipFile(Path(__file__).parents[1] / "data" / "srsd-1.0.4.zip") as archive:
        with archive.open(f"data/SRSD {name}.npz") as file, np.load(file) as data:
            X, y = data["X"], data["y"]
    tokens = expr.split()
    library = _library(entry)
    assert all(token in library.symbols or token in "()" for token in tokens)
    settings = Settings(estimation={"estimator_class": "thorough", "num_starts": 20})
    bounds = entry["background_knowledge"]["constant_bounds"]
    ev = Evaluator(X, y, symbol_library=library, constant_bounds=tuple(bounds), settings=settings, seed=0)
    assert ev.evaluate_expr(tokens).error < entry["success_threshold"]


def test_feynman_datasets_share_one_library():
    """All Feynman datasets offer the same symbols, 1 included, and constants within [-10, 10]. (clause)"""
    libraries = set()
    for name, entry in Feynman().datasets.items():
        libraries.add(tuple(s.token for s in _library(entry).symbols.values() if s.type != "var"))
        assert entry["background_knowledge"]["constant_bounds"] == [-10, 10], name
    (library,) = libraries
    assert {"1", "pi", "C", "^4", "^5"} <= set(library)


@pytest.mark.parametrize("benchmark", [c[0] for c in _CATALOGUES], ids=_IDS)
def test_ground_truth_fits_shipped_data(benchmark):
    """On the shipped training and test data, every ground truth is below the success threshold. (clause)"""
    datasets = benchmark().datasets
    first = next(iter(datasets.values()))
    folder = Path(__file__).parents[1] / "data"
    urls = [source["sources"][0]["url"] for source in (first["data_source"], first["test"]["data_source"])]
    with (
        zipfile.ZipFile(folder / urls[0].rsplit("/", 1)[1]) as train_archive,
        zipfile.ZipFile(folder / urls[1].rsplit("/", 1)[1]) as test_archive,
    ):
        for name, entry in datasets.items():
            truth = compile_expr(entry["ground_truth"], _library(entry))
            inputs = []
            for archive, key, rows in ((train_archive, name, 10000), (test_archive, f"{name}/test", 2000)):
                with archive.open(f"data/{key}.npz") as file, np.load(file) as data:
                    X, y = data["X"], data["y"]
                assert X.shape == (rows, entry["num_variables"]), key
                assert np.sqrt(np.mean((truth(X, None) - y) ** 2)) < entry["success_threshold"], key
                inputs.append(X)
            if name != "SRSD III.12.43":  # its one input has only 99 values
                assert not set(map(tuple, inputs[0])) & set(map(tuple, inputs[1])), name  # no test row was trained on


def test_nguyen_7_uses_the_natural_logarithm():
    """NG-7 is ln(1+x)+ln(1+x^2), in the ground truth and in the shipped data. (regression)"""
    # Regression: it used log10, unlike the published benchmark.
    entry = Nguyen().datasets["NG-7"]
    archive_name = entry["data_source"]["sources"][0]["url"].rsplit("/", 1)[1]
    with zipfile.ZipFile(Path(__file__).parents[1] / "data" / archive_name) as archive:
        with archive.open("data/NG-7.npz") as file, np.load(file) as data:
            X, y = data["X"], data["y"]
    expected = np.log(1 + X[:, 0]) + np.log(1 + X[:, 0] ** 2)
    np.testing.assert_allclose(y, expected)
    np.testing.assert_allclose(compile_expr(entry["ground_truth"], _library(entry))(X, None), expected)
