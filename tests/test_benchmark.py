"""Tests for SRToolkit.dataset.benchmark (stage C: background knowledge, format 4)."""

import copy
import json
import re
import warnings
import zipfile

import numpy as np
import pytest

from SRToolkit.dataset import data_cache
from SRToolkit.dataset.background_knowledge import VariableInfo
from SRToolkit.dataset.benchmark import Benchmark
from SRToolkit.dataset.data_source import FallbackSource, SampleSource, UrlSource
from SRToolkit.dataset.data_split import DataSplit
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.dataset.sampling import LogUniformSampling, UniformSampling
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.evaluation.ranking import BEDRanking, RMSERanking
from SRToolkit.utils import units as u
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_constraints import MaxTreeDepth
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.grammar.grammar import Grammar, Rule
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import Budget
from SRToolkit.utils.units import Unit

_GT = ["X_0", "+", "X_1"]
_X = np.random.default_rng(0).random((5, 2))


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: tmp_path / "cache")


class _TargetRanking(RMSERanking):
    """A custom ranking that needs targets, resolved by its import path."""

    name = "custom_targets"


class _NoTargetRanking(BEDRanking):
    """A custom ranking without targets, resolved by its import path."""

    name = "custom_no_targets"


class _GroundTruthRanking(BEDRanking):
    """A custom ranking that needs a ground truth (no built-in ranking does)."""

    name = "custom_needs_gt"
    needs_ground_truth = True


_TARGETS = f"{_TargetRanking.__module__}.{_TargetRanking.__qualname__}"
_NO_TARGETS = f"{_NoTargetRanking.__module__}.{_NoTargetRanking.__qualname__}"
_NEEDS_GT = f"{_GroundTruthRanking.__module__}.{_GroundTruthRanking.__qualname__}"


def _lib2c():
    return SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)


def _samplers():
    return {"X_1": UniformSampling(10, 11), "X_0": UniformSampling(0, 1)}


_FREE = Constant("C_0", prior=UniformSampling(0, 1))
_LU_DEFAULT = Constant(prior=LogUniformSampling(0.1, 10), bounds=(0, float("inf")))


def _grammar():
    return Grammar(Rule.from_line("E -> E '+' F [0.4] | F [0.6]") + Rule.from_line("F -> 'X_0' [1.0]"))


def _lib_sq():
    # "sq" is not a default symbol, so y can only be computed with this library.
    lib = SymbolLibrary.from_symbol_list(["+"], num_variables=2)
    lib.add_symbol("sq", "fn", 5, "np.square({})")
    return lib


# ── original_equation: stored only when given, derived when built or listed ────

_NAMES = dict(variables={"X_0": VariableInfo("x")}, target=VariableInfo("z"))


# ══ Spec tests (black-box, from the docstrings) ══════════════════════════════════════════════════
# Shared setup: X = [[1,2],[3,4],[5,6]], y = X_0 + X_1 = [3,7,11], default_symbols(2).

_X3 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
_Y3 = np.array([3.0, 7.0, 11.0])


def _lib():
    return SymbolLibrary.default_symbols(2)


def _u01():
    return [UniformSampling(0, 1), UniformSampling(0, 1)]


def _cached(name, benchmark="BM", version="1.0.0"):
    return data_cache.dataset_path(benchmark, version, name).exists()


def _plain_dataset(**kwargs):
    return Dataset(_X3.copy(), _lib(), y=_Y3.copy(), **kwargs)


class TestBenchmarkInit:
    def test_init_names_datasets_from_one(self):
        """Bare Datasets are named BM_1, BM_2; a tuple keeps its name. (clause)"""
        bm = Benchmark("BM", datasets=[_plain_dataset(), _plain_dataset(), ("own", _plain_dataset())])
        assert bm.list_datasets(verbose=False) == ["BM_1", "BM_2", "own"]

    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: [5], "datasets"),
            (lambda: [("a", 5)], "datasets"),
            (lambda: [("a", _plain_dataset(), "x")], "datasets"),
            (lambda: [()], "datasets"),
            (lambda: [("dup", _plain_dataset()), ("dup", _plain_dataset())], "dup"),
        ],
        ids=["int", "tuple-non-dataset", "three-tuple", "empty-tuple", "duplicate-name"],
    )
    def test_init_invalid_datasets_raises(self, make, match):
        """A malformed element or a duplicate name raises ValueError. (clause)"""
        with pytest.raises(ValueError, match=match):
            Benchmark("BM", datasets=make())

    def test_init_copies_metadata(self):
        """The caller's metadata dict is copied, not shared. (regression)"""
        metadata = {"cite": "x"}
        bm = Benchmark("BM", metadata=metadata)
        bm.metadata["new"] = 1
        assert metadata == {"cite": "x"}

    def test_init_has_no_base_dir(self):
        """The removed base_dir argument is rejected. (regression)"""
        with pytest.raises(TypeError, match="base_dir"):
            Benchmark("BM", base_dir="x")


class TestAddDatasetInstance:
    def test_add_dataset_instance_stores_renamed_copy(self):
        """A renamed copy is stored; the caller's Dataset is unchanged. (clause)"""
        ds = _plain_dataset()
        bm = Benchmark("BM", version="2.0")
        bm.add_dataset_instance("sq", ds)
        d = bm.create_dataset("sq").to_dict()
        assert (d["benchmark"], d["version"], d["dataset_name"]) == ("BM", "2.0", "sq")
        with pytest.raises(ValueError, match="benchmark"):
            ds.to_dict()  # still without benchmark and version
        ds.X[0, 0] = 99.0
        np.testing.assert_array_equal(bm.create_dataset("sq").X, _X3)
        bm.to_dict()  # to_dict writes the instance's arrays to the cache
        assert _cached("sq", version="2.0")

    @pytest.mark.parametrize(
        "add",
        [
            lambda bm: bm.add_dataset_instance("t", Dataset(2 * _X3, _lib(), y=_Y3)),
            lambda bm: bm.add_dataset(_lib(), (2 * _X3, _Y3), "t"),
            lambda bm: bm.add_from_samplers(_GT, _u01(), dataset_name="t", n_samples=5, seed=0),
        ],
        ids=["instance", "arrays", "samplers"],
    )
    def test_add_duplicate_name_raises(self, add):
        """Re-using a name raises and keeps the first entry's data. (clause)"""
        bm = Benchmark("BM")
        bm.add_dataset(_lib(), (_X3, _Y3), "t")
        with pytest.raises(ValueError, match="t"):
            add(bm)
        np.testing.assert_array_equal(bm.create_dataset("t").X, _X3)


class TestAddDataset:
    def test_add_dataset_xy_builds_same_data(self):
        """An (X, y) entry is listed and builds the given arrays. (clause)"""
        bm = Benchmark("BM")
        bm.add_dataset(_lib(), (_X3, _Y3), "t")
        assert bm.list_datasets(verbose=False) == ["t"]
        assert _cached("t")  # written at add time, before any build
        ds = bm.create_dataset("t")
        np.testing.assert_array_equal(ds.X, _X3)
        np.testing.assert_array_equal(ds.y, _Y3)

    @pytest.mark.parametrize(
        "make_lib, make_gt, ranking, expected_y",
        [
            (_lib, lambda: _GT, "rmse", [3.0, 7.0, 11.0]),  # X_0 + X_1
            (
                _lib,
                lambda: Expression(["C_0", "*", "X_0"], free_constants=[Constant("C_0", value=2.0, fixed=True)]),
                "rmse",
                [2.0, 6.0, 10.0],  # 2 * X_0
            ),
            (_lib_sq, lambda: ["sq", "(", "X_0", ")", "+", "X_1"], "rmse", [3.0, 13.0, 31.0]),  # X_0^2 + X_1
            (_lib, lambda: _GT, _TARGETS, [3.0, 7.0, 11.0]),
            (_lib, lambda: _GT, _NO_TARGETS, None),
            (_lib, lambda: _GT, "bed", None),  # bed needs no targets
            (_lib, lambda: Expression(["C_0", "*", "X_0"], free_constants=[_FREE]), "bed", None),
        ],
        ids=["plain", "fixed-constant", "library-symbol", "custom-targets", "custom-no-targets", "bed",
             "bed-unfixed-constant"],
    )  # fmt: skip
    def test_add_dataset_computes_y_from_ground_truth(self, make_lib, make_gt, ranking, expected_y):
        """A bare X gets y from ground_truth when the ranking needs it. (clause)"""
        # The ranking's needs_targets decides, not its name; y uses the given library.
        bm = Benchmark("BM")
        bm.add_dataset(make_lib(), _X3, "t", ranking_function=ranking, ground_truth=make_gt())
        y = bm.create_dataset("t").y
        assert (y is None) == (expected_y is None)
        if expected_y is not None:
            np.testing.assert_allclose(y, expected_y)

    def test_add_dataset_keeps_other_cached_data(self):
        """Re-adding under the same keys: same data ok, other data refused. (clause)"""
        first = Benchmark("BM")
        first.add_dataset(_lib(), (_X3, _Y3), "t")
        Benchmark("BM").add_dataset(_lib(), (_X3, _Y3), "t")
        with pytest.raises(ValueError, match=r"\[Benchmark.add_dataset\] The data cache already holds other data"):
            Benchmark("BM").add_dataset(_lib(), (2 * _X3, _Y3), "t")
        np.testing.assert_array_equal(first.create_dataset("t").X, _X3)

    def test_add_dataset_ignores_stray_allow_pickle_array(self):
        """A cached allow_pickle array from old NumPy is not other data. (regression)"""
        path = data_cache.dataset_path("BM", "1.0.0", "t")
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:  # as np.savez without an allow_pickle keyword wrote it
            for name, array in {"X": _X3, "y": _Y3, "allow_pickle": np.array(False)}.items():
                with archive.open(f"{name}.npy", "w") as member:
                    np.lib.format.write_array(member, array)
        Benchmark("BM").add_dataset(_lib(), (_X3, _Y3), "t")
        with pytest.raises(ValueError, match="holds other data"):
            Benchmark("BM").add_dataset(_lib(), (2 * _X3, _Y3), "t")

    def test_add_dataset_data_source_is_lazy(self):
        """data_source wins over dataset and is used only at first build. (clause)"""
        bm = Benchmark("BM")
        bm.add_dataset(
            _lib(), _X3, "t", ground_truth=_GT, samplers=_u01(), data_source=SampleSource(n_samples=20, seed=0)
        )
        assert not _cached("t")
        ds = bm.create_dataset("t")
        assert ds.X.shape == (20, 2)
        assert ds.X.min() >= 0.0 and ds.X.max() <= 1.0
        np.testing.assert_allclose(ds.y, ds.X[:, 0] + ds.X[:, 1])
        assert _cached("t")

    @pytest.mark.parametrize("given", ["y=a+b", None], ids=["given", "derived"])
    def test_add_dataset_original_equation(self, given):
        """A given original_equation is kept; None derives it. (clause)"""
        bm = Benchmark("BM")
        bm.add_dataset(_lib(), (_X3, _Y3), "t", ground_truth=_GT, original_equation=given)
        reference = Dataset(_X3, _lib(), y=_Y3, ground_truth=_GT, original_equation=given).original_equation
        assert bm.create_dataset("t").original_equation == reference

    @pytest.mark.parametrize(
        "add",
        [
            lambda bm: bm.add_dataset(_lib(), (_X3, _Y3), "t", dataset_metadata={"b": 3}),
            lambda bm: bm.add_from_samplers(
                _GT, _u01(), dataset_name="t", n_samples=5, seed=0, dataset_metadata={"b": 3}
            ),
        ],
        ids=["arrays", "samplers"],
    )
    def test_dataset_metadata_merged_over_benchmark(self, add):
        """dataset_metadata is exactly benchmark metadata merged under it. (clause)"""
        bm = Benchmark("BM", metadata={"a": 1, "b": 2})
        add(bm)
        assert bm.create_dataset("t").to_dict()["dataset_metadata"] == {"a": 1, "b": 3}

    @pytest.mark.parametrize("all_arguments", [False, True], ids=["defaults", "all-arguments"])
    def test_add_dataset_forwards_dataset_arguments(self, all_arguments):
        """The built Dataset equals one constructed with the same args. (clause)"""
        c0, c1 = Constant("C_0", value=2.0, fixed=True), Constant("C_1", value=1.0, fixed=True)
        kwargs = dict(
            ground_truth=Expression(["C_1", "*", "X_0", "+", "C_0"], free_constants=[c1, c0]),  # specs unsorted
            success_threshold=1e-3, budget=50, seed=7, max_constants=3, max_expr_length=12,
            constant_bounds=(-2.0, 2.0), description="toy", ranking_resample=True, samplers=_u01(),
            variables={"X_0": VariableInfo("x", unit=u.m)}, target=VariableInfo("z"),
            named_constants={"pi": VariableInfo("π", unit=Unit())}, default_constant=_LU_DEFAULT,
            reference_grammar=_grammar(), required_constraints=[MaxTreeDepth(5)],
            advisory_constraints=[MaxTreeDepth(3)], settings=Settings(minimize={"max_iter": 5}),
        ) if all_arguments else {}  # fmt: skip
        bm = Benchmark("BM")
        bm.add_dataset(_lib(), (_X3, _Y3), "t", **kwargs)
        built = bm.create_dataset("t").to_dict()
        reference = Dataset(
            _X3, _lib(), y=_Y3, benchmark="BM", version="1.0.0", dataset_name="t",
            dataset_metadata={}, **kwargs,  # {}: the (empty) benchmark metadata merged with none
        ).to_dict()  # fmt: skip
        assert built == reference

    @pytest.mark.parametrize(
        "make_kwargs, error, match",
        [
            (lambda: dict(dataset=None, ground_truth=_GT), ValueError, "data_source"),
            (lambda: dict(dataset=(np.ones((3, 3)), _Y3), ground_truth=_GT), ValueError, "column|variable"),
            (lambda: dict(dataset=np.ones((3, 3)), ground_truth=_GT), ValueError, "column|variable"),
            (lambda: dict(dataset=(_X3, _Y3[:2]), ground_truth=_GT), ValueError, "y has 2 rows but X has 3"),
            (lambda: dict(dataset=_X3[:, 0], ground_truth=_GT), ValueError, "X must be 2-D"),
            (lambda: dict(dataset=_X3), ValueError, "ground_truth"),
            (lambda: dict(dataset=(_X3, _Y3), ranking_function=_NEEDS_GT), ValueError, "ground_truth"),
            (
                lambda: dict(dataset=_X3, ground_truth=Expression(["C_0", "*", "X_0"], free_constants=[_FREE])),
                ValueError,
                "constant|C_0",
            ),
            (lambda: dict(dataset="abc", ground_truth=_GT), TypeError, "dataset.*got str"),
            (lambda: dict(dataset=(_X3, _Y3), ground_truth=["X_0", "+"]), ExpressionParseError, "ground_truth"),
            (lambda: dict(dataset=(_X3, _Y3), ranking_function="no_such_mod.R"), ImportError, "no_such_mod"),
        ],
        ids=[
            "no-data",
            "column-mismatch",
            "bare-X-column-mismatch",
            "y-rows",
            "X-1d",
            "gt-missing-for-y",
            "gt-missing-for-ranking",
            "unfixed-constant",
            "bad-dataset-type",
            "unparsable-gt",
            "unimportable-ranking",
        ],
    )
    def test_add_dataset_invalid_raises_and_writes_nothing(self, make_kwargs, error, match):
        """Documented errors raise, with nothing cached or listed. (clause)"""
        bm = Benchmark("BM")
        with pytest.raises(error, match=match):
            bm.add_dataset(_lib(), dataset_name="t", **make_kwargs())
        assert not _cached("t")
        assert bm.list_datasets(verbose=False) == []

    @pytest.mark.parametrize(
        "make_kwargs, match",
        [
            (lambda: dict(dataset=(_X3, _Y3), budget=0), "proposed"),
            (lambda: dict(dataset=(_X3, _Y3), ranking_function="mae"), "ranking_function"),
            (
                # value 10 lies outside the default spec's bounds (-5, 5)
                lambda: dict(dataset=(_X3, _Y3), ground_truth=Expression(
                    ["C_0", "*", "X_0"], free_constants=[Constant("C_0", value=10.0)])),
                "bounds",
            ),
            (lambda: dict(dataset=(_X3,)), "dataset"),
            (lambda: dict(dataset=(_X3, _Y3, _Y3)), "dataset"),
            (lambda: dict(dataset=(_X3, [3.0, 7.0, 11.0])), "dataset"),
        ],
        ids=["zero-budget", "unknown-ranking-name", "spec-value-out-of-bounds", "one-tuple", "three-tuple",
             "tuple-y-not-array"],
    )  # fmt: skip
    def test_add_dataset_rejects_detail_inputs(self, make_kwargs, match):
        """Further rejected inputs raise ValueError naming them. (detail)"""
        # Decided: budget=0, an unknown bare ranking name, a spec value outside its bounds
        # and a dataset tuple that is not (X, y) raise ValueError.
        with pytest.raises(ValueError, match=match):
            Benchmark("BM").add_dataset(_lib(), dataset_name="t", **make_kwargs())

    def test_add_dataset_chains_ground_truth_eval_error(self):
        """A gt failing on bare X raises ValueError chained. (detail)"""
        # Decided: the original evaluation error is kept as __cause__.
        lib = _lib()
        lib.add_symbol("bad", "fn", 5, "no_such_function({})")
        with pytest.raises(ValueError, match="ground truth") as info:
            Benchmark("BM").add_dataset(lib, _X3, "t", ground_truth=["bad", "(", "X_0", ")"])
        assert info.value.__cause__ is not None

    def test_add_dataset_bed_without_ground_truth(self):
        """bed on a bare X needs no gt; the evaluator then needs bed_gt. (detail)"""
        # Decided: accepted at add; create_evaluator raises unless settings.bed.bed_gt is set.
        bm = Benchmark("BM")
        bm.add_dataset(_lib(), _X3, "plain", ranking_function="bed", samplers=_u01())
        bed = {"bed_gt": np.ones((3, 4)), "num_consts_sampled": 4, "num_points_sampled": 3}
        bm.add_dataset(_lib(), _X3, "with_gt", ranking_function="bed", samplers=_u01(), settings=Settings(bed=bed))
        with pytest.raises(ValueError, match="bed_gt|ground"):
            bm.create_dataset("plain").create_evaluator()
        assert isinstance(bm.create_dataset("with_gt").create_evaluator(), Evaluator)

    def test_add_dataset_test_source_gives_test_split(self):
        """test_source builds the test split, for (X, y) data too, and survives to_dict / from_dict. (clause)"""
        bm = Benchmark("BM_test_source")
        source = SampleSource(n_samples=7, seed=5)
        bm.add_dataset(_lib(), _X3, "t", ground_truth=_GT, samplers=_u01(), test_source=source)
        bm.add_dataset(_lib(), _X3, "none", ground_truth=_GT, samplers=_u01())
        ds = bm.create_dataset("t")
        X, y = ds.resample(7, seed=5)
        np.testing.assert_array_equal(ds.X, _X3)
        for built in (ds, Benchmark.from_dict(bm.to_dict()).create_dataset("t")):
            np.testing.assert_array_equal(built.test_X, X)
            np.testing.assert_array_equal(built.test_y, y)
        assert bm.create_dataset("none").test is None

    def test_test_source_needs_ground_truth(self):
        """A SampleSource for the test split needs a ground truth when the ranking needs targets. (detail)"""
        data = (_X3, np.zeros(len(_X3)))
        with pytest.raises(ValueError, match="ground_truth"):
            Benchmark("BM").add_dataset(_lib(), data, "t", samplers=_u01(), test_source=SampleSource(7, 5))

    def test_fallback_sample_source_needs_ground_truth(self):
        """A SampleSource inside a FallbackSource needs a gt at add. (detail)"""
        # Decided: y must be computed then, so a missing ground_truth raises before any download.
        source = FallbackSource([UrlSource("http://127.0.0.1:9/missing.npz"), SampleSource(n_samples=5)])
        with pytest.raises(ValueError, match="ground_truth"):
            Benchmark("BM").add_dataset(_lib(), None, "t", samplers=_u01(), data_source=source)

    def test_add_dataset_auto_name_skips_used_and_failed(self):
        """Auto names skip taken ones; a failed add uses no index. (detail)"""
        # Decided: i is the first unused index from len(datasets) + 1; failures do not consume one.
        bm = Benchmark("BM")
        with pytest.raises(ValueError):
            bm.add_dataset(_lib(), None)
        bm.add_dataset(_lib(), (_X3, _Y3))
        bm.add_dataset(_lib(), (_X3, _Y3), "BM_3")
        bm.add_dataset(_lib(), (2 * _X3, _Y3))
        assert bm.list_datasets(verbose=False) == ["BM_1", "BM_3", "BM_4"]
        np.testing.assert_array_equal(bm.create_dataset("BM_3").X, _X3)

    def test_add_dataset_without_ground_truth_does_not_warn(self):
        """An (X, y) entry without ground_truth adds without a warning. (regression)"""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Benchmark("BM").add_dataset(_lib(), (_X3, _Y3), "t")


class TestAddFromSamplers:
    def test_add_from_samplers_generates_on_first_build(self):
        """Data is drawn and cached at first build, not at add. (clause)"""
        bm = Benchmark("BM")
        bm.add_from_samplers(_GT, [UniformSampling(0, 5)] * 2, dataset_name="add", n_samples=100, seed=0)
        assert not _cached("add")
        ds = bm.create_dataset("add")
        assert ds.X.shape == (100, 2)
        assert ds.X.min() >= 0.0 and ds.X.max() <= 5.0
        np.testing.assert_allclose(ds.y, ds.X[:, 0] + ds.X[:, 1])
        assert _cached("add")
        bm.add_from_samplers(_GT, _u01(), dataset_name="default", seed=0)
        assert bm.create_dataset("default").X.shape == (10000, 2)  # signature default n_samples=10000

    def test_add_from_samplers_seed_reproducible(self):
        """The same seed gives the same data, another seed other data. (clause)"""
        built = {}
        for name, seed in [("A", 0), ("B", 0), ("C", 1)]:
            bm = Benchmark(name)
            bm.add_from_samplers(_GT, _u01(), dataset_name="t", n_samples=20, seed=seed)
            built[name] = bm.create_dataset("t").X
        np.testing.assert_array_equal(built["A"], built["B"])
        assert not np.array_equal(built["A"], built["C"])

    def test_add_from_samplers_accepts_sampler_mapping(self):
        """A {token: sampler} mapping assigns each sampler to its column. (clause)"""
        bm = Benchmark("BM")
        bm.add_from_samplers(_GT, _samplers(), dataset_name="t", n_samples=50, seed=0)
        X = bm.create_dataset("t").X
        assert X[:, 0].min() >= 0.0 and X[:, 0].max() <= 1.0
        assert X[:, 1].min() >= 10.0 and X[:, 1].max() <= 11.0

    @pytest.mark.parametrize(
        "make_gt, expected_library",
        [
            (lambda: Expression(_GT, _lib2c()), _lib2c),
            (lambda: _GT, _lib),
            (lambda: Expression(_GT, _lib()), _lib2c),
        ],
        ids=["expression", "tokens", "explicit"],
    )
    def test_add_from_samplers_default_library(self, make_gt, expected_library, request):
        """No library: the Expression's, else default_symbols(n). (clause)"""
        # [explicit]: a passed symbol_library wins over the Expression's own library.
        explicit = _lib2c() if request.node.callspec.id == "explicit" else None
        bm = Benchmark("BM")
        bm.add_from_samplers(make_gt(), _u01(), symbol_library=explicit, dataset_name="t", n_samples=5, seed=0)
        assert bm.create_dataset("t").symbol_library.to_dict() == expected_library().to_dict()

    @pytest.mark.parametrize("all_args", [False, True], ids=["defaults", "all-arguments"])
    def test_add_from_samplers_matches_dataset_from_samplers(self, all_args):
        """Same args and seed give Dataset.from_samplers' X, y and config. (clause)"""
        kwargs = dict(
            ranking_function="bed", original_equation="z = x + y", success_threshold=1e-6,
            budget=50, dataset_metadata={"cite": "x"}, variables={"X_0": VariableInfo("x", unit=u.m)},
            target=VariableInfo("z"), named_constants={"pi": VariableInfo("π", unit=Unit())}, description="toy",
            constant_bounds=(-2.0, 3.0), default_constant=_LU_DEFAULT, reference_grammar=_grammar(),
            max_constants=2, max_expr_length=9, required_constraints=[MaxTreeDepth(5)],
            advisory_constraints=[MaxTreeDepth(3)], settings=Settings(minimize={"method": "Nelder-Mead"}),
            ranking_resample=True,
        ) if all_args else {}  # fmt: skip
        kwargs.update(n_samples=30, seed=0)
        bm = Benchmark("BM")
        bm.add_from_samplers(_GT, _u01(), dataset_name="t", **kwargs)
        built = bm.create_dataset("t")
        reference = Dataset.from_samplers(_GT, _u01(), benchmark="BM", version="1.0.0", dataset_name="t", **kwargs)
        np.testing.assert_array_equal(built.X, reference.X)
        built_d = built.to_dict()
        # Differences by design: seed is also the dataset's default seed here (None in from_samplers),
        # the data comes from the entry's data_source, and the metadata is merged over the benchmark's ({}).
        expected = {**reference.to_dict(), "seed": 0, "data_source": built_d["data_source"]}
        expected["dataset_metadata"] = expected["dataset_metadata"] or {}
        assert built_d == expected

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(samplers=None), "samplers"),
            (dict(samplers=[]), "samplers"),
            (dict(samplers={}), "samplers"),
            (
                dict(ground_truth=Expression(["C_0", "*", "X_0", "+", "X_1"], _lib(), [_FREE])),
                "constant|C_0",
            ),
            (dict(budget=0), "proposed"),
        ],
        ids=["none", "empty-list", "empty-mapping", "unfixed-constant", "zero-budget"],
    )
    def test_add_from_samplers_invalid_raises(self, kwargs, match):
        """Missing samplers, an unfixed constant or a zero budget raise. (clause)"""
        # budget=0 is decided (detail); the unfixed constant raises at add time.
        bm = Benchmark("BM")
        args = {"ground_truth": _GT, "samplers": _u01(), **kwargs}
        with pytest.raises(ValueError, match=match):
            bm.add_from_samplers(dataset_name="t", n_samples=5, seed=0, **args)
        assert bm.list_datasets(verbose=False) == []

    @pytest.mark.parametrize(
        "add",
        [
            lambda bm, s: bm.add_dataset(_lib(), (_X3, _Y3), "t", ground_truth=_GT, samplers=s),
            lambda bm, s: bm.add_from_samplers(_GT, s, dataset_name="t", n_samples=5, seed=0),
        ],
        ids=["add-dataset", "add-from-samplers"],
    )
    def test_add_accepts_sampler_pairs(self, add):
        """(low, high) pairs act as UniformSampling(low, high). (clause)"""
        bm, reference = Benchmark("BM"), Benchmark("REF")
        add(bm, [(0, 1), [0, 1]])
        add(reference, _u01())
        built = bm.create_dataset("t")
        assert built.samplers == tuple(_u01())
        np.testing.assert_array_equal(built.X, reference.create_dataset("t").X)


def _add_arrays(bm):
    bm.add_dataset(_lib(), (_X3, _Y3), "t", ground_truth=_GT, samplers=_u01())


def _add_samplers(bm):
    bm.add_from_samplers(_GT, _u01(), dataset_name="t", n_samples=5, seed=0)


def _add_instance(bm):
    bm.add_dataset_instance(
        "t", Dataset.from_samplers(_GT, _u01(), n_samples=5, seed=0, benchmark="BM", version="1.0.0", dataset_name="t")
    )


class TestCreateDataset:
    @pytest.mark.parametrize(
        "add",
        [_add_arrays, _add_samplers, _add_instance],
        ids=["arrays", "samplers", "instance"],
    )
    def test_create_dataset_returns_independent_copies(self, add):
        """Each call returns a new Dataset; edits do not leak back. (clause)"""
        bm = Benchmark("BM")
        add(bm)
        a, b = bm.create_dataset("t"), bm.create_dataset("t")
        original = b.X.copy()
        assert a is not b
        a.X[0, 0] = 99.0
        np.testing.assert_array_equal(bm.create_dataset("t").X, original)

    @pytest.mark.parametrize(
        "add",
        [_add_arrays, _add_samplers, _add_instance],
        ids=["arrays-with-samplers", "samplers", "instance"],
    )
    def test_create_dataset_n_samples_draws_fresh_rows(self, add):
        """n_samples draws seeded fresh rows; the stored data is unchanged. (clause)"""
        # Decided: the first resample may build and cache the stored data, but never changes it.
        bm, reference = Benchmark("BM"), Benchmark("REF")
        add(bm)
        add(reference)
        first = bm.create_dataset("t", n_samples=50, seed=0)
        again = bm.create_dataset("t", n_samples=50, seed=0)
        other = bm.create_dataset("t", n_samples=50, seed=1)
        assert first.X.shape == (50, 2)
        assert first.X.min() >= 0.0 and first.X.max() <= 1.0
        np.testing.assert_allclose(first.y, first.X[:, 0] + first.X[:, 1])
        np.testing.assert_array_equal(first.X, again.X)
        assert not np.array_equal(first.X, other.X)
        np.testing.assert_array_equal(bm.create_dataset("t").X, reference.create_dataset("t").X)
        assert bm.create_dataset("t", n_samples=1, seed=0).X.shape == (1, 2)  # smallest allowed

    def test_create_dataset_n_samples_names_by_hash(self):
        """n_samples gives "<name>_<hash>": same seed, same name. (clause)"""
        bm = Benchmark("BM")
        _add_samplers(bm)
        first = bm.create_dataset("t", n_samples=5, seed=0).dataset_name
        assert re.fullmatch(r"t_[0-9a-f]{8}", first)
        assert first == bm.create_dataset("t", n_samples=5, seed=0).dataset_name
        assert first != bm.create_dataset("t", n_samples=5, seed=1).dataset_name
        unseeded = bm.create_dataset("t", n_samples=5), bm.create_dataset("t", n_samples=5)
        assert unseeded[0].dataset_name != unseeded[1].dataset_name
        assert bm.create_dataset("t").dataset_name == "t"

    def test_create_dataset_n_samples_keeps_test_and_aux(self):
        """n_samples keeps the stored test/aux data; it reloads. (clause)"""
        stored = Dataset.from_samplers(_GT, _u01(), n_samples=5, seed=0, n_test=4)
        stored.aux_data["drawn"] = DataSplit(arrays={"X": stored.resample(3, 7)[0]}, data_source=SampleSource(3, 7))
        bm = Benchmark("BM")
        bm.add_dataset_instance("t", stored)
        result = bm.create_dataset("t", n_samples=10, seed=1)
        np.testing.assert_array_equal(result.test_X, stored.test_X)
        np.testing.assert_array_equal(result.aux_data["drawn"].X, stored.aux_data["drawn"].X)
        # detail: their sources are dropped, so to_dict saves their arrays under the new name
        assert (result.test.data_source, result.aux_data["drawn"].data_source) == (None, None)
        loaded = Dataset.from_dict(result.to_dict())
        np.testing.assert_array_equal(loaded.X, result.X)
        np.testing.assert_array_equal(loaded.test_X, stored.test_X)
        np.testing.assert_array_equal(loaded.aux_data["drawn"].X, stored.aux_data["drawn"].X)

    def test_create_dataset_resample_reloads_its_own_data(self):
        """A resampled dataset reloads its own rows, not the stored ones. (regression)"""
        # The old code kept the stored name, so from_dict reloaded the 100 cached stored rows.
        bm = Benchmark("BM")
        bm.add_from_samplers(_GT, _u01(), dataset_name="t", n_samples=100, seed=0)
        bm.create_dataset("t")  # caches the stored data
        result = bm.create_dataset("t", n_samples=10, seed=1)
        loaded = Dataset.from_dict(result.to_dict())
        assert loaded.X.shape == (10, 2)
        np.testing.assert_array_equal(loaded.X, result.X)

    @pytest.mark.parametrize(
        "add, name, n_samples, error, match",
        [
            (_add_arrays, "nope", None, ValueError, "nope"),
            (lambda bm: bm.add_dataset(_lib(), (_X3, _Y3), "t"), "t", 10, ValueError, "samplers"),
            (_add_samplers, "t", 0, ValueError, "n_samples"),
            (_add_arrays, "t", None, FileNotFoundError, "cache.*share.save"),
        ],
        ids=["unknown-name", "no-samplers", "zero-n-samples", "missing-cache-data"],
    )
    def test_create_dataset_invalid_raises(self, add, name, n_samples, error, match):
        """Unknown name, no samplers, n_samples < 1, lost data raise. (clause)"""
        bm = Benchmark("BM")
        add(bm)
        data_cache.dataset_path("BM", "1.0.0", "t").unlink(missing_ok=True)
        with pytest.raises(error, match=match):
            bm.create_dataset(name, n_samples=n_samples, seed=0)

    @pytest.mark.parametrize(
        "break_entry, error, match",
        [
            (lambda e: e["budget"].update(proposed=0), ValueError, "broken_entry"),
            (lambda e: e["background_knowledge"]["samplers"][0].update(sampler_class="no_such_mod.S"), ImportError,
             "no_such_mod"),
        ],
        ids=["invalid-value", "unimportable-sampler"],
    )  # fmt: skip
    def test_create_dataset_config_errors(self, break_entry, error, match):
        """A bad saved config keeps its error type; ValueError names it. (detail)"""
        # Decided: create_dataset wraps Dataset.from_dict's ValueError with the dataset name; other
        # documented types (ImportError) pass through unchanged.
        bm = Benchmark("BM")
        bm.add_dataset(_lib(), (_X3, _Y3), "broken_entry", samplers=_u01())
        d = bm.to_dict()
        break_entry(d["datasets"]["broken_entry"])
        with pytest.raises(error, match=match):
            Benchmark.from_dict(d).create_dataset("broken_entry")


def _sort_bench():
    bm = Benchmark("BM")
    for name, n in [("b", 2), ("z", 1), ("c", 3)]:
        bm.add_dataset(SymbolLibrary.default_symbols(n), (np.ones((3, n)), _Y3), name)
    bm.add_dataset_instance("a", _plain_dataset())  # 2 variables; instance entries sort and filter too
    return bm


class TestListDatasets:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, ["z", "a", "b", "c"]),
            ({"num_variables": -3}, ["z", "a", "b", "c"]),
            ({"num_variables": 2}, ["a", "b"]),
            ({"num_variables": 5}, []),
            ({"num_variables": 0}, []),
        ],
        ids=["all-default", "negative", "two", "none-match", "zero"],
    )
    def test_list_datasets_sorts_and_filters(self, kwargs, expected):
        """Sorted by variable count then name; filtered by count. (clause)"""
        assert _sort_bench().list_datasets(verbose=False, **kwargs) == expected

    def test_list_datasets_compares_numbers_in_names_as_numbers(self):
        """NG-9 sorts before NG-10: digit runs compare as numbers. (clause)"""
        bm = Benchmark("BM")
        for name in ["NG-10", "NG-9", "NG-1", "I.12.1", "I.6.2a"]:
            bm.add_dataset(SymbolLibrary.default_symbols(1), (np.ones((3, 1)), _Y3), name)
        assert bm.list_datasets(verbose=False) == ["I.6.2a", "I.12.1", "NG-1", "NG-9", "NG-10"]

    def test_list_datasets_empty(self, capsys):
        """An empty benchmark lists nothing and prints nothing. (boundary)"""
        assert Benchmark("BM").list_datasets() == []
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize(
        "add, ground_truth, kwargs",
        [
            (lambda bm, gt, kw: bm.add_from_samplers(gt, _u01(), dataset_name="t", n_samples=5, seed=0, **kw), _GT, {}),
            (lambda bm, gt, kw: bm.add_dataset(_lib(), (_X3, _Y3), "t", ground_truth=gt, **kw), _GT,
             {"original_equation": "z = x + y"}),
            (lambda bm, gt, kw: bm.add_dataset(_lib(), (_X3, _Y3), "t", ground_truth=gt, **kw), _GT, _NAMES),
            (lambda bm, gt, kw: bm.add_dataset_instance("t", _plain_dataset(
                ground_truth=gt, benchmark="BM", version="1.0.0", dataset_name="t", **kw)), ["X_0", "*", "X_1"], _NAMES),
        ],
        ids=["derived", "given", "derived-with-names", "instance"],
    )  # fmt: skip
    def test_list_datasets_verbose_lines(self, add, ground_truth, kwargs, capsys):
        """verbose prints name, count and equation, builds nothing. (clause)"""
        bm = Benchmark("BM")
        add(bm, ground_truth, kwargs)
        was_cached = _cached("t")
        equation = Dataset(_X3, _lib(), y=_Y3, ground_truth=ground_truth, **kwargs).original_equation
        bm.list_datasets()
        assert capsys.readouterr().out == f"t: 2 variables, Expression: {equation}\n"
        bm.list_datasets(verbose=False)
        assert capsys.readouterr().out == ""
        assert _cached("t") == was_cached

    def test_list_datasets_verbose_without_equation_and_instance(self, capsys):
        """No equation: name and count only; instances show theirs. (detail)"""
        # Decided: columns stay aligned; a line without an equation is "<name>: <n> variables",
        # padded after the name only, with no trailing spaces.
        bm = Benchmark("BM")
        bm.add_dataset(SymbolLibrary.default_symbols(1), (_X3[:, :1], _Y3), "ab")
        ds = _plain_dataset(ground_truth=["X_0", "*", "X_0"], benchmark="BM", version="1.0.0", dataset_name="abc")
        bm.add_dataset_instance("abc", ds)
        bm.list_datasets()
        lines = capsys.readouterr().out.splitlines()
        assert lines[1].startswith("abc: 2 variables") and ds.original_equation in lines[1]
        assert lines[0].split() == ["ab:", "1", "variable"] and lines[0] == lines[0].rstrip()
        assert lines[0].index("1") == lines[1].index("2")  # the count column is aligned


def _roundtrip_bench():
    bm = Benchmark("BM", version="2.0", metadata={"cite": "x"})
    bm.add_dataset(_lib(), (_X3, _Y3), "arrays", ground_truth=_GT)
    bm.add_from_samplers(_GT, _u01(), dataset_name="samplers", n_samples=5, seed=0)
    bm.add_dataset_instance("instance", Dataset(2 * _X3, _lib(), y=_Y3, benchmark="BM", version="2.0",
                                                dataset_name="instance"))  # fmt: skip
    return bm


class TestToDictFromDict:
    @pytest.mark.parametrize("form", ["dict", "str-path", "Path"])
    def test_to_dict_from_dict_roundtrip(self, form, tmp_path):
        """from_dict(to_dict()) rebuilds every entry's data, also via JSON. (clause)"""
        bm = _roundtrip_bench()
        d = bm.to_dict()
        path = tmp_path / "bm.json"
        path.write_text(json.dumps(d))  # also checks JSON safety
        source = {"dict": d, "str-path": str(path), "Path": path}[form]
        loaded = Benchmark.from_dict(source)
        assert (loaded.benchmark_name, loaded.version, loaded.metadata) == ("BM", "2.0", {"cite": "x"})
        # regression: an instance entry's to_dict lacked num_variables, which from_dict added
        assert json.loads(json.dumps(loaded.to_dict())) == json.loads(json.dumps(d))
        assert loaded.list_datasets(verbose=False) == ["arrays", "instance", "samplers"]
        for name in ["arrays", "samplers", "instance"]:
            np.testing.assert_array_equal(loaded.create_dataset(name).X, bm.create_dataset(name).X)
            np.testing.assert_array_equal(loaded.create_dataset(name).y, bm.create_dataset(name).y)

    def test_to_dict_refuses_other_cached_instance_data(self):
        """An instance's arrays never replace other cached data. (clause)"""
        Benchmark("BM", datasets=[("clash", Dataset(2 * _X3, _lib(), y=_Y3))]).to_dict()
        bm = Benchmark("BM", datasets=[("clash", _plain_dataset())])
        with pytest.raises(ValueError, match=r"(?s)(?=.*clash)(?=.*data_cache\.remove)"):
            bm.to_dict()

    def test_from_dict_rejects_zip_path(self):
        """A .zip path raises ValueError pointing to share.load. (clause)"""
        with pytest.raises(ValueError, match="share.load"):
            Benchmark.from_dict("bm.zip")

    def test_from_dict_missing_benchmark_name_raises(self):
        """A dict without benchmark_name raises ValueError naming it. (detail)"""
        # Decided: ValueError naming the missing key.
        d = _roundtrip_bench().to_dict()
        del d["benchmark_name"]
        with pytest.raises(ValueError, match="benchmark_name"):
            Benchmark.from_dict(d)

    @pytest.mark.parametrize(
        "samplers",
        [_u01(), None],
        ids=["with-samplers", "without-samplers"],
    )
    def test_from_dict_infers_num_variables_from_library(self, samplers):
        """An entry without num_variables counts its library's variables. (detail)"""
        # Decided: count the symbol library's variables like add_dataset, not the samplers.
        bm = Benchmark("BM")
        bm.add_dataset(_lib(), (_X3, _Y3), "t", samplers=samplers)
        d = bm.to_dict()
        del d["datasets"]["t"]["num_variables"]
        assert Benchmark.from_dict(d).list_datasets(verbose=False, num_variables=2) == ["t"]

    def test_from_dict_minimal_dict(self):
        """Only benchmark_name given: version 1.0.0, no datasets. (detail)"""
        # Decided: "version" defaults to "1.0.0" and a missing "datasets" key means no datasets.
        loaded = Benchmark.from_dict({"benchmark_name": "BM"})
        assert (loaded.benchmark_name, loaded.version, loaded.list_datasets(verbose=False)) == ("BM", "1.0.0", [])

    def test_from_dict_does_not_mutate_input(self):
        """from_dict leaves its input dict unchanged. (detail)"""
        d = _roundtrip_bench().to_dict()
        del d["datasets"]["samplers"]["num_variables"]
        before = copy.deepcopy(d)
        loaded = Benchmark.from_dict(d)
        loaded.metadata["new"] = 1  # the loaded benchmark does not share the input's metadata
        assert d == before

    @pytest.mark.parametrize("version", [2, 3, 4, 5])
    def test_from_dict_reads_old_entry_formats(self, version):
        """Dataset entries of formats 2-5 build the cached data. (detail)"""
        bm = Benchmark("BM")
        bm.add_dataset(_lib(), (_X3, _Y3), "t", ground_truth=_GT, samplers=_u01())
        d = bm.to_dict()
        entry = d["datasets"]["t"]
        del entry["budget"]
        entry.update(format_version=5, max_evaluations=40)
        if version < 5:
            bk = entry.pop("background_knowledge")
            for key in ["settings", "ranking_resample"]:
                entry.pop(key)
        if version == 5:
            pass
        elif version == 4:
            entry.update(background_knowledge=bk, format_version=4, kwargs={})
        else:
            for key in ["required_constraints", "ground_truth_constants"]:
                entry.pop(key)
            entry.update(
                format_version=version, kwargs={}, symbol_library=bk["symbol_library"], samplers=bk["samplers"]
            )
        if version == 2:
            entry.pop("test", None), entry.pop("aux", None)
        ds = Benchmark.from_dict(d).create_dataset("t")
        assert ds.budget == Budget(proposed=40)
        np.testing.assert_array_equal(ds.X, _X3)
        np.testing.assert_array_equal(ds.y, _Y3)
