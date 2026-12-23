"""Spec tests for SRToolkit.dataset.data_source."""

import contextlib
import copy
import io
import json
import urllib.error
import warnings
import zipfile

import numpy as np
import pytest

from SRToolkit.dataset import data_cache, data_source
from SRToolkit.dataset.data_source import DataSource, FallbackSource, NoisySource, SampleSource, UrlSource
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils.free_constants import Constant

_MOD = "SRToolkit.dataset.data_source"

_LIB_SQ = SymbolLibrary.from_symbol_list(["+"], num_variables=2)
_LIB_SQ.add_symbol("sq", "fn", 5, "np.square({})")
_GT_SQ = ["sq", "(", "X_0", ")", "+", "X_1"]

_DEFAULT_SAMPLERS = (UniformSampling(10, 11), UniformSampling(-3, -2))
_MIRRORED = (UniformSampling(0, 1, mirror=True), UniformSampling(0, 1, mirror=True))
_NO_ACTIVE = contextlib.nullcontext()


def _config(samplers=_DEFAULT_SAMPLERS, library=None, **over):
    """A format-5 dataset config: samplers and library under ``background_knowledge``, gt X_0 + X_1."""
    cfg = {
        "format_version": 5,
        "dataset_name": "eq",
        "benchmark": "bench",
        "version": "1.0.0",
        "ranking_function": "rmse",
        "ground_truth": ["X_0", "+", "X_1"],
        "ground_truth_constants": None,
        "background_knowledge": {
            "symbol_library": (library or SymbolLibrary.default_symbols(2)).to_dict(),
            "samplers": None if samplers is None else [s.to_dict() for s in samplers],
        },
    }
    cfg.update(over)
    return cfg


_NO_LIBRARY = {**_config(), "background_knowledge": {"samplers": [s.to_dict() for s in _DEFAULT_SAMPLERS]}}


def _npz_bytes(X, y=None):
    buf = io.BytesIO()
    np.savez(buf, X=X) if y is None else np.savez(buf, X=X, y=y)
    return buf.getvalue()


def _npy_bytes(a):
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def _write_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in members.items():
            zf.writestr(name, content)


def _array_ds(name, benchmark, offset):
    """Dataset from arrays; X lies outside any sampler range, so it can only come from an archive."""
    X = np.arange(8.0).reshape(4, 2) + offset
    return Dataset(
        X,
        SymbolLibrary.default_symbols(2),
        ground_truth=["X_0", "+", "X_1"],
        y=X.sum(axis=1),
        dataset_name=name,
        benchmark=benchmark,
        version="1.0.0",
    )


def _write_share_archive(zip_path, tmp_path, monkeypatch):
    """share.save a grid of b1/a, b1/a2 and b2/c (version 1.0.0) from a separate sender cache."""
    from SRToolkit import share
    from SRToolkit.approaches import ProGED
    from SRToolkit.experiments import ExperimentGrid

    monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: tmp_path / "sender")
    datasets = [_array_ds("a", "b1", 10.0), _array_ds("a2", "b1", 20.0), _array_ds("c", "b2", 40.0)]
    grid = ExperimentGrid(datasets, [ProGED()], num_experiments=1, results_dir=str(tmp_path / "run"))
    share.save(grid, zip_path)
    monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: tmp_path / "cache")
    return datasets


def _write_bad_zip(members):
    def build(zip_path, tmp_path, monkeypatch):
        _write_zip(zip_path, members)

    return build


def _no_archive(zip_path, tmp_path, monkeypatch):
    pass


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Point the data cache at ``tmp_path / "cache"``."""
    root = tmp_path / "cache"
    monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: root)
    return root


class _Custom(DataSource):
    """A user-defined source (the documented extension point)."""

    def __init__(self, param):
        self.param = param

    def to_dict(self):
        return {"source_class": f"{type(self).__module__}.{type(self).__qualname__}", "param": self.param}

    @classmethod
    def from_dict(cls, d):
        return cls(d["param"])

    def materialize(self, cache_path, config):
        raise NotImplementedError


class _NoFromDict(DataSource):
    """A subclass that forgets to override ``from_dict``."""

    def to_dict(self):
        return {"source_class": f"{type(self).__module__}.{type(self).__qualname__}"}

    def materialize(self, cache_path, config):
        raise NotImplementedError


class _Ok(DataSource):
    """Records its call and writes a small file."""

    def __init__(self, calls):
        self.calls = calls

    def to_dict(self):
        return {"source_class": "unused"}

    @classmethod
    def from_dict(cls, d):
        raise NotImplementedError

    def materialize(self, cache_path, config):
        self.calls.append("ok")
        np.savez(cache_path, X=np.ones((2, 2)))


class _Boom(DataSource):
    """Records its call and raises the given exception."""

    def __init__(self, error, calls=None):
        self.error = error
        self.calls = calls if calls is not None else []

    def to_dict(self):
        return {"source_class": "unused"}

    @classmethod
    def from_dict(cls, d):
        raise NotImplementedError

    def materialize(self, cache_path, config):
        self.calls.append("boom")
        raise self.error


_FIRST_ERROR = OSError("first failure")
_LAST_ERROR = ValueError("last failure")


# ---------------------------------------------------------------------------
# DataSource: from_dict dispatch and the to_dict of every source
# ---------------------------------------------------------------------------
class TestDataSource:
    @pytest.mark.parametrize(
        "source",
        [
            UrlSource("https://example.org/a.zip"),
            SampleSource(n_samples=5, seed=2),
            SampleSource(n_samples=5, seed=None),
            FallbackSource([UrlSource("https://example.org/a.zip"), SampleSource(n_samples=5, seed=2)]),
            FallbackSource([UrlSource("https://example.org/a.zip")]),
            NoisySource(UrlSource("https://example.org/a.zip"), "eq", 0.05, kind="laplace", seed=7),
        ],
        ids=["url", "sample", "sample-unseeded", "fallback-nested", "fallback-single", "noisy"],
    )
    def test_from_dict_round_trips_each_source(self, source):
        """from_dict rebuilds a source from its JSON'd to_dict. (clause)"""
        restored = DataSource.from_dict(json.loads(json.dumps(source.to_dict())))
        assert type(restored) is type(source)
        assert restored.to_dict() == source.to_dict()

    def test_from_dict_none_returns_none(self):
        """from_dict(None) returns None: data supplied directly. (clause)"""
        assert DataSource.from_dict(None) is None

    def test_from_dict_reconstructs_user_subclass(self):
        """A user-defined subclass round-trips without a registry. (clause)"""
        restored = DataSource.from_dict(json.loads(json.dumps(_Custom(7).to_dict())))
        assert type(restored) is _Custom
        assert restored.param == 7

    @pytest.mark.parametrize(
        "make, expected",
        [
            (
                lambda: UrlSource("https://example.org/a.zip"),
                {"source_class": f"{_MOD}.UrlSource", "url": "https://example.org/a.zip"},
            ),
            (
                lambda: SampleSource(n_samples=5, seed=2),
                {"source_class": f"{_MOD}.SampleSource", "n_samples": 5, "seed": 2},
            ),
            (
                lambda: SampleSource(),
                {"source_class": f"{_MOD}.SampleSource", "n_samples": 10000, "seed": None},
            ),
            (
                lambda: FallbackSource([UrlSource("u.zip"), SampleSource(n_samples=5, seed=2)]),
                {
                    "source_class": f"{_MOD}.FallbackSource",
                    "sources": [
                        {"source_class": f"{_MOD}.UrlSource", "url": "u.zip"},
                        {"source_class": f"{_MOD}.SampleSource", "n_samples": 5, "seed": 2},
                    ],
                },
            ),
            (
                lambda: NoisySource(SampleSource(n_samples=5, seed=2), "eq", 0.1, seed=3),
                {
                    "source_class": f"{_MOD}.NoisySource",
                    "source": {"source_class": f"{_MOD}.SampleSource", "n_samples": 5, "seed": 2},
                    "base_key": "eq",
                    "level": 0.1,
                    "kind": "gaussian",
                    "seed": 3,
                },
            ),
        ],
        ids=["url", "sample", "sample-defaults", "fallback", "noisy"],
    )
    def test_to_dict_lists_parameters_and_class_path(self, make, expected):
        """to_dict holds the parameters and the class path. (clause)"""
        # Built inside the test, so the constructor defaults are checked too.
        assert make().to_dict() == expected

    @pytest.mark.parametrize(
        "d, exc, match",
        [
            ({"url": "u.zip"}, KeyError, "source_class"),
            ({"source_class": "no_such_module_xyz.Source"}, ImportError, "no_such_module_xyz"),
            ({"source_class": f"{_MOD}.NoSuchSource"}, ImportError, "NoSuchSource"),
            ({"source_class": "SRToolkit.evaluation.ranking.RMSERanking"}, TypeError, "RMSERanking"),
        ],
        ids=["no-class-key", "missing-module", "missing-class", "not-a-source"],
    )
    def test_from_dict_invalid_raises(self, d, exc, match):
        """A dict naming no importable DataSource raises. (clause)"""
        with pytest.raises(exc, match=match):
            DataSource.from_dict(d)

    @pytest.mark.parametrize(
        "cls",
        [UrlSource, SampleSource, FallbackSource, NoisySource],
        ids=["url", "sample", "fallback", "noisy"],
    )
    def test_subclass_from_dict_none_raises(self, cls):
        """A subclass's from_dict(None) raises ValueError. (clause)"""
        with pytest.raises(ValueError, match="None"):
            cls.from_dict(None)

    def test_from_dict_without_override_raises(self):
        """A subclass without its own from_dict cannot be rebuilt. (detail)"""
        # Decided: the base dispatch delegating to a non-overriding subclass raises NotImplementedError.
        with pytest.raises(NotImplementedError, match="_NoFromDict"):
            DataSource.from_dict(_NoFromDict().to_dict())


# ---------------------------------------------------------------------------
# UrlSource.materialize (archives served from tmp_path over localhost)
# ---------------------------------------------------------------------------
class TestUrlSource:
    @pytest.mark.parametrize(
        "layout",
        [
            {"eq1.npz": None},
            {"benchmark.json": "{}", "data/eq1.npz": None},
            {"data/": "", "data/eq1.npz": None},
        ],
        ids=["flat", "hosted-data-prefix", "with-directory-entry"],
    )
    def test_materialize_extracts_dataset_file(self, cache, http_dir, monkeypatch, layout):
        """<key>.npz at the root or under data/ lands at cache_path; 60 s timeout. (clause)"""
        served, base = http_dir
        X = np.arange(8.0).reshape(4, 2) + 10
        y = X.sum(axis=1)
        _write_zip(served / "a.zip", {k: _npz_bytes(X, y) if v is None else v for k, v in layout.items()})
        calls = []
        real_urlopen = data_source.urlopen

        def recording_urlopen(url, *args, **kwargs):
            calls.append(kwargs)
            return real_urlopen(url, *args, **kwargs)

        monkeypatch.setattr(data_source, "urlopen", recording_urlopen)
        path = data_cache.dataset_path("bench", "1.0.0", "eq1")

        UrlSource(f"{base}/a.zip").materialize(path, {})

        assert calls == [{"timeout": 60}]
        with np.load(path) as data:
            np.testing.assert_array_equal(data["X"], X)
            np.testing.assert_array_equal(data["y"], y)

    def test_materialize_takes_own_part_of_share_archive(self, tmp_path, monkeypatch, http_dir):
        """Only the own benchmark+version part of a share archive is taken. (clause)"""
        served, base = http_dir
        a, a2, _ = _write_share_archive(served / "run.zip", tmp_path, monkeypatch)
        # Detail (decided): the stale .meta.json sidecar of an overwritten file is removed.
        stale_meta = data_cache.dataset_path("b1", "1.0.0", "a2").with_suffix(".meta.json")
        stale_meta.parent.mkdir(parents=True)
        stale_meta.write_text('{"source_hash": "stale"}')

        UrlSource(f"{base}/run.zip").materialize(data_cache.dataset_path("b1", "1.0.0", "a"), {})

        assert sorted((tmp_path / "cache").rglob("*.npz")) == sorted(
            [data_cache.dataset_path("b1", "1.0.0", "a"), data_cache.dataset_path("b1", "1.0.0", "a2")]
        )
        with np.load(data_cache.dataset_path("b1", "1.0.0", "a")) as data:
            np.testing.assert_array_equal(data["X"], a.X)
        with np.load(data_cache.dataset_path("b1", "1.0.0", "a2")) as data:
            np.testing.assert_array_equal(data["X"], a2.X)
        assert not stale_meta.exists()

    def test_materialize_writes_sibling_files_and_overwrites(self, cache, http_dir):
        """Every data file is written, test/aux keys too, overwriting. (clause)"""
        served, base = http_dir
        _write_zip(
            served / "a.zip",
            {
                "eq1.npz": _npz_bytes(np.full((2, 2), 1.0)),
                "eq2.npz": _npz_bytes(np.full((2, 2), 2.0)),
                "eq1/test.npz": _npz_bytes(np.full((2, 2), 3.0)),
                "eq1/aux/k.npz": _npz_bytes(np.full((2, 2), 4.0)),
            },
        )
        old_eq2 = data_cache.dataset_path("bench", "1.0.0", "eq2")
        old_eq2.parent.mkdir(parents=True)
        np.savez(old_eq2, X=np.full((3, 2), -1.0))

        UrlSource(f"{base}/a.zip").materialize(data_cache.dataset_path("bench", "1.0.0", "eq1"), {})

        def x_of(key):
            with np.load(data_cache.dataset_path("bench", "1.0.0", key)) as data:
                return data["X"]

        np.testing.assert_array_equal(x_of("eq1"), np.full((2, 2), 1.0))
        np.testing.assert_array_equal(x_of("eq2"), np.full((2, 2), 2.0))
        np.testing.assert_array_equal(x_of("eq1/test"), np.full((2, 2), 3.0))
        np.testing.assert_array_equal(x_of("eq1/aux/k"), np.full((2, 2), 4.0))

    @pytest.mark.parametrize(
        "build, key, exc, match",
        [
            (_no_archive, ("bench", "1.0.0", "eq1"), urllib.error.URLError, "404"),
            (_write_bad_zip({"readme.txt": "no data"}), ("bench", "1.0.0", "eq1"), RuntimeError, "eq1"),
            (
                _write_bad_zip({"eq1.npz": _npz_bytes(np.ones((2, 2))), "../evil.npz": _npz_bytes(np.ones((2, 2)))}),
                ("bench", "1.0.0", "eq1"),
                ValueError,
                "evil.npz",
            ),
            (_write_share_archive, ("b3", "1.0.0", "a3"), RuntimeError, "a3"),
        ],
        ids=["unreachable", "no-file-for-key", "member-outside-folder", "share-without-own-part"],
    )
    def test_materialize_invalid_archive_raises(self, tmp_path, monkeypatch, http_dir, build, key, exc, match):
        """A missing or unusable archive raises and writes nothing. (clause)"""
        served, base = http_dir
        monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: tmp_path / "cache")
        build(served / "a.zip", tmp_path, monkeypatch)

        with pytest.raises(exc, match=match):
            UrlSource(f"{base}/a.zip").materialize(data_cache.dataset_path(*key), {})

        assert list((tmp_path / "cache").rglob("*.npz")) == []

    def test_materialize_missing_key_raises_even_with_old_file(self, cache, http_dir):
        """No file for the key raises although an old one exists. (clause)"""
        served, base = http_dir
        _write_zip(served / "a.zip", {"other.npz": _npz_bytes(np.full((2, 2), 2.0))})
        old = data_cache.dataset_path("bench", "1.0.0", "eq1")
        old.parent.mkdir(parents=True)
        np.savez(old, X=np.full((3, 2), -1.0))

        with pytest.raises(RuntimeError, match="eq1"):
            UrlSource(f"{base}/a.zip").materialize(old, {})

        with np.load(old) as data:
            np.testing.assert_array_equal(data["X"], np.full((3, 2), -1.0))
        assert not data_cache.dataset_path("bench", "1.0.0", "other").exists()

    def test_materialize_extracts_only_data_files_and_readme(self, cache, http_dir):
        """Only .npz, .npy and the top-level readme are extracted. (detail)"""
        # Decided: *.npz and *.npy files, plus a file named readme* (any case) at the top of the
        # dataset's part, go into the version folder; every other file is skipped.
        served, base = http_dir
        _write_zip(
            served / "a.zip",
            {
                "eq1.npz": _npz_bytes(np.ones((2, 2))),
                "eq1_gt.npy": _npy_bytes(np.ones((3, 2))),
                "README.md": "# bench",
                "readme/notes.txt": "not at the top",
                "notes.txt": "not data",
            },
        )
        path = data_cache.dataset_path("bench", "1.0.0", "eq1")

        UrlSource(f"{base}/a.zip").materialize(path, {})

        assert sorted(p.name for p in path.parent.iterdir()) == ["README.md", "eq1.npz", "eq1_gt.npy"]


# ---------------------------------------------------------------------------
# SampleSource
# ---------------------------------------------------------------------------
class TestSampleSource:
    @pytest.mark.parametrize("n", [1, 7], ids=["n=1", "n=7"])
    def test_materialize_draws_each_column_from_its_sampler(self, tmp_path, n):
        """n_samples rows; column j from sampler j; parent dirs created. (clause)"""
        path = tmp_path / "new" / "dir" / "d.npz"
        SampleSource(n_samples=n, seed=0).materialize(path, _config())
        with np.load(path) as data:
            X = data["X"]
        assert X.shape == (n, 2)
        assert ((X[:, 0] >= 10) & (X[:, 0] <= 11)).all()
        assert ((X[:, 1] >= -3) & (X[:, 1] <= -2)).all()

    @pytest.mark.parametrize(
        "over, expected_y",
        [
            ({}, lambda X: X[:, 0] + X[:, 1]),
            (
                {
                    "ground_truth": ["X_0", "*", "C_1"],
                    "ground_truth_constants": [Constant("C_1", value=3.0, fixed=True).to_dict()],
                },
                lambda X: 3.0 * X[:, 0],
            ),
        ],
        ids=["plain", "fixed-constant"],
    )
    def test_materialize_y_is_ground_truth_on_x(self, tmp_path, over, expected_y):
        """y is the ground truth, with its constants, evaluated on X. (clause)"""
        path = tmp_path / "d.npz"
        SampleSource(n_samples=6, seed=0).materialize(path, _config(**over))
        with np.load(path) as data:
            np.testing.assert_allclose(data["y"], expected_y(data["X"]))

    def test_materialize_without_targets_writes_only_x(self, tmp_path):
        """A ranking without targets (BED) gets X only, free C allowed. (clause)"""
        path = tmp_path / "d.npz"
        cfg = _config(ranking_function="bed", ground_truth=["X_0", "*", "C"])
        SampleSource(n_samples=6, seed=0).materialize(path, cfg)
        with np.load(path) as data:
            assert data["X"].shape == (6, 2)
            assert "y" not in data

    def test_materialize_redraws_non_finite_rows(self, tmp_path):
        """Rows with a non-finite target are redrawn, y matches X. (clause)"""
        path = tmp_path / "d.npz"
        cfg = _config(samplers=_MIRRORED, ground_truth=["sqrt", "(", "X_0", ")"])
        SampleSource(n_samples=50, seed=0).materialize(path, cfg)
        with np.load(path) as data:
            assert data["X"].shape == (50, 2)
            assert np.isfinite(data["y"]).all()
            np.testing.assert_array_equal(data["y"], np.sqrt(data["X"][:, 0]))

    def test_materialize_redraws_targets_above_float32(self, tmp_path):
        """Rows with |y| above the float32 range are redrawn, also negative ones; y matches X. (clause)"""
        path = tmp_path / "d.npz"
        cfg = _config(samplers=[UniformSampling(0, 200)] * 2, ground_truth=["u-", "exp", "(", "X_0", ")"])
        SampleSource(n_samples=200, seed=0).materialize(path, cfg)
        with np.load(path) as data:
            assert data["X"].shape == (200, 2)
            assert 1e30 < np.abs(data["y"]).max() <= np.finfo(np.float32).max
            np.testing.assert_allclose(data["y"], -np.exp(data["X"][:, 0]))

    def test_materialize_seed_determines_data(self, tmp_path):
        """Same seed gives the same data, another seed other data. (clause)"""
        SampleSource(n_samples=20, seed=3).materialize(tmp_path / "a.npz", _config())
        SampleSource(n_samples=20, seed=3).materialize(tmp_path / "b.npz", _config())
        SampleSource(n_samples=20, seed=4).materialize(tmp_path / "c.npz", _config())
        a, b, c = np.load(tmp_path / "a.npz"), np.load(tmp_path / "b.npz"), np.load(tmp_path / "c.npz")
        np.testing.assert_array_equal(a["X"], b["X"])
        np.testing.assert_array_equal(a["y"], b["y"])
        assert not np.array_equal(a["X"], c["X"])

    def test_materialize_unseeded_differs_between_calls(self, tmp_path):
        """seed=None gives different data each time. (clause)"""
        SampleSource(n_samples=20).materialize(tmp_path / "a.npz", _config())
        SampleSource(n_samples=20).materialize(tmp_path / "b.npz", _config())
        assert not np.array_equal(np.load(tmp_path / "a.npz")["X"], np.load(tmp_path / "b.npz")["X"])

    @pytest.mark.parametrize(
        "seed, ranking", [(3, "rmse"), (None, "rmse"), (3, "bed")], ids=["seeded", "unseeded", "bed-seeded"]
    )
    def test_materialize_leaves_global_random_state_untouched(self, tmp_path, seed, ranking):
        """NumPy's global random state is never touched. (clause)"""
        np.random.seed(12345)
        before = np.random.get_state()
        SampleSource(n_samples=5, seed=seed).materialize(tmp_path / "d.npz", _config(ranking_function=ranking))
        after = np.random.get_state()
        np.testing.assert_array_equal(after[1], before[1])
        assert after[2] == before[2]

    def test_materialize_uses_own_samplers(self, tmp_path):
        """The source's own samplers replace the config's. (clause)"""
        SampleSource(6, 0, [UniformSampling(5, 6), (7, 8)]).materialize(tmp_path / "a.npz", _config())
        reference = _config(samplers=(UniformSampling(5, 6), UniformSampling(7, 8)))
        SampleSource(6, 0).materialize(tmp_path / "b.npz", reference)
        a, b = np.load(tmp_path / "a.npz"), np.load(tmp_path / "b.npz")
        assert ((a["X"][:, 0] >= 5) & (a["X"][:, 0] <= 6) & (a["X"][:, 1] >= 7) & (a["X"][:, 1] <= 8)).all()
        np.testing.assert_array_equal(a["X"], b["X"])
        np.testing.assert_array_equal(a["y"], b["y"])

    def test_materialize_does_not_mutate_config(self, tmp_path):
        """The config dict is left unchanged. (implied)"""
        cfg = _config(
            ground_truth=["X_0", "*", "C_1"],
            ground_truth_constants=[Constant("C_1", value=3.0, fixed=True).to_dict()],
        )
        expected = copy.deepcopy(cfg)
        SampleSource(n_samples=5, seed=0).materialize(tmp_path / "d.npz", cfg)
        assert cfg == expected

    @pytest.mark.parametrize(
        "cfg, match",
        [
            (_config(samplers=None), "samplers"),
            (_config(ranking_function="foo"), "foo"),
            (_config(ground_truth=None), "targets"),
            (_config(ground_truth=["X_0", "*", "C"]), r"\bC\b"),
            (_config(samplers=_MIRRORED, ground_truth=["ln", "(", "X_0", "*", "X_0", "-", "2", ")"]), r"'eq'.*finite"),
        ],
        ids=["no-samplers", "unknown-alias", "no-ground-truth", "free-constant", "never-finite"],
    )
    def test_materialize_unusable_config_raises(self, tmp_path, cfg, match):
        """An unusable config raises ValueError naming it; no file. (clause)"""
        path = tmp_path / "d.npz"
        with pytest.raises(ValueError, match=match):
            SampleSource(n_samples=5, seed=0).materialize(path, cfg)
        assert not path.exists()

    def test_materialize_own_samplers_wrong_count_raises(self, tmp_path):
        """Own samplers not one per variable: ValueError, no file. (detail)"""
        # Decided: materialize checks the count against the config's symbol library.
        path = tmp_path / "d.npz"
        with pytest.raises(ValueError, match=r"(?s)(?=.*samplers)(?=.*1 samplers)(?=.*2 variables)"):
            SampleSource(5, 0, [(0, 1)]).materialize(path, _config())
        assert not path.exists()

    @pytest.mark.parametrize(
        "ranking, exc, match",
        [
            ("SRToolkit.dataset.sampling.UniformSampling", TypeError, "UniformSampling"),
            ("no_such_module_xyz.Ranking", ImportError, "no_such_module_xyz"),
        ],
        ids=["not-a-ranking", "missing-module"],
    )
    def test_materialize_bad_ranking_path_raises(self, tmp_path, ranking, exc, match):
        """A bad import-path ranking raises TypeError / ImportError. (clause)"""
        path = tmp_path / "d.npz"
        with pytest.raises(exc, match=match):
            SampleSource(n_samples=5, seed=0).materialize(path, _config(ranking_function=ranking))
        assert not path.exists()

    @pytest.mark.parametrize(
        "ground_truth, specs, match",
        [
            (["X_0", "*", "C_1"], [Constant(value=1.0, fixed=True)], "label"),
            (["X_0", "*", "C_1"], [Constant("C_1", value=1.0, fixed=True)] * 2, "C_1"),
            (["X_0", "*", "C_1"], [Constant("C_9", value=1.0, fixed=True)], "C_9"),
            (["X_0", "*", "C_1", "+", "C"], [Constant("C_1", value=3.0, fixed=True)], r"'eq'.*\bC\b"),
            # Regression (issue #4): a free constant used to reach the Cython backend, which read past the
            # empty constant array and returned garbage y.
            (["X_0", "*", "C_1"], [], r"\bC_1\b"),
            (["X_0", "*", "C_1"], [Constant("C_1", value=1.0)], r"\bC_1\b"),
        ],
        ids=["no-label", "duplicate-label", "label-not-in-expr", "fixed-plus-free", "labelled", "spec-not-fixed"],
    )
    def test_materialize_bad_constant_specs_raise(self, tmp_path, ground_truth, specs, match):
        """Constant specs that do not fit the ground truth raise. (detail)"""
        # Decided: ValueError naming the offending label (or the missing label / free constant);
        # the message names the dataset ('eq'), checked in one case here and in never-finite.
        path = tmp_path / "d.npz"
        cfg = _config(ground_truth=ground_truth, ground_truth_constants=[s.to_dict() for s in specs])
        with pytest.raises(ValueError, match=match):
            SampleSource(n_samples=5, seed=0).materialize(path, cfg)
        assert not path.exists()

    @pytest.mark.parametrize(
        "cfg, active, expected_y",
        [
            (
                {
                    **{k: v for k, v in _config().items() if k != "background_knowledge"},
                    "format_version": 3,
                    "symbol_library": _LIB_SQ.to_dict(),
                    "samplers": [s.to_dict() for s in _DEFAULT_SAMPLERS],
                    "ground_truth": _GT_SQ,
                },
                _NO_ACTIVE,
                lambda X: X[:, 0] ** 2 + X[:, 1],
            ),
            (_config(library=_LIB_SQ, ground_truth=_GT_SQ), _NO_ACTIVE, lambda X: X[:, 0] ** 2 + X[:, 1]),
            (
                {
                    **{k: v for k, v in _config().items() if k not in ("background_knowledge", "ranking_function")},
                    "background_knowledge": {"samplers": [s.to_dict() for s in _DEFAULT_SAMPLERS]},
                },
                _NO_ACTIVE,
                lambda X: X[:, 0] + X[:, 1],
            ),
            (_NO_LIBRARY, SymbolLibrary.from_symbol_list(["*"], num_variables=2), lambda X: X[:, 0] + X[:, 1]),
        ],
        ids=["format-3", "format-5", "no-library-no-ranking", "active-library-ignored"],
    )
    @pytest.mark.filterwarnings("error")
    def test_materialize_reads_both_config_layouts(self, tmp_path, cfg, active, expected_y):
        """Samplers/library at top level or in background_knowledge. (detail)"""
        # Decided: formats 2-3 keep them at the top level, 4-5 under background_knowledge; no
        # "ranking_function" means "rmse" (no warning); no library means the default symbols,
        # whatever library is active in a `with library:` block.
        path = tmp_path / "d.npz"
        with active:
            SampleSource(n_samples=6, seed=0).materialize(path, cfg)
        with np.load(path) as data:
            np.testing.assert_allclose(data["y"], expected_y(data["X"]))

    @pytest.mark.parametrize(
        "make, extra",
        [
            (lambda: SampleSource(6, 0), {}),
            (
                lambda: SampleSource(6, 0, [(5, 6), UniformSampling(7, 8)]),
                {"samplers": [UniformSampling(5, 6).to_dict(), UniformSampling(7, 8).to_dict()]},
            ),
        ],
        ids=["no-samplers", "own-samplers"],
    )
    def test_to_dict_from_dict_samplers(self, make, extra):
        """Own samplers are saved only if set, pairs as UniformSampling. (clause)"""
        d = make().to_dict()
        assert d == {"source_class": f"{_MOD}.SampleSource", "n_samples": 6, "seed": 0, **extra}
        assert SampleSource.from_dict(d).to_dict() == d

    def test_from_dict_fills_defaults(self):
        """from_dict without n_samples/seed uses 10000 and None. (detail)"""
        # Decided: missing keys take the constructor defaults.
        source = SampleSource.from_dict({"source_class": f"{_MOD}.SampleSource"})
        assert source.n_samples == 10000
        assert source.seed is None

    @pytest.mark.parametrize(
        "n_samples, exc",
        [(True, TypeError), (2.5, TypeError), ("10", TypeError), (0, ValueError), (-1, ValueError)],
        ids=["bool", "float", "str", "zero", "negative"],
    )
    def test_invalid_n_samples_raises(self, n_samples, exc):
        """A non-int or < 1 n_samples raises TypeError / ValueError. (clause)"""
        with pytest.raises(exc, match="n_samples"):
            SampleSource(n_samples=n_samples)

    @pytest.mark.parametrize(
        "samplers, exc",
        [
            ([], TypeError),
            ({"X_0": (0, 1), "X_1": (0, 1)}, TypeError),
            ([(0, 1, 2), (0, 1)], TypeError),
            ([("a", "b"), (0, 1)], TypeError),
            ([5, (0, 1)], TypeError),
            ([np.array([0, 5]), (0, 1)], TypeError),
            ([(5, 1), (0, 1)], ValueError),
            ([(0, float("inf")), (0, 1)], ValueError),
            ({(0, 1), (50, 60)}, TypeError),
            ((pair for pair in [(0, 1), (0, 1)]), TypeError),
        ],
        ids=["empty", "mapping", "three-values", "strings", "not-a-sampler", "numpy-array", "low-above-high",
             "infinite-bound", "set", "generator"],
    )  # fmt: skip
    def test_invalid_samplers_raise(self, samplers, exc):
        """Bad samplers raise TypeError, a bad pair ValueError. (clause)"""
        # detail (decided): empty samplers and a NumPy array as a pair are TypeErrors
        # set, generator (regression): unordered or unsized collections were accepted or failed unprefixed
        with pytest.raises(exc, match="samplers"):
            SampleSource(5, 0, samplers)


# ---------------------------------------------------------------------------
# FallbackSource
# ---------------------------------------------------------------------------
class TestFallbackSource:
    @pytest.mark.filterwarnings("error")
    def test_materialize_stops_at_first_success(self, tmp_path):
        """The first succeeding source is used; later ones not tried. (clause)"""
        calls = []
        path = tmp_path / "d.npz"
        FallbackSource([_Ok(calls), _Boom(_LAST_ERROR, calls)]).materialize(path, {})
        assert calls == ["ok"]
        assert path.exists()

    def test_materialize_samples_when_download_fails(self, cache, tmp_path, http_dir):
        """A failed download warns, then the data is sampled. (clause)"""
        _, base = http_dir
        path = data_cache.dataset_path("bench", "1.0.0", "eq")
        source = FallbackSource([UrlSource(f"{base}/missing.zip"), SampleSource(n_samples=5, seed=0)])

        with pytest.warns(UserWarning) as record:
            source.materialize(path, _config())

        (warning,) = [w for w in record if w.category is UserWarning]
        assert "UrlSource" in str(warning.message)
        assert "404" in str(warning.message)
        SampleSource(n_samples=5, seed=0).materialize(tmp_path / "ref.npz", _config())
        with np.load(path) as data, np.load(tmp_path / "ref.npz") as ref:
            np.testing.assert_array_equal(data["X"], ref["X"])
            np.testing.assert_array_equal(data["y"], ref["y"])

    @pytest.mark.parametrize(
        "sources, n_warnings",
        [([_Boom(_LAST_ERROR)], 0), ([_Boom(_FIRST_ERROR), _Boom(_LAST_ERROR)], 1)],
        ids=["one-source", "two-sources"],
    )
    def test_materialize_all_fail_raises_chained(self, tmp_path, sources, n_warnings):
        """All failing: RuntimeError from the last error; warn but last. (clause)"""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="failed") as excinfo:
                FallbackSource(sources).materialize(tmp_path / "d.npz", {})
        assert excinfo.value.__cause__ is _LAST_ERROR
        assert len([w for w in caught if issubclass(w.category, UserWarning)]) == n_warnings

    @pytest.mark.parametrize(
        "make",
        [
            lambda: FallbackSource([]),
            lambda: FallbackSource.from_dict({"source_class": f"{_MOD}.FallbackSource", "sources": []}),
        ],
        ids=["constructor", "from_dict"],
    )
    def test_empty_sources_raises(self, make):
        """An empty source list raises ValueError. (clause)"""
        with pytest.raises(ValueError, match="source"):
            make()


# ---------------------------------------------------------------------------
# NoisySource: the base data plus noise
# ---------------------------------------------------------------------------
def _base_path():
    return data_cache.dataset_path("bench", "1.0.0", "eq")


def _write_base_without_y():
    _base_path().parent.mkdir(parents=True, exist_ok=True)
    np.savez(_base_path(), X=np.ones((3, 2)))


class TestNoisySource:
    def test_materialize_builds_base_then_adds_noise(self, cache, tmp_path):
        """A missing base is cached first; y gets with_noise's noise. (clause)"""
        path = data_cache.dataset_path("bench", "1.0.0", "eq_noisy")
        NoisySource(SampleSource(n_samples=50, seed=0), "eq", 0.1, seed=1).materialize(
            path, _config(dataset_name="eq_noisy")
        )
        SampleSource(n_samples=50, seed=0).materialize(tmp_path / "ref.npz", _config())
        with np.load(_base_path()) as base, np.load(tmp_path / "ref.npz") as ref, np.load(path) as out:
            np.testing.assert_array_equal(base["X"], ref["X"])
            np.testing.assert_array_equal(base["y"], ref["y"])
            np.testing.assert_array_equal(out["X"], ref["X"])
            expected = Dataset(ref["X"], SymbolLibrary.default_symbols(2), y=ref["y"]).with_noise(0.1, seed=1).y
            np.testing.assert_array_equal(out["y"], expected)

    def test_materialize_reuses_cached_base(self, cache):
        """A cached base is reused; the base source is not called. (clause)"""
        X, y = np.arange(6.0).reshape(3, 2), np.array([1.0, 2.0, 3.0])
        _base_path().parent.mkdir(parents=True, exist_ok=True)
        np.savez(_base_path(), X=X, y=y)
        path = data_cache.dataset_path("bench", "1.0.0", "eq_noisy")
        # _Custom.materialize raises, so calling the base source would fail the test.
        NoisySource(_Custom(7), "eq", 0.1, seed=1).materialize(path, _config(dataset_name="eq_noisy"))
        with np.load(path) as out:
            np.testing.assert_array_equal(out["X"], X)
            assert not np.array_equal(out["y"], y)

    @pytest.mark.parametrize(
        "setup, error, match",
        [
            (_write_base_without_y, ValueError, r"\by\b"),
            (lambda: None, NotImplementedError, None),
        ],
        ids=["base-no-y", "source-fails"],
    )
    def test_materialize_raises(self, cache, setup, error, match):
        """A base without y raises ValueError; errors of source propagate. (clause)"""
        setup()
        path = data_cache.dataset_path("bench", "1.0.0", "eq_noisy")
        with pytest.raises(error, match=match):
            NoisySource(_Custom(7), "eq", 0.1, seed=1).materialize(path, _config(dataset_name="eq_noisy"))

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"level": "0.1"}, TypeError, "level"),
            ({"level": -0.1}, ValueError, "level"),
            ({"level": float("inf")}, ValueError, "level"),
            ({"level": 0.1, "kind": "cauchy"}, ValueError, "kind"),
            ({"level": 0.1, "seed": None}, TypeError, "seed"),
            ({"level": 0.1, "seed": True}, TypeError, "seed"),
        ],
        ids=["string", "negative", "infinite", "kind", "seed-none", "seed-bool"],
    )
    def test_invalid_raises(self, kwargs, error, match):
        """A non-real, negative or infinite level, unknown kind or non-int seed raises. (clause)"""
        with pytest.raises(error, match=match):
            NoisySource(SampleSource(n_samples=5, seed=0), "eq", **{"seed": 1, **kwargs})
