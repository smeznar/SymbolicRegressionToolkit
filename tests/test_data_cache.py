"""
Tests for SRToolkit.dataset.data_cache.
"""

import copy
import io
import tempfile
import warnings
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import platformdirs
import pytest

from SRToolkit.dataset import data_cache
from SRToolkit.dataset.data_source import DataSource, SampleSource, UrlSource
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils.free_constants import Constant

_SYMBOL_LIST = ["+", "-", "*", "/", "u-", "sqrt", "sin", "cos", "exp", "ln", "C"]


def _simple_dataset_config(name: str = "test_ds", benchmark: str = "test_bench", version: str = "1.0.0") -> dict:
    """Return a minimal format_version=3 dataset config for use in tests."""
    return {
        "format_version": 3,
        "dataset_name": name,
        "benchmark": benchmark,
        "version": version,
        "symbol_library": SymbolLibrary.from_symbol_list(_SYMBOL_LIST, 2).to_dict(),
        "ranking_function": "rmse",
        "max_evaluations": 100,
        "success_threshold": 1e-6,
        "original_equation": "y = x0 + x1",
        "seed": 0,
        "dataset_metadata": None,
        "kwargs": {},
        "samplers": [
            {
                "sampler_class": "SRToolkit.dataset.sampling.UniformSampling",
                "min_value": 0,
                "max_value": 1,
                "mirror": True,
            },
            {
                "sampler_class": "SRToolkit.dataset.sampling.UniformSampling",
                "min_value": 0,
                "max_value": 1,
                "mirror": True,
            },
        ],
        "ground_truth": ["X_0", "+", "X_1"],
        "data_source": {"source_class": "SRToolkit.dataset.data_source.SampleSource", "n_samples": 20, "seed": 0},
    }


_UNIFORM = {
    "sampler_class": "SRToolkit.dataset.sampling.UniformSampling",
    "min_value": 0,
    "max_value": 1,
    "mirror": True,
}
_C1 = Constant(label="C_1", value=2.0, fixed=True).to_dict()


def _migrated(cfg: dict) -> dict:
    """``Dataset.from_dict(cfg).to_dict()``, loaded in a throwaway cache (not the user's)."""
    with tempfile.TemporaryDirectory() as tmp, mock.patch("SRToolkit.dataset.data_cache.data_root", lambda: Path(tmp)):
        return Dataset.from_dict(cfg).to_dict()


_BASE = _migrated({**_simple_dataset_config(), "data_source": SampleSource(n_samples=5, seed=0).to_dict()})
_OLD_LAYOUT = _simple_dataset_config()
_OLD_LAYOUT_MIGRATED = _migrated(_OLD_LAYOUT)


def _config(**changes) -> dict:
    """Format-5 config of a 2-variable dataset: y = X_0 + X_1, 5 sampled rows."""
    return {**copy.deepcopy(_BASE), **changes}


def _with_samplers(cfg: dict, samplers: list) -> dict:
    return {**cfg, "background_knowledge": {**cfg["background_knowledge"], "samplers": samplers}}


def _write_sentinel(path: Path) -> None:
    """Overwrite a cached file with X = zeros((1, 1)), to tell "kept" from "regenerated"."""
    np.savez(path, X=np.zeros((1, 1)))


def _x_shape(path: Path) -> tuple:
    with np.load(path) as data:
        return data["X"].shape


def _npz(path: Path) -> Path:
    """Write a small .npz at ``path`` (creating its folders) and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=np.ones((3, 2)))
    return path


def _cached_triples() -> set:
    return {(e["benchmark"], e["version"], e["key"]) for e in data_cache.list()}


class _FailingSource(DataSource):
    """Writes a partial file, then fails (like an interrupted download)."""

    def to_dict(self):
        return {"source_class": f"{type(self).__module__}.{type(self).__qualname__}"}

    @classmethod
    def from_dict(cls, d):
        return cls()

    def materialize(self, cache_path, config):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(b"partial")
        raise RuntimeError("boom")


class _RefusingSource(_FailingSource):
    """Fails before writing anything (like a refused connection)."""

    def materialize(self, cache_path, config):
        raise RuntimeError("boom")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Point the data cache at ``tmp_path / "cache"`` (not created)."""
    root = tmp_path / "cache"
    monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: root)
    return root


class TestDataRootAndPath:
    @pytest.mark.real_data_root
    @pytest.mark.parametrize("value", [None, "", "~/srtk"], ids=["unset", "empty", "set-with-tilde"])
    def test_data_root_follows_environment_variable(self, monkeypatch, value):
        """data_root follows SRTOOLKIT_DATA_DIR, else platformdirs. (clause)"""
        monkeypatch.delenv("SRTOOLKIT_DATA_DIR", raising=False)
        if value is not None:
            monkeypatch.setenv("SRTOOLKIT_DATA_DIR", value)
        folder = Path.home() / "srtk" if value else Path(platformdirs.user_data_dir("SRToolkit"))
        assert data_cache.data_root() == folder / "data"

    @pytest.mark.real_data_root
    def test_relative_data_dir_raises(self, monkeypatch):
        """A relative SRTOOLKIT_DATA_DIR is refused. (regression)"""
        # Regression: it named another folder after os.chdir, or in jobs started elsewhere.
        monkeypatch.setenv("SRTOOLKIT_DATA_DIR", "rel")
        with pytest.raises(ValueError, match="SRTOOLKIT_DATA_DIR.*'rel'"):
            data_cache.data_root()

    @pytest.mark.parametrize(
        "version, key, rel",
        [
            ("1.0.0", "I.16.6", "feynman/1_0_0/I.16.6.npz"),
            ("1.0.0-rc1", "I.16.6", "feynman/1_0_0_rc1/I.16.6.npz"),
            ("1.0.0", "I.16.6/test", "feynman/1_0_0/I.16.6/test.npz"),
            ("1.0.0", "I.16.6/aux/noise", "feynman/1_0_0/I.16.6/aux/noise.npz"),
        ],
        ids=["main", "rc-version", "test-split", "aux-split"],
    )
    def test_dataset_path_layout(self, cache, version, key, rel):
        """Path is root/benchmark/<slug>/<key>.npz; nothing is created. (clause)"""
        assert data_cache.dataset_path("feynman", version, key) == cache / rel
        assert not cache.exists()


class TestResolve:
    def test_resolve_miss_writes_npz_at_dataset_path(self, cache):
        """On a miss the source writes the .npz at dataset_path. (clause)"""
        path = data_cache.resolve("bench", "1.0.0", "eq1", _config())
        assert path == data_cache.dataset_path("bench", "1.0.0", "eq1")
        with np.load(path) as data:
            assert data["X"].shape == (5, 2)
            np.testing.assert_allclose(data["y"], data["X"][:, 0] + data["X"][:, 1])

    def test_resolve_hit_returns_cached_file_unchanged(self, cache):
        """A cache hit returns the file as is, without a warning. (clause)"""
        path = data_cache.resolve("bench", "1.0.0", "eq1", _config())
        _write_sentinel(path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert data_cache.resolve("bench", "1.0.0", "eq1", _config()) == path
        assert _x_shape(path) == (1, 1)

    def test_resolve_force_regenerates(self, cache):
        """force=True regenerates the data even when cached. (clause)"""
        path = data_cache.resolve("bench", "1.0.0", "eq1", _config())
        _write_sentinel(path)
        data_cache.resolve("bench", "1.0.0", "eq1", _config(), force=True)
        assert _x_shape(path) == (5, 2)

    @pytest.mark.parametrize(
        "base, change",
        [
            (_config(), lambda c: {**c, "data_source": SampleSource(n_samples=6, seed=0).to_dict()}),
            (_config(), lambda c: _with_samplers(c, [_UNIFORM, {**_UNIFORM, "max_value": 2}])),
            (_config(), lambda c: {**c, "ground_truth": ["X_0", "*", "X_1"]}),
            (
                _config(ground_truth=["X_0", "+", "X_1", "+", "C_1"], ground_truth_constants=[_C1]),
                lambda c: {**c, "ground_truth_constants": [{**_C1, "value": 3.0}]},
            ),
        ],
        ids=["source", "samplers", "ground-truth", "gt-constants"],
    )
    def test_resolve_changed_config_warns(self, cache, base, change):
        """A changed source/samplers/GT warns, naming the dataset; no regen. (clause)"""
        path = data_cache.resolve("bench", "1.0.0", "eq1", base)
        _write_sentinel(path)
        with pytest.warns(UserWarning, match=r"bench/1\.0\.0/eq1.*refresh"):
            data_cache.resolve("bench", "1.0.0", "eq1", change(base))
        assert _x_shape(path) == (1, 1)

    @pytest.mark.parametrize(
        "base, same",
        [
            (_config(), _config(max_evaluations=5)),
            (_config(ground_truth_constants=None), _config(ground_truth_constants=[])),
            (_OLD_LAYOUT, _OLD_LAYOUT_MIGRATED),
            (_config(), _config(data_source={"seed": 0, "n_samples": 5, **_BASE["data_source"]})),
        ],
        ids=["other-field", "empty-gt-constants", "old-layout", "reordered-keys"],
    )
    def test_resolve_equivalent_config_does_not_warn(self, cache, base, same):
        """Fields that don't generate data, or equivalent forms, don't warn. (implied)"""
        data_cache.resolve("bench", "1.0.0", "eq1", base)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data_cache.resolve("bench", "1.0.0", "eq1", same)

    def test_resolve_force_records_new_config(self, cache):
        """After force=True the new config's hash is recorded: no warning. (clause)"""
        changed = _config(ground_truth=["X_0", "*", "X_1"])
        data_cache.resolve("bench", "1.0.0", "eq1", _config())
        data_cache.resolve("bench", "1.0.0", "eq1", changed, force=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data_cache.resolve("bench", "1.0.0", "eq1", changed)

    def test_resolve_without_config_returns_cached_path(self, cache):
        """config=None on a cached dataset returns its path untouched. (boundary)"""
        path = data_cache.resolve("bench", "1.0.0", "eq1", _config())
        _write_sentinel(path)
        assert data_cache.resolve("bench", "1.0.0", "eq1") == path
        assert _x_shape(path) == (1, 1)

    @pytest.mark.parametrize(
        "prefill, config, force",
        [
            (False, None, False),
            (False, _config(data_source=None), False),
            (True, _config(data_source=None), True),
        ],
        ids=["no-config", "null-source", "force-without-source"],
    )
    def test_resolve_without_source_raises(self, cache, prefill, config, force):
        """No data source and nothing (usable) cached: FileNotFoundError. (clause)"""
        if prefill:
            data_cache.resolve("bench", "1.0.0", "eq1", _config())
        with pytest.raises(FileNotFoundError, match="eq1"):
            data_cache.resolve("bench", "1.0.0", "eq1", config, force=force)

    def test_resolve_source_error_propagates(self, cache):
        """An error raised by the data source propagates. (clause)"""
        with pytest.raises(RuntimeError, match="boom"):
            data_cache.resolve("bench", "1.0.0", "eq1", _config(data_source=_RefusingSource().to_dict()))

    def test_resolve_url_source_extracts_whole_archive(self, cache, http_dir):
        """A UrlSource miss extracts every archive file into the version folder. (clause)"""
        served, base = http_dir
        X_b = np.arange(6.0).reshape(3, 2)
        buf_a, buf_b = io.BytesIO(), io.BytesIO()
        np.savez(buf_a, X=np.ones((3, 2)), y=np.full(3, 2.0))
        np.savez(buf_b, X=X_b, y=X_b.sum(axis=1))
        with zipfile.ZipFile(served / "data.zip", "w") as zf:
            zf.writestr("a.npz", buf_a.getvalue())
            zf.writestr("b.npz", buf_b.getvalue())
        cfg = _config(data_source=UrlSource(f"{base}/data.zip").to_dict())

        data_cache.resolve("bench", "1.0.0", "a", cfg)

        assert data_cache.dataset_path("bench", "1.0.0", "a").exists()
        with np.load(data_cache.dataset_path("bench", "1.0.0", "b")) as data:
            np.testing.assert_array_equal(data["X"], X_b)

    def test_resolve_failing_source_leaves_nothing(self, cache):
        """Detail (decided): a failing source leaves no .npz and no sidecar. (detail)"""
        path = data_cache.dataset_path("bench", "1.0.0", "eq1")
        with pytest.raises(RuntimeError):
            data_cache.resolve("bench", "1.0.0", "eq1", _config(data_source=_FailingSource().to_dict()))
        assert not path.exists()
        assert not path.with_name("eq1.meta.json").exists()

    def test_resolve_failed_force_keeps_cached_file(self, cache):
        """Detail (decided): a source failing under force=True keeps the cached file. (detail)"""
        path = data_cache.resolve("bench", "1.0.0", "eq1", _config())
        before = path.read_bytes()
        with pytest.raises(RuntimeError, match="boom"):
            data_cache.resolve("bench", "1.0.0", "eq1", _config(data_source=_RefusingSource().to_dict()), force=True)
        assert path.read_bytes() == before
        assert path.with_name("eq1.meta.json").exists()

    def test_resolve_sourceless_config_skips_drift_check(self, cache):
        """Detail (decided): a config without data source is not drift-checked. (detail)"""
        path = data_cache.resolve("bench", "1.0.0", "eq1", _config())
        changed = _config(data_source=None, ground_truth=["X_0", "*", "X_1"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert data_cache.resolve("bench", "1.0.0", "eq1", changed) == path

    @pytest.mark.parametrize(
        "damage",
        [
            "missing",
            "{not json",
            "[]",
        ],
        ids=["missing", "corrupt", "not-a-dict"],
    )
    def test_resolve_missing_or_corrupt_sidecar_skips_check(self, cache, damage):
        """Detail (decided): a missing/unreadable sidecar skips the check. (detail)"""
        path = data_cache.resolve("bench", "1.0.0", "I.16.6", _config())
        meta = path.parent / "I.16.6.meta.json"
        assert meta.exists()
        if damage == "missing":
            meta.unlink()
        else:
            meta.write_text(damage)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert data_cache.resolve("bench", "1.0.0", "I.16.6", _config(ground_truth=["X_0", "*", "X_1"])) == path

    def test_drift_hash_is_stable_across_releases(self):
        """The drift hash of a fixed config never changes. (implied)"""
        # Golden value: the persisted hash itself is the contract (existing sidecars must keep matching).
        config = {
            "format_version": 5,
            "data_source": {"source_class": "SRToolkit.dataset.data_source.SampleSource", "n_samples": 5, "seed": 0},
            "background_knowledge": {"samplers": [_UNIFORM, _UNIFORM]},
            "ground_truth": ["X_0", "+", "X_1"],
            "ground_truth_constants": None,
        }
        assert data_cache._drift_hash(config) == "91d37e5eb0d26eb5"


class TestList:
    def test_list_reports_cached_datasets(self, cache):
        """One sorted entry per dataset; splits and non-.npz files not listed. (clause)"""
        w = _npz(data_cache.dataset_path("A", "1.0.0", "w"))
        x = _npz(data_cache.dataset_path("A", "1.0.0", "x"))
        _npz(data_cache.dataset_path("A", "1.0.0", "x/test"))
        (cache / "A" / "1_0_0" / "README.md").write_text("about")
        y = _npz(data_cache.dataset_path("B", "2.0.0", "y"))

        entries = data_cache.list()

        assert [(e["benchmark"], e["version"], e["key"], e["path"]) for e in entries] == [
            ("A", "1.0.0", "w", w),
            ("A", "1.0.0", "x", x),
            ("B", "2.0.0", "y", y),
        ]
        assert set(entries[0]) == {"benchmark", "version", "key", "path", "size_bytes"}
        assert entries[2]["size_bytes"] == y.stat().st_size

    @pytest.mark.parametrize("make_root", [False, True], ids=["no-root", "empty-root"])
    def test_list_empty_cache(self, cache, make_root):
        """Nothing cached gives an empty list. (boundary)"""
        if make_root:
            cache.mkdir()
        assert data_cache.list() == []

    def test_list_version_round_trips_through_remove(self, cache):
        """version is rebuilt from the folder name and works with remove. (clause)"""
        _npz(data_cache.dataset_path("bench", "1.0.0-rc1", "k"))
        (entry,) = data_cache.list()
        assert entry["version"] == "1.0.0.rc1"
        data_cache.remove(entry["benchmark"], entry["version"], entry["key"])
        assert data_cache.list() == []

    def test_list_and_gc_ignore_stray_files(self, cache):
        """Detail (decided): stray files are never listed nor deleted. (detail)"""
        old = _npz(data_cache.dataset_path("b", "1.0", "k"))
        new = _npz(data_cache.dataset_path("b", "2.0", "k"))
        # ".DS_Store" sorts before every folder name used here.
        strays = [cache / ".DS_Store", cache / "a" / ".DS_Store", cache / "b" / ".DS_Store"]
        (cache / "a").mkdir()
        for stray in strays:
            stray.write_text("x")

        assert [Path(e["path"]) for e in data_cache.list()] == [old, new]
        assert data_cache.gc() == [cache / "b" / "1_0"]
        assert data_cache.gc(keep_latest=False) == [cache / "b" / "2_0"]
        assert all(stray.exists() for stray in strays)

    def test_list_size_counts_everything_remove_deletes(self, cache):
        """size_bytes is the total of what remove(b, v, key) deletes. (clause)"""
        npz = data_cache.resolve("bench", "1.0.0", "I.16.6", _config())
        meta = npz.parent / "I.16.6.meta.json"
        test = _npz(data_cache.dataset_path("bench", "1.0.0", "I.16.6/test"))
        aux = _npz(data_cache.dataset_path("bench", "1.0.0", "I.16.6/aux/noise"))
        expected = npz.stat().st_size + meta.stat().st_size + test.stat().st_size + aux.stat().st_size

        (entry,) = data_cache.list()

        assert entry["size_bytes"] == expected


class TestGarbageCollect:
    def _versions(self, cache):
        for benchmark, version in [("A", "1.9.0"), ("A", "1.10.0"), ("A", "1.2.0rc1"), ("B", "0.1")]:
            _npz(data_cache.dataset_path(benchmark, version, "k"))

    def test_gc_keeps_highest_version_per_benchmark(self, cache):
        """Only the highest PEP 440 version per benchmark is kept. (clause)"""
        self._versions(cache)
        removed = data_cache.gc()
        assert set(removed) == {cache / "A" / "1_9_0", cache / "A" / "1_2_0rc1"}
        assert [p.name for p in (cache / "A").iterdir()] == ["1_10_0"]
        assert [p.name for p in (cache / "B").iterdir()] == ["0_1"]

    def test_gc_keep_latest_false_removes_every_version(self, cache):
        """keep_latest=False deletes every version; benchmark folders stay. (clause)"""
        self._versions(cache)
        removed = data_cache.gc(keep_latest=False)
        assert set(removed) == {
            cache / "A" / "1_9_0",
            cache / "A" / "1_10_0",
            cache / "A" / "1_2_0rc1",
            cache / "B" / "0_1",
        }
        assert list((cache / "A").iterdir()) == []
        assert list((cache / "B").iterdir()) == []

    @pytest.mark.parametrize("populate", [False, True], ids=["no-root", "single-version"])
    def test_gc_nothing_to_remove_returns_empty(self, cache, populate):
        """Nothing to remove gives [] and keeps the only version. (boundary)"""
        if populate:
            _npz(data_cache.dataset_path("A", "1.0.0", "k"))
        assert data_cache.gc() == []
        assert data_cache.dataset_path("A", "1.0.0", "k").exists() == populate

    def test_gc_deletes_non_version_folders(self, cache):
        """Non-version folders count as older and are deleted. (clause)"""
        for version in ("1.0.0", "2.0.0", "latest"):
            _npz(data_cache.dataset_path("A", version, "k"))
        assert set(data_cache.gc()) == {cache / "A" / "1_0_0", cache / "A" / "latest"}
        assert [p.name for p in (cache / "A").iterdir()] == ["2_0_0"]

    def test_gc_without_valid_versions_keeps_last_by_name(self, cache):
        """Detail (decided): no folder parses, the last by name is kept. (detail)"""
        _npz(data_cache.dataset_path("A", "alpha", "k"))
        _npz(data_cache.dataset_path("A", "beta", "k"))
        assert data_cache.gc() == [cache / "A" / "alpha"]
        assert [p.name for p in (cache / "A").iterdir()] == ["beta"]

    def test_gc_breaks_version_ties_by_folder_name(self, cache):
        """Detail (decided): equal versions (1_0, 1_0_0) keep the last by name. (detail)"""
        _npz(data_cache.dataset_path("A", "1.0.0", "k"))
        _npz(data_cache.dataset_path("A", "1.0", "k"))
        assert data_cache.gc() == [cache / "A" / "1_0"]
        assert [p.name for p in (cache / "A").iterdir()] == ["1_0_0"]


class TestRemoveCached:
    @pytest.mark.parametrize(
        "args, removed, left",
        [
            (("A",), ["A"], {("B", "1.0.0", "x")}),
            (("A", "1.0.0"), ["A/1_0_0"], {("A", "2.0.0", "x"), ("B", "1.0.0", "x")}),
            (
                ("A", "1.0.0", "x"),
                ["A/1_0_0/x.npz"],
                {("A", "1.0.0", "y"), ("A", "2.0.0", "x"), ("B", "1.0.0", "x")},
            ),
        ],
        ids=["benchmark", "version", "dataset"],
    )
    def test_remove_granularity(self, cache, args, removed, left):
        """The fewer arguments, the more is deleted. (clause)"""
        for benchmark, version, key in [
            ("A", "1.0.0", "x"),
            ("A", "1.0.0", "y"),
            ("A", "2.0.0", "x"),
            ("B", "1.0.0", "x"),
        ]:
            _npz(data_cache.dataset_path(benchmark, version, key))
        assert data_cache.remove(*args) == [cache / r for r in removed]
        assert _cached_triples() == left

    def test_remove_dataset_deletes_its_files_and_splits(self, cache):
        """A dataset goes with its sidecar, split folder and legacy _gt.npy. (clause)"""
        npz = data_cache.resolve("bench", "1.0.0", "I.16.6", _config())
        folder = npz.parent
        _npz(data_cache.dataset_path("bench", "1.0.0", "I.16.6/test"))
        _npz(data_cache.dataset_path("bench", "1.0.0", "I.16.6/aux/noise"))
        np.save(folder / "I.16.6_gt.npy", np.ones(3))
        sibling = _npz(data_cache.dataset_path("bench", "1.0.0", "J"))

        removed = data_cache.remove("bench", "1.0.0", "I.16.6")

        assert set(removed) == {npz, folder / "I.16.6.meta.json", folder / "I.16.6", folder / "I.16.6_gt.npy"}
        assert sorted(p.name for p in folder.iterdir()) == ["J.npz"]
        assert sibling.exists()

    @pytest.mark.parametrize(
        "populate, args",
        [(False, ("A",)), (True, ("nope",)), (True, ("A", "9.9.9")), (True, ("A", "1.0.0", "ghost"))],
        ids=["no-root", "benchmark", "version", "key"],
    )
    def test_remove_missing_target_returns_empty(self, cache, populate, args):
        """No match gives [] without raising and deletes nothing. (boundary)"""
        if populate:
            _npz(data_cache.dataset_path("A", "1.0.0", "x"))
        assert data_cache.remove(*args) == []
        assert data_cache.dataset_path("A", "1.0.0", "x").exists() == populate

    def test_remove_key_without_version_raises(self, cache):
        """Detail (decided): key without version raises ValueError. (detail)"""
        _npz(data_cache.dataset_path("A", "1.0.0", "x"))
        with pytest.raises(ValueError, match="key"):
            data_cache.remove("A", key="x")
