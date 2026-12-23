"""Tests for SRToolkit.bundle (pack, install, bind_config, ...), written from the docstrings.

The bundle store is redirected to ``tmp_path`` and ``input()`` is replaced by a queue of answers;
both are external boundaries (filesystem location, terminal).
"""

import builtins
import copy
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import SRToolkit.bundle
from SRToolkit.bundle import (
    BundleManifest,
    bind_config,
    install,
    list_installed,
    pack,
    read_manifest,
    uninstall,
)
from SRToolkit.bundle._install import _repack
from SRToolkit.bundle._relocate import _auto_bind, _class_refs, _import_class, bundle_class_index
from SRToolkit.dataset.sampling import Sampler, UniformSampling
from SRToolkit.utils.grammar import Grammar, Rule
from SRToolkit.utils.settings import Settings

APPROACH = "from .ops import f\n\n\nclass MyGP:\n    def run(self):\n        return f()\n"
OPS = "class Helper:\n    pass\n\n\ndef f():\n    return 42\n"
SHARED_APPROACH = "class MyGP:\n    pass\n\n\nclass Shared:\n    pass\n"
SHARED_OPS = "class Helper:\n    pass\n\n\nclass Shared:\n    pass\n"
SAMPLERS = """import numpy as np

from SRToolkit.dataset.sampling import Sampler


class ConstSampler(Sampler):
    def __init__(self, value):
        self.value = value

    def __call__(self, sample_size, rng=None):
        return np.full(sample_size, self.value)

    def to_dict(self):
        return {"sampler_class": "alice.samplers.ConstSampler", "value": self.value}

    @classmethod
    def from_dict(cls, d):
        return cls(d["value"])
"""


CONSTRAINTS = """from SRToolkit.utils.grammar import GrammarConstraint


class ForbidY(GrammarConstraint):
    def allows(self, slot, rule, global_):
        return "y" not in rule.rhs

    @classmethod
    def from_dict(cls, d):
        return cls()
"""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def rewrite_zip(path: Path, members: dict[str, str]) -> None:
    """Replace or add archive members, keeping all others."""
    with zipfile.ZipFile(path) as zf:
        content = {n: zf.read(n) for n in zf.namelist()}
    content.update({n: t.encode() for n, t in members.items()})
    with zipfile.ZipFile(path, "w") as zf:
        for n, data in content.items():
            zf.writestr(n, data)


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    """Store under tmp_path; its sys.path entry exists before the directory does."""
    data = tmp_path / "data"
    monkeypatch.setenv("SRTOOLKIT_DATA_DIR", str(data / "SRToolkit"))
    monkeypatch.syspath_prepend(str(data / "SRToolkit"))
    yield data / "SRToolkit" / "srtk_bundles"
    for mod in [m for m in sys.modules if m == "srtk_bundles" or m.startswith("srtk_bundles.")]:
        del sys.modules[mod]


class Answers:
    def __init__(self):
        self.queue: list = []
        self.prompts: list[str] = []

    def __call__(self, prompt=""):
        self.prompts.append(prompt)
        if not self.queue:
            raise EOFError
        answer = self.queue.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


@pytest.fixture
def answers(monkeypatch):
    """Scripted terminal: answers in order, then end of input."""
    a = Answers()
    monkeypatch.setattr(builtins, "input", a)
    return a


@pytest.fixture
def write(tmp_path):
    """Write ``{relative path: text or dict}`` under tmp_path/src; return the paths."""

    def _write(files: dict) -> list[Path]:
        paths = []
        for rel, content in files.items():
            p = tmp_path / "src" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(content) if isinstance(content, dict) else content)
            paths.append(p)
        return paths

    return _write


@pytest.fixture
def make_bundle(tmp_path):
    """Pack ``{relative path: source}`` into tmp_path/out/<name>-<version>.srtk."""

    def _make(name="alice-gp", version="0.1.0", files=None, **kw) -> Path:
        root = tmp_path / "bundle_src" / f"{name}-{version}"
        paths = []
        for rel, text in (files or {"a/approach.py": APPROACH, "b/ops.py": OPS}).items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            paths.append(p)
        out = tmp_path / "out" / f"{name}-{version}.srtk"
        out.parent.mkdir(parents=True, exist_ok=True)
        pack(files=paths, out_path=out, name=name, version=version, **kw)
        return out

    return _make


@pytest.fixture
def installed(make_bundle, answers):
    """Pack and install a bundle, answering "y" to every prompt."""

    def _installed(name="alice-gp", version="0.1.0", files=None, **kw) -> Path:
        out = make_bundle(name, version, files, **kw)
        answers.queue[:] = ["y", "y", "y"]
        install(out)
        answers.queue.clear()
        answers.prompts.clear()
        return out

    return _installed


def listed() -> list[tuple[str, str]]:
    return [(e["name"], e["version"]) for e in list_installed()]


# ---------------------------------------------------------------------------
# pack
# ---------------------------------------------------------------------------


class TestPack:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            (
                {"author": "alice", "python_deps": ["numpy>=1.0"], "srtk_min_version": "0.1"},
                ("alice", ["numpy>=1.0"], "0.1"),
            ),
            ({}, ("", [], "")),
        ],
        ids=["given", "defaults"],
    )
    def test_pack_manifest_records_metadata_and_checksums(self, make_bundle, kwargs, expected):
        """Manifest holds the pack args (defaults "", [], "") and sha256s. (clause)"""
        m = read_manifest(make_bundle(**kwargs))
        assert (m.name, m.version) == ("alice-gp", "0.1.0")
        assert (m.author, m.python_deps, m.srtk_min_version) == expected
        assert m.files == {"src/approach.py": sha(APPROACH), "src/ops.py": sha(OPS)}

    def test_pack_writes_annotated_config_copy(self, tmp_path, write):
        """Config copied to <stem>.srtk.json with _bundle/_version. (clause)"""
        config = {"approach_class": "alice.approach.MyGP", "n": 3}
        src, cfg = write({"approach.py": SHARED_APPROACH, "benchmark.json": config})
        before = cfg.read_bytes()
        pack(files=[src], out_path=tmp_path / "b.srtk", name="alice-gp", version="0.1.0", configs=[cfg])
        annotated = json.loads((cfg.parent / "benchmark.srtk.json").read_text())
        assert annotated == {**config, "_bundle": "alice-gp", "_version": "0.1.0"}
        assert cfg.read_bytes() == before

    def test_pack_overwrites_out_path(self, tmp_path, write):
        """An existing out_path is replaced by the new bundle. (clause)"""
        out = tmp_path / "b.srtk"
        out.write_bytes(b"junk")
        pack(files=write({"approach.py": APPROACH}), out_path=out, name="alice-gp", version="0.2.0")
        assert read_manifest(out).version == "0.2.0"

    @pytest.mark.parametrize(
        "name, version, stored",
        [
            pytest.param("A-b_9", "0.1.0", "0.1.0", id="dash-underscore-digit"),
            pytest.param("x", "1.0.0rc1", "1.0.0rc1", id="pep440-pre"),
            # 1.0-1 is 1.0.post1; kept raw, its slug would collide with 1.0.1.
            pytest.param("x", "1.0-1", "1.0.post1", id="normalised"),
        ],
    )
    def test_pack_stores_name_and_normalised_version(self, tmp_path, write, name, version, stored):
        """Valid names and PEP 440 versions are stored, normalised. (boundary)"""
        out = tmp_path / "b.srtk"
        pack(files=write({"approach.py": APPROACH}), out_path=out, name=name, version=version)
        m = read_manifest(out)
        assert (m.name, m.version) == (name, stored)

    @pytest.mark.parametrize(
        "files, configs, match",
        [({"nope.py": None}, {}, "nope.py"), ({}, {"nope.json": None}, "nope.json")],
        ids=["source", "config"],
    )
    def test_pack_missing_file_raises(self, tmp_path, write, files, configs, match):
        """A missing source or config raises FileNotFoundError. (clause)"""
        src = write({"approach.py": APPROACH}) + [tmp_path / n for n in files]
        cfgs = [tmp_path / n for n in configs]
        with pytest.raises(FileNotFoundError, match=match):
            pack(files=src, out_path=tmp_path / "b.srtk", name="alice-gp", version="0.1.0", configs=cfgs)

    @pytest.mark.parametrize(
        "name, version, files, configs, python_deps, match",
        [
            pytest.param("a.b", "0.1.0", {"x.py": APPROACH}, {}, [], "name", id="name-dot"),
            pytest.param("a b", "0.1.0", {"x.py": APPROACH}, {}, [], "name", id="name-space"),
            pytest.param("ab", "one", {"x.py": APPROACH}, {}, [], "version", id="version-not-pep440"),
            pytest.param("ab", "0.1.0", {"notes.txt": "x"}, {}, [], r"\.txt", id="not-py"),
            pytest.param("ab", "0.1.0", {"__init__.py": ""}, {}, [], "__init__", id="init-py"),
            pytest.param("ab", "0.1.0", {"a/ops.py": OPS, "b/ops.py": OPS}, {}, [], "ops.py", id="dup-basename"),
            pytest.param("ab", "0.1.0", {}, {}, [], "files", id="empty-files"),
            pytest.param("ab", "1!2.0", {"x.py": APPROACH}, {}, [], "version", id="version-epoch"),
            pytest.param("ab", "1.0+local", {"x.py": APPROACH}, {}, [], "version", id="version-local"),
            pytest.param(
                "ab", "0.1.0", {"x.py": APPROACH}, {"c.json": {"_bundle": "z"}}, [], "_bundle", id="config-has-_bundle"
            ),
            pytest.param(
                "ab",
                "0.1.0",
                {"x.py": APPROACH},
                {"c.json": {"_version": "1"}},
                [],
                "_version",
                id="config-has-_version",
            ),
            pytest.param("ab", "0.1.0", {"x.py": APPROACH}, {}, ["not a req!!"], "not a req", id="bad-python-dep"),
        ],
    )
    def test_pack_invalid_input_raises(self, tmp_path, write, name, version, files, configs, python_deps, match):
        """Invalid name, version, files or config raises ValueError. (clause)"""
        with pytest.raises(ValueError, match=match):
            pack(
                files=write(files),
                out_path=tmp_path / "b.srtk",
                name=name,
                version=version,
                configs=write(configs),
                python_deps=python_deps,
            )

    @pytest.mark.parametrize(
        "files",
        [{"notes.txt": "x"}, {"a/ops.py": OPS, "b/ops.py": OPS}],
        ids=["not-py", "dup-basename"],
    )
    def test_pack_invalid_source_leaves_out_path_untouched(self, tmp_path, write, files):
        """Sources are checked before out_path is written. (detail)"""
        # Decided: an invalid source file leaves an existing out_path as it was.
        out = tmp_path / "b.srtk"
        out.write_bytes(b"old")
        with pytest.raises(ValueError):
            pack(files=write(files), out_path=out, name="ab", version="0.1.0")
        assert out.read_bytes() == b"old"

    def test_pack_failed_config_keeps_earlier_outputs(self, tmp_path, write):
        """A failing config leaves the archive and earlier copies. (detail)"""
        # Decided: configs are processed in order after the archive is written; no rollback.
        src, good, bad = write({"x.py": APPROACH, "good.json": {"n": 1}, "bad.json": {"_bundle": "z"}})
        out = tmp_path / "b.srtk"
        with pytest.raises(ValueError, match="_bundle"):
            pack(files=[src], out_path=out, name="ab", version="0.1.0", configs=[good, bad])
        assert read_manifest(out).name == "ab"
        assert json.loads((good.parent / "good.srtk.json").read_text()) == {
            "n": 1,
            "_bundle": "ab",
            "_version": "0.1.0",
        }


# ---------------------------------------------------------------------------
# read_manifest and invalid archives
# ---------------------------------------------------------------------------


class TestReadManifest:
    def test_read_manifest_skips_install_and_checksums(self, make_bundle, store):
        """Reads a tampered bundle; nothing installed, store untouched. (clause)"""
        out = make_bundle()
        rewrite_zip(out, {"src/approach.py": "class MyGP:\n    pass  # tampered\n"})
        assert read_manifest(out).files["src/approach.py"] == sha(APPROACH)
        assert list_installed() == []
        assert not store.exists()

    @pytest.mark.parametrize(
        "fn, case, exc",
        [
            pytest.param(read_manifest, "missing", FileNotFoundError, id="read_manifest-missing"),
            pytest.param(read_manifest, "not-zip", ValueError, id="read_manifest-not-zip"),
            pytest.param(read_manifest, "no-manifest", ValueError, id="read_manifest-no-manifest"),
            pytest.param(install, "missing", FileNotFoundError, id="install-missing"),
            pytest.param(install, "not-zip", ValueError, id="install-not-zip"),
            pytest.param(install, "no-manifest", ValueError, id="install-no-manifest"),
            pytest.param(read_manifest, "bad-manifest", ValueError, id="read_manifest-bad-manifest"),
            pytest.param(install, "bad-manifest", ValueError, id="install-bad-manifest"),
        ],
    )
    def test_invalid_bundle_raises(self, tmp_path, answers, fn, case, exc):
        """Missing path: FileNotFoundError; not a bundle: ValueError. (clause)"""
        (tmp_path / "not-zip.srtk").write_text("plain text")
        with zipfile.ZipFile(tmp_path / "no-manifest.srtk", "w") as zf:
            zf.writestr("src/approach.py", APPROACH)
        with zipfile.ZipFile(tmp_path / "bad-manifest.srtk", "w") as zf:
            zf.writestr("manifest.json", "{}")
        with pytest.raises(exc, match=f"{case}.srtk") as info:
            fn(tmp_path / f"{case}.srtk")
        assert info.type is exc
        assert answers.prompts == []


# ---------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------


class TestInstall:
    def test_install_makes_classes_importable(self, make_bundle, answers):
        """Classes import as <prefix>.<module>.<Class>; relative imports work. (clause)"""
        out = make_bundle()
        # Any import scans sys.path while the store directory does not exist yet.
        assert importlib.util.find_spec("srtk_no_such_module_xyz") is None
        answers.queue[:] = ["y"]
        install(out)
        module = importlib.import_module(read_manifest(out).import_prefix + ".approach")
        assert module.MyGP().run() == 42

    @pytest.mark.parametrize(
        "answer, expected",
        [
            pytest.param("y", [("alice-gp", "0.1.0")], id="y"),
            pytest.param("Y", [("alice-gp", "0.1.0")], id="y-upper"),
            pytest.param("yes", [("alice-gp", "0.1.0")], id="yes"),
            pytest.param("YeS", [("alice-gp", "0.1.0")], id="yes-mixed"),
            pytest.param("n", [], id="no"),
            pytest.param("sure", [], id="other"),
            pytest.param(None, [], id="end-of-input"),
            pytest.param(KeyboardInterrupt(), [], id="ctrl-c"),
        ],
    )
    def test_install_prompt_answer_decides(self, make_bundle, answers, answer, expected):
        """Only y/yes (any case) installs and returns True, else False. (clause)"""
        out = make_bundle()
        answers.queue[:] = [answer] if answer is not None else []
        assert install(out) is bool(expected)
        assert listed() == expected
        assert len(answers.prompts) == 1

    @pytest.mark.parametrize(
        "dep, queue, n_prompts",
        [
            ("srtk_no_such_pkg_xyz>=1", ["n"], 1),
            ("srtk_no_such_pkg_xyz>=1", ["y", "n"], 2),
            pytest.param("packaging>=9999", ["n"], 1, id="wrong-version"),
        ],
        ids=["decline-deps", "decline-install", "wrong-version"],
    )
    def test_install_missing_deps_prints_pip_and_asks(self, make_bundle, answers, capsys, dep, queue, n_prompts):
        """Missing deps are printed with pip install and asked about. (clause)"""
        out = make_bundle(python_deps=[dep])
        answers.queue[:] = queue
        install(out)
        printed = capsys.readouterr().out
        assert re.search(rf"pip install .*{re.escape(dep)}", printed)
        assert len(answers.prompts) == n_prompts
        assert listed() == []

    def test_install_yes_skips_all_prompts(self, make_bundle, answers):
        """yes=True installs without prompting, even with missing deps. (clause)"""
        out = make_bundle(python_deps=["srtk_no_such_pkg_xyz>=1"])
        assert install(out, yes=True) is True
        assert answers.prompts == []
        assert listed() == [("alice-gp", "0.1.0")]

    def test_install_same_version_replaces(self, installed, tmp_path):
        """Reinstalling a name and version replaces the old install. (clause)"""
        installed()
        new = "class MyGP:\n    pass\n"
        installed(files={"approach.py": new})
        [entry] = list_installed()
        assert (Path(entry["path"]) / "approach.py").read_text() == new
        assert not (Path(entry["path"]) / "ops.py").exists()

    @pytest.mark.parametrize(
        "tampered, srtk_min_version, exc, match",
        [
            ({"src/approach.py": "class MyGP:\n    pass\n"}, "", ValueError, "approach.py"),
            ({}, "999.0", RuntimeError, "999.0"),
        ],
        ids=["checksum", "srtk-version"],
    )
    def test_install_failed_check_raises_before_prompt(
        self, make_bundle, answers, tampered, srtk_min_version, exc, match
    ):
        """Checksum and SRToolkit version are checked before the prompt. (clause)"""
        out = make_bundle(srtk_min_version=srtk_min_version)
        rewrite_zip(out, tampered)
        answers.queue[:] = ["y", "y"]
        with pytest.raises(exc, match=match):
            install(out)
        assert answers.prompts == []
        assert listed() == []

    def test_install_accepts_exactly_the_min_srtk_version(self, make_bundle, answers):
        """srtk_min_version equal to the installed SRToolkit installs. (boundary)"""
        answers.queue[:] = ["y"]
        install(make_bundle(srtk_min_version=SRToolkit.__version__))
        assert listed() == [("alice-gp", "0.1.0")]

    def test_install_rejects_name_differing_only_in_dash(self, installed, make_bundle, answers):
        """my_b cannot be installed next to my-b (same import path). (clause)"""
        installed(name="my-b")
        out = make_bundle(name="my_b")
        answers.queue[:] = ["y", "y"]
        with pytest.raises(ValueError, match="my-b"):
            install(out)
        assert listed() == [("my-b", "0.1.0")]

    def test_install_prints_only_ascii(self, make_bundle, answers, capsys):
        """install's messages are ASCII, safe on any console encoding. (detail)"""
        # Decided: a non-UTF-8 console must not fail after a successful install.
        answers.queue[:] = ["y"]
        install(make_bundle(author="alice"))
        assert capsys.readouterr().out.isascii()

    def test_install_pip_hint_quotes_each_requirement(self, make_bundle, answers, capsys):
        """The printed pip install line can be pasted into a shell. (detail)"""
        # Decided: each requirement is shlex-quoted, so ">=" is not a shell redirect.
        deps = ["srtk_no_such_pkg_xyz>=1", "srtk_other_pkg_xyz<2"]
        install(make_bundle(python_deps=deps))
        line = re.search(r"pip install .*", capsys.readouterr().out).group()
        assert line == "pip install 'srtk_no_such_pkg_xyz>=1' 'srtk_other_pkg_xyz<2'"
        assert shlex.split(line)[2:] == deps

    def test_install_copies_unlisted_src_files(self, make_bundle, answers):
        """Files under src/ not in the manifest are copied unchecked. (detail)"""
        # Decided: install copies every src/ file; only listed files are verified.
        out = make_bundle()
        rewrite_zip(out, {"src/extra.py": "X = 1\n"})
        answers.queue[:] = ["y"]
        install(out)
        [entry] = list_installed()
        assert (Path(entry["path"]) / "extra.py").read_text() == "X = 1\n"


# ---------------------------------------------------------------------------
# uninstall, list_installed
# ---------------------------------------------------------------------------


class TestUninstallAndList:
    def test_uninstall_version_removes_only_it(self, installed):
        """uninstall(name, version) removes that version only. (clause)"""
        installed(version="0.1.0")
        installed(version="0.2.0")
        old_dir = Path(list_installed()[0]["path"])
        uninstall("alice-gp", "0.1.0")
        assert listed() == [("alice-gp", "0.2.0")]
        assert not old_dir.exists()

    def test_uninstall_without_version_removes_latest(self, installed):
        """version=None removes the latest by PEP 440 (0.10.0 > 0.9.0). (clause)"""
        installed(version="0.9.0")
        installed(version="0.10.0")
        uninstall("alice-gp")
        assert listed() == [("alice-gp", "0.9.0")]

    @pytest.mark.parametrize(
        "name, version, match", [("bob-gp", None, "bob-gp"), ("alice-gp", "9.9", "9.9")], ids=["name", "version"]
    )
    def test_uninstall_unknown_raises(self, installed, name, version, match):
        """An unknown bundle or version raises KeyError. (clause)"""
        installed()
        with pytest.raises(KeyError, match=match):
            uninstall(name, version)
        assert listed() == [("alice-gp", "0.1.0")]

    def test_uninstall_after_manual_delete_deregisters(self, installed):
        """uninstall drops the entry even if the folder was deleted. (detail)"""
        # Decided: uninstall cleans up the index after a manual delete, without error.
        installed()
        shutil.rmtree(list_installed()[0]["path"])
        uninstall("alice-gp", "0.1.0")
        assert list_installed() == []

    def test_list_installed_entry_fields(self, installed, store):
        """Entry has the documented keys; path is the install dir str. (clause)"""
        installed(author="alice", python_deps=["numpy>=1.0"], srtk_min_version="0.0.1")
        [entry] = list_installed()
        assert type(entry["path"]) is str
        assert Path(entry.pop("path")) == store / "alice_gp_0_1_0"
        assert entry == {
            "name": "alice-gp",
            "version": "0.1.0",
            "author": "alice",
            "srtk_min_version": "0.0.1",
            "python_deps": ["numpy>=1.0"],
            "import_prefix": "srtk_bundles.alice_gp_0_1_0",
        }

    def test_copied_store_is_independent(self, installed, store, tmp_path, monkeypatch):
        """In a copy of the data folder, paths follow and uninstall spares the original. (regression)"""
        # Regression: the absolute path saved in the index was used, so the original's files were deleted.
        installed()
        copy = tmp_path / "copy"
        shutil.copytree(store.parent, copy)
        monkeypatch.setenv("SRTOOLKIT_DATA_DIR", str(copy))
        installed_copy = copy / "srtk_bundles" / "alice_gp_0_1_0"
        assert [entry["path"] for entry in list_installed()] == [str(installed_copy)]
        uninstall("alice-gp")
        assert not installed_copy.exists()
        assert (store / "alice_gp_0_1_0").exists()

    def test_list_installed_sorted_by_name_then_version(self, installed):
        """Entries sorted by name, then PEP 440 version. (clause)"""
        installed(name="bob-gp", version="1.0.0")
        installed(version="0.10.0")
        installed(version="0.9.0")
        assert listed() == [("alice-gp", "0.9.0"), ("alice-gp", "0.10.0"), ("bob-gp", "1.0.0")]


# ---------------------------------------------------------------------------
# bind_config
# ---------------------------------------------------------------------------


ALICE = "srtk_bundles.alice_gp_0_1_0"


@pytest.fixture
def alice(installed):
    """alice-gp 0.1.0: approach.py (MyGP, Shared), ops.py (Helper, Shared)."""
    return installed(files={"approach.py": SHARED_APPROACH, "ops.py": SHARED_OPS})


class TestBindConfig:
    @pytest.mark.parametrize(
        "path, expected",
        [
            ("alice.pkg.approach.MyGP", f"{ALICE}.approach.MyGP"),
            ("x.y.z.MyGP", f"{ALICE}.approach.MyGP"),
            ("alice.approach.Helper", f"{ALICE}.ops.Helper"),
        ],
        ids=["same-module", "other-layout", "other-file"],
    )
    def test_bind_config_rewrites_by_class_name(self, alice, path, expected):
        """A class is found by name, whatever the author's layout. (clause)"""
        assert bind_config({"approach_class": path}, "alice-gp") == {"approach_class": expected}

    @pytest.mark.parametrize(
        "path",
        ["SRToolkit.dataset.sampling.UniformSampling", pytest.param("rmse", id="alias")],
        ids=["srtoolkit", "alias"],
    )
    def test_bind_config_keeps_builtin_and_alias(self, alice, path):
        """SRToolkit. paths and dotless aliases are left unchanged. (clause)"""
        assert bind_config({"ranking_class": path}, "alice-gp") == {"ranking_class": path}

    def test_bind_config_rewrites_nested_and_strips_keys(self, alice):
        """Nested _class paths rewritten, others kept, keys dropped. (clause)"""
        config = {
            "_bundle": "alice-gp",
            "_version": "0.1.0",
            "approach_class": "alice.approach.MyGP",
            "settings": {"helper_class": "alice.ops.Helper", "n": 1},
            "items": [{"sampler_class": "x.approach.MyGP"}, 3],
            "name": "alice.approach.MyGP",
        }
        before = copy.deepcopy(config)
        assert bind_config(config) == {
            "approach_class": f"{ALICE}.approach.MyGP",
            "settings": {"helper_class": f"{ALICE}.ops.Helper", "n": 1},
            "items": [{"sampler_class": f"{ALICE}.approach.MyGP"}, 3],
            "name": "alice.approach.MyGP",
        }
        assert config == before

    def test_bind_config_rewrites_estimator_setting(self, alice):
        """A custom estimator in saved settings is rebound like any _class path. (clause)"""
        config = {
            "_bundle": "alice-gp",
            "settings": Settings(estimation={"estimator_class": "x.approach.MyGP"}).to_dict(),
        }
        bound = bind_config(config)
        assert bound["settings"]["sections"]["estimation"]["estimator_class"] == f"{ALICE}.approach.MyGP"

    def test_bind_config_skips_nested_bundle_dict(self, alice):
        """A sub-dict with its own _bundle is returned unchanged. (clause)"""
        inner = {"_bundle": "bob-gp", "_version": "1.0.0", "ranking_class": "bob.rank.MyRank"}
        config = {"_bundle": "alice-gp", "approach_class": "a.approach.MyGP", "inner": inner}
        assert bind_config(config) == {"approach_class": f"{ALICE}.approach.MyGP", "inner": inner}

    @pytest.mark.parametrize(
        "keys, bundle_name, version, prefix",
        [
            pytest.param(
                {"_bundle": "alice-gp", "_version": "0.9.0"}, None, None, "alice_gp_0_9_0", id="config-version"
            ),
            pytest.param(
                {"_bundle": "alice-gp", "_version": "0.9.0"}, "alice-gp", None, "alice_gp_0_9_0", id="same-bundle-name"
            ),
            pytest.param(
                {"_bundle": "alice-gp", "_version": "0.9.0"}, None, "0.10.0", "alice_gp_0_10_0", id="explicit-version"
            ),
            pytest.param({"_bundle": "alice-gp"}, None, None, "alice_gp_0_10_0", id="latest"),
            pytest.param(
                {"_bundle": "alice-gp", "_version": "0.9.0"},
                "bob-gp",
                None,
                "bob_gp_1_0_0",
                id="other-bundle",
            ),
        ],
    )
    def test_bind_config_version_choice(self, installed, keys, bundle_name, version, prefix):
        """Version: explicit, else config _version for that bundle, else latest. (clause)"""
        files = {"approach.py": SHARED_APPROACH}
        installed(version="0.9.0", files=files)
        installed(version="0.10.0", files=files)
        installed(name="bob-gp", version="1.0.0", files=files)
        config = {**keys, "approach_class": "a.approach.MyGP"}
        expected = {"approach_class": f"srtk_bundles.{prefix}.approach.MyGP"}
        assert bind_config(config, bundle_name, version) == expected

    @pytest.mark.parametrize(
        "path, bundle_name, version, exc, match",
        [
            pytest.param("a.approach.MyGP", None, None, ValueError, "_bundle", id="no-bundle-name"),
            pytest.param("a.approach.MyGP", "bob-gp", None, KeyError, "bob-gp", id="unknown-bundle"),
            pytest.param("a.approach.MyGP", "alice-gp", "9.9", KeyError, "9.9", id="unknown-version"),
            pytest.param("a.approach.Nope", "alice-gp", None, LookupError, "Nope", id="unknown-class"),
            pytest.param(
                "a.other.Shared",
                "alice-gp",
                None,
                LookupError,
                "approach.*ops|ops.*approach",
                id="ambiguous-class",
            ),
        ],
    )
    def test_bind_config_errors(self, alice, path, bundle_name, version, exc, match):
        """Documented errors, with the exact exception type. (clause)"""
        with pytest.raises(exc, match=match) as info:
            bind_config({"approach_class": path}, bundle_name, version)
        assert info.type is exc

    def test_from_dict_binds_bundled_config(self, installed):
        """Sampler.from_dict binds a config with _bundle automatically. (clause)"""
        installed(files={"samplers.py": SAMPLERS})
        d = {"sampler_class": "alice.samplers.ConstSampler", "value": 2.0, "_bundle": "alice-gp", "_version": "0.1.0"}
        sampler = Sampler.from_dict(d)
        assert type(sampler).__module__ == f"{ALICE}.samplers"
        assert sampler.value == 2.0

    def test_grammar_from_dict_binds_bundled_constraint(self, installed):
        """A constraint saved with _bundle loads its bundled class. (clause)"""
        installed(files={"constraints.py": CONSTRAINTS})
        g = Grammar([Rule("E", ["x"])])
        d = g.to_dict()
        d["constraints"] = [
            {"constraint_class": "alice.constraints.ForbidY", "_bundle": "alice-gp", "_version": "0.1.0"}
        ]
        (c,) = Grammar.from_dict(d).to_dict()["constraints"]
        assert c["constraint_class"] == f"{ALICE}.constraints.ForbidY"

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("x.y.approach.Shared", f"{ALICE}.approach.Shared"),
            ("x.y.ops.Shared", f"{ALICE}.ops.Shared"),
            ("ops.Shared", f"{ALICE}.ops.Shared"),
        ],
        ids=["approach", "ops", "top-level-module"],
    )
    def test_bind_config_prefers_matching_module_stem(self, alice, path, expected):
        """Class in several files: the original module's stem wins. (detail)"""
        # Decided: the file whose stem equals the path's module segment is chosen.
        assert bind_config({"approach_class": path}, "alice-gp") == {"approach_class": expected}

    def test_bind_config_does_not_run_bundle_code(self, installed):
        """Binding imports nothing; unparsable files are skipped. (detail)"""
        # Decided: binding reads the sources only; a file that does not parse is ignored.
        installed(
            files={
                "approach.py": "class MyGP:\n    pass\n\n\nraise SystemExit('bundle code ran')\n",
                "broken.py": "class Broken(:\n",
            }
        )
        assert bind_config({"approach_class": "a.approach.MyGP"}, "alice-gp") == {
            "approach_class": f"{ALICE}.approach.MyGP"
        }
        assert [m for m in sys.modules if m.startswith("srtk_bundles.alice")] == []

    @pytest.mark.parametrize("cls", ["InitOnly", "Deep"], ids=["init-py", "nested-file"])
    def test_bind_config_ignores_init_and_nested_files(self, make_bundle, answers, cls):
        """Classes in __init__.py or src/ subfolders are not bound to. (detail)"""
        # Decided: only top-level src/ files other than __init__.py are scanned.
        out = make_bundle(files={"approach.py": SHARED_APPROACH})
        rewrite_zip(
            out, {"src/__init__.py": "class InitOnly:\n    pass\n", "src/sub/deep.py": "class Deep:\n    pass\n"}
        )
        answers.queue[:] = ["y"]
        install(out)
        with pytest.raises(LookupError, match=cls):
            bind_config({"approach_class": f"a.x.{cls}"}, "alice-gp")


# ---------------------------------------------------------------------------
# BundleManifest, package surface
# ---------------------------------------------------------------------------


class TestBundleManifest:
    @pytest.mark.parametrize(
        "name, version, prefix",
        [
            ("alice-gp", "0.1.0", "srtk_bundles.alice_gp_0_1_0"),
            ("x", "1.0.0-rc.1", "srtk_bundles.x_1_0_0_rc_1"),
            ("a_b", "2", "srtk_bundles.a_b_2"),
        ],
        ids=["name-dash", "version-dash", "underscore-kept"],
    )
    def test_import_prefix_replaces_dash_and_dot(self, name, version, prefix):
        """import_prefix is srtk_bundles.<name>_<version>, - and . as _. (clause)"""
        assert BundleManifest(name=name, version=version).import_prefix == prefix

    def test_manifest_json_round_trip(self):
        """from_dict inverts to_dict through JSON. (clause)"""
        m = BundleManifest(
            name="alice-gp",
            version="0.1.0",
            author="alice",
            srtk_min_version="1.0",
            python_deps=["torch>=2.0"],
            files={"src/approach.py": sha(APPROACH)},
        )
        assert BundleManifest.from_dict(json.loads(json.dumps(m.to_dict()))) == m

    @pytest.mark.parametrize(
        "written, match",
        [
            ({"src/approach.py": APPROACH}, "ops.py"),
            ({"src/approach.py": "class MyGP:\n    pass\n", "src/ops.py": OPS}, "approach.py"),
        ],
        ids=["missing", "changed"],
    )
    def test_verify_rejects_missing_or_changed_file(self, tmp_path, written, match):
        """verify raises ValueError naming a missing or changed file. (clause)"""
        for rel, text in written.items():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text)
        m = BundleManifest(name="x", version="1", files={"src/approach.py": sha(APPROACH), "src/ops.py": sha(OPS)})
        with pytest.raises(ValueError, match=match):
            m.verify(tmp_path)

    @pytest.mark.parametrize("key", ["name", "version", "author", "srtk_min_version", "python_deps", "files"])
    def test_manifest_from_dict_missing_key_raises(self, key):
        """A manifest dict missing any key raises ValueError. (detail)"""
        # Decided: no fallbacks; every pack since v1.6.0 writes all keys.
        d = BundleManifest(name="x", version="1").to_dict()
        del d[key]
        with pytest.raises(ValueError, match=key):
            BundleManifest.from_dict(d)


class TestPackageSurface:
    def test_public_api(self, make_bundle):
        """__all__ lists the public API; read_manifest returns it. (clause)"""
        assert set(SRToolkit.bundle.__all__) == {
            "pack",
            "install",
            "uninstall",
            "list_installed",
            "read_manifest",
            "bind_config",
            "BundleManifest",
        }
        assert type(read_manifest(make_bundle())) is SRToolkit.bundle.BundleManifest

    def test_import_srtoolkit_puts_store_on_sys_path(self):
        """import SRToolkit puts the store's parent on sys.path. (clause)"""
        code = "import sys, SRToolkit; print(*sys.path, sep=chr(10))"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        assert os.environ["SRTOOLKIT_DATA_DIR"] in out.splitlines()

    def test_files_in_data_folder_shadow_no_module(self, store):
        """Modules lying next to the store do not replace others. (regression)"""
        # Regression: the folder came first on sys.path, and SRTOOLKIT_DATA_DIR can be any folder.
        store.parent.mkdir(parents=True)
        (store.parent / "colorsys.py").write_text("")
        code = "import SRToolkit, colorsys; colorsys.rgb_to_hsv"
        subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# Internal API used by the rest of the package
# ---------------------------------------------------------------------------


class TestInternalApi:
    def test_auto_bind_copies_only_bundled_configs(self, alice):
        """_auto_bind binds a _bundle config, else returns it as is. (implied)"""
        plain = {"approach_class": "a.approach.MyGP"}
        bundled = {"_bundle": "alice-gp", "_version": "0.1.0", "approach_class": "a.approach.MyGP"}
        assert _auto_bind(plain) is plain
        assert _auto_bind(bundled) == {"approach_class": f"{ALICE}.approach.MyGP"}

    @pytest.mark.parametrize(
        "path, base, expected",
        [("SRToolkit.dataset.sampling.UniformSampling", Sampler, UniformSampling), ("builtins.dict", None, dict)],
        ids=["subclass-of-base", "no-base"],
    )
    def test_import_class_returns_class(self, path, base, expected):
        """_import_class returns the named class. (clause)"""
        assert _import_class(path, "widget", base) is expected

    @pytest.mark.parametrize(
        "path, base, exc",
        [
            pytest.param("no_such_module_xyz.Foo", None, ImportError, id="missing-module"),
            pytest.param("SRToolkit.dataset.sampling.Nope", None, ImportError, id="missing-attr"),
            pytest.param("Foo", None, ImportError, id="no-dot"),
            pytest.param(".x.Foo", None, ImportError, id="leading-dot"),
            pytest.param("builtins.dict", Sampler, TypeError, id="wrong-base"),
            pytest.param("builtins.len", Sampler, TypeError, id="not-a-class"),
            pytest.param("SRToolkit.dataset.sampling.Sampler", Sampler, TypeError, id="base-itself"),
        ],
    )
    def test_import_class_errors(self, path, base, exc):
        """Unimportable path: ImportError; wrong class: TypeError. (clause)"""
        # Decided: ValueError/TypeError raised while importing are reported as ImportError.
        match = f"{re.escape(path)}(?s:.*)bind_config" if path == "no_such_module_xyz.Foo" else re.escape(path)
        with pytest.raises(exc, match=match) as info:
            _import_class(path, "widget", base)
        assert info.type is exc

    def test_class_refs_yields_paths_with_enclosing_bundles(self):
        """Every *_class string, with truthy (_bundle, _version) pairs. (clause)"""
        config = {
            "_bundle": "a",
            "_version": "1",
            "approach_class": "a.approach.MyGP",
            "inner": {"_bundle": "b", "ranking_class": "b.rank.R"},
            "items": [{"sampler_class": "SRToolkit.dataset.sampling.UniformSampling"}],
            "plain": {"_bundle": "", "metric_class": "rmse"},
        }
        assert sorted(_class_refs(config)) == sorted(
            [
                ("a.approach.MyGP", (("a", "1"),)),
                ("b.rank.R", (("a", "1"), ("b", None))),
                ("SRToolkit.dataset.sampling.UniformSampling", (("a", "1"),)),
                ("rmse", (("a", "1"),)),
            ]
        )

    def test_bundle_class_index_maps_names_to_stems(self, make_bundle):
        """Top-level classes of top-level src/*.py map to stems. (clause)"""
        nested = SHARED_APPROACH + "\n\nclass Outer:\n    class Inner:\n        pass\n"
        out = make_bundle(files={"approach.py": nested, "ops.py": SHARED_OPS + "\n\ndef f():\n    pass\n"})
        # Appended after manifest.json, so skipped entries come before a file that counts.
        rewrite_zip(
            out,
            {
                "src/__init__.py": "class Init:\n    pass\n",
                "src/broken.py": "class Broken(:\n",
                "src/notes.txt": "class Notes:\n    pass\n",
                "src/late.py": "class Late:\n    pass\n",
                "src/sub/deep.py": "class Deep:\n    pass\n",
            },
        )
        assert bundle_class_index(out) == {
            "MyGP": ["approach"],
            "Shared": ["approach", "ops"],
            "Outer": ["approach"],
            "Helper": ["ops"],
            "Late": ["late"],
        }

    @pytest.mark.parametrize(
        "case, exc", [("missing", FileNotFoundError), ("not-zip", zipfile.BadZipFile)], ids=["missing", "not-zip"]
    )
    def test_bundle_class_index_bad_path_raises(self, tmp_path, case, exc):
        """A missing path or a non-zip raises the documented error. (clause)"""
        (tmp_path / "not-zip.srtk").write_text("plain text")
        with pytest.raises(exc):
            bundle_class_index(tmp_path / f"{case}.srtk")

    @pytest.mark.parametrize("version, expected", [(None, "0.2.0"), ("0.1.0", "0.1.0")], ids=["latest", "explicit"])
    def test_repack_reproduces_installed_bundle(self, installed, make_bundle, answers, tmp_path, version, expected):
        """_repack gives the original manifest; overwrites, makes parents. (clause)"""
        kw = {"author": "alice", "python_deps": ["numpy>=1.0"], "srtk_min_version": "0.0.1"}
        installed(version="0.1.0", **kw)
        latest = make_bundle(version="0.2.0", files={"approach.py": SHARED_APPROACH, "ops.py": OPS}, **kw)
        rewrite_zip(latest, {"src/__init__.py": ""})  # unlisted: installed, but not repacked
        answers.queue[:] = ["y"]
        install(latest)
        out = tmp_path / "new" / "deep" / "x.srtk"
        assert _repack("alice-gp", version, out) == out
        assert _repack("alice-gp", version, out) == out
        assert read_manifest(out) == read_manifest(tmp_path / "out" / f"alice-gp-{expected}.srtk")

    def test_repack_unknown_bundle_raises(self):
        """_repack of a bundle that is not installed raises KeyError. (clause)"""
        with pytest.raises(KeyError, match="bob-gp"):
            _repack("bob-gp", None, Path("unused.srtk"))

    def test_repack_without_sources_raises(self, installed, tmp_path):
        """_repack of an install folder with no .py files raises ValueError. (clause)"""
        installed()
        for f in Path(list_installed()[0]["path"]).glob("*.py"):
            f.unlink()
        with pytest.raises(ValueError, match="alice-gp"):
            _repack("alice-gp", None, tmp_path / "x.srtk")
