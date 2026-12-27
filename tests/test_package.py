"""Tests for the package ``__init__`` files: the root ``__all__`` and the subpackage exports."""

import importlib
import subprocess
import sys
import textwrap

import pytest

import SRToolkit.evaluation


class TestPackageRoot:
    def test_star_import_binds_exactly_the_subpackages(self):
        """import * binds the 8 submodules and loads no torch/pymoo. (clause)"""
        code = """
            import sys
            ns = {}
            exec("from SRToolkit import *", ns)
            print(sorted(set(ns) - {"__builtins__"}))
            print(ns["share"] is sys.modules["SRToolkit.share"])
            print([m for m in ("torch", "pymoo") if m in sys.modules])
        """
        done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip().splitlines() == [
            "['analysis', 'approaches', 'bundle', 'dataset', 'evaluation', 'experiments', 'share', 'utils']",
            "True",
            "[]",
        ]


class TestSubpackageExports:
    @pytest.mark.parametrize(
        "package",
        [
            "SRToolkit.utils",
            "SRToolkit.utils.grammar",
            "SRToolkit.dataset",
            "SRToolkit.evaluation",
            "SRToolkit.approaches",
            "SRToolkit.experiments",
            "SRToolkit.bundle",
            "SRToolkit.analysis",
        ],
        ids=["utils", "grammar", "dataset", "evaluation", "approaches", "experiments", "bundle", "analysis"],
    )
    def test_subpackage_all_is_unique_and_resolves(self, package):
        """Every __all__ has no duplicates and every name resolves. (implied)"""
        pkg = importlib.import_module(package)
        assert len(set(pkg.__all__)) == len(pkg.__all__)
        assert [name for name in pkg.__all__ if not hasattr(pkg, name)] == []

    # Decided: DerivationError and RunSummary are re-exported by utils, and the
    # ranking classes by evaluation, as the objects of their defining modules.
    @pytest.mark.parametrize(
        "package, name, defining",
        [
            ("SRToolkit.utils", "DerivationError", "SRToolkit.utils.grammar.derivation"),
            ("SRToolkit.utils", "RunSummary", "SRToolkit.utils.types"),
            ("SRToolkit.evaluation", "RankingFunction", "SRToolkit.evaluation.ranking"),
            ("SRToolkit.evaluation", "RankingResult", "SRToolkit.evaluation.ranking"),
            ("SRToolkit.evaluation", "RMSERanking", "SRToolkit.evaluation.ranking"),
            ("SRToolkit.evaluation", "BEDRanking", "SRToolkit.evaluation.ranking"),
        ],
        ids=["derivation-error", "run-summary", "ranking-function", "ranking-result", "rmse-ranking", "bed-ranking"],
    )
    def test_new_exports_are_the_defining_objects(self, package, name, defining):
        """A new export is the defining module's object, in __all__. (detail)"""
        pkg = importlib.import_module(package)
        assert name in pkg.__all__
        assert getattr(pkg, name) is getattr(importlib.import_module(defining), name)

    # Decided: one API path per name. EvalResult and ModelResult live in utils;
    # ModelStore and build_ranking stay at their module paths.
    @pytest.mark.parametrize(
        "name",
        ["EvalResult", "ModelResult", "ModelStore", "build_ranking"],
        ids=["eval-result", "model-result", "model-store", "build-ranking"],
    )
    def test_evaluation_does_not_export_module_path_names(self, name):
        """evaluation does not re-export names kept elsewhere. (detail)"""
        assert name not in SRToolkit.evaluation.__all__
        assert not hasattr(SRToolkit.evaluation, name)
