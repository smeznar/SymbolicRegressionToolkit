"""Symbolic regression approaches and the base class for implementing new ones.

Modules:
    approach: [Approach][SRToolkit.approaches.approach.Approach] — abstract base class
        for all SR approaches,
        [SinglePassApproach][SRToolkit.approaches.approach.SinglePassApproach] — base class for
        those that compute their expressions from the data at once,
        [Candidate][SRToolkit.approaches.approach.Candidate] — a proposed expression, optionally
        with values for its constants, and
        [check_dependencies][SRToolkit.approaches.approach.check_dependencies], which an approach
        calls to fail early when its optional dependencies are missing.
    ProGED: [ProGED][SRToolkit.approaches.ProGED.ProGED] — probabilistic grammar-based equation
        discovery by Brence et al.
    GP: [GeneticProgramming][SRToolkit.approaches.GP.GeneticProgramming] — genetic programming on
        expression trees.
    EDHiE: [EDHiE][SRToolkit.approaches.EDHiE.EDHiE] — equation discovery with hierarchical
        variational autoencoders by Mežnar et al. Requires PyTorch and pymoo
        (``pip install 'symbolic-regression-toolkit[approaches]'``); without them, ``EDHiE`` raises
        an ``ImportError`` when instantiated.
"""

import importlib as _importlib
import sys as _sys
import types as _types
from typing import Any

from .approach import Approach, Candidate, SinglePassApproach, check_dependencies
from .GP import GeneticProgramming
from .ProGED import ProGED

# EDHiE is defined lazily by __getattr__ below.
__all__ = [  # noqa: F822
    "Approach",
    "Candidate",
    "SinglePassApproach",
    "ProGED",
    "GeneticProgramming",
    "EDHiE",
    "check_dependencies",
]

_LAZY_EDHIE = ("EDHiE",)
_INSTALL_HINT = (
    "requires PyTorch and pymoo. Please install the required dependencies either manually or using "
    "the command: pip install 'symbolic-regression-toolkit[approaches]'"
)


def _missing_dependency_stubs(error: ImportError) -> dict[str, Any]:
    """Return placeholder classes that raise the original ``ImportError`` when instantiated."""

    class EDHiE:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(f"EDHiE {_INSTALL_HINT}") from error

    return {"EDHiE": EDHiE}


def __getattr__(name: str) -> Any:
    """Import ``EDHiE`` on first access (PEP 562).

    Returns:
        The class, or a placeholder raising ``ImportError`` when instantiated if PyTorch or pymoo
        is missing.

    Raises:
        AttributeError: If ``name`` is not ``EDHiE``.
    """
    if name not in _LAZY_EDHIE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = _importlib.import_module(".EDHiE", __name__)
        values = {attr: getattr(module, attr) for attr in _LAZY_EDHIE}
    except ImportError as error:
        values = _missing_dependency_stubs(error)
    globals().update(values)
    return values[name]


class _ApproachesPackage(_types.ModuleType):
    """Package module type that keeps ``EDHiE`` bound to the class when its submodule is imported."""

    def __setattr__(self, name: str, value: Any) -> None:
        # Importing SRToolkit.approaches.EDHiE sets the package attribute to the submodule; ignore it.
        if name in _LAZY_EDHIE and isinstance(value, _types.ModuleType):
            return
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _ApproachesPackage
