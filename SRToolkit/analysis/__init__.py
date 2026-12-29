"""Read-only analysis of finished runs.

- [select][SRToolkit.analysis.runs.select] — choose the runs to analyse, from an experiment grid or
  from results.
- [collect][SRToolkit.analysis.runs.collect] — get values from the runs, one row per run.
- [success_curve][SRToolkit.analysis.success.success_curve] — how often runs succeed within a budget.
- [iter_models][SRToolkit.analysis.runs.iter_models] — go through the models of a run.
- [Runs][SRToolkit.analysis.runs.Runs] — the chosen runs, loaded one at a time.
- [Run][SRToolkit.analysis.runs.Run] — one run: its dataset, approach, seed and noise, and its result.
- [Analysis][SRToolkit.analysis.base.Analysis] — what the analysis functions return: the numbers, and
  their figure with ``plot``.
- [make_style][SRToolkit.analysis.style.make_style] — the look that all figures of a paper share, a
  [PlotStyle][SRToolkit.analysis.style.PlotStyle].
"""

from .base import Analysis
from .runs import Run, Runs, collect, iter_models, select
from .style import PAPER, TALK, PlotStyle, make_style
from .success import success_curve

__all__ = [
    "PAPER",
    "TALK",
    "Analysis",
    "PlotStyle",
    "Run",
    "Runs",
    "collect",
    "iter_models",
    "make_style",
    "select",
    "success_curve",
]
