"""Read-only analysis of finished runs.

- [select][SRToolkit.analysis.runs.select] — choose the runs to analyse, from an experiment grid or
  from results.
- [collect][SRToolkit.analysis.runs.collect] — get values from the runs, one row per run.
- [iter_models][SRToolkit.analysis.runs.iter_models] — go through the models of a run.
- [Runs][SRToolkit.analysis.runs.Runs] — the chosen runs, loaded one at a time.
- [Run][SRToolkit.analysis.runs.Run] — one run: its dataset, approach, seed and noise, and its result.
"""

from .runs import Run, Runs, collect, iter_models, select

__all__ = [
    "Run",
    "Runs",
    "collect",
    "iter_models",
    "select",
]
