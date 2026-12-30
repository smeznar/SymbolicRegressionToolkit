"""Job-based experiment runner for multi-dataset, multi-approach symbolic regression experiments.

- [AdaptedState][SRToolkit.experiments.experiment_grid.AdaptedState] — the file of an adapted state
  (e.g. a trained model) and the runs of a grid that use it.
- [ExperimentInfo][SRToolkit.experiments.experiment_grid.ExperimentInfo] — seed, result path, and
  adaptation-state path for a single run.
- [ExperimentJob][SRToolkit.experiments.experiment_grid.ExperimentJob] — one atomic experiment
  (dataset × approach × seed); can be run in-process or rebuilt from a grid by the CLI.
- [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid] — full cross-product grid
  with saving/loading (``save``, ``to_dict``, ``from_dict``), HPC command-file generation, progress
  tracking, and result loading. Share a whole grid with [share.save][SRToolkit.share.save].
"""

from .experiment_grid import AdaptedState, ExperimentGrid, ExperimentInfo, ExperimentJob

__all__ = [
    "AdaptedState",
    "ExperimentGrid",
    "ExperimentInfo",
    "ExperimentJob",
]
