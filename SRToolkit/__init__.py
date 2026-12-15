"""A toolkit for symbolic regression (equation discovery).

Load a benchmark from [dataset][SRToolkit.dataset], run an approach from
[approaches][SRToolkit.approaches], and inspect the [Results][SRToolkit.evaluation.results.Results];
the [quickstart](../guides/quickstart.md) shows the whole loop.

Modules:
    dataset: [Datasets, benchmarks][SRToolkit.dataset] and the dataset cache
        ([data_cache][SRToolkit.dataset.data_cache]).
    approaches: [Built-in approaches][SRToolkit.approaches] and the base class for new ones.
    evaluation: [Scoring candidate expressions][SRToolkit.evaluation] and collecting results.
    experiments: [Grids of experiments][SRToolkit.experiments], run locally or on a cluster.
    utils: [Building blocks][SRToolkit.utils]: expressions, symbol libraries, grammars, measures.
    bundle: [Packing and installing][SRToolkit.bundle] user-defined code as bundles.
    share: [Saving][SRToolkit.share] a dataset, benchmark or experiment grid as one archive.
"""

from . import approaches, bundle, dataset, evaluation, experiments, share, utils
from .bundle._store import enable_bundle_imports as _enable_bundle_imports

_enable_bundle_imports()  # installed bundles import as srtk_bundles.*

__version__ = "1.6.0"
__license__ = "GPL-3.0 License"
__author__ = "Sebastian Mežnar, Jure Brence"
__credits__ = "Jožef Stefan Institute"


__all__ = ["approaches", "bundle", "dataset", "evaluation", "experiments", "share", "utils"]
