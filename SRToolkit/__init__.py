"""A toolkit for symbolic regression (equation discovery).

Load a benchmark from [dataset][SRToolkit.dataset], run an approach from
[approaches][SRToolkit.approaches], and inspect the [Results][SRToolkit.evaluation.results.Results];
the [quickstart](../guides/quickstart.md) shows the whole loop.

## Where to start

**A task and its data**

| To ... | use |
|---|---|
| load a built-in benchmark | [Nguyen][SRToolkit.dataset.nguyen.Nguyen], [Feynman][SRToolkit.dataset.feynman.Feynman], [SRSD_Feynman][SRToolkit.dataset.srsd_feynman.SRSD_Feynman] |
| list a benchmark's tasks and build one | [Benchmark.list_datasets][SRToolkit.dataset.benchmark.Benchmark.list_datasets], [Benchmark.create_dataset][SRToolkit.dataset.benchmark.Benchmark.create_dataset] |
| make a task from your own data | [Dataset][SRToolkit.dataset.dataset.Dataset] |
| make a synthetic task from a ground truth | [Dataset.from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers] and the [samplers][SRToolkit.dataset.sampling] |
| tell approaches about the task (variables, units, hints) | [BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge], [VariableInfo][SRToolkit.dataset.background_knowledge.VariableInfo], [Unit][SRToolkit.utils.units.Unit] |
| restrict which expressions count | [expression constraints][SRToolkit.utils.expression_constraints], e.g. [MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize], [ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits] |
| build your own benchmark | [Benchmark][SRToolkit.dataset.benchmark.Benchmark] |

**Runs and results**

| To ... | use |
|---|---|
| run an approach on a task | [Dataset.evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach] with [ProGED][SRToolkit.approaches.ProGED.ProGED], [GeneticProgramming][SRToolkit.approaches.GP.GeneticProgramming] or [EDHiE][SRToolkit.approaches.EDHiE.EDHiE] |
| watch or stop a run (progress, time limit, log) | [callbacks][SRToolkit.evaluation.callbacks] |
| resume or extend a run | checkpoints ([evaluator][SRToolkit.evaluation.evaluator]), [Dataset.extend_run][SRToolkit.dataset.dataset.Dataset.extend_run] |
| choose how expressions are scored | [RMSERanking][SRToolkit.evaluation.ranking.RMSERanking], [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking], [Settings][SRToolkit.utils.settings.Settings] |
| score expressions without an approach | [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] |
| run datasets × approaches × seeds, locally or on a cluster | [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid], the [command line][SRToolkit.experiments.__main__] |
| read and compare results | [Results][SRToolkit.evaluation.results.Results], [EvalResult][SRToolkit.utils.types.EvalResult] |
| choose the runs of a grid to analyse | [analysis.select][SRToolkit.analysis.runs.select] |
| get values from many runs as a table | [analysis.collect][SRToolkit.analysis.runs.collect] |
| add LaTeX, simplified forms or held-out scores | [result augmenters][SRToolkit.evaluation.result_augmentation] |

**Approaches and expressions**

| To ... | use |
|---|---|
| write an approach | [Approach][SRToolkit.approaches.approach.Approach] |
| generate expressions from a grammar | [Grammar][SRToolkit.utils.grammar.grammar.Grammar], [generate_n_expressions][SRToolkit.utils.expression_generator.generate_n_expressions] |
| choose the symbols expressions use | [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] |
| parse, convert and inspect an expression | [Expression][SRToolkit.utils.expression.Expression], [expression trees][SRToolkit.utils.expression_tree] |
| evaluate an expression on data | [compile_expr][SRToolkit.utils.expression_compiler.compile_expr] |
| simplify an expression | [simplify][SRToolkit.utils.expression_simplifier.simplify] |
| fit an expression's constants | [LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt], [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator] (to plug in your own), [Constant][SRToolkit.utils.free_constants.Constant] |
| compare two expressions | [edit_distance][SRToolkit.utils.measures.edit_distance], [tree_edit_distance][SRToolkit.utils.measures.tree_edit_distance], [bed][SRToolkit.utils.measures.bed] |

**Sharing**

| To ... | use |
|---|---|
| share a dataset, benchmark or grid with its data and code | [share.save][SRToolkit.share.save], [share.load][SRToolkit.share.load] |
| share only your code | [bundle.pack][SRToolkit.bundle.pack], [bundle.install][SRToolkit.bundle.install] |
| inspect or clean the dataset cache | [data_cache][SRToolkit.dataset.data_cache] |

Modules:
    dataset: [Datasets, benchmarks][SRToolkit.dataset] and the dataset cache
        ([data_cache][SRToolkit.dataset.data_cache]).
    approaches: [Built-in approaches][SRToolkit.approaches] and the base class for new ones.
    evaluation: [Scoring candidate expressions][SRToolkit.evaluation] and collecting results.
    experiments: [Grids of experiments][SRToolkit.experiments], run locally or on a cluster.
    analysis: [Analysing finished runs][SRToolkit.analysis] of a grid or other results.
    utils: [Building blocks][SRToolkit.utils]: expressions, symbol libraries, grammars, measures.
    bundle: [Packing and installing][SRToolkit.bundle] user-defined code as bundles.
    share: [Saving][SRToolkit.share] a dataset, benchmark or experiment grid as one archive.
"""

from . import analysis, approaches, bundle, dataset, evaluation, experiments, share, utils
from .bundle._store import enable_bundle_imports as _enable_bundle_imports

_enable_bundle_imports()  # installed bundles import as srtk_bundles.*

__version__ = "2.0.0"
__license__ = "GPL-3.0 License"
__author__ = "Sebastian Mežnar, Jure Brence"
__credits__ = "Jožef Stefan Institute"


__all__ = ["analysis", "approaches", "bundle", "dataset", "evaluation", "experiments", "share", "utils"]
