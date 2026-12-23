"""Nguyen symbolic regression benchmark: 10 expressions without free constants."""

from SRToolkit.utils.symbol_library import SymbolLibrary

from .benchmark import Benchmark
from .data_source import FallbackSource, SampleSource, UrlSource
from .sampling import UniformSampling


class Nguyen(Benchmark):
    """The Nguyen symbolic regression benchmark: 10 expressions with 1 or 2 variables.

    None of the expressions has free constants; the first 4 are polynomials, the first 8 use one
    variable and the last 2 use two.

    Each dataset's data (10,000 rows) is downloaded from the SRToolkit repository the first time it
    is built; if the download fails, it is sampled from the dataset's samplers. The same holds for
    its test split of 2,000 other rows from the same input ranges, which every finished run is scored
    on (``test_rmse``).
    Data is built once per dataset and cached; to apply changed arguments to it, call
    [Dataset.refresh][SRToolkit.dataset.dataset.Dataset.refresh], or pass ``n_samples`` and ``seed``
    to [create_dataset][SRToolkit.dataset.benchmark.Benchmark.create_dataset] for a fresh, uncached
    draw.

    Args:
        n_samples: Training rows to sample per dataset when the data is sampled rather than downloaded.
            Defaults to ``10000``, the size of the downloaded data.
        seed: Seed of the sampled data and default seed of each dataset's evaluators and
            experiments. Defaults to ``42``.
        force_generate: If ``True``, sample the data instead of downloading it. Defaults to
            ``False``.

    See Also:
        - [Benchmark][SRToolkit.dataset.benchmark.Benchmark]: listing and building the datasets.
        - [Feynman][SRToolkit.dataset.feynman.Feynman]: the original 100 Feynman equations.
        - [Dataset.refresh][SRToolkit.dataset.dataset.Dataset.refresh]: regenerate cached data
          after changing the arguments.

    Examples:
        >>> benchmark = Nguyen()
        >>> len(benchmark.list_datasets(verbose=False))
        10

    References:
        [Uy et al. (2011)][cite-nguyen]
    """

    __data_version__ = "1.0.1"

    def __init__(
        self,
        n_samples: int = 10000,
        seed: int | None = 42,
        force_generate: bool = False,
    ):
        super().__init__("Nguyen", version=self.__data_version__)
        self._n_samples = n_samples
        self._seed = seed
        self._force_generate = force_generate
        self._populate()

    def _populate(self):
        # fmt: off
        seed = self._seed
        # SRToolkit 2.0 downloads nguyen.zip, where NG-7 uses log10.
        url = "https://raw.githubusercontent.com/smeznar/SymbolicRegressionToolkit/master/data/nguyen-1.0.1.zip"
        # Download the canonical archive so every machine uses identical data; sample from the
        # samplers if it is unavailable. force_generate: sample only.
        if self._force_generate:
            data_source = SampleSource(n_samples=self._n_samples, seed=seed)
        else:
            data_source = FallbackSource(
                [UrlSource(url), SampleSource(n_samples=self._n_samples, seed=seed)]
            )
        # The held-out test split, from the same samplers. Its seed is far from the training seed, so that
        # create_dataset(n_samples=..., seed=...) with a nearby seed does not draw the test rows for training.
        test_url = "https://raw.githubusercontent.com/smeznar/SymbolicRegressionToolkit/master/data/nguyen-test.zip"
        test_sample = SampleSource(n_samples=2000, seed=None if seed is None else seed + 1_000_000)
        test_source = test_sample if self._force_generate else FallbackSource([UrlSource(test_url), test_sample])
        symbols = ["+", "-", "*", "/", "sin", "cos", "exp", "ln", "sqrt", "^2", "^3"]
        sl_1v = SymbolLibrary.from_symbol_list(symbols, 1, const_symbol=None)
        sl_2v = SymbolLibrary.from_symbol_list(symbols, 2, const_symbol=None)

        self.metadata = {
            "description": "Symbolic regression benchmark with 10 expressions that don't contain constant "
            "parameters. First 4 are polynomials of different degrees. First eight expressions "
            "contain 1 variable, last two expressions contain two variables. Inputs are sampled on "
            "wider ranges and with more points than in the original paper.",
            "citation": """@article{Uy2011,
    author={Uy, Nguyen Quang and Hoai, Nguyen Xuan and O'Neill, Michael and McKay, R. I. and Galv{\'a}n-L{\'o}pez, Edgar},
    title={Semantically-based crossover in genetic programming: application to real-valued symbolic regression},
    journal={Genetic Programming and Evolvable Machines},
    year={2011},
    month={Jun},
    day={01},
    volume={12},
    number={2},
    pages={91-119},
    doi={10.1007/s10710-010-9121-2},
}""",
        }

        # Add datasets to the benchmark
        self.add_dataset(sl_1v, None, dataset_name="NG-1", ranking_function="rmse", budget=100000,
                         ground_truth=["X_0", "+", "X_0", "^2", "+", "X_0", "^3"], original_equation="y = x+x^2+x^3",
                         success_threshold=1e-7, seed=seed, dataset_metadata=self.metadata,
                         samplers=[UniformSampling(0, 20, mirror=True)], data_source=data_source, test_source=test_source)

        self.add_dataset(sl_1v, None, dataset_name="NG-2", ranking_function="rmse", budget=100000,
                         ground_truth=["X_0", "+", "X_0", "^2", "+", "X_0", "^3", "+", "X_0", "*", "X_0", "^3"],
                         original_equation="y = x+x^2+x^3+x^4", success_threshold=1e-7, seed=seed,
                         dataset_metadata=self.metadata, samplers=[UniformSampling(0, 20, mirror=True)], data_source=data_source, test_source=test_source)

        self.add_dataset(sl_1v, None, dataset_name="NG-3", ranking_function="rmse", budget=100000,
                         ground_truth=[
                             "X_0",
                             "+",
                             "X_0",
                             "^2",
                             "+",
                             "X_0",
                             "^3",
                             "+",
                             "X_0",
                             "*",
                             "X_0",
                             "^3",
                             "+",
                             "X_0",
                             "^2",
                             "*",
                             "X_0",
                             "^3",
                         ], original_equation="y = x+x^2+x^3+x^4+x^5", success_threshold=1e-7, seed=seed,
                         dataset_metadata=self.metadata, samplers=[UniformSampling(0, 20, mirror=True)], data_source=data_source, test_source=test_source)

        self.add_dataset(sl_1v, None, dataset_name="NG-4", ranking_function="rmse", budget=100000,
                         ground_truth=[
                             "X_0",
                             "+",
                             "X_0",
                             "^2",
                             "+",
                             "X_0",
                             "^3",
                             "+",
                             "X_0",
                             "*",
                             "X_0",
                             "^3",
                             "+",
                             "X_0",
                             "^2",
                             "*",
                             "X_0",
                             "^3",
                             "+",
                             "X_0",
                             "^3",
                             "*",
                             "X_0",
                             "^3",
                         ], original_equation="y = x+x^2+x^3+x^4+x^5+x^6", success_threshold=1e-7, seed=seed,
                         dataset_metadata=self.metadata, samplers=[UniformSampling(0, 20, mirror=True)], data_source=data_source, test_source=test_source)

        self.add_dataset(sl_1v, None, dataset_name="NG-5", ranking_function="rmse", budget=100000,
                         ground_truth=["sin", "(", "X_0", "^2", ")", "*", "cos", "(", "X_0", ")", "-", "1"],
                         original_equation="y = sin(x^2)*cos(x)-1", success_threshold=1e-7, seed=seed,
                         dataset_metadata=self.metadata, samplers=[UniformSampling(0, 20, mirror=True)], data_source=data_source, test_source=test_source)

        self.add_dataset(sl_1v, None, dataset_name="NG-6", ranking_function="rmse", budget=100000,
                         ground_truth=["sin", "(", "X_0", ")", "+", "sin", "(", "X_0", "+", "X_0", "^2", ")"],
                         original_equation="y = sin(x)+sin(x+x^2)", success_threshold=1e-7, seed=seed,
                         dataset_metadata=self.metadata, samplers=[UniformSampling(0, 20, mirror=True)], data_source=data_source, test_source=test_source)

        self.add_dataset(sl_1v, None, dataset_name="NG-7", ranking_function="rmse", budget=100000,
                         ground_truth=["ln", "(", "1", "+", "X_0", ")", "+", "ln", "(", "1", "+", "X_0", "^2", ")"],
                         original_equation="y = ln(1+x)+ln(1+x^2)", success_threshold=1e-7, seed=seed,
                         dataset_metadata=self.metadata, samplers=[UniformSampling(1, 100)],
                         data_source=data_source, test_source=test_source)

        self.add_dataset(sl_1v, None, dataset_name="NG-8", ranking_function="rmse", budget=100000,
                         ground_truth=["sqrt", "(", "X_0", ")"], original_equation="y = sqrt(x)",
                         success_threshold=1e-7, seed=seed, dataset_metadata=self.metadata,
                         samplers=[UniformSampling(0, 100)], data_source=data_source, test_source=test_source)

        self.add_dataset(sl_2v, None, dataset_name="NG-9", ranking_function="rmse", budget=100000,
                         ground_truth=["sin", "(", "X_0", ")", "+", "sin", "(", "X_1", "^2", ")"],
                         original_equation="z = sin(x)+sin(y^2)", success_threshold=1e-7, seed=seed,
                         dataset_metadata=self.metadata, samplers=[UniformSampling(0, 20, mirror=True), UniformSampling(0, 20, mirror=True)],
                         data_source=data_source, test_source=test_source)

        self.add_dataset(sl_2v, None, dataset_name="NG-10", ranking_function="rmse", budget=100000,
                         ground_truth=["2", "*", "sin", "(", "X_0", ")", "*", "cos", "(", "X_1", ")"],
                         original_equation="z = 2*sin(x)*cos(y)", success_threshold=1e-7, seed=seed,
                         dataset_metadata=self.metadata, samplers=[UniformSampling(0, 20, mirror=True), UniformSampling(0, 20, mirror=True)],
                         data_source=data_source, test_source=test_source)

    # fmt: on
