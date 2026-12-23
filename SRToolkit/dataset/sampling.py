"""Samplers: one-dimensional distributions for drawing input data and constants.

A [Sampler][SRToolkit.dataset.sampling.Sampler] is the input distribution of a variable
([Dataset.from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers],
[Benchmark.add_dataset][SRToolkit.dataset.benchmark.Benchmark.add_dataset]) or the prior of a free
constant ([Constant][SRToolkit.utils.free_constants.Constant]). The built-ins are:

- [UniformSampling][SRToolkit.dataset.sampling.UniformSampling]: uniform on an interval, the usual
  choice.
- [LogUniformSampling][SRToolkit.dataset.sampling.LogUniformSampling]: log-uniform, for quantities
  spanning orders of magnitude.
- [IntegerUniformSampling][SRToolkit.dataset.sampling.IntegerUniformSampling]: uniform on a range
  of integers, e.g. counts or quantum numbers.

Wherever input samplers are taken (datasets, benchmarks, the ``Evaluator``), a ``(low, high)``
pair (tuple or list) may stand for ``UniformSampling(low, high)``, e.g.
``Dataset.from_samplers(ground_truth, [(0, 5), (1, 6)])`` (see
[Dataset.from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers]); it is stored as that
sampler. A constant's ``prior`` must be a Sampler.

With ``mirror=True`` each also samples the negated interval, each half with probability ½:
``UniformSampling(1, 5, mirror=True)`` draws from ``[-5, -1] ∪ [1, 5]``. The log-uniform and
mirrored sampling follow the SRSD benchmark ([Matsubara et al., 2024][cite-srsd-feynman];
github.com/omron-sinicx/srsd-benchmark), whose datasets
[SRSD_Feynman][SRToolkit.dataset.srsd_feynman.SRSD_Feynman] reproduces.

``sampler(n, rng)`` draws ``n`` values. Pass a ``numpy.random.Generator`` for reproducible draws;
without one, NumPy's global random state is used. [ppf][SRToolkit.dataset.sampling.Sampler.ppf]
maps values in ``[0, 1)`` through the inverse CDF, turning stratified points (e.g. Latin Hypercube)
into samples.

## Custom samplers

Subclass [Sampler][SRToolkit.dataset.sampling.Sampler] and implement ``__call__``,
[to_dict][SRToolkit.dataset.sampling.Sampler.to_dict] and
[from_dict][SRToolkit.dataset.sampling.Sampler.from_dict], and optionally
[ppf][SRToolkit.dataset.sampling.Sampler.ppf] and
[describe][SRToolkit.dataset.sampling.Sampler.describe]. ``to_dict`` stores the fully-qualified
path of the class under ``"sampler_class"``, so
[Sampler.from_dict][SRToolkit.dataset.sampling.Sampler.from_dict] loads any sampler, built-in or
custom, and a saved dataset keeps its samplers.
"""

from abc import ABC, abstractmethod

import numpy as np

from SRToolkit.bundle._relocate import _auto_bind, _import_class


def _check_bounds(min_value, max_value, mirror: bool, name: str) -> None:
    """Raise if a bound is not finite, ``min_value > max_value``, or ``mirror`` is set and ``min_value < 0``."""
    for arg, value in (("min_value", min_value), ("max_value", max_value)):
        if not np.isfinite(value):
            raise ValueError(f"[{name}] {arg} must be finite (got {value}).")
    if min_value > max_value:
        raise ValueError(f"[{name}] min_value ({min_value}) is greater than max_value ({max_value}).")
    if mirror and min_value < 0:
        raise ValueError(
            f"[{name}] mirror=True requires min_value >= 0 (got {min_value}); the mirrored halves would overlap."
        )


# Mirrored draw adapted from the SRSD benchmark's sampling (omron-sinicx/srsd-benchmark, MIT).
def _draw(sample_size: int, draw, mirror: bool, rng) -> np.ndarray:
    """Draw ``sample_size`` values with ``draw(n)``, negating each with probability ½ when ``mirror`` is set."""
    if not mirror:
        return draw(sample_size)
    src = np.random if rng is None else rng
    num_positives = int(np.count_nonzero(src.uniform(0.0, 1.0, size=sample_size) > 0.5))
    all_samples = np.concatenate([draw(num_positives), -draw(sample_size - num_positives)])
    src.shuffle(all_samples)
    return all_samples


def _mirror_ppf(u, ppf, mirror: bool) -> np.ndarray:
    """Apply ``ppf``; with ``mirror``, ``u < ½`` maps onto the negated interval and ``u >= ½`` onto the interval."""
    u = np.asarray(u, dtype=float)
    if not mirror:
        return ppf(u)
    return np.where(u < 0.5, -ppf(1.0 - 2.0 * u), ppf(2.0 * u - 1.0))


def _intervals(low: float, high: float, mirror: bool) -> str:
    """``[low, high]``, or with ``mirror`` also ``[-high, -low]`` (one interval if ``low == 0``)."""
    if not mirror:
        return f"[{low:.15g}, {high:.15g}]"
    if low == 0:
        return f"[{-high:.15g}, {high:.15g}]"
    return f"[{-high:.15g}, {-low:.15g}] ∪ [{low:.15g}, {high:.15g}]"


def _sample_inputs(samplers, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw ``n`` input rows, one column per sampler, from ``rng`` (NumPy's global state if ``None``)."""
    return np.column_stack([s(n, rng) for s in samplers])


_MAX_BATCH = 100_000  # most rows drawn at once when redrawing rows with an unusable target
_MAX_TARGET = float(np.finfo(np.float32).max)  # as in the SRSD generator; the squares of larger targets can overflow
_MAX_DRAWN = 1000  # give up after drawing this many times n rows (usable share below 0.1 %)


def _sample_finite(
    samplers, n: int, target, context: str, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n`` rows with ``|target(X)| <= _MAX_TARGET`` from ``rng``, redrawing the others.

    Each redraw draws enough rows for the share of usable rows seen so far, plus 10 %, at most ``_MAX_BATCH``
    and what is left of the ``_MAX_DRAWN * n`` budget.

    Returns:
        ``(X, y)``: ``n`` input rows and their targets.

    Raises:
        ValueError: If fewer than ``n`` usable rows are found among ``_MAX_DRAWN * n`` drawn rows.
    """
    X = _sample_inputs(samplers, n, rng)
    drawn = n
    with np.errstate(all="ignore"):
        y = target(X)
    finite = np.abs(y) <= _MAX_TARGET  # False for nan
    X, y = X[finite], y[finite]
    while len(y) < n and drawn < _MAX_DRAWN * n:
        want = 1.1 * (n - len(y)) * drawn / len(y) if len(y) else _MAX_BATCH
        size = int(min(np.ceil(want), _MAX_BATCH, _MAX_DRAWN * n - drawn))
        X_new = _sample_inputs(samplers, size, rng)
        drawn += size
        with np.errstate(all="ignore"):
            y_new = target(X_new)
        finite = np.abs(y_new) <= _MAX_TARGET
        X, y = np.vstack([X, X_new[finite]]), np.concatenate([y, y_new[finite]])
    if len(y) < n:
        raise ValueError(
            f"{context} Only {len(y)} of {n} rows have a finite target of at most {_MAX_TARGET:.1e} after drawing "
            f"{drawn} rows (a share below 1 in {_MAX_DRAWN}); narrow the samplers to where the ground truth is defined."
        )
    return X[:n], y[:n]


class Sampler(ABC):
    """A one-dimensional distribution to draw a variable's values or a constant's prior from.

    Two samplers are equal, and hash equally, when their
    [to_dict][SRToolkit.dataset.sampling.Sampler.to_dict] are equal, so a sampler loaded from its
    dictionary equals the original. The module docstring explains how to write a custom sampler.

    See Also:
        - [Dataset.from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers]: build a dataset
          from samplers and a ground truth.
        - [Constant][SRToolkit.utils.free_constants.Constant]: use a sampler as the prior of a free
          constant.
    """

    def __eq__(self, other: object) -> bool:
        """Return whether ``other`` is a sampler with the same ``to_dict``."""
        if not isinstance(other, Sampler):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        """Hash by class, consistent with ``__eq__``."""
        # Equal samplers have equal to_dict, so the same "sampler_class".
        return hash(self.to_dict()["sampler_class"])

    @abstractmethod
    def __call__(self, sample_size: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw ``sample_size`` values.

        Args:
            sample_size: Number of values to draw.
            rng: Generator to draw from. If ``None``, NumPy's global random state is used.

        Returns:
            Array of shape ``(sample_size,)``.
        """

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Map values ``u`` in ``[0, 1)`` through the inverse CDF.

        Pushing uniform or stratified (e.g. Latin Hypercube) values through ``ppf`` gives samples
        from this distribution. Optional: samplers without it are drawn with ``__call__`` instead
        (no stratification).

        Args:
            u: Values in ``[0, 1)``.

        Returns:
            Samples of the same shape as ``u``.

        Raises:
            NotImplementedError: If the sampler does not implement it.

        See Also:
            - [create_behavior_matrix][SRToolkit.utils.measures.create_behavior_matrix]: draws
              constants through ``ppf``.
        """
        raise NotImplementedError(f"{type(self).__name__}.ppf is not implemented.")

    @abstractmethod
    def to_dict(self) -> dict:
        """Return the sampler as a JSON-compatible dictionary.

        Returns:
            The sampler's parameters, plus ``"sampler_class"``: the fully-qualified path of the
            sampler's own class (e.g. ``"SRToolkit.dataset.sampling.UniformSampling"``).

        See Also:
            - [to_json_safe][SRToolkit.utils.serialization.to_json_safe]: encode arrays and tuples
              among the parameters.
        """

    def describe(self) -> str:
        """Return a short phrase saying what the sampler draws, e.g. ``"uniform on [1, 5]"``.

        [BackgroundKnowledge.describe][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.describe]
        lists it under "Input distribution", for people and LLM prompts. Defaults to
        ``ClassName(key=value, ...)`` from [to_dict][SRToolkit.dataset.sampling.Sampler.to_dict],
        without ``"sampler_class"``; override it in a custom sampler.

        Returns:
            The phrase.
        """
        args = ", ".join(f"{k}={v!r}" for k, v in self.to_dict().items() if k != "sampler_class")
        return f"{type(self).__name__}({args})"

    @classmethod
    def from_dict(cls, d: dict) -> "Sampler":
        """Rebuild a sampler from the output of [to_dict][SRToolkit.dataset.sampling.Sampler.to_dict].

        Called on [Sampler][SRToolkit.dataset.sampling.Sampler], it builds the class named by
        ``"sampler_class"``, built-in or custom. A subclass must override it.

        Args:
            d: Dictionary from [to_dict][SRToolkit.dataset.sampling.Sampler.to_dict].

        Returns:
            The sampler, equal to the one saved.

        Raises:
            ImportError: If the class cannot be imported, e.g. a bundle class whose bundle is not
                installed.
            TypeError: If ``"sampler_class"`` names a class that is not a sampler.
            NotImplementedError: If called on a subclass that does not override it.

        Examples:
            >>> d = UniformSampling(1, 5).to_dict()
            >>> Sampler.from_dict(d) == UniformSampling(1, 5)
            True
        """
        if cls is Sampler:
            d = _auto_bind(d)
            resolved = _import_class(d["sampler_class"], "sampler", Sampler)
            return resolved.from_dict(d)
        raise NotImplementedError(f"{cls.__name__}.from_dict is not implemented.")


class LogUniformSampling(Sampler):
    """Log-uniform sampler on ``[min_value, max_value]``: ``log10(|x|)`` is uniform.

    For quantities spanning orders of magnitude. Both bounds must be nonzero and of the same sign;
    negative bounds (e.g. ``(-10, -0.1)``) give negative samples. With ``mirror=True`` (positive
    bounds only), each sample is negated with probability ½, so the support is
    ``[-max_value, -min_value] ∪ [min_value, max_value]``.

    Args:
        min_value: Lower bound.
        max_value: Upper bound.
        mirror: If ``True``, also sample the negated interval.

    Attributes:
        min_value: Lower bound, as given.
        max_value: Upper bound, as given.
        mirror: Whether the negated interval is also sampled.

    Raises:
        ValueError: If a bound is zero, the bounds differ in sign, ``min_value > max_value``, or
            ``mirror`` is ``True`` with negative bounds.

    Examples:
        >>> LogUniformSampling(0.1, 10, mirror=True).describe()
        'log-uniform on [-10, -0.1] ∪ [0.1, 10]'
    """

    def __init__(self, min_value: float, max_value: float, mirror: bool = False):
        _check_bounds(min_value, max_value, mirror, "LogUniformSampling")
        if min_value == 0 or max_value == 0 or (min_value < 0) != (max_value < 0):
            raise ValueError(
                f"[LogUniformSampling] Bounds must be nonzero and of the same sign (got {min_value}, {max_value})."
            )
        self.min_value = min_value
        self.max_value = max_value
        self.mirror = mirror
        self._negative = min_value < 0
        # log10 of the smallest and largest magnitude
        self._log_low, self._log_high = np.log10(sorted((abs(min_value), abs(max_value))))

    def __call__(self, sample_size: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw ``sample_size`` values.

        Args:
            sample_size: Number of values to draw.
            rng: Generator to draw from. If ``None``, NumPy's global random state is used.

        Returns:
            Array of shape ``(sample_size,)``.
        """
        src = np.random if rng is None else rng

        def draw(n):
            magnitudes = 10.0 ** src.uniform(self._log_low, self._log_high, size=n)
            return -magnitudes if self._negative else magnitudes

        return _draw(sample_size, draw, self.mirror, rng)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Return the inverse CDF at ``u`` (see [Sampler.ppf][SRToolkit.dataset.sampling.Sampler.ppf]).

        Args:
            u: Values in ``[0, 1)``.

        Returns:
            Samples of the same shape as ``u``; ``u = 0`` gives ``min_value`` (``-max_value`` with
            ``mirror``).
        """

        def ppf(v):
            if self._negative:  # u = 0 is the largest magnitude, i.e. min_value
                return -(10.0 ** (self._log_high - v * (self._log_high - self._log_low)))
            return 10.0 ** (self._log_low + v * (self._log_high - self._log_low))

        return _mirror_ppf(u, ppf, self.mirror)

    def describe(self) -> str:
        """Return ``"log-uniform on <intervals>"``, e.g. ``"log-uniform on [-10, -0.1] ∪ [0.1, 10]"``.

        Returns:
            The phrase.
        """
        return "log-uniform on " + _intervals(self.min_value, self.max_value, self.mirror)

    def to_dict(self) -> dict:
        """Return the sampler as a JSON-compatible dictionary.

        Returns:
            ``"sampler_class"`` (path of the sampler's own class), ``"min_value"``,
            ``"max_value"`` and ``"mirror"``.
        """
        return {
            "sampler_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "min_value": self.min_value,
            "max_value": self.max_value,
            "mirror": self.mirror,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LogUniformSampling":
        """Rebuild the sampler from [to_dict][SRToolkit.dataset.sampling.LogUniformSampling.to_dict] output.

        Args:
            d: Dictionary with the keys ``"min_value"``, ``"max_value"`` and ``"mirror"``, all
                required.

        Returns:
            The sampler.
        """
        return cls(d["min_value"], d["max_value"], d["mirror"])


class UniformSampling(Sampler):
    """Uniform sampler on ``[min_value, max_value]``.

    With ``mirror=True`` (``min_value >= 0`` only), each sample is negated with probability ½, so
    the support is ``[-max_value, -min_value] ∪ [min_value, max_value]``.

    Args:
        min_value: Lower bound.
        max_value: Upper bound.
        mirror: If ``True``, also sample the negated interval.

    Attributes:
        min_value: Lower bound, as given.
        max_value: Upper bound, as given.
        mirror: Whether the negated interval is also sampled.

    Raises:
        ValueError: If a bound is not finite, ``min_value > max_value``, or ``mirror`` is ``True``
            and ``min_value < 0``.

    Examples:
        >>> import numpy as np
        >>> sampler = UniformSampling(1, 5)
        >>> sampler(3, rng=np.random.default_rng(0))
        array([3.54784675, 2.07914686, 1.1638941 ])
        >>> sampler.describe()
        'uniform on [1, 5]'
    """

    def __init__(self, min_value: float, max_value: float, mirror: bool = False):
        _check_bounds(min_value, max_value, mirror, "UniformSampling")
        self.min_value = min_value
        self.max_value = max_value
        self.mirror = mirror

    def __call__(self, sample_size: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw ``sample_size`` values.

        Args:
            sample_size: Number of values to draw.
            rng: Generator to draw from. If ``None``, NumPy's global random state is used.

        Returns:
            Array of shape ``(sample_size,)``.
        """
        src = np.random if rng is None else rng
        return _draw(sample_size, lambda n: src.uniform(self.min_value, self.max_value, size=n), self.mirror, rng)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Return the inverse CDF at ``u`` (see [Sampler.ppf][SRToolkit.dataset.sampling.Sampler.ppf]).

        Args:
            u: Values in ``[0, 1)``.

        Returns:
            ``min_value + u * (max_value - min_value)``, of the same shape as ``u``. With
            ``mirror``, ``u < 0.5`` maps onto the negated interval and ``u >= 0.5`` onto the interval,
            in increasing order: ``u = 0`` gives ``-max_value`` and ``u = 0.5`` gives ``min_value``.
        """
        low, high = self.min_value, self.max_value
        return _mirror_ppf(u, lambda v: low + v * (high - low), self.mirror)

    def describe(self) -> str:
        """Return ``"uniform on <intervals>"``, e.g. ``"uniform on [-5, -1] ∪ [1, 5]"``.

        Returns:
            The phrase.
        """
        return "uniform on " + _intervals(self.min_value, self.max_value, self.mirror)

    def to_dict(self) -> dict:
        """Return the sampler as a JSON-compatible dictionary.

        Returns:
            ``"sampler_class"`` (path of the sampler's own class), ``"min_value"``,
            ``"max_value"`` and ``"mirror"``.
        """
        return {
            "sampler_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "min_value": self.min_value,
            "max_value": self.max_value,
            "mirror": self.mirror,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UniformSampling":
        """Rebuild the sampler from [to_dict][SRToolkit.dataset.sampling.UniformSampling.to_dict] output.

        Args:
            d: Dictionary with the keys ``"min_value"``, ``"max_value"`` and ``"mirror"``, all
                required.

        Returns:
            The sampler.
        """
        return cls(d["min_value"], d["max_value"], d["mirror"])


class IntegerUniformSampling(Sampler):
    """Uniform sampler on the integers ``min_value, ..., max_value`` (both included).

    With ``mirror=True`` (``min_value >= 1`` only, so that ``0`` is not drawn from both halves),
    each sample is negated with probability ½.

    Args:
        min_value: Lower bound, an integer.
        max_value: Upper bound, an integer.
        mirror: If ``True``, also sample the negated range.

    Attributes:
        min_value: Lower bound, as ``int``.
        max_value: Upper bound, as ``int``.
        mirror: Whether the negated range is also sampled.

    Raises:
        ValueError: If a bound is not integral, ``min_value > max_value``, or ``mirror`` is
            ``True`` and ``min_value < 1``.
    """

    def __init__(self, min_value: int, max_value: int, mirror: bool = False):
        _check_bounds(min_value, max_value, mirror, "IntegerUniformSampling")
        for arg, value in (("min_value", min_value), ("max_value", max_value)):
            if value != int(value):
                raise ValueError(f"[IntegerUniformSampling] {arg} must be an integer (got {value}).")
        min_value, max_value = int(min_value), int(max_value)
        if mirror and min_value == 0:
            raise ValueError(
                "[IntegerUniformSampling] mirror=True requires min_value >= 1 (got 0); 0 would be drawn from both halves."
            )
        self.min_value = min_value
        self.max_value = max_value
        self.mirror = mirror

    def __call__(self, sample_size: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw ``sample_size`` values.

        Args:
            sample_size: Number of values to draw.
            rng: Generator to draw from. If ``None``, NumPy's global random state is used.

        Returns:
            Integer array of shape ``(sample_size,)``.
        """
        integers = np.random.randint if rng is None else rng.integers  # both exclude the upper bound
        return _draw(sample_size, lambda n: integers(self.min_value, self.max_value + 1, size=n), self.mirror, rng)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Return the inverse CDF at ``u`` (see [Sampler.ppf][SRToolkit.dataset.sampling.Sampler.ppf]).

        Args:
            u: Values in ``[0, 1)``.

        Returns:
            ``floor(min_value + u * (max_value - min_value + 1))`` as ``int64``, of the same shape
            as ``u``. With ``mirror``, ``u < 0.5`` maps onto the negated range, in increasing order:
            ``u = 0`` gives ``-max_value`` and ``u = 0.5`` gives ``min_value``.
        """
        u = np.asarray(u, dtype=float)
        low, high = self.min_value, self.max_value
        n = high - low + 1
        if not self.mirror:
            return low + np.minimum(np.floor(n * u), n - 1).astype(np.int64)
        # Index k into the 2n sorted values -high..-low, low..high; the clip keeps u -> 1 at max_value.
        k = np.minimum(np.floor(2 * n * u), 2 * n - 1).astype(np.int64)
        return np.where(k < n, k - high, low + k - n)

    def describe(self) -> str:
        """Return ``"integers from <a> to <b>, uniform"``.

        With ``mirror``: ``"integers from -<b> to -<a> and from <a> to <b>, uniform"``.

        Returns:
            The phrase.
        """
        low, high = self.min_value, self.max_value
        span = f"from {low} to {high}"
        return "integers " + (f"from {-high} to {-low} and " if self.mirror else "") + span + ", uniform"

    def to_dict(self) -> dict:
        """Return the sampler as a JSON-compatible dictionary.

        Returns:
            ``"sampler_class"`` (path of the sampler's own class), ``"min_value"``,
            ``"max_value"`` and ``"mirror"``.
        """
        return {
            "sampler_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "min_value": self.min_value,
            "max_value": self.max_value,
            "mirror": self.mirror,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IntegerUniformSampling":
        """Rebuild the sampler from [to_dict][SRToolkit.dataset.sampling.IntegerUniformSampling.to_dict] output.

        Args:
            d: Dictionary with the keys ``"min_value"``, ``"max_value"`` and ``"mirror"``, all
                required.

        Returns:
            The sampler.
        """
        return cls(d["min_value"], d["max_value"], d["mirror"])


def _as_sampler(value: object) -> Sampler:
    """Return ``value`` if it is a sampler, or ``UniformSampling(low, high)`` for a ``(low, high)`` tuple or list."""
    if isinstance(value, Sampler):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            return UniformSampling(*value)
        except (TypeError, ValueError) as e:
            raise type(e)(f"pair {value!r}: {e}") from None
    raise TypeError(f"must hold Samplers or (low, high) pairs, got {type(value).__name__}.")
