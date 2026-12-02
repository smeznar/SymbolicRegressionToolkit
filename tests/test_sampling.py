"""Tests for SRToolkit.dataset.sampling (spec-first; see the module docstrings)."""

import json

import numpy as np
import pytest
from scipy import stats

from SRToolkit.dataset.sampling import IntegerUniformSampling, LogUniformSampling, Sampler, UniformSampling


class _Fixed(Sampler):
    """A complete custom sampler that always draws ``value``."""

    def __init__(self, value):
        self.value = value

    def __call__(self, sample_size, rng=None):
        return np.full(sample_size, self.value)

    def to_dict(self):
        return {"sampler_class": f"{__name__}._Fixed", "value": self.value}

    @classmethod
    def from_dict(cls, d):
        return cls(d["value"])


class _TwoParams(_Fixed):
    """_Fixed with a second to_dict key."""

    def to_dict(self):
        return {**super().to_dict(), "label": "a"}


class _NoFromDict(Sampler):
    """A custom sampler that does not override from_dict."""

    def __call__(self, sample_size, rng=None):
        return np.zeros(sample_size)

    def to_dict(self):
        return {"sampler_class": f"{__name__}._NoFromDict"}


class _ShiftedUniform(UniformSampling):
    """A subclass of a built-in that overrides only __call__."""

    def __call__(self, sample_size, rng=None):
        return super().__call__(sample_size, rng) + 100


@pytest.fixture
def restore_global_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


_BUILTINS = [
    UniformSampling(-2, 5),
    UniformSampling(1, 5, mirror=True),
    LogUniformSampling(0.1, 10),
    LogUniformSampling(0.1, 10, mirror=True),
    IntegerUniformSampling(-3, 6),
    IntegerUniformSampling(1, 9, mirror=True),
]
_BUILTIN_IDS = ["uniform", "uniform-mirror", "log", "log-mirror", "integer", "integer-mirror"]
_CLASSES = [UniformSampling, LogUniformSampling, IntegerUniformSampling]
_CLASS_IDS = ["uniform", "log", "integer"]


class TestSampler:
    @pytest.mark.parametrize(
        "a, b",
        [
            (UniformSampling(1, 5), UniformSampling(1, 5)),
            (UniformSampling(0, 2), UniformSampling(0.0, 2.0)),
            (LogUniformSampling(0.1, 10, mirror=True), LogUniformSampling(0.1, 10, mirror=True)),
            (IntegerUniformSampling(1, 4), IntegerUniformSampling(1, 4)),
            (_Fixed([1, 2]), _Fixed([1, 2])),
        ],
        ids=["uniform", "int-vs-float-bounds", "log-mirror", "integer", "custom-unhashable-param"],
    )
    def test_equal_dicts_mean_equal_and_same_hash(self, a, b):
        """Samplers with equal to_dict are equal and hash alike. (clause)"""
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1

    @pytest.mark.parametrize(
        "a, b",
        [
            (UniformSampling(1, 5), UniformSampling(1, 6)),
            (UniformSampling(1, 5), UniformSampling(1, 5, mirror=True)),
            (UniformSampling(1, 2), LogUniformSampling(1, 2)),
            (_Fixed([1, 2]), _Fixed([1, 3])),
            (UniformSampling(1, 5), {"min_value": 1, "max_value": 5, "mirror": False}),
        ],
        ids=["bound", "mirror", "class", "custom-param", "not-a-sampler"],
    )
    def test_different_dicts_mean_unequal(self, a, b):
        """Samplers with different to_dict (or a non-sampler) are unequal. (clause)"""
        assert not a == b
        assert a != b

    @pytest.mark.parametrize(
        "sampler, expected",
        [
            (
                UniformSampling(1, 5, mirror=True),
                {
                    "sampler_class": "SRToolkit.dataset.sampling.UniformSampling",
                    "min_value": 1,
                    "max_value": 5,
                    "mirror": True,
                },
            ),
            (
                LogUniformSampling(0.1, 10),
                {
                    "sampler_class": "SRToolkit.dataset.sampling.LogUniformSampling",
                    "min_value": 0.1,
                    "max_value": 10,
                    "mirror": False,
                },
            ),
            (
                IntegerUniformSampling(-3, 6),
                {
                    "sampler_class": "SRToolkit.dataset.sampling.IntegerUniformSampling",
                    "min_value": -3,
                    "max_value": 6,
                    "mirror": False,
                },
            ),
        ],
        ids=_CLASS_IDS,
    )
    def test_builtin_to_dict_lists_parameters(self, sampler, expected):
        """to_dict holds the own class path and all parameters. (clause)"""
        assert sampler.to_dict() == expected

    @pytest.mark.parametrize("sampler", [*_BUILTINS, _Fixed(2.0)], ids=[*_BUILTIN_IDS, "custom"])
    def test_from_dict_round_trips_through_json(self, sampler):
        """Sampler.from_dict rebuilds an equal sampler of the same class. (clause)"""
        loaded = Sampler.from_dict(json.loads(json.dumps(sampler.to_dict())))
        assert loaded == sampler
        assert type(loaded) is type(sampler)

    def test_builtin_subclass_round_trips_as_itself(self):
        """A built-in's subclass saves and loads as itself. (clause)"""
        child = _ShiftedUniform(0, 2)
        d = child.to_dict()
        assert d["sampler_class"] == f"{__name__}._ShiftedUniform"
        assert type(Sampler.from_dict(d)) is _ShiftedUniform
        assert child != UniformSampling(0, 2)

    def test_default_ppf_raises(self):
        """The base ppf raises NotImplementedError. (clause)"""
        with pytest.raises(NotImplementedError, match="_Fixed.ppf"):
            _Fixed(3).ppf(np.array([0.5]))

    @pytest.mark.parametrize(
        "sampler, text",
        [(_Fixed(3), "_Fixed(value=3)"), (_TwoParams(3), "_TwoParams(value=3, label='a')")],
        ids=["one-key", "two-keys"],
    )
    def test_default_describe_lists_to_dict_params(self, sampler, text):
        """Default describe is ClassName(key=value, ...) without sampler_class. (clause)"""
        assert sampler.describe() == text

    @pytest.mark.parametrize(
        "d, error, match",
        [
            ({"sampler_class": "no_such_pkg.X"}, ImportError, "no_such_pkg"),
            ({"sampler_class": "SRToolkit.evaluation.ranking.RMSERanking"}, TypeError, "RMSERanking"),
            ({"sampler_class": f"{__name__}._NoFromDict"}, NotImplementedError, "_NoFromDict"),
            ({"min_value": 1, "max_value": 5, "mirror": False}, KeyError, "sampler_class"),
        ],
        ids=["unimportable", "not-a-sampler", "subclass-without-from-dict", "no-sampler-class"],
    )
    def test_from_dict_invalid_raises(self, d, error, match):
        """from_dict raises the documented errors; no class key is KeyError. (clause)"""
        with pytest.raises(error, match=match):
            Sampler.from_dict(d)

    @pytest.mark.parametrize("cls", _CLASSES, ids=_CLASS_IDS)
    def test_builtin_from_dict_requires_mirror(self, cls):
        """Built-in from_dict raises KeyError without "mirror". (detail)"""
        # Decision: "mirror" is a required key; old dicts without it are not loaded.
        d = {"sampler_class": f"SRToolkit.dataset.sampling.{cls.__name__}", "min_value": 1, "max_value": 2}
        with pytest.raises(KeyError, match="mirror"):
            cls.from_dict(d)

    @pytest.mark.parametrize(
        "cls, args, match",
        [
            (UniformSampling, (1, np.inf), "max_value must be finite"),
            (UniformSampling, (np.nan, 5), "min_value must be finite"),
            (LogUniformSampling, (1, np.inf), "max_value must be finite"),
            (LogUniformSampling, (np.nan, 10), "min_value must be finite"),
            (IntegerUniformSampling, (1, np.inf), "max_value must be finite"),
        ],
        ids=["uniform-inf", "uniform-nan", "log-inf", "log-nan", "integer-inf"],
    )
    def test_non_finite_bound_raises(self, cls, args, match):
        """A non-finite bound raises ValueError naming it. (detail)"""
        # Decision: inf / nan bounds are rejected at construction.
        with pytest.raises(ValueError, match=match):
            cls(*args)


class TestCall:
    @pytest.mark.parametrize("sampler", _BUILTINS, ids=_BUILTIN_IDS)
    def test_call_reproducible_with_rng(self, sampler, restore_global_rng):
        """Seeded draws: shape (n,), repeatable, global state untouched. (clause)"""
        np.random.seed(0)
        before = np.random.get_state()[1].copy()
        a = sampler(50, rng=np.random.default_rng(0))
        assert a.shape == (50,)
        np.testing.assert_array_equal(a, sampler(50, rng=np.random.default_rng(0)))
        assert not np.array_equal(a, sampler(50, rng=np.random.default_rng(1)))
        np.testing.assert_array_equal(np.random.get_state()[1], before)

    @pytest.mark.parametrize("sampler", _BUILTINS, ids=_BUILTIN_IDS)
    def test_call_without_rng_uses_global_state(self, sampler, restore_global_rng):
        """rng=None draws from NumPy's global random state. (clause)"""
        np.random.seed(0)
        a = sampler(5)
        np.random.seed(0)
        np.testing.assert_array_equal(a, sampler(5))

    @pytest.mark.parametrize("sampler", _BUILTINS[::2], ids=_CLASS_IDS)
    @pytest.mark.parametrize("n", [0, 1])
    def test_call_zero_and_one_samples(self, sampler, n):
        """sample_size 0 and 1 give shapes (0,) and (1,). (boundary)"""
        assert sampler(n, rng=np.random.default_rng(0)).shape == (n,)

    @pytest.mark.parametrize("sampler", _BUILTINS, ids=_BUILTIN_IDS)
    def test_ppf_of_uniform_u_matches_call(self, sampler):
        """ppf of uniform u is distributed like __call__ (KS test). (implied)"""
        from_ppf = sampler.ppf(np.random.default_rng(0).random(2000))
        from_call = sampler(2000, rng=np.random.default_rng(1))
        assert stats.ks_2samp(from_ppf, from_call).pvalue > 0.01

    @pytest.mark.parametrize("sampler", _BUILTINS[::2], ids=_CLASS_IDS)
    def test_ppf_keeps_shape(self, sampler):
        """ppf returns an array of the same shape as u. (clause)"""
        assert sampler.ppf(np.full((2, 3), 0.5)).shape == (2, 3)

    @pytest.mark.parametrize(
        "cls, value",
        [(UniformSampling, 2), (LogUniformSampling, 2), (IntegerUniformSampling, 3)],
        ids=_CLASS_IDS,
    )
    def test_degenerate_interval_is_constant(self, cls, value):
        """An interval with min_value == max_value always draws the bound. (detail)"""
        # Decision: (a, a) is allowed and constant.
        np.testing.assert_allclose(cls(value, value)(20, rng=np.random.default_rng(0)), value)


class TestUniformSampling:
    def test_uniform_draws_uniform_on_interval(self):
        """Draws lie in [min, max] and are uniform (KS test). (clause)"""
        x = UniformSampling(1, 5)(2000, rng=np.random.default_rng(0))
        assert x.min() >= 1 and x.max() <= 5
        assert stats.kstest(x, stats.uniform(1, 4).cdf).pvalue > 0.01

    def test_uniform_mirror_draws_both_halves(self):
        """mirror: each half with prob 1/2, |x| uniform on [min, max]. (clause)"""
        x = UniformSampling(1, 5, mirror=True)(4000, rng=np.random.default_rng(0))
        assert 0.45 <= np.mean(x < 0) <= 0.55
        assert stats.kstest(np.abs(x), stats.uniform(1, 4).cdf).pvalue > 0.01

    @pytest.mark.parametrize(
        "mirror, expected",
        [(False, [1, 2, 3, 4]), (True, [-5, -3, 1, 3])],
        ids=["plain", "mirror"],
    )
    def test_uniform_ppf_values(self, mirror, expected):
        """ppf is min + u (max - min); mirrored, the monotone inverse CDF. (clause)"""
        u = np.array([0, 0.25, 0.5, 0.75])
        np.testing.assert_allclose(UniformSampling(1, 5, mirror=mirror).ppf(u), expected)

    @pytest.mark.parametrize(
        "sampler, text",
        [
            (UniformSampling(1, 5), "uniform on [1, 5]"),
            (UniformSampling(1, 5, mirror=True), "uniform on [-5, -1] ∪ [1, 5]"),
            (UniformSampling(-5, -1), "uniform on [-5, -1]"),
            (UniformSampling(-2, 5), "uniform on [-2, 5]"),
            (UniformSampling(0.5, 2.5), "uniform on [0.5, 2.5]"),
            (UniformSampling(0, 5, mirror=True), "uniform on [-5, 5]"),
        ],
        ids=["positive", "mirror", "negative", "across-zero", "floats", "mirror-from-zero"],
    )
    def test_uniform_describe(self, sampler, text):
        """describe gives "uniform on <intervals>". (clause)"""
        # Detail: a mirrored interval from 0 is written as one interval.
        assert sampler.describe() == text

    @pytest.mark.parametrize(
        "args, match",
        [((5, 1), "min_value"), ((-1, 5, True), "mirror")],
        ids=["min-above-max", "mirror-negative-min"],
    )
    def test_uniform_invalid_raises(self, args, match):
        """Invalid bounds raise ValueError naming the argument. (clause)"""
        with pytest.raises(ValueError, match=match):
            UniformSampling(*args)

    def test_uniform_mirror_from_zero_is_symmetric_interval(self):
        """UniformSampling(0, b, mirror=True) is uniform on [-b, b]. (detail)"""
        # Decision: min_value = 0 with mirror is allowed.
        x = UniformSampling(0, 5, mirror=True)(2000, rng=np.random.default_rng(0))
        assert stats.kstest(x, stats.uniform(-5, 10).cdf).pvalue > 0.01


class TestLogUniformSampling:
    @pytest.mark.parametrize(
        "sampler, sign",
        [(LogUniformSampling(0.1, 10), 1), (LogUniformSampling(-10, -0.1), -1)],
        ids=["positive", "negative"],
    )
    def test_log_draws_log_uniform(self, sampler, sign):
        """log10(|x|) is uniform; negative bounds give negative draws. (clause)"""
        x = sampler(2000, rng=np.random.default_rng(0))
        assert np.all(sign * x >= 0.1) and np.all(sign * x <= 10)
        assert stats.kstest(np.log10(sign * x), stats.uniform(-1, 2).cdf).pvalue > 0.01

    def test_log_mirror_draws_both_halves(self):
        """mirror: each half with prob 1/2, log10(|x|) uniform. (clause)"""
        x = LogUniformSampling(0.1, 10, mirror=True)(4000, rng=np.random.default_rng(0))
        assert 0.45 <= np.mean(x < 0) <= 0.55
        assert stats.kstest(np.log10(np.abs(x)), stats.uniform(-1, 2).cdf).pvalue > 0.01

    @pytest.mark.parametrize(
        "args, expected",
        [
            ((0.1, 10), [0.1, 10**-0.5, 1, 10**0.5]),
            ((-10, -0.1), [-10, -(10**0.5), -1, -(10**-0.5)]),
            ((0.1, 10, True), [-10, -1, 0.1, 1]),
            ((0.01, 1), [0.01, 10**-1.5, 0.1, 10**-0.5]),
            ((0.001, 0.1), [0.001, 10**-2.5, 0.01, 10**-1.5]),
        ],
        ids=["positive", "negative", "mirror", "up-to-one", "below-one"],
    )
    def test_log_ppf_values(self, args, expected):
        """ppf is the monotone inverse CDF; u = 0 gives the lowest value. (clause)"""
        # Built in the test body so that constructor mutants are seen by mutmut.
        np.testing.assert_allclose(LogUniformSampling(*args).ppf(np.array([0, 0.25, 0.5, 0.75])), expected)

    @pytest.mark.parametrize(
        "sampler, text",
        [
            (LogUniformSampling(0.1, 10), "log-uniform on [0.1, 10]"),
            (LogUniformSampling(-10, -0.1), "log-uniform on [-10, -0.1]"),
            (LogUniformSampling(0.1, 10, mirror=True), "log-uniform on [-10, -0.1] ∪ [0.1, 10]"),
        ],
        ids=["positive", "negative", "mirror"],
    )
    def test_log_describe(self, sampler, text):
        """describe gives "log-uniform on <intervals>". (clause)"""
        assert sampler.describe() == text

    @pytest.mark.parametrize(
        "args, match",
        [
            ((0, 10), "same sign"),
            ((-1, 0), "same sign"),
            ((-1, 10), "same sign"),
            ((10, 0.1), "min_value|max_value"),
            ((-10, -0.1, True), "mirror"),
        ],
        ids=["zero-min", "zero-max", "signs-differ", "min-above-max", "mirror-negative"],
    )
    def test_log_invalid_raises(self, args, match):
        """Invalid bounds raise ValueError naming the argument. (clause)"""
        with pytest.raises(ValueError, match=match):
            LogUniformSampling(*args)


class TestIntegerUniformSampling:
    def test_integer_draws_each_value_uniformly(self):
        """Integer draws cover both bounds, uniformly (chi-square). (clause)"""
        x = IntegerUniformSampling(1, 4)(4000, rng=np.random.default_rng(0))
        assert np.issubdtype(x.dtype, np.integer)
        values, counts = np.unique(x, return_counts=True)
        assert values.tolist() == [1, 2, 3, 4]
        assert stats.chisquare(counts).pvalue > 0.01

    def test_integer_mirror_draws_both_ranges(self):
        """mirror: values -4..-1 and 1..4, never 0, each 1/8. (clause)"""
        x = IntegerUniformSampling(1, 4, mirror=True)(4000, rng=np.random.default_rng(0))
        values, counts = np.unique(x, return_counts=True)
        assert values.tolist() == [-4, -3, -2, -1, 1, 2, 3, 4]
        assert stats.chisquare(counts).pvalue > 0.01

    @pytest.mark.parametrize(
        "mirror, u, expected",
        [
            (False, [0, 0.25, 0.5, 0.9999], [1, 2, 3, 4]),
            (True, [0, 0.2, 0.49, 0.5, 0.9999], [-4, -3, -1, 1, 4]),
        ],
        ids=["plain", "mirror"],
    )
    def test_integer_ppf_values(self, mirror, u, expected):
        """ppf is floor(min + u (max - min + 1)) as int64, monotone. (clause)"""
        q = IntegerUniformSampling(1, 4, mirror=mirror).ppf(np.array(u))
        assert q.dtype == np.int64
        assert q.tolist() == expected

    @pytest.mark.parametrize(
        "sampler, text",
        [
            (IntegerUniformSampling(1, 4), "integers from 1 to 4, uniform"),
            (IntegerUniformSampling(-4, -1), "integers from -4 to -1, uniform"),
            (IntegerUniformSampling(1, 4, mirror=True), "integers from -4 to -1 and from 1 to 4, uniform"),
        ],
        ids=["positive", "negative", "mirror"],
    )
    def test_integer_describe(self, sampler, text):
        """describe gives "integers from <a> to <b>, uniform". (clause)"""
        assert sampler.describe() == text

    @pytest.mark.parametrize("bounds", [(2.0, 5.0), (np.int64(2), np.int64(5))], ids=["float", "numpy-int"])
    def test_integer_bounds_stored_as_int(self, bounds):
        """Integral bounds are accepted and stored as int. (clause)"""
        s = IntegerUniformSampling(*bounds)
        assert (s.min_value, s.max_value) == (2, 5)
        assert type(s.min_value) is int and type(s.max_value) is int

    @pytest.mark.parametrize(
        "args, match",
        [
            # Regression: the message reports the given max_value, not the exclusive bound.
            ((5, 1), r"max_value \(1\)"),
            ((0, 4, True), "mirror"),
            ((-1, 4, True), "mirror"),
        ],
        ids=["min-above-max", "mirror-from-zero", "mirror-negative-min"],
    )
    def test_integer_invalid_raises(self, args, match):
        """Invalid bounds raise ValueError naming the argument. (clause)"""
        with pytest.raises(ValueError, match=match):
            IntegerUniformSampling(*args)

    @pytest.mark.parametrize(
        "args, match",
        [
            ((2.7, 5), "min_value must be an integer"),
            ((2, 5.5), "max_value must be an integer"),
            ((-2.5, 3), "min_value must be an integer"),
        ],
        ids=["min", "max", "negative-min"],
    )
    def test_integer_non_integral_bound_raises(self, args, match):
        """A non-integral bound raises ValueError naming it. (clause)"""
        with pytest.raises(ValueError, match=match):
            IntegerUniformSampling(*args)

    @pytest.mark.parametrize("mirror", [False, True], ids=["plain", "mirror"])
    def test_integer_ppf_just_below_one_stays_in_range(self, mirror):
        """ppf at the largest u below 1 gives max_value, never more. (detail)"""
        # Decision: u is documented on [0, 1); its upper end must not overshoot max_value.
        q = IntegerUniformSampling(1, 1000, mirror=mirror).ppf(np.array([np.nextafter(1.0, 0.0)]))
        assert q.tolist() == [1000]

    def test_integer_mirror_ppf_grid_hits_each_value_once(self):
        """Mirrored ppf on the grid u = i/8 gives each value once. (detail)"""
        # Decision: the negative half uses the same floor convention as the positive half.
        q = IntegerUniformSampling(1, 4, mirror=True).ppf(np.arange(8) / 8)
        assert q.tolist() == [-4, -3, -2, -1, 1, 2, 3, 4]
