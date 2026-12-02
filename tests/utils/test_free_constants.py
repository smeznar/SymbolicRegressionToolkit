"""Spec tests for SRToolkit.utils.free_constants (Constant, uniform_default, _spec_key)."""

import dataclasses
import json

import numpy as np
import pytest

from SRToolkit.dataset import UniformSampling
from SRToolkit.utils.free_constants import Constant, _spec_key, uniform_default

INF = float("inf")
NAN = float("nan")


class TestConstant:
    @pytest.mark.parametrize(
        "a_kwargs, b_kwargs",
        [
            ({"bounds": (0, 1)}, {"bounds": (0.0, 1.0)}),
            ({"bounds": (0.0, 1.0)}, {"bounds": [0.0, 1.0]}),
            ({"label": "C_0", "value": 2}, {"label": "C_0", "value": 2.0}),
            ({"prior": UniformSampling(0, 2)}, {"prior": UniformSampling(0.0, 2.0)}),
        ],
        ids=["int-vs-float-bounds", "list-bounds", "int-value", "separate-prior"],
    )
    def test_equal_specs_compare_and_hash_equal(self, a_kwargs, b_kwargs):
        """Specs equal after normalisation compare and hash equal. (clause)"""
        a, b = Constant(**a_kwargs), Constant(**b_kwargs)
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1

    @pytest.mark.parametrize(
        "change",
        [
            {"label": "C_1"},
            {"prior": UniformSampling(0.0, 3.0)},
            {"bounds": (0.0, 3.0)},
            {"value": 1.5},
            {"fixed": True},
        ],
        ids=["label", "prior", "bounds", "value", "fixed"],
    )
    def test_specs_differing_in_one_field_are_unequal(self, change):
        """Changing any one field makes the specs unequal. (clause)"""
        base = {"label": "C_0", "prior": UniformSampling(0.0, 2.0), "bounds": (0.0, 2.0), "value": 1.0}
        assert Constant(**base) != Constant(**{**base, **change})

    def test_fields_cannot_be_reassigned(self):
        """Specs are immutable. (clause)"""
        c = Constant(label="C_0", value=1.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            c.value = 2.0

    @pytest.mark.parametrize(
        "kwargs, bounds, value",
        [
            ({"bounds": (-INF, INF)}, (-INF, INF), None),
            ({"bounds": (0.0, INF)}, (0.0, INF), None),
            ({"bounds": (0.0, 1.0), "value": 0.0}, (0.0, 1.0), 0.0),
            ({"bounds": (0.0, 1.0), "value": 1.0}, (0.0, 1.0), 1.0),
        ],
        ids=["unbounded", "half-infinite", "value-at-lower", "value-at-upper"],
    )
    def test_accepts_domain_edges(self, kwargs, bounds, value):
        """Infinite bounds and a value on either bound are accepted. (boundary)"""
        c = Constant(label="C_0", **kwargs)
        assert (c.bounds, c.value) == (bounds, value)

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"bounds": (1.0, 1.0)}, ValueError, "bounds"),
            ({"bounds": (2.0, 1.0)}, ValueError, "bounds"),
            ({"bounds": (NAN, 1.0)}, ValueError, "bounds"),
            ({"value": NAN}, ValueError, "value"),
            ({"value": INF}, ValueError, "value"),
            ({"bounds": (0.0, 1.0), "value": 2.0}, ValueError, "value"),
            ({"fixed": True}, ValueError, "value"),
            ({"fixed": True, "value": INF}, ValueError, "value"),
            ({"bounds": (0.0, 1.0), "value": -0.1}, ValueError, "value"),
            ({"value": 1 + 2j}, TypeError, "value"),
            ({"label": 5}, TypeError, "label"),
            ({"prior": (0.0, 1.0)}, TypeError, "prior"),
            ({"prior": {"min_value": 0.0}}, TypeError, "prior"),
            ({"bounds": (0, 1, 2)}, TypeError, "bounds"),
            ({"bounds": (0,)}, TypeError, "bounds"),
            ({"bounds": 1.0}, TypeError, "bounds"),
            ({"bounds": ("a", "b")}, TypeError, "bounds"),
            ({"bounds": (True, 1)}, TypeError, "bounds"),
            ({"value": True}, TypeError, "value"),
            ({"value": "1"}, TypeError, "value"),
            ({"value": 1.0, "fixed": 1}, TypeError, "fixed"),
            ({"value": 1.0, "fixed": None}, TypeError, "fixed"),
            ({"value": 1.0, "fixed": np.bool_(True)}, TypeError, "fixed"),
        ],
        ids=[
            "value-below-bounds",
            "complex-value",
            "equal-bounds",
            "reversed-bounds",
            "nan-bound",
            "nan-value",
            "inf-value",
            "value-outside-bounds",
            "fixed-no-value",
            "fixed-inf-value",
            "int-label",
            "tuple-prior",
            "dict-prior",
            "three-bounds",
            "one-bound",
            "scalar-bounds",
            "str-bounds",
            "bool-bound",
            "bool-value",
            "str-value",
            "int-fixed",
            "none-fixed",
            "numpy-bool-fixed",
        ],
    )
    def test_invalid_arguments_raise(self, kwargs, exc, match):
        """Wrong types raise TypeError, bad values ValueError. (implied)"""
        with pytest.raises(exc, match=match):
            Constant(**kwargs)

    @pytest.mark.parametrize(
        "bounds",
        [[0, 2], (np.float32(0.0), np.int64(2)), np.array([0, 2])],
        ids=["list", "numpy_scalars", "numpy_array"],
    )
    def test_normalises_bounds_to_tuple_of_floats(self, bounds):
        """bounds become a tuple of two floats. (detail)"""
        c = Constant(bounds=bounds)
        assert c.bounds == (0.0, 2.0)
        assert type(c.bounds) is tuple
        assert [type(b) for b in c.bounds] == [float, float]

    @pytest.mark.parametrize("value", [2, np.float64(2.0)], ids=["int", "numpy_float"])
    def test_normalises_value_to_float(self, value):
        """value becomes a float. (detail)"""
        c = Constant(value=value)
        assert c.value == 2.0
        assert type(c.value) is float

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"label": ""},
            {"label": "X_0"},
            {"label": "C_0", "value": 100.0},
            {"value": 1.0},
            {"value": 1.0, "fixed": True},
            {"label": "C_0", "value": 100.0, "fixed": True, "bounds": (0, 1)},
        ],
        ids=[
            "empty-label",
            "X-label",
            "value-without-bounds",
            "template-with-value",
            "fixed-template",
            "fixed-outside-bounds",
        ],
    )
    def test_accepts_fields_checked_later(self, kwargs):
        """Label, inherited bounds and template use are checked later. (detail)"""
        # Decided: Constant does not know the symbol library or the default spec; Expression and
        # BackgroundKnowledge check these. A fixed spec's bounds are unused, so it may exclude value.
        c = Constant(**kwargs)
        assert c.label == kwargs.get("label")
        assert c.value == kwargs.get("value")


# ---------------------------------------------------------------------------------------------------
# Constant.to_dict / Constant.from_dict
# ---------------------------------------------------------------------------------------------------


class TestConstantSerialization:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            (
                {"label": "C_1", "prior": UniformSampling(0.0, 2.0), "bounds": (0, INF), "value": 1.0},
                {
                    "label": "C_1",
                    "prior": UniformSampling(0.0, 2.0).to_dict(),
                    "bounds": [0.0, INF],
                    "value": 1.0,
                    "fixed": False,
                },
            ),
            ({}, {"label": None, "prior": None, "bounds": None, "value": None, "fixed": False}),
        ],
        ids=["full", "template"],
    )
    def test_to_dict_layout(self, kwargs, expected):
        """to_dict has the five keys, unset None, bounds a list. (clause)"""
        d = Constant(**kwargs).to_dict()
        assert d == expected
        assert d["bounds"] is None or type(d["bounds"]) is list

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"label": "C_1", "prior": UniformSampling(0.0, 2.0), "bounds": (0.0, 2.0), "value": 1.0},
            {},
            {"label": "C_0", "value": 9.81, "fixed": True},
            {"label": "C_0", "bounds": (-INF, INF)},
            {"bounds": (-INF, 0.0)},
        ],
        ids=["full", "template", "fixed", "unbounded", "negative-infinite-lower"],
    )
    def test_round_trip_through_json(self, kwargs):
        """from_dict after a JSON round trip gives an equal spec. (clause)"""
        c = Constant(**kwargs)
        assert Constant.from_dict(json.loads(json.dumps(c.to_dict()))) == c

    def test_from_dict_ignores_unknown_keys(self):
        """Unknown keys in the dict are ignored. (clause)"""
        c = Constant(label="C_0", bounds=(0.0, 1.0), value=0.5)
        assert Constant.from_dict({**c.to_dict(), "note": "x"}) == c

    @pytest.mark.parametrize(
        "drop, match",
        [
            (["label"], "label"),
            (["prior"], "prior"),
            (["bounds"], "bounds"),
            (["value"], "value"),
            (["fixed"], "fixed"),
            (["fixed", "value"], "(?s)(?=.*fixed)(?=.*value)"),
        ],
        ids=["label", "prior", "bounds", "value", "fixed", "two-keys"],
    )
    def test_from_dict_missing_keys_raise(self, drop, match):
        """A missing key raises ValueError naming every missing key. (clause)"""
        d = Constant(label="C_0", prior=UniformSampling(0.0, 1.0), bounds=(0.0, 1.0), value=0.5).to_dict()
        with pytest.raises(ValueError, match=match):
            Constant.from_dict({k: v for k, v in d.items() if k not in drop})

    @pytest.mark.parametrize(
        "override, exc, match",
        [
            ({"bounds": [1.0, 0.0]}, ValueError, "bounds"),
            ({"fixed": True, "value": None}, ValueError, "value"),
            ({"value": "x"}, TypeError, "value"),
            ({"prior": {"sampler_class": "builtins.dict"}}, TypeError, "builtins.dict"),
            ({"prior": {"sampler_class": "no_such_pkg.Sampler"}}, ImportError, "no_such_pkg"),
        ],
        ids=["reversed-bounds", "fixed-without-value", "str-value", "non-sampler-class", "unimportable-sampler"],
    )
    def test_from_dict_invalid_values_raise(self, override, exc, match):
        """Invalid values raise as for Constant; bad sampler class too. (clause)"""
        # The ImportError for an unimportable sampler class is a decided detail.
        d = {"label": "C_0", "prior": None, "bounds": [0.0, 1.0], "value": 0.5, "fixed": False}
        with pytest.raises(exc, match=match):
            Constant.from_dict({**d, **override})


# ---------------------------------------------------------------------------------------------------
# uniform_default
# ---------------------------------------------------------------------------------------------------


class TestUniformDefault:
    @pytest.mark.parametrize(
        "constant_bounds",
        [(-5.0, 5.0), [-5, 5], np.array([-5.0, 5.0])],
        ids=["float-tuple", "int-list", "array"],
    )
    def test_uniform_default_is_uniform_template(self, constant_bounds):
        """A template with prior U(lower, upper), not mirrored, and bounds. (clause)"""
        c = uniform_default(constant_bounds)
        assert c == Constant(prior=UniformSampling(-5.0, 5.0), bounds=(-5.0, 5.0))
        assert c.prior.mirror is False

    def test_uniform_default_returns_new_spec_each_call(self):
        """Each call returns a new, equal template with its own prior. (clause)"""
        a, b = uniform_default((0.0, 1.0)), uniform_default((0.0, 1.0))
        assert a == b
        assert a is not b
        assert a.prior is not b.prior

    @pytest.mark.parametrize(
        "constant_bounds, exc",
        [
            (None, TypeError),
            (5.0, TypeError),
            ((0, 1, 2), TypeError),
            (("a", "b"), TypeError),
            ((True, 1), TypeError),
            ((1.0, 1.0), ValueError),
            ((2.0, 1.0), ValueError),
            ((-INF, 0.0), ValueError),
            ((0.0, INF), ValueError),
            ((NAN, 1.0), ValueError),
        ],
        ids=["none", "scalar", "three", "str", "bool", "equal", "reversed", "inf-lower", "inf-upper", "nan"],
    )
    def test_uniform_default_invalid_bounds_raise(self, constant_bounds, exc):
        """Invalid constant_bounds raise, naming constant_bounds. (clause)"""
        with pytest.raises(exc, match="constant_bounds"):
            uniform_default(constant_bounds)


# ---------------------------------------------------------------------------------------------------
# _spec_key (feeds seeds and cache keys)
# ---------------------------------------------------------------------------------------------------


BASE = dict(label="C_0", prior=UniformSampling(0.0, 1.0), bounds=(0.0, 1.0), value=0.5)


def _base_spec():
    return Constant(**{**BASE, "prior": UniformSampling(0.0, 1.0)})


class TestSpecKey:
    def test_order_independent(self):
        """The key does not depend on the order of the specs. (clause)"""
        a = _base_spec()
        b = Constant(label="C_1", value=2.0, fixed=True)
        assert _spec_key([a, b]) == _spec_key([b, a])

    @pytest.mark.parametrize(
        "low, high",
        [(0.0, 1.0), (0, 1), (np.int64(0), np.int64(1))],
        ids=["float", "int", "numpy_int"],
    )
    def test_compares_prior_numbers_as_floats(self, low, high):
        """Prior numbers count as floats, however they were typed. (clause)"""
        spec = Constant(**{**BASE, "prior": UniformSampling(low, high)})
        assert _spec_key([spec]) == _spec_key([_base_spec()])

    @pytest.mark.parametrize(
        "variant",
        [
            [dict(label="C_1", prior=UniformSampling(0.0, 1.0), bounds=(0.0, 1.0), value=0.5)],
            [dict(label="C_0", prior=UniformSampling(0.0, 2.0), bounds=(0.0, 1.0), value=0.5)],
            [dict(label="C_0", prior=UniformSampling(0.0, 1.0, mirror=True), bounds=(0.0, 1.0), value=0.5)],
            [dict(label="C_0", bounds=(0.0, 1.0), value=0.5)],
            [dict(label="C_0", prior=UniformSampling(0.0, 1.0), bounds=(0.0, 2.0), value=0.5)],
            [dict(label="C_0", prior=UniformSampling(0.0, 1.0), bounds=(-INF, 1.0), value=0.5)],
            [dict(label="C_0", prior=UniformSampling(0.0, 1.0), value=0.5)],
            [dict(label="C_0", prior=UniformSampling(0.0, 1.0), bounds=(0.0, 1.0), value=0.25)],
            [dict(label="C_0", prior=UniformSampling(0.0, 1.0), bounds=(0.0, 1.0))],
            [dict(label="C_0", prior=UniformSampling(0.0, 1.0), bounds=(0.0, 1.0), value=0.5, fixed=True)],
            [BASE, dict(label="C_1")],
        ],
        ids=[
            "label",
            "prior_range",
            "prior_mirror",
            "prior_none",
            "bounds",
            "bounds_infinite",
            "bounds_none",
            "value",
            "value_none",
            "fixed",
            "extra_spec",
        ],
    )
    def test_changes_with_each_field(self, variant):
        """A change in any field or spec changes the key. (clause)"""
        assert _spec_key([Constant(**kw) for kw in variant]) != _spec_key([_base_spec()])

    @pytest.mark.parametrize("specs", [None, ()], ids=["none", "empty"])
    def test_spec_key_is_empty_without_specs(self, specs):
        """No specs give "", which adds nothing to seeds. (implied)"""
        assert _spec_key(specs) == ""
