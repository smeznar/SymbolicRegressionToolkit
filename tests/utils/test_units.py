"""Spec tests for SRToolkit.utils.units.

Expected values are derived from the docstrings and the SI definitions of the derived units, never
from the implementation.
"""

import copy
import json
import pickle
from fractions import Fraction as Fr

import pytest
from hypothesis import given
from hypothesis import strategies as st
from strategies import units

from SRToolkit.utils import units as u
from SRToolkit.utils.units import Unit, UnitRule

EXPONENTS = st.fractions(min_value=-3, max_value=3, max_denominator=4)
BIT = Unit({"bit": 1}, custom_units=["bit"])

# Expected base dimensions of derived units come from the SI definitions:
# N = kg m s^-2, J = N m, W = J/s, Pa = N/m^2, Hz = 1/s, C = A s, V = W/A, Ohm = V/A, F = C/V,
# T = V s/m^2.

RATIONAL_ONLY = "int|Fraction"


class TestUnitConstructor:
    @pytest.mark.parametrize(
        "units_, custom, expected",
        [
            ({"m": 1, "s": -1}, (), {"m": 1, "s": -1}),
            ({"J": 1, "K": -1}, (), {"K": -1, "kg": 1, "m": 2, "s": -2}),
            ({"N": 1, "m": 1}, (), {"kg": 1, "m": 2, "s": -2}),
            ({"m": Fr(1, 2)}, (), {"m": Fr(1, 2)}),
            ({"m": Fr(2, 1)}, (), {"m": 2}),
            (None, (), {}),
            ({"bit": 1, "s": -1}, ["bit"], {"bit": 1, "s": -1}),
            ({"m": 0}, (), {}),
            ({"bit": 1}, "bit", {"bit": 1}),
            ({"m": 1}, ["bit"], {"m": 1}),
        ],
        ids=[
            "base",
            "derived-expands",
            "same-dimension-merges",
            "fraction",
            "whole-fraction",
            "none-dimensionless",
            "custom",
            "detail-zero-exponent-dropped",
            "detail-custom-single-string",
            "implied-unused-custom-ignored",
        ],
    )
    def test_unit_expands_names_to_base_dimensions(self, units_, custom, expected):
        assert dict(Unit(units_, custom_units=custom).dimensions) == expected

    @pytest.mark.parametrize(
        "unit, expected",
        [
            (u.m, {"m": 1}),
            (u.kg, {"kg": 1}),
            (u.s, {"s": 1}),
            (u.A, {"A": 1}),
            (u.K, {"K": 1}),
            (u.mol, {"mol": 1}),
            (u.cd, {"cd": 1}),
            (u.N, {"kg": 1, "m": 1, "s": -2}),
            (u.J, {"kg": 1, "m": 2, "s": -2}),
            (u.W, {"kg": 1, "m": 2, "s": -3}),
            (u.Pa, {"kg": 1, "m": -1, "s": -2}),
            (u.Hz, {"s": -1}),
            (u.C, {"A": 1, "s": 1}),
            (u.V, {"A": -1, "kg": 1, "m": 2, "s": -3}),
            (u.Ohm, {"A": -2, "kg": 1, "m": 2, "s": -3}),
            (u.F, {"A": 2, "kg": -1, "m": -2, "s": 4}),
            (u.T, {"A": -1, "kg": 1, "s": -2}),
        ],
        ids=["m", "kg", "s", "A", "K", "mol", "cd", "N", "J", "W", "Pa", "Hz", "C", "V", "Ohm", "F", "T"],
    )
    def test_predefined_units_have_si_base_dimensions(self, unit, expected):
        assert dict(unit.dimensions) == expected

    @pytest.mark.parametrize(
        "units_, custom, error, match",
        [
            ({"meter": 1}, (), ValueError, r"(?s)(?=.*meter)(?=.*kg)(?=.*Ohm)"),
            ({"bit": 1}, (), ValueError, "bit"),
            ({"m": 1}, [1, "a b"], ValueError, "a b"),
            ({"m": 1}, ["my unit"], ValueError, "my unit"),
            ({"m": 1}, ["1bit"], ValueError, "1bit"),
            ({"m": 0.5}, (), TypeError, RATIONAL_ONLY),
            ({"m": 2.0}, (), TypeError, RATIONAL_ONLY),
            ({"m": "1"}, (), TypeError, RATIONAL_ONLY),
            ({"m": True}, (), TypeError, RATIONAL_ONLY),
        ],
        ids=[
            "unknown-name",
            "unconfirmed-custom",
            "custom-non-string",
            "custom-with-space",
            "custom-leading-digit",
            "float",
            "whole-float",
            "string",
            "detail-bool",
        ],
    )
    def test_unit_rejects_invalid_input(self, units_, custom, error, match):
        with pytest.raises(error, match=match):
            Unit(units_, custom_units=custom)

    @pytest.mark.parametrize("name", ["T", "C", "m"])
    def test_predefined_name_in_custom_units_raises(self, name):
        with pytest.raises(ValueError, match=name):
            Unit({name: 1}, custom_units=[name])

    def test_unit_is_independent_of_input_mapping(self):
        d = {"m": 1}
        x = Unit(d)
        d["m"] = 2
        assert x == u.m

    def test_dimensions_are_name_ordered_and_read_only(self):
        x = Unit({"s": -1, "m": 1, "A": 1, "kg": 1})
        assert list(x.dimensions) == ["A", "kg", "m", "s"]
        with pytest.raises(TypeError):
            x.dimensions["m"] = Fr(5)
        assert dict(x.dimensions) == {"A": 1, "kg": 1, "m": 1, "s": -1}
        assert all(type(e) is Fr for e in x.dimensions.values())


class TestUnitArithmetic:
    @pytest.mark.parametrize(
        "result, expected",
        [
            (u.m * u.m, {"m": 2}),
            (u.m / u.s, {"m": 1, "s": -1}),
            (u.m / u.m, {}),
            (BIT / u.s, {"bit": 1, "s": -1}),
            ((u.m**2) ** Fr(1, 2), {"m": 1}),
            (u.J ** Fr(1, 2), {"kg": Fr(1, 2), "m": 1, "s": -1}),
            (u.m**-1, {"m": -1}),
            (u.J**0, {}),
        ],
        ids=["mul", "div", "div-self", "custom-div", "pow-fraction", "derived-sqrt", "pow-negative", "detail-pow-zero"],
    )
    def test_unit_arithmetic(self, result, expected):
        assert dict(result.dimensions) == expected

    @given(units(custom=True), units(custom=True), EXPONENTS)
    def test_unit_arithmetic_laws(self, a, b, k):
        assert a * b == b * a
        assert a / b == a * b**-1
        assert (a * b) ** k == a**k * b**k
        assert (a / b) * b == a

    @pytest.mark.parametrize("exponent", [0.5, 2.0, "2", True], ids=["float", "whole-float", "string", "detail-bool"])
    def test_pow_rejects_non_rational_exponent(self, exponent):
        with pytest.raises(TypeError, match=RATIONAL_ONLY):
            u.m**exponent

    @pytest.mark.parametrize(
        "operation",
        [lambda: u.m * 2, lambda: u.m / 2, lambda: 2 * u.m],
        ids=["unit-times-int", "unit-over-int", "int-times-unit"],
    )
    def test_arithmetic_with_non_unit_raises_type_error(self, operation):
        with pytest.raises(TypeError):
            operation()

    @pytest.mark.parametrize(
        "a, b, equal",
        [
            (Unit({"J": 1}), u.kg * u.m**2 / u.s**2, True),
            (Unit({"m": Fr(2, 1)}), u.m**2, True),
            (BIT / u.s, Unit({"bit": 1, "s": -1}, custom_units=["bit"]), True),
            (u.m, u.s, False),
            (u.m, u.m**2, False),
            (BIT, Unit(), False),
        ],
        ids=["derived-vs-built", "fraction-vs-int", "custom", "m-vs-s", "m-vs-m2", "custom-vs-dimensionless"],
    )
    def test_equality_and_hash_ignore_construction_path(self, a, b, equal):
        assert (a == b) is equal
        if equal:
            assert hash(a) == hash(b)


class TestUnitForms:
    @pytest.mark.parametrize(
        "unit, text",
        [
            (Unit(), "1"),
            (u.m, "m"),
            (u.J, "kg m^2 s^-2"),
            (Unit({"J": 1, "K": -1}), "K^-1 kg m^2 s^-2"),
            (u.F, "A^2 kg^-1 m^-2 s^4"),
            (u.m ** Fr(1, 2), "m^(1/2)"),
            (u.m ** Fr(-1, 2), "m^(-1/2)"),
            (BIT / u.s, "bit s^-1"),
        ],
        ids=[
            "dimensionless",
            "base",
            "derived",
            "uppercase-first",
            "farad",
            "fraction",
            "detail-negative-fraction",
            "custom",
        ],
    )
    def test_str_and_repr(self, unit, text):
        assert str(unit) == text
        assert repr(unit) == f"Unit('{text}')"

    @pytest.mark.parametrize(
        "unit, expected",
        [
            (u.J, {"kg": "1", "m": "2", "s": "-2"}),
            (Unit({"J": 1, "K": -1}), {"K": "-1", "kg": "1", "m": "2", "s": "-2"}),
            (u.m ** Fr(1, 2), {"m": "1/2"}),
            (Unit(), {}),
        ],
        ids=["derived", "uppercase-first", "fraction", "dimensionless"],
    )
    def test_to_dict_exact_form(self, unit, expected):
        d = unit.to_dict()
        assert d == expected
        assert list(d) == list(expected)

    @given(units(custom=True))
    def test_dict_json_round_trip(self, x):
        assert Unit.from_dict(json.loads(json.dumps(x.to_dict()))) == x

    @pytest.mark.parametrize(
        "d, expected",
        [
            ({"m": 1, "s": -1}, u.m / u.s),
            ({"m": "1", "s": "-1"}, u.m / u.s),
            ({"m": Fr(1), "s": Fr(-1)}, u.m / u.s),
            ({"m": "1/2"}, u.m ** Fr(1, 2)),
            ({"J": "1"}, u.J),
            ({"T": "1"}, u.kg / (u.A * u.s**2)),
            ({"bit": "1", "s": "-1"}, BIT / u.s),
            ({"m": "0.5"}, u.m ** Fr(1, 2)),
        ],
        ids=[
            "int",
            "string",
            "fraction",
            "string-fraction",
            "derived",
            "tesla-is-predefined",
            "custom",
            "detail-decimal-string",
        ],
    )
    def test_from_dict_reads_names_and_exponents(self, d, expected):
        assert Unit.from_dict(d) == expected

    @pytest.mark.parametrize(
        "d, match",
        [
            ({"my unit": "1"}, "my unit"),
            ({"m": 0.5}, "exponent"),
            ({"m": "abc"}, "exponent"),
            ({"m": ""}, "exponent"),
            ({"m": True}, "exponent"),
            ({"m": "1/0"}, "exponent"),
            ({"m": "(-1/2)"}, "exponent"),
        ],
        ids=[
            "non-identifier",
            "float",
            "non-number",
            "empty-string",
            "detail-bool",
            "detail-zero-denominator",
            "bracketed-str",
        ],
    )
    def test_from_dict_rejects_invalid_data(self, d, match):
        with pytest.raises(ValueError, match=match):
            Unit.from_dict(d)


class TestValueSemantics:
    """Detail (moved from the docstrings): units and rules are immutable and survive copy/pickle."""

    @pytest.mark.parametrize(
        "obj, attr",
        [(u.m, "dimensions"), (u.m, "new_attribute"), (UnitRule.SAME, "kind"), (UnitRule.SAME, "new_attribute")],
        ids=["unit-existing", "unit-new", "rule-existing", "rule-new"],
    )
    def test_assigning_an_attribute_raises(self, obj, attr):
        with pytest.raises(AttributeError):
            setattr(obj, attr, "x")

    @pytest.mark.parametrize(
        "obj",
        [u.J, BIT / u.s, u.m ** Fr(1, 2), UnitRule.SAME, UnitRule.power(Fr(1, 3))],
        ids=["derived", "custom", "fraction", "rule", "power-rule"],
    )
    def test_copy_and_pickle_round_trip(self, obj):
        assert copy.deepcopy(obj) == obj
        assert pickle.loads(pickle.dumps(obj)) == obj


class TestUnitRule:
    @pytest.mark.parametrize(
        "rule, kind, exponent, arities",
        [
            (UnitRule.SAME, "same", None, (1, 2)),
            (UnitRule.MULTIPLY, "multiply", None, (2,)),
            (UnitRule.DIVIDE, "divide", None, (2,)),
            (UnitRule.EXPONENT, "exponent", None, (2,)),
            (UnitRule.DIMENSIONLESS, "dimensionless", None, (1, 2)),
            (UnitRule.power(Fr(1, 3)), "power", Fr(1, 3), (1,)),
            (UnitRule.power(2), "power", Fr(2), (1,)),
            (UnitRule.power(Fr(2, 4)), "power", Fr(1, 2), (1,)),
            (UnitRule.power(0), "power", Fr(0), (1,)),
        ],
        ids=[
            "same",
            "multiply",
            "divide",
            "exponent",
            "dimensionless",
            "power",
            "power-int",
            "power-normalised",
            "detail-power-zero",
        ],
    )
    def test_rule_attributes(self, rule, kind, exponent, arities):
        assert (rule.kind, rule.exponent, rule.arities) == (kind, exponent, arities)
        assert exponent is None or type(rule.exponent) is Fr

    @pytest.mark.parametrize(
        "a, b, equal",
        [
            (UnitRule.power(Fr(1, 2)), UnitRule.power(Fr(2, 4)), True),
            (UnitRule.power(2), UnitRule.power(Fr(2, 1)), True),
            (UnitRule.SAME, UnitRule.DIMENSIONLESS, False),
            (UnitRule.power(2), UnitRule.power(3), False),
            (UnitRule.power(1), UnitRule.SAME, False),
        ],
        ids=["equivalent-fractions", "int-vs-fraction", "kinds-differ", "exponents-differ", "power1-vs-same"],
    )
    def test_rule_equality_is_by_kind_and_exponent(self, a, b, equal):
        """Detail: rules compare by kind and exponent and equal rules hash alike."""
        assert (a == b) is equal
        if equal:
            assert hash(a) == hash(b)

    @pytest.mark.parametrize("k", [0.5, 2.0, "2", True], ids=["float", "whole-float", "string", "detail-bool"])
    def test_power_rejects_non_rational_k(self, k):
        with pytest.raises(TypeError, match=RATIONAL_ONLY):
            UnitRule.power(k)

    @pytest.mark.parametrize(
        "rule, text",
        [
            (UnitRule.SAME, "UnitRule.SAME"),
            (UnitRule.MULTIPLY, "UnitRule.MULTIPLY"),
            (UnitRule.DIVIDE, "UnitRule.DIVIDE"),
            (UnitRule.EXPONENT, "UnitRule.EXPONENT"),
            (UnitRule.DIMENSIONLESS, "UnitRule.DIMENSIONLESS"),
            (UnitRule.power(2), "UnitRule.power(2)"),
            (UnitRule.power(Fr(4, 2)), "UnitRule.power(2)"),
            (UnitRule.power(Fr(1, 2)), "UnitRule.power(Fraction(1, 2))"),
            (UnitRule.power(Fr(-1, 2)), "UnitRule.power(Fraction(-1, 2))"),
        ],
        ids=[
            "same",
            "multiply",
            "divide",
            "exponent",
            "dimensionless",
            "power-int",
            "power-whole-fraction",
            "power-fraction",
            "power-negative-fraction",
        ],
    )
    def test_rule_repr_builds_the_rule(self, rule, text):
        assert repr(rule) == text
        assert eval(text, {"UnitRule": UnitRule, "Fraction": Fr}) == rule

    @pytest.mark.parametrize(
        "rule, expected",
        [
            (UnitRule.SAME, {"kind": "same"}),
            (UnitRule.MULTIPLY, {"kind": "multiply"}),
            (UnitRule.DIVIDE, {"kind": "divide"}),
            (UnitRule.EXPONENT, {"kind": "exponent"}),
            (UnitRule.DIMENSIONLESS, {"kind": "dimensionless"}),
            (UnitRule.power(2), {"kind": "power", "exponent": "2"}),
            (UnitRule.power(Fr(1, 2)), {"kind": "power", "exponent": "1/2"}),
        ],
        ids=["same", "multiply", "divide", "exponent", "dimensionless", "power-int", "power-fraction"],
    )
    def test_rule_to_dict_and_round_trip(self, rule, expected):
        assert rule.to_dict() == expected
        assert UnitRule.from_dict(json.loads(json.dumps(rule.to_dict()))) == rule

    @pytest.mark.parametrize(
        "d, expected",
        [
            ({"kind": "power", "exponent": 2}, UnitRule.power(2)),
            ({"kind": "power", "exponent": Fr(2)}, UnitRule.power(2)),
            ({"kind": "power", "exponent": "2"}, UnitRule.power(2)),
            ({"kind": "power", "exponent": "1/2"}, UnitRule.power(Fr(1, 2))),
            ({"kind": "power", "exponent": "0.5"}, UnitRule.power(Fr(1, 2))),
            ({"kind": "same", "note": "x"}, UnitRule.SAME),
        ],
        ids=["int", "fraction", "string", "string-fraction", "detail-decimal-string", "detail-other-keys-ignored"],
    )
    def test_rule_from_dict_forms(self, d, expected):
        assert UnitRule.from_dict(d) == expected

    @pytest.mark.parametrize(
        "d, match",
        [
            ({}, "kind"),
            ({"kind": "bogus"}, "kind"),
            ({"kind": "SAME"}, "kind"),
            ({"kind": "power"}, "exponent"),
            ({"kind": "power", "exponent": 0.5}, "exponent"),
            ({"kind": "power", "exponent": "x"}, "exponent"),
            ({"kind": "power", "exponent": True}, "exponent"),
            ({"kind": "power", "exponent": "1/0"}, "exponent"),
            ({"kind": ["same"]}, "kind"),
        ],
        ids=[
            "missing-kind",
            "unknown-kind",
            "attribute-name-not-kind",
            "missing-exponent",
            "float-exponent",
            "non-number-exponent",
            "detail-bool",
            "detail-zero-denominator",
            "detail-non-string-kind",
        ],
    )
    def test_rule_from_dict_rejects_invalid_data(self, d, match):
        with pytest.raises(ValueError, match=match):
            UnitRule.from_dict(d)
