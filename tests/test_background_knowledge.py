"""Tests for SRToolkit.dataset.background_knowledge (spec-first; see the module docstrings)."""

import dataclasses
import json
import logging

import numpy as np
import pytest

from SRToolkit.dataset.background_knowledge import BackgroundKnowledge, VariableInfo
from SRToolkit.dataset.sampling import LogUniformSampling, UniformSampling
from SRToolkit.utils import units as u
from SRToolkit.utils.expression_constraints import MaxConstants, MaxTreeDepth, NoNesting, RequiredVariables
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.grammar.constraints import MaxDepth
from SRToolkit.utils.grammar.grammar import Grammar, Rule
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.units import Unit

_LU = LogUniformSampling(0.1, 10)
_FULL_LU = Constant(prior=_LU, bounds=(0, float("inf")))


def _lib(num_variables=2, symbols=("+", "*", "C")):
    # A library has the free constant only when "C" is listed, as before libraries always had one.
    return SymbolLibrary.from_symbol_list(
        list(symbols), num_variables=num_variables, const_symbol="C" if "C" in symbols else None
    )


def _lib_with_c():
    """Named constants in library order: pi, e, c."""
    lib = _lib(1, ("+", "*", "pi", "e"))
    lib.add_symbol("c", "lit", 1000, "299792458.0")
    return lib


def _grammar():
    return Grammar(Rule.from_line("E -> E '+' F [0.4] | F [0.6]") + Rule.from_line("F -> 'X_0' [1.0]"))


_INF = float("inf")
_S0 = UniformSampling(1, 5)
_S1 = UniformSampling(2, 3)
_LOGGER = "SRToolkit.dataset.background_knowledge"


def _sin_grammar():
    return Grammar(Rule.from_line("E -> 'sin' '(' E ')' [0.5] | 'X_0' [0.5]"))


def _bracket_grammar():
    return Grammar(Rule.from_line("E -> '(' E '+' '1.5' ')' [0.5] | 'X_0' [0.5]"))


def _full_bk():
    return BackgroundKnowledge(
        _lib(2, ("+", "*", "C", "pi")),
        samplers={"X_1": _S1, "X_0": _S0},
        constant_bounds=(-2, 3),
        constraints=[MaxTreeDepth(4)],
        reference_grammar=_grammar(),
        description="Voltage across a conductor.",
        variables={"X_1": VariableInfo("R", "resistance"), "X_0": VariableInfo("I", unit=u.A)},
        target=VariableInfo("U", "voltage", u.m),
        named_constants={"pi": VariableInfo("π")},
        default_constant=_FULL_LU,
    )


def _minimal_bk():
    return BackgroundKnowledge(_lib(1, ("+", "*")))


class TestVariableInfo:
    @pytest.mark.parametrize(
        "info, expected",
        [
            (
                VariableInfo("v", "velocity", u.m / u.s),
                {"name": "v", "description": "velocity", "unit": {"m": "1", "s": "-1"}},
            ),
            (VariableInfo("v", "velocity"), {"name": "v", "description": "velocity", "unit": None}),
        ],
        ids=["with-unit", "no-unit"],
    )
    def test_variable_info_to_dict_layout(self, info, expected):
        """to_dict gives name, description and unit.to_dict() or None. (clause)"""
        assert info.to_dict() == expected

    @pytest.mark.parametrize(
        "info",
        [VariableInfo("v", "velocity", u.m / u.s), VariableInfo(), VariableInfo(unit=u.kg)],
        ids=["full", "empty", "unit-only"],
    )
    def test_dict_round_trip_through_json(self, info):
        """from_dict(to_dict) through JSON gives an equal record. (clause)"""
        assert VariableInfo.from_dict(json.loads(json.dumps(info.to_dict()))) == info

    @pytest.mark.parametrize(
        "info, expected",
        [
            (VariableInfo("v", "velocity", u.m / u.s), "v: velocity [m s^-1]"),
            (VariableInfo("v"), "v"),
            (VariableInfo(description="velocity"), "velocity"),
            (VariableInfo(unit=u.m / u.s), "[m s^-1]"),
            (VariableInfo("v", unit=u.m / u.s), "v [m s^-1]"),
            (VariableInfo("v", "velocity"), "v: velocity"),
            (VariableInfo(), ""),
            (VariableInfo("v", unit=Unit()), "v [1]"),
        ],
        ids=["full", "name", "description", "unit", "name+unit", "name+desc", "empty", "dimensionless"],
    )
    def test_describe_leaves_out_empty_fields(self, info, expected):
        """describe is '<name>: <description> [<unit>]' minus empty parts. (clause)"""
        assert info.describe() == expected

    @pytest.mark.parametrize(
        "make, field_name",
        [
            (lambda: VariableInfo(name=1), "name"),
            (lambda: VariableInfo(description=None), "description"),
            (lambda: VariableInfo(unit="m"), "unit"),
            (lambda: VariableInfo(unit={"m": 1}), "unit"),
        ],
        ids=["name-int", "description-none", "unit-str", "unit-dict"],
    )
    def test_wrong_field_type_raises(self, make, field_name):
        """A field of the wrong type raises TypeError naming it. (implied)"""
        with pytest.raises(TypeError, match=field_name):
            make()

    def test_equal_fields_are_equal_and_hashable(self):
        """Equal fields give equal, equally hashed records. (detail)"""
        a, b = VariableInfo("v", "d", u.m), VariableInfo("v", "d", u.m)
        assert a == b
        assert hash(a) == hash(b)
        assert a != VariableInfo("v", "d", u.s)

    @pytest.mark.parametrize(
        "d, expected",
        [
            ({}, VariableInfo()),
            ({"name": "v", "other": 1}, VariableInfo("v")),
            ({"name": "v", "unit": None}, VariableInfo("v")),
        ],
        ids=["empty", "extra-key", "unit-none"],
    )
    def test_from_dict_fills_defaults_and_ignores_unknown_keys(self, d, expected):
        """Missing keys take defaults, unknown keys are ignored. (detail)"""
        assert VariableInfo.from_dict(d) == expected

    @pytest.mark.parametrize(
        "d, error",
        [({"name": 3}, TypeError), ({"unit": {"m": "x"}}, ValueError)],
        ids=["name-int", "bad-unit-exponent"],
    )
    def test_from_dict_rejects_malformed(self, d, error):
        """A malformed saved record raises. (detail)"""
        with pytest.raises(error):
            VariableInfo.from_dict(d)


@pytest.mark.parametrize(
    "make, attribute",
    [(lambda: VariableInfo("v"), "name"), (lambda: BackgroundKnowledge(_lib()), "description")],
    ids=["VariableInfo", "BackgroundKnowledge"],
)
def test_instances_are_frozen(make, attribute):
    """Both classes are frozen dataclasses. (implied)"""
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(make(), attribute, "x")


class TestBackgroundKnowledgeInit:
    @pytest.mark.parametrize(
        "samplers, expected",
        [({"X_1": _S1, "X_0": _S0}, (_S0, _S1)), ([_S0, _S1], (_S0, _S1)), (None, None)],
        ids=["mapping-reversed", "list", "none"],
    )
    def test_samplers_become_tuple_in_variable_order(self, samplers, expected):
        """samplers become a tuple in variable order; None stays None. (clause)"""
        assert BackgroundKnowledge(_lib(), samplers=samplers).samplers == expected

    @pytest.mark.parametrize(
        "samplers, expected",
        [
            ([(0, 1), (2, 3)], (UniformSampling(0, 1), UniformSampling(2, 3))),
            ([[0, 1], UniformSampling(2, 3)], (UniformSampling(0, 1), UniformSampling(2, 3))),
            ({"X_1": (2, 3), "X_0": UniformSampling(0, 1)}, (UniformSampling(0, 1), UniformSampling(2, 3))),
            ([(1, 1), (2, 3)], (UniformSampling(1, 1), UniformSampling(2, 3))),
        ],
        ids=["tuple-pairs", "list-pair", "mapping-mixed", "point-mass"],
    )
    def test_sampler_pairs_become_uniform_sampling(self, samplers, expected):
        """A (low, high) pair becomes UniformSampling(low, high). (clause)"""
        # detail (decided): (1, 1), a point mass, is accepted
        assert BackgroundKnowledge(_lib(), samplers=samplers).samplers == expected

    @pytest.mark.parametrize(
        "bounds", [(0, 1), [0, 1], (np.int64(0), np.int64(1))], ids=["int-tuple", "list", "numpy-int"]
    )
    def test_constant_bounds_become_floats(self, bounds):
        """constant_bounds become a tuple of two floats. (clause)"""
        result = BackgroundKnowledge(_lib(), constant_bounds=bounds).constant_bounds
        assert result == (0.0, 1.0)
        assert (type(result), type(result[0]), type(result[1])) == (tuple, float, float)

    @pytest.mark.parametrize(
        "template, expected",
        [
            (None, uniform_default((-1, 2))),
            (Constant(prior=_LU), Constant(prior=_LU, bounds=(-1, 2))),
            (Constant(bounds=(0, _INF)), Constant(prior=uniform_default((-1, 2)).prior, bounds=(0, _INF))),
            (_FULL_LU, _FULL_LU),
            (Constant(), uniform_default((-1, 2))),
        ],
        ids=["none", "prior-only", "bounds-only", "both", "empty-template"],
    )
    def test_default_constant_is_completed(self, template, expected):
        """Unset prior/bounds come from uniform_default(constant_bounds). (clause)"""
        bk = BackgroundKnowledge(_lib(), constant_bounds=(-1, 2), default_constant=template)
        assert bk.default_constant == expected

    def test_constant_bounds_unchanged_by_default_constant(self):
        """constant_bounds does not follow default_constant.bounds. (clause)"""
        bk = BackgroundKnowledge(_lib(), default_constant=_FULL_LU)
        assert bk.constant_bounds == (-5.0, 5.0)
        assert bk.default_constant.bounds == (0.0, _INF)

    def test_constraints_are_set_up_tuple_in_order(self):
        """Constraints become a tuple in order, set up for the library. (clause)"""
        lib = SymbolLibrary.default_symbols(1)
        bk = BackgroundKnowledge(lib, constraints=(c for c in [MaxTreeDepth(4), NoNesting(["exp", "ln"])]))
        assert type(bk.constraints) is tuple
        assert [type(c) for c in bk.constraints] == [MaxTreeDepth, NoNesting]
        assert [c.symbol_library for c in bk.constraints] == [lib, lib]
        assert bk.constraints[0].symbol_library is bk.symbol_library
        assert bk.constraints[1].pre_check(["exp", "(", "ln", "(", "X_0", ")", ")"]).passed is False
        assert bk.constraints[1].pre_check(["exp", "(", "X_0", ")"]).passed is True

    @pytest.mark.parametrize(
        "lib, kwargs, attribute, expected",
        [
            (
                lambda: _lib(),
                {"variables": {"X_1": VariableInfo("r"), "X_0": VariableInfo("i")}},
                "variables",
                ["X_0", "X_1"],
            ),
            (lambda: _lib(), {"variables": {"X_1": VariableInfo("r")}}, "variables", ["X_1"]),
            (
                _lib_with_c,
                {"named_constants": {"c": VariableInfo("c"), "pi": VariableInfo("π")}},
                "named_constants",
                ["pi", "c"],
            ),
        ],
        ids=["variables-reversed", "variables-partial", "named-constants"],
    )
    def test_info_mappings_in_library_order(self, lib, kwargs, attribute, expected):
        """variables / named_constants are re-keyed in library order. (clause)"""
        bk = BackgroundKnowledge(lib(), **kwargs)
        assert list(getattr(bk, attribute)) == expected
        assert dict(getattr(bk, attribute)) == kwargs[attribute]

    @pytest.mark.parametrize("samplers", [[], {}], ids=["list", "mapping"])
    def test_zero_variable_library_accepts_empty_samplers(self, samplers):
        """A library without variables takes empty samplers. (boundary)"""
        assert BackgroundKnowledge(_lib(0), samplers=samplers).samplers == ()

    def test_reference_grammar_with_brackets_and_numbers_accepted(self):
        """Grammar terminals may be symbols, brackets or numbers. (clause)"""
        g = _bracket_grammar()
        assert BackgroundKnowledge(_lib(1), reference_grammar=g).reference_grammar is g

    def test_sampling_grammar_returns_reference_and_logs(self, caplog):
        """sampling_grammar returns reference_grammar, logged at INFO. (clause)"""
        g = _grammar()
        bk = BackgroundKnowledge(_lib(1), reference_grammar=g)
        with caplog.at_level(logging.INFO, logger=_LOGGER):
            assert bk.sampling_grammar() is g
        assert [(r.name, r.levelno) for r in caplog.records] == [(_LOGGER, logging.INFO)]
        assert "reference grammar" in caplog.records[0].getMessage().lower()

    def test_sampling_grammar_defaults_to_library_grammar(self, caplog):
        """Without reference grammar: Grammar.from_symbol_library. (clause)"""
        lib = _lib()
        with caplog.at_level(logging.INFO, logger=_LOGGER):
            grammar = BackgroundKnowledge(lib).sampling_grammar()
        assert grammar.to_dict() == Grammar.from_symbol_library(lib).to_dict()
        assert [r for r in caplog.records if r.levelno >= logging.INFO] == []

    def test_inputs_are_not_shared(self):
        """Later changes to the inputs don't leak; constraints are copies. (implied)"""
        variables = {"X_0": VariableInfo("i")}
        constraints = [MaxTreeDepth(4)]
        bk = BackgroundKnowledge(_lib(), variables=variables, constraints=constraints)
        variables["X_1"] = VariableInfo("r")
        constraints.append(MaxTreeDepth(6))
        assert list(bk.variables) == ["X_0"]
        assert len(bk.constraints) == 1
        assert bk.constraints[0] is not constraints[0]
        assert constraints[0].symbol_library is None

    def test_equality_is_identity(self):
        """Equality is identity; equal content shows in to_dict. (implied)"""
        bk1, bk2 = _full_bk(), _full_bk()
        assert bk1 == bk1
        assert bk1 != bk2
        assert bk1.to_dict() == bk2.to_dict()

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"samplers": {"X_0": _S0}}, r"(?s)(?=.*samplers)(?=.*X_1)"),
            ({"samplers": {"X_0": _S0, "X_1": _S1, "X_9": _S0}}, r"(?s)(?=.*samplers)(?=.*X_9)"),
            ({"samplers": [_S0]}, "samplers"),
            ({"samplers": [(1, 0), _S1]}, r"samplers' pair \(1, 0\): .*min_value"),
            ({"samplers": [(0, _INF), _S1]}, "samplers"),
            ({"samplers": [(float("nan"), 1), _S1]}, "samplers"),
            ({"variables": {"X_9": VariableInfo()}}, "variables"),
            ({"named_constants": {"X_0": VariableInfo()}}, "named_constants"),
            ({"constant_bounds": (1, 1)}, "constant_bounds"),
            ({"constant_bounds": (2, 1)}, "constant_bounds"),
            ({"constant_bounds": (0, _INF)}, "constant_bounds"),
            ({"constant_bounds": (float("nan"), 1)}, "constant_bounds"),
            ({"constant_bounds": (1, 1), "default_constant": _FULL_LU}, "constant_bounds"),
            ({"default_constant": Constant(label="C_0")}, "default_constant"),
            ({"default_constant": Constant(value=1.0)}, "default_constant"),
            ({"default_constant": Constant(value=1.0, fixed=True)}, "default_constant"),
            ({"reference_grammar": _sin_grammar()}, "reference_grammar"),
        ],
        ids=[
            "samplers-missing",
            "samplers-unknown",
            "samplers-short-list",
            "pair-reversed",
            "pair-infinite",
            "pair-nan",
            "variables-unknown-key",
            "named-constants-not-lit",
            "bounds-equal",
            "bounds-reversed",
            "bounds-infinite",
            "bounds-nan",
            "bounds-checked-with-full-default",
            "default-with-label",
            "default-with-value",
            "default-fixed",
            "grammar-unknown-token",
        ],
    )
    def test_invalid_value_raises(self, kwargs, match):
        """An invalid value raises ValueError naming the argument. (clause)"""
        with pytest.raises(ValueError, match=match):
            BackgroundKnowledge(**{"symbol_library": _lib(2, ("+", "*", "C", "pi")), **kwargs})

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"symbol_library": "x"}, "symbol_library"),
            ({"constant_bounds": (True, 5)}, "constant_bounds"),
            ({"constant_bounds": "ab"}, "constant_bounds"),
            ({"constraints": MaxTreeDepth(4)}, "constraints"),
            ({"reference_grammar": "g"}, "reference_grammar"),
            ({"description": 3}, "description"),
            ({"variables": {"X_0": "x"}}, "variables"),
            ({"target": "x"}, "target"),
            ({"named_constants": {"pi": 1}}, "named_constants"),
            ({"default_constant": UniformSampling(0, 1)}, "default_constant"),
            ({"variables": ["X_0"]}, "variables"),
            ({"named_constants": ["pi"]}, "named_constants"),
        ],
        ids=[
            "library-str",
            "bounds-bool",
            "bounds-str",
            "lone-constraint",
            "grammar-str",
            "description-int",
            "variable-info-str",
            "target-str",
            "named-constant-int",
            "default-is-prior",
            "variables-not-mapping",
            "named-constants-not-mapping",
        ],
    )
    def test_wrong_type_raises(self, kwargs, match):
        """A wrong argument type raises TypeError naming it. (implied)"""
        with pytest.raises(TypeError, match=match):
            BackgroundKnowledge(**{"symbol_library": _lib(2, ("+", "*", "C", "pi")), **kwargs})

    @pytest.mark.parametrize(
        "constraint, match",
        [
            (NoNesting(["sin"]), "sin"),
            (RequiredVariables(["X_9"]), "X_9"),
        ],
        ids=["no-nesting", "required-variables"],
    )
    def test_constraint_with_unknown_token_raises(self, constraint, match):
        """A constraint with unknown tokens: ValueError naming the token. (clause)"""
        with pytest.raises(ValueError, match=match):
            BackgroundKnowledge(_lib(), constraints=[constraint])

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"samplers": 5}, "samplers"),
            ({"samplers": [UniformSampling(1, 5), 5]}, "samplers.*got int"),
            ({"samplers": UniformSampling(1, 5)}, "samplers"),
            ({"samplers": {UniformSampling(1, 5), UniformSampling(2, 3)}}, "samplers"),
            ({"samplers": [("a", "b"), UniformSampling(2, 3)]}, r"samplers' pair \('a', 'b'\)"),
            ({"samplers": [(0, 1, 2), UniformSampling(2, 3)]}, "samplers"),
            ({"constraints": "abc"}, "constraints"),
            ({"constraints": [MaxDepth(3)]}, "constraints"),
        ],
        ids=[
            "samplers-int",
            "sampler-not-sampler",
            "single-sampler",
            "samplers-set",
            "pair-strings",
            "pair-three-values",
            "constraints-str",
            "constraint-not-constraint",
        ],
    )
    def test_wrong_type_message_names_argument(self, kwargs, match):
        """A wrong type raises TypeError naming the argument. (implied)"""
        with pytest.raises(TypeError, match=match):
            BackgroundKnowledge(_lib(), **kwargs)


class TestBackgroundKnowledgeDescribe:
    def test_describe_full_layout(self):
        """All sections in the documented order, no trailing newline. (clause)"""
        assert _full_bk().describe([MaxConstants(2)]) == (
            "Task: Voltage across a conductor.\n"
            "Target: U: voltage [m]\n"
            "Variables:\n"
            "  X_0: I [A]\n"
            "  X_1: R: resistance\n"
            "Named constants:\n"
            "  pi: π\n"
            "Symbols: +, *, pi, C, X_0, X_1\n"
            "Free constants without a spec: log-uniform on [0.1, 10], fitted in [0.0, inf].\n"
            "Input distribution:\n"
            "  X_0: uniform on [1, 5]\n"
            "  X_1: uniform on [2, 3]\n"
            "Enforced constraints (expressions that break them are rejected):\n"
            "  - at most 2 free constants\n"
            "Hints (advisory, may be ignored):\n"
            "  - expression tree at most 4 levels deep\n"
            "Reference grammar: given"
        )

    @pytest.mark.parametrize(
        "make, expected",
        [
            (_minimal_bk, "Symbols: +, *, X_0"),
            (
                lambda: BackgroundKnowledge(_lib(1, ("+", "*", "pi")), named_constants={"pi": VariableInfo()}),
                "Named constants:\n  pi\nSymbols: +, *, pi, X_0",
            ),
            (lambda: BackgroundKnowledge(_lib(0, ("+", "*")), samplers=[]), "Symbols: +, *"),
            (
                lambda: BackgroundKnowledge(_lib(1, ("+", "*")), samplers=[_S0]),
                "Symbols: +, *, X_0\nInput distribution:\n  X_0: uniform on [1, 5]",
            ),
            (lambda: BackgroundKnowledge(_lib(1, ("+", "*")), target=VariableInfo()), "Symbols: +, *, X_0"),
            (
                lambda: BackgroundKnowledge(_lib(1, ("+", "*")), variables={"X_0": VariableInfo()}),
                "Variables:\n  X_0\nSymbols: +, *, X_0",
            ),
            (
                lambda: BackgroundKnowledge(_lib(2, ("+", "*")), variables={"X_1": VariableInfo("r")}),
                "Variables:\n  X_1: r\nSymbols: +, *, X_0, X_1",
            ),
        ],
        ids=[
            "minimal",
            "empty-constant-info",
            "no-variables",
            "one-sampler",
            "empty-target",
            "empty-variable-info",
            "partial-variables",
        ],
    )
    def test_describe_omits_empty_sections(self, make, expected):
        """Empty sections and empty infos are left out. (boundary)"""
        assert make().describe() == expected

    @pytest.mark.parametrize(
        "make, expected",
        [
            (
                lambda: BackgroundKnowledge(_lib(1, ("+", "*")), default_constant=_FULL_LU),
                "Symbols: +, *, X_0",
            ),
            (lambda: BackgroundKnowledge(_lib(1)), "Symbols: +, *, C, X_0\nFree constants are fitted in [-5.0, 5.0]."),
            (
                lambda: BackgroundKnowledge(_lib(1), default_constant=Constant(bounds=(-5, 5))),
                "Symbols: +, *, C, X_0\nFree constants are fitted in [-5.0, 5.0].",
            ),
            (
                lambda: BackgroundKnowledge(_lib(1), default_constant=_FULL_LU),
                "Symbols: +, *, C, X_0\nFree constants without a spec: log-uniform on [0.1, 10], fitted in [0.0, inf].",
            ),
        ],
        ids=["no-const-symbol", "default", "explicit-uniform", "log-uniform"],
    )
    def test_describe_free_constant_line(self, make, expected):
        """Free-constant line only with a const symbol; prior if not uniform. (clause)"""
        assert make().describe() == expected

    @pytest.mark.parametrize(
        "constraints, expected",
        [
            (
                [MaxTreeDepth(4), MaxTreeDepth(6)],
                [{"kind": "max_tree_depth", "limit": 4}, {"kind": "max_tree_depth", "limit": 6}],
            ),
            ([], []),
        ],
        ids=["two-same-kind", "none"],
    )
    def test_priors_are_summaries_in_order(self, constraints, expected):
        """One summary per hint, in order, same kind not merged. (clause)"""
        assert BackgroundKnowledge(_lib(), constraints=constraints).priors() == expected


class TestBackgroundKnowledgeSerialisation:
    @pytest.mark.parametrize(
        "make, expected",
        [
            (
                _full_bk,
                {
                    "format_version": 1,
                    "symbol_library": _lib(2, ("+", "*", "C", "pi")).to_dict(),
                    "samplers": [_S0.to_dict(), _S1.to_dict()],
                    "constant_bounds": [-2.0, 3.0],
                    "constraints": [MaxTreeDepth(4).to_dict()],
                    "reference_grammar": _grammar().to_dict(),
                    "description": "Voltage across a conductor.",
                    "variables": {
                        "X_0": VariableInfo("I", unit=u.A).to_dict(),
                        "X_1": VariableInfo("R", "resistance").to_dict(),
                    },
                    "target": VariableInfo("U", "voltage", u.m).to_dict(),
                    "named_constants": {"pi": VariableInfo("π").to_dict()},
                    "default_constant": _FULL_LU.to_dict(),
                },
            ),
            (
                _minimal_bk,
                {
                    "format_version": 1,
                    "symbol_library": _lib(1, ("+", "*")).to_dict(),
                    "samplers": None,
                    "constant_bounds": [-5.0, 5.0],
                    "constraints": [],
                    "reference_grammar": None,
                    "description": "",
                    "variables": {},
                    "target": None,
                    "named_constants": {},
                },
            ),
        ],
        ids=["full", "minimal"],
    )
    def test_to_dict_layout(self, make, expected):
        """format_version 1 plus one key per field, nested to_dicts. (clause)"""
        d = make().to_dict()
        assert d == expected
        assert json.loads(json.dumps(d)) == expected

    @pytest.mark.parametrize(
        "template, expected",
        [
            (None, "absent"),
            (Constant(bounds=(-5, 5)), "absent"),
            (_FULL_LU, _FULL_LU.to_dict()),
            (Constant(prior=_LU), Constant(prior=_LU, bounds=(-5, 5)).to_dict()),
        ],
        ids=["none", "explicit-uniform", "log-uniform", "prior-only"],
    )
    def test_to_dict_writes_default_constant_only_when_not_uniform(self, template, expected):
        """default_constant key is left out when equal to the uniform one. (clause)"""
        d = BackgroundKnowledge(_lib(), default_constant=template).to_dict()
        assert d.get("default_constant", "absent") == expected

    @pytest.mark.parametrize("make", [_full_bk, _minimal_bk], ids=["full", "minimal"])
    def test_round_trip_equal_in_content(self, make):
        """from_dict(to_dict) through JSON has the same to_dict. (clause)"""
        bk = make()
        d = bk.to_dict()
        loaded = BackgroundKnowledge.from_dict(json.loads(json.dumps(d)))
        assert loaded.to_dict() == d
        assert loaded.describe() == bk.describe()
        assert loaded.default_constant == bk.default_constant

    @pytest.mark.parametrize(
        "change",
        [lambda d: d.pop("format_version"), lambda d: d.update(unknown=1)],
        ids=["no-version", "extra-key"],
    )
    def test_from_dict_tolerates_missing_version_and_unknown_keys(self, change):
        """Missing format_version reads as 1; unknown keys are ignored. (detail)"""
        original = _full_bk().to_dict()
        d = _full_bk().to_dict()
        change(d)
        assert BackgroundKnowledge.from_dict(d).to_dict() == original

    @pytest.mark.parametrize(
        "change, error, match",
        [
            (lambda d: d.update(format_version=2), ValueError, "format_version"),
            (lambda d: d.update(constant_bounds=[1, 1]), ValueError, "constant_bounds"),
            (lambda d: d.pop("symbol_library"), KeyError, "symbol_library"),
            (lambda d: d.update(constraints=[{"constraint_class": "nowhere.Mod"}]), ImportError, "nowhere"),
        ],
        ids=["future-version", "bad-bounds", "no-library", "unimportable-constraint"],
    )
    def test_from_dict_rejects_bad_dicts(self, change, error, match):
        """Unsupported or broken saved dicts raise. (clause)"""
        d = _minimal_bk().to_dict()
        change(d)
        with pytest.raises(error, match=match):
            BackgroundKnowledge.from_dict(d)

    def test_from_dict_loads_dicts_saved_before_units(self):
        """A format-1 dict saved before units and named constants loads. (regression)"""
        lib = _lib()
        old = {
            "format_version": 1,
            "symbol_library": lib.to_dict(),
            "samplers": None,
            "constant_bounds": [-5.0, 5.0],
            "constraints": [],
            "reference_grammar": None,
            "description": "",
            "variables": {"X_0": {"name": "I", "description": "current"}},
            "target": {"name": "U", "description": "voltage"},
        }
        loaded = BackgroundKnowledge.from_dict(old)
        assert loaded.to_dict() == {
            **old,
            "variables": {"X_0": {"name": "I", "description": "current", "unit": None}},
            "target": {"name": "U", "description": "voltage", "unit": None},
            "named_constants": {},
        }
