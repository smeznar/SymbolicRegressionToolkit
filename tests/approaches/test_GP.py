"""Tests for SRToolkit.approaches.GP: constructor, operations, select, ask, tell, whole runs."""

import inspect
import json
from collections import Counter

import numpy as np
import pytest

from SRToolkit.approaches import Approach, Candidate, GeneticProgramming
from SRToolkit.dataset import Dataset, Nguyen
from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.evaluation import Evaluator
from SRToolkit.utils import Expression
from SRToolkit.utils.expression_constraints import MaxSymbolCount
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.grammar.grammar import Grammar, Rule
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import ModelResult

_LIB = SymbolLibrary.from_symbol_list(["+", "*", "sin", "C"], num_variables=2)
_X = np.random.default_rng(0).random((20, 2)) + 0.5
_NO_OPERATIONS = {"p_crossover": 0, "p_subtree_mutation": 0, "p_random": 0}


def _e(text):
    return Expression(text.split(), _LIB)


def _grammar(*lines):
    return Grammar([rule for line in lines for rule in Rule.from_line(line)], start="E")


_SUMS = _grammar("E -> E '+' 'X_0' [0.4] | 'X_0' [0.3] | 'X_1' [0.3]")


def _gp(grammar=_SUMS, **kwargs):
    """A GP adapted to a task with the given reference grammar (``None``: the library's own)."""
    gp = GeneticProgramming(**kwargs)
    gp.adapt(_X, BackgroundKnowledge(symbol_library=_LIB, reference_grammar=grammar), [])
    return gp


def _ev(**kwargs):
    return Evaluator(_X, _X[:, 0] * 7 + np.sin(_X[:, 1]), symbol_library=_LIB, seed=0, **kwargs)


def _state(gp, population, errors, seed=0):
    state = gp.start(_ev(), seed)
    state.population, state.errors = list(population), list(errors)
    state.identities = [(expr.tokens, expr.free_constants) for expr in population]
    return state


def _leaf_depths(node, depth=1):
    children = [child for child in (node.left, node.right) if child is not None]
    return [d for child in children for d in _leaf_depths(child, depth + 1)] or [depth]


def _shape(node):
    return None if node is None else (_shape(node.left), _shape(node.right))


def _calls(result):
    return [(tuple(m.expr), m.error) for m in result.all_models]


class TestConstructor:
    def test_combined_operations_may_sum_to_more_than_1(self):
        """With ``combine_operations`` only each probability is limited. (clause)"""
        gp = _gp(combine_operations=True, p_crossover=0.9, p_subtree_mutation=0.9)
        gp.start(_ev(), 0)
        with pytest.raises(ValueError, match="p_random"):
            GeneticProgramming(combine_operations=True, p_random=1.1)

    def test_steady_state_does_not_limit_elites(self):
        """``elites`` is not used by steady state, so it may be as large as the population. (regression)"""
        assert GeneticProgramming(population_size=1, replacement="steady_state").elites == 1

    def test_dict_round_trip_keeps_every_option(self):
        """A saved approach is rebuilt with the same options. (clause)"""
        options = {
            "population_size": 33,
            "init": "grow",
            "init_depth": (1, 4),
            "selection": "rank",
            "tournament_size": 3,
            "replacement": "steady_state",
            "elites": 2,
            "p_crossover": 0.5,
            "p_subtree_mutation": 0.2,
            "p_point_mutation": 0.05,
            "p_hoist_mutation": 0.04,
            "p_shrink_mutation": 0.03,
            "p_random": 0.1,
            "combine_operations": True,
            "p_inner_node": 0.7,
            "max_depth": 9,
            "max_length": 25,
            "parsimony": 0.01,
            "constants": "evolve",
            "retry_repeats": True,
            "name": "small",
        }
        parameters = set(inspect.signature(GeneticProgramming).parameters)
        assert set(options) == parameters  # none is forgotten here
        rebuilt = Approach.from_dict(json.loads(json.dumps(GeneticProgramming(**options).to_dict())))
        assert type(rebuilt) is GeneticProgramming
        assert {name: getattr(rebuilt, name) for name in options} == options

    def test_rounded_probabilities_are_accepted(self):
        """Probabilities that exceed 1 only by a rounding error are valid. (boundary)"""
        assert 0.9 + 0.1 + 1e-15 > 1  # the case tested
        gp = _gp(p_crossover=0.9, p_subtree_mutation=0.1, p_random=1e-15, population_size=20)
        gp.ask(_ev(), _state(gp, [_e("X_0")], [1.0]))

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"population_size": 0}, "population_size"),
            ({"tournament_size": 0}, "tournament_size"),
            ({"max_depth": 0}, "max_depth"),
            ({"max_length": 0}, "max_length"),
            ({"elites": -1}, "elites"),
            ({"population_size": 5, "elites": 5}, "elites"),
            ({"p_random": -0.1}, "p_random"),
            ({"p_inner_node": 1.1}, "p_inner_node"),
            ({"p_random": 0.1}, "sum to at most 1"),
            ({"init": "ramped"}, "init"),
            ({"selection": "best"}, "selection"),
            ({"replacement": "all"}, "replacement"),
            ({"constants": "none"}, "constants"),
            ({"init": "full", "init_depth": (3, 2)}, "init_depth"),
            ({"init": "full", "init_depth": (0, 2)}, "init_depth"),
            ({"init": "full", "max_depth": 5}, "init_depth"),
            ({"parsimony": -0.1}, "parsimony"),
        ],
        ids=lambda value: "-".join(value) if isinstance(value, dict) else "",
    )
    def test_invalid_options_raise(self, kwargs, match):
        """Sizes, limits, probabilities and their sum are checked, naming the argument. (clause)"""
        with pytest.raises(ValueError, match=match):
            GeneticProgramming(**kwargs)


class TestSample:
    def test_uses_the_reference_grammar(self):
        """Samples come from the task's reference grammar. (clause)"""
        gp, rng = _gp(_grammar("E -> 'X_1' '*' 'X_1'")), np.random.default_rng(0)
        assert gp.sample(rng=rng).tokens == ("X_1", "*", "X_1")

    @pytest.mark.parametrize(
        "limit, size",
        [({"max_depth": 3}, lambda e: e.tree.height()), ({"max_length": 5}, lambda e: len(e.tree))],
        ids=["depth", "length"],
    )
    def test_stays_within_the_limits(self, limit, size):
        """No sample exceeds a limit, and the limit itself is reached. (clause)"""
        gp, rng = _gp(**limit), np.random.default_rng(0)
        assert max(size(gp.sample(rng=rng)) for _ in range(200)) == next(iter(limit.values()))

    @pytest.mark.parametrize(
        "init, kinds", [("full", {True}), ("grow", {True, False}), ("half_and_half", {True, False})]
    )
    def test_init_builds_trees_of_the_given_depths(self, init, kinds):
        """``"full"`` puts all leaves at one depth, the others need not; depths follow ``init_depth``. (clause)"""
        gp, rng = _gp(init=init, init_depth=(2, 4), max_depth=4), np.random.default_rng(0)
        depths = [_leaf_depths(gp.sample(rng=rng).tree) for _ in range(1000)]
        assert {max(d) for d in depths} == {2, 3, 4}
        if init == "full":  # the depth of the others can be below the one drawn
            shares = Counter(d[0] for d in depths)
            assert [shares[depth] / 1000 for depth in (2, 3, 4)] == pytest.approx([1 / 3] * 3, abs=0.06)
        assert {len(set(d)) == 1 for d in depths} == kinds

    def test_grow_picks_symbols_uniformly(self):
        """Below the root, each symbol of the library is equally likely. (clause)"""
        gp, rng = GeneticProgramming(init="grow", init_depth=(3, 3)), np.random.default_rng(0)
        library = SymbolLibrary.from_symbol_list(["+", "C"], num_variables=3)
        gp.adapt(_X, BackgroundKnowledge(library), [])
        roots = [gp.sample(rng=rng).tree for _ in range(3000)]
        for counts in (Counter(root.left.symbol for root in roots), Counter(root.right.symbol for root in roots)):
            assert [counts[t] / 3000 for t in ("+", "X_0", "X_1", "X_2", "C")] == pytest.approx([1 / 5] * 5, abs=0.03)

    def test_half_and_half_mixes_full_and_grow(self):
        """``"half_and_half"`` has more full trees than ``"grow"`` and fewer than ``"full"``. (clause)"""

        def share_full(init):
            gp, rng = _gp(init=init, init_depth=(4, 4)), np.random.default_rng(0)
            depths = [set(_leaf_depths(gp.sample(rng=rng).tree)) for _ in range(1000)]
            return np.mean([d == {4} for d in depths])

        assert share_full("half_and_half") == pytest.approx((1 + share_full("grow")) / 2, abs=0.06)

    def test_redundant_brackets_of_the_grammar_are_dropped(self):
        """A sample is written as the operations write it, so a repeat of it is recognised. (regression)"""
        gp = _gp(_grammar("E -> '(' 'X_0' '+' '(' 'X_1' ')' ')'"))
        assert gp.sample(rng=np.random.default_rng(0)).tokens == ("X_0", "+", "X_1")

    @pytest.mark.parametrize(
        "lines",
        [["E -> 'X_0' '+' [0.9] | 'X_0' [0.1]"], ["E -> A [0.9] | 'X_0' [0.1]", "A -> 'X_0' [0]"]],
        ids=["invalid", "dead-end"],
    )
    def test_failed_samples_are_drawn_again(self, lines):
        """A grammar that often gives no valid expression still gives a sample. (implied)"""
        gp, rng = _gp(_grammar(*lines)), np.random.default_rng(0)
        assert {gp.sample(rng=rng).tokens for _ in range(20)} == {("X_0",)}

    def test_labelled_constants_become_bare(self):
        """Labels of a grammar's constants are dropped. (clause)"""
        gp = _gp(_grammar("E -> 'C_0' '*' 'X_0' '+' 'C_1'"))
        assert gp.sample(rng=np.random.default_rng(0)).tokens == ("C", "*", "X_0", "+", "C")

    @pytest.mark.parametrize(
        "line", ["E -> 'X_0' '+' 'X_0'", "E -> 'X_0' [0]", "E -> 'X_0' '+'"], ids=["too-long", "dead-end", "invalid"]
    )
    def test_grammar_without_valid_expressions_raises(self, line):
        """A grammar that gives only too long expressions, or none, raises, naming the limits. (clause)"""
        with pytest.raises(ValueError, match="max_length=2"):
            _gp(_grammar(line), max_length=2).sample(rng=np.random.default_rng(0))

    def test_without_adapt_raises(self):
        """``sample`` and ``start`` need the task's grammar. (clause)"""
        with pytest.raises(RuntimeError, match="adapt"):
            GeneticProgramming().sample(rng=np.random.default_rng(0))
        with pytest.raises(RuntimeError, match="adapt"):
            GeneticProgramming().start(_ev())


class TestOperations:
    @pytest.mark.parametrize(
        "p_inner_node, expected",
        [
            # Inner nodes: the root and sin; C and * are replaced or moved whole.
            (1.0, {("X_0", "X_1 + sin ( X_1 )"), ("X_1 + X_0", "sin ( X_1 )")}),
            # Leaves: the two X_1.
            (0.0, {("X_0 + sin ( X_1 )", "X_1"), ("X_1 + sin ( X_0 )", "X_1")}),
        ],
        ids=["inner", "leaves"],
    )
    def test_p_inner_node_chooses_the_cut(self, p_inner_node, expected):
        """Crossover swaps one subtree of each parent, which do not change; 1 cuts at inner nodes, 0 at leaves. (clause)"""
        gp, rng = _gp(p_inner_node=p_inner_node), np.random.default_rng(0)
        parents = _e("X_1 + sin ( X_1 )"), _e("X_0")
        made = {tuple(" ".join(c.tokens) for c in gp.subtree_crossover(*parents, rng=rng)) for _ in range(50)}
        assert made == expected
        assert [e.tree.to_list(notation="prefix") for e in parents] == [["+", "X_1", "sin", "X_1"], ["X_0"]]

    def test_mutation_replaces_one_subtree_with_a_sample(self):
        """Every child is the parent with one subtree replaced; the parent does not change. (clause)"""
        gp, rng = _gp(_grammar("E -> 'C'")), np.random.default_rng(0)
        parent = _e("X_0 * sin ( X_1 )")
        children = {" ".join(gp.subtree_mutation(parent, rng=rng).tokens) for _ in range(200)}
        assert children == {"C", "C * sin ( X_1 )", "X_0 * C", "X_0 * sin ( C )"}
        assert parent.tokens == _e("X_0 * sin ( X_1 )").tokens

    def test_point_mutation_changes_one_symbol(self):
        """The shape stays, one symbol becomes another of its kind, and the parent does not change. (clause)"""
        gp, rng = _gp(p_inner_node=0.5), np.random.default_rng(0)
        parent = _e("X_0 * sin ( X_1 )")
        children = [gp.point_mutation(parent, rng=rng) for _ in range(200)]
        assert {" ".join(c.tokens) for c in children} == {
            "X_0 + sin ( X_1 )",
            "X_1 * sin ( X_1 )",
            "C * sin ( X_1 )",
            "X_0 * sin ( X_0 )",
            "X_0 * sin ( C )",
            "X_0 * sin ( X_1 )",  # sin is the only function
        }
        assert {_shape(c.tree) for c in children} == {_shape(parent.tree)}
        assert parent.tree.to_list(notation="prefix") == ["*", "X_0", "sin", "X_1"]

    def test_hoist_mutation_returns_a_subtree(self):
        """The child is a subtree of the parent, which does not change. (clause)"""
        gp, rng = _gp(p_inner_node=0.5), np.random.default_rng(0)
        parent = _e("X_0 * sin ( X_1 )")
        children = {" ".join(gp.hoist_mutation(parent, rng=rng).tokens) for _ in range(100)}
        assert children == {"X_0 * sin ( X_1 )", "X_0", "sin ( X_1 )", "X_1"}
        assert parent.tree.to_list(notation="prefix") == ["*", "X_0", "sin", "X_1"]

    def test_shrink_mutation_puts_in_a_leaf(self):
        """A subtree becomes a variable or constant; the parent does not change. (clause)"""
        gp, rng = _gp(p_inner_node=1.0), np.random.default_rng(0)
        parent = _e("X_0 * sin ( X_1 )")
        children = {" ".join(gp.shrink_mutation(parent, rng=rng).tokens) for _ in range(200)}
        assert children == {"X_0", "X_1", "C", "X_0 * X_0", "X_0 * X_1", "X_0 * C"}
        assert parent.tree.to_list(notation="prefix") == ["*", "X_0", "sin", "X_1"]

    def test_operations_keep_custom_symbols(self):
        """Operations work on expressions with symbols of the task's own library. (implied)"""
        library = SymbolLibrary.from_symbol_list(["+"], num_variables=1)
        library.add_symbol("f", "fn", 5, "np.abs({})")
        gp, rng = GeneticProgramming(p_inner_node=0.5), np.random.default_rng(0)
        grammar = _grammar("E -> 'f' '(' 'X_0' ')'")
        gp.adapt(_X[:, :1], BackgroundKnowledge(library, reference_grammar=grammar), [])
        parent = Expression("f ( X_0 ) + f ( X_0 )".split(), library)
        for operation in gp.operations().values():
            operands = [parent] * (len(inspect.signature(operation).parameters) - 1)
            for _ in range(20):
                made = operation(*operands, rng=rng)
                for child in made if isinstance(made, tuple) else (made,):
                    assert child.parses
                    assert "f" in child.symbol_library


class TestEvolvedConstants:
    @staticmethod
    def _evolving():
        gp = GeneticProgramming(constants="evolve", p_inner_node=0)
        default = Constant(prior=UniformSampling(2, 3), bounds=(2, 3))
        grammar = _grammar("E -> 'C_0'")
        gp.adapt(_X, BackgroundKnowledge(_LIB, reference_grammar=grammar, default_constant=default), [])
        return gp

    def test_constants_are_drawn_from_the_prior(self):
        """Every constant is a number from the task's prior. (clause)"""
        gp, rng = self._evolving(), np.random.default_rng(0)
        values = [float(gp.sample(rng=rng).tokens[0]) for _ in range(200)]
        assert 2 <= min(values) < 2.1 and 2.9 < max(values) <= 3
        assert len(set(values)) > 150

    @pytest.mark.parametrize("make", ["sample", "point_mutation", "shrink_mutation"])
    def test_new_constants_are_numbers(self, make):
        """No operation puts in the symbol C; its constants come from the prior, drawn with ``rng``. (clause)"""
        gp = self._evolving()
        gp.init, gp.init_depth = "full", (1, 1)
        operands = [] if make == "sample" else [_e("X_0")]

        def draw():
            rng = np.random.default_rng(0)
            return [getattr(gp, make)(*operands, rng=rng).tokens[0] for _ in range(100)]

        made = draw()
        assert draw() == made
        numbers = [float(token) for token in made if token not in ("X_0", "X_1")]
        assert len(numbers) > 10 and all(2 <= number <= 3 for number in numbers)

    def test_constants_stay_within_narrow_bounds(self):
        """Large constants with narrow bounds are neither rounded out of them nor all equal. (regression)"""
        low, high = 299792457.0, 299792459.0
        gp, rng = GeneticProgramming(constants="evolve"), np.random.default_rng(0)
        default = Constant(prior=UniformSampling(low, high), bounds=(low, high))
        grammar = _grammar("E -> 'C'")
        gp.adapt(_X, BackgroundKnowledge(_LIB, reference_grammar=grammar, default_constant=default), [])
        values = {float(gp.sample(rng=rng).tokens[0]) for _ in range(50)}
        assert len(values) == 50 and low <= min(values) < max(values) <= high

    def test_point_mutation_moves_a_number(self):
        """An evolved constant changes by about 10%, within the bounds. (clause)"""
        gp, rng = self._evolving(), np.random.default_rng(0)
        values = np.array([float(gp.point_mutation(_e("2.5"), rng=rng).tokens[0]) for _ in range(1000)])
        assert values.min() == 2 and values.max() == 3  # two standard deviations away
        assert values.mean() == pytest.approx(2.5, abs=0.03)
        assert np.mean(np.abs(values - 2.5) < 0.25) == pytest.approx(0.68, abs=0.05)

    def test_named_constants_do_not_move(self):
        """A number that is a symbol of the library is swapped for another symbol instead. (clause)"""
        library = SymbolLibrary.from_symbol_list(["+"], num_variables=1, const_symbol=None)
        library.add_symbol("1", "lit", 5, "1.0")
        gp, rng = self._evolving(), np.random.default_rng(0)
        assert gp.point_mutation(Expression(["1"], library), rng=rng).tokens == ("X_0",)


class TestSelect:
    def test_best_of_the_tournament_wins(self):
        """A large tournament picks the best, a tournament of one any expression, also if all are ``inf``. (clause)"""
        population, rng = [_e("X_0"), _e("X_1"), _e("C")], np.random.default_rng(0)
        large, single = _gp(tournament_size=100), _gp(tournament_size=1)
        errors = [2.0, 1.0, float("inf")]
        assert all(large.select(population, errors, rng=rng) is population[1] for _ in range(20))
        assert {single.select(population, errors, rng=rng).tokens for _ in range(100)} == {("X_0",), ("X_1",), ("C",)}
        assert large.select(population, [float("inf")] * 3, rng=rng) in population

    @pytest.mark.parametrize(
        "selection, expected",
        # 1 / (1 + error) = 0.1, 0.4, 0, over their sum; ranks 2, 3, 1 over 6.
        [("roulette", [0.2, 0.8, 0.0]), ("rank", [2 / 6, 3 / 6, 1 / 6])],
    )
    def test_roulette_and_rank_follow_their_weights(self, selection, expected):
        """Parents are chosen in proportion to the documented weights. (clause)"""
        population, rng = [_e("X_0"), _e("X_1"), _e("C")], np.random.default_rng(0)
        gp = _gp(selection=selection)
        chosen = Counter(gp.select(population, [9.0, 1.5, float("inf")], rng=rng).tokens[0] for _ in range(3000))
        # The standard deviation of a share is about 0.01.
        assert [chosen[t] / 3000 for t in ("X_0", "X_1", "C")] == pytest.approx(expected, abs=0.03)

    @pytest.mark.parametrize("parsimony, parent", [(0.2, 0), (0.3, 1)], ids=["too-low", "high-enough"])
    def test_parsimony_changes_parents_not_elites(self, parsimony, parent):
        """The penalty per symbol, not bracket, decides who becomes a parent; the elites follow the errors. (clause)"""
        long, short = _e("( X_0 + X_1 ) * X_0"), _e("X_1")
        gp = _gp(population_size=2, tournament_size=50, parsimony=parsimony, **_NO_OPERATIONS)
        state = _state(gp, [long, short], [1.0, 2.0])  # with the penalty 2.0 and 2.2, or 2.5 and 2.3
        candidates = gp.ask(_ev(), state)
        assert [c.expr for c in candidates] == [[long, short][parent]]
        gp.tell(_ev(), state, candidates, [ModelResult(["X_1"], 2.0)])
        assert state.population[0] is long
        assert state.errors == [1.0, 2.0]

    @pytest.mark.parametrize("selection", ["roulette", "rank"])
    def test_population_without_errors(self, selection):
        """If all errors are ``inf``, a parent is still chosen. (boundary)"""
        population = [_e("X_0"), _e("X_1")]
        assert _gp(selection=selection).select(population, [np.inf, np.inf], rng=np.random.default_rng(0)) in population


class _Fixed(GeneticProgramming):
    """GP with one more operation, ``swap``, that records its operands and returns ``made``."""

    def __init__(self, made, p_swap=1.0, grammar=_SUMS, **kwargs):
        super().__init__(**{**_NO_OPERATIONS, **kwargs})
        self.p_swap, self.made, self.calls = p_swap, made, []
        self.adapt(_X, BackgroundKnowledge(symbol_library=_LIB, reference_grammar=grammar), [])

    def operations(self):
        return {**super().operations(), "swap": self.swap}

    def swap(self, first, second, *, rng):
        self.calls.append((first, second))
        return self.made


class TestStart:
    @pytest.mark.parametrize("p_swap, match", [(0.3, "p_swap must sum to at most 1"), (-0.1, "p_swap must be between")])
    def test_invalid_probability_of_an_added_operation_raises(self, p_swap, match):
        """Probabilities of a subclass's operations are checked before the search. (clause)"""
        gp = _Fixed(_e("X_0"), p_swap=p_swap, p_crossover=0.9)
        with pytest.raises(ValueError, match=match):
            gp.start(_ev(), 0)


class TestAsk:
    def test_first_generation_is_sampled(self):
        """The first call proposes ``population_size`` random expressions. (clause)"""
        gp = _gp(_grammar("E -> 'X_1'"), population_size=7)
        candidates = gp.ask(_ev(), gp.start(_ev(), 0))
        assert [c.expr.tokens for c in candidates] == [("X_1",)] * 7

    def test_elites_are_kept_and_not_proposed(self):
        """The best ``elites`` stay in the population; only the others are proposed. (clause)"""
        gp = _gp(_grammar("E -> 'C'"), population_size=5, elites=2, **{**_NO_OPERATIONS, "p_random": 1})
        state = _state(gp, [_e("X_0"), _e("X_1"), _e("X_0 + X_1")], [3.0, 1.0, 2.0])
        candidates = gp.ask(_ev(), state)
        assert len(candidates) == 3
        gp.tell(_ev(), state, candidates, [ModelResult(["C"], 5.0)] * 3)
        assert [e.tokens for e in state.population] == [("X_1",), ("X_0", "+", "X_1")] + [("C",)] * 3
        assert state.errors == [1.0, 2.0, 5.0, 5.0, 5.0]

    @pytest.mark.parametrize("limit", [{"max_length": 4}, {"max_depth": 2}], ids=["length", "depth"])
    def test_child_over_a_limit_becomes_its_own_parent(self, limit):
        """A too large child is replaced by the parent in its place; the other child is kept. (clause)"""
        big, small = _e("( X_0 + X_0 ) * X_0"), _e("X_0 + X_0")
        gp = _Fixed((small, big), population_size=2, elites=0, tournament_size=1, **limit)
        state = _state(gp, [_e("X_0"), _e("X_1"), _e("C")], [1.0, 1.0, 1.0])
        first, second = gp.ask(_ev(), state)
        assert first.expr is small
        assert second.expr is gp.calls[0][1]

    def test_too_large_child_without_a_parent_is_replaced(self):
        """A parent takes the place of every too large child of an operation without operands. (regression)"""

        class Large(GeneticProgramming):
            p_large = 1.0

            def operations(self):
                return {"large": lambda *, rng: (_e("X_0 + X_0 + X_0"),) * 2}

        gp = Large(population_size=3, max_length=3)
        gp.adapt(_X, BackgroundKnowledge(symbol_library=_LIB), [])
        candidates = gp.ask(_ev(), _state(gp, [_e("X_1")], [1.0]))
        assert [c.expr.tokens for c in candidates] == [("X_1",)] * 2

    def test_unpaired_child_is_dropped(self):
        """A second child without a free place is dropped. (clause)"""
        gp = _Fixed((_e("X_0"), _e("X_1")), population_size=4, elites=1)
        candidates = gp.ask(_ev(), _state(gp, [_e("C")], [1.0]))
        assert [c.expr.tokens for c in candidates] == [("X_0",), ("X_1",), ("X_0",)]

    def test_probabilities_choose_the_operation(self):
        """Operations are used in proportion to ``p_<name>``, also added ones; the rest copies a parent. (clause)"""
        made = _e("X_1 * X_1")
        gp = _Fixed(made, p_swap=0.5, p_random=0.3, population_size=2001, grammar=_grammar("E -> 'C'"))
        parent = _e("sin ( X_0 )")
        counts = Counter(c.expr.tokens for c in gp.ask(_ev(), _state(gp, [parent], [1.0])))
        # 2000 draws: the standard deviation of each share is about 0.01.
        shares = [counts[e.tokens] / 2000 for e in (made, _e("C"), parent)]
        assert shares == pytest.approx([0.5, 0.3, 0.2], abs=0.05)
        assert sum(counts.values()) == 2000

    def test_repeats_and_rejected_children_are_skipped(self):
        """Evaluated before, proposed earlier in the generation, rejected by a constraint, or new. (clause)"""
        ev = _ev(required_constraints=[MaxSymbolCount(["sin"], 0)])
        ev.evaluate_expr(["X_0"])
        gp = _Fixed(tuple(map(_e, ["X_0", "X_1", "X_1", "sin ( X_0 )"])), population_size=4, elites=0)
        candidates = gp.ask(ev, _state(gp, [_e("C")], [1.0]))
        assert [c.skip for c in candidates] == ["evaluated", None, "evaluated", "rejected"]
        assert [c.expr for c in candidates] == list(gp.made)

    def test_different_fixed_constants_are_not_repeats(self):
        """Expressions with the same tokens but other fixed constants are all evaluated. (regression)"""

        def scaled(value):
            return Expression("C_0 * X_0".split(), _LIB, [Constant(label="C_0", value=value, fixed=True)])

        gp = _Fixed((scaled(1.0), scaled(2.0), scaled(1.0)), population_size=3, elites=0)
        candidates = gp.ask(_ev(), _state(gp, [_e("C")], [1.0]))
        assert [c.skip for c in candidates] == [None, None, "evaluated"]

    def test_combined_operations_act_on_one_child(self):
        """Operations follow one another, a random expression comes first, a step over a limit is undone. (clause)"""

        class Combined(GeneticProgramming):
            p_wrap = p_grow = 1.0

            def operations(self):
                return {"wrap": self.wrap, "grow": self.too_long, "random": self.sample}

            def wrap(self, expr, *, rng):
                return Expression(["sin", "(", *expr.tokens, ")"], _LIB)

            def too_long(self, expr, *, rng):
                return Expression([*expr.tokens, "+", *expr.tokens], _LIB)

        gp = Combined(population_size=2, combine_operations=True, max_length=4, p_random=1.0)
        gp.adapt(_X, BackgroundKnowledge(_LIB, reference_grammar=_grammar("E -> 'X_1'")), [])
        assert [c.expr.tokens for c in gp.ask(_ev(), _state(gp, [_e("C")], [1.0]))] == [("sin", "(", "X_1", ")")]
        gp.p_random = 0.0
        assert [c.expr.tokens for c in gp.ask(_ev(), _state(gp, [_e("C")], [1.0]))] == [("sin", "(", "C", ")")]

    def test_combined_operations_have_their_own_chance(self):
        """Each operation is used with its own probability, whatever the others. (clause)"""
        gp = _Fixed(
            (_e("X_1"), _e("X_0")),
            p_swap=0.7,
            p_random=0.6,
            population_size=2001,
            combine_operations=True,
            grammar=_grammar("E -> 'C'"),
        )
        counts = Counter(c.expr.tokens[0] for c in gp.ask(_ev(), _state(gp, [_e("X_0")], [1.0])))
        # swap replaces the result of random: 0.7, 0.3 * 0.6 and 0.3 * 0.4.
        assert [counts[t] / 2000 for t in ("X_1", "C", "X_0")] == pytest.approx([0.7, 0.18, 0.12], abs=0.05)

    def test_retry_replaces_repeats_up_to_a_limit(self):
        """A repeat is dropped for another child; after 10 per child on average it is kept. (clause)"""
        ev = _ev()
        ev.evaluate_expr(["C"])
        options = {"population_size": 4, "elites": 1, "retry_repeats": True}
        mixed = _Fixed((_e("C"), _e("X_0 + X_1")), **options)
        assert [c.skip for c in mixed.ask(ev, _state(mixed, [_e("C")], [1.0]))][:1] == [None]
        only_repeats = _Fixed(_e("C"), **options)
        candidates = only_repeats.ask(ev, _state(only_repeats, [_e("C")], [1.0]))
        assert [c.skip for c in candidates] == ["evaluated"] * 3
        assert len(only_repeats.calls) == 3 + 30


class TestTell:
    def test_steady_state_replaces_the_worst(self):
        """One child per step takes the place of the worst; a duplicate or a worse child is not added. (clause)"""
        gp = _Fixed((_e("C"), _e("X_0")), population_size=2, elites=0, replacement="steady_state", parsimony=5.0)
        state = _state(gp, [_e("X_0"), _e("X_1 + X_1")], [3.0, 1.0])
        candidates = gp.ask(_ev(), state)
        assert [c.expr.tokens for c in candidates] == [("C",)]
        gp.tell(_ev(), state, candidates, [ModelResult(["C"], 2.0)])
        assert [e.tokens for e in state.population] == [("X_1", "+", "X_1"), ("C",)]
        assert state.errors == [1.0, 2.0]
        gp.tell(_ev(), state, [Candidate(_e("X_1 + X_1"))], [ModelResult(["X_1"], 1.0)])
        gp.tell(_ev(), state, [Candidate(_e("X_0"))], [ModelResult(["X_0"], 3.0)])
        assert [e.tokens for e in state.population] == [("X_1", "+", "X_1"), ("C",)]

    def test_missing_and_nan_errors_become_inf(self):
        """No result and the error ``nan`` count as ``inf``; other errors are kept. (clause)"""
        gp = _gp(population_size=3)
        state = _state(gp, [], [])
        candidates = gp.ask(_ev(), state)
        results = [None, ModelResult(["X_0"], float("nan")), ModelResult(["X_0"], 0.5)]
        gp.tell(_ev(), state, candidates, results)
        assert state.errors == [float("inf"), float("inf"), 0.5]
        assert state.population == [c.expr for c in candidates]

    def test_steady_state_compares_stored_forms(self):
        """Expressions the evaluator stores as one model take one place in the population. (regression)"""
        ev = _ev(settings=Settings(evaluator={"canonicalise_constants": True}))
        gp = _gp(population_size=3, replacement="steady_state")
        state = _state(gp, [], [])
        gp.tell(ev, state, [Candidate(_e("C * X_0")), Candidate(_e("X_1"))], [ModelResult(["C"], 1.0)] * 2)
        gp.tell(ev, state, [Candidate(_e("C_4 * X_0"))], [ModelResult(["C"], 1.0)])
        assert [e.tokens for e in state.population] == [("C", "*", "X_0"), ("X_1",)]

    def test_steady_state_starts_without_duplicates(self):
        """Repeats in the first population are dropped, and it then grows to its size. (regression)"""
        gp = _gp(population_size=3, replacement="steady_state")
        state = _state(gp, [], [])
        gp.tell(_ev(), state, [Candidate(_e(t)) for t in ("X_0", "X_0", "X_1")], [ModelResult(["X_0"], 1.0)] * 3)
        assert [e.tokens for e in state.population] == [("X_0",), ("X_1",)]
        gp.tell(_ev(), state, [Candidate(_e("C"))], [ModelResult(["C"], 2.0)])
        assert [e.tokens for e in state.population] == [("X_0",), ("X_1",), ("C",)]


class TestRuns:
    @staticmethod
    def _dataset(budget):
        y = _X[:, 0] * 7 + np.sin(_X[:, 1] * 3)
        settings = Settings(refit={"enabled": False})  # slow, and not part of the search
        return Dataset(_X, _LIB, y=y, budget=budget, settings=settings, dataset_name="gp")

    def test_seed_decides_the_run(self):
        """The same seed gives the same run whatever NumPy's global state; another seed does not. (clause)"""

        def run(seed, global_seed):
            np.random.seed(global_seed)
            gp = GeneticProgramming(population_size=20, constants="evolve")  # fitting them takes longer
            return self._dataset(150).evaluate_approach(gp, num_experiments=1, initial_seed=seed, verbose=False)[0]

        first = _calls(run(1, 0))
        assert _calls(run(1, 5)) == first
        assert _calls(run(2, 0)) != first

    @pytest.mark.parametrize(
        "options",
        [{}, {"replacement": "steady_state", "p_crossover": 0.5, "p_point_mutation": 0.4}],
        ids=["generational", "steady-state"],
    )
    def test_extended_run_equals_a_full_one(self, tmp_path, options):
        """A run stopped by its budget and extended equals one with the larger budget. (clause)"""
        kwargs = {"num_experiments": 1, "initial_seed": 1, "verbose": False}

        def gp():
            return GeneticProgramming(population_size=20, constants="evolve", **options)

        full = self._dataset(200).evaluate_approach(gp(), **kwargs)[0]
        short = self._dataset(90).evaluate_approach(gp(), checkpoint_dir=tmp_path, keep_checkpoint=True, **kwargs)[0]
        extended = self._dataset(90).extend_run(gp(), short.checkpoint["path"], budget=200)[0]
        assert short.evaluation_calls == 90
        assert _calls(extended) == _calls(full)

    def test_solves_nguyen_1(self):
        """The defaults find x + x^2 + x^3 within 800 evaluations for each of three seeds. (clause)"""
        dataset = Nguyen().create_dataset("NG-1").replace(budget=800)
        results = dataset.evaluate_approach(GeneticProgramming(), num_experiments=3, initial_seed=0, verbose=False)
        assert [result.success for result in results] == [True] * 3
