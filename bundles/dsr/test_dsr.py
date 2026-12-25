"""Tests of the DSR bundle: what it writes and skips, how it learns and how runs repeat."""

import inspect
import json
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dsr import DSR

from SRToolkit.approaches import Approach
from SRToolkit.bundle import pack, read_manifest
from SRToolkit.dataset import Dataset
from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.ranking import RMSERanking
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils.expression_constraints import (
    ExpressionConstraint,
    MaxConstants,
    MaxSymbolCount,
    MaxTreeDepth,
    MaxTreeSize,
    NoNesting,
    RequiredVariables,
)
from SRToolkit.utils.types import CheckResult, ModelResult

_LIB = SymbolLibrary.from_symbol_list(["+", "*", "sin", "cos", "exp", "ln", "C"], num_variables=2)


class NoCosine(ExpressionConstraint):
    """A custom constraint, which DSR does not know."""

    def pre_check(self, expr):
        return CheckResult("cos" not in expr.tokens)


class PenalisedRMSE(RMSERanking):
    """A custom ranking, whose error is not the RMSE."""


class NoExp(ExpressionConstraint):
    """Another custom constraint, used as a hint."""

    def pre_check(self, expr):
        return CheckResult("exp" not in expr.tokens)


def _start(library=_LIB, required=(), hints=(), seed=0, zero_network=False, **options):
    X = np.random.default_rng(0).random((20, len(library.get_symbols_of_type("var")))) + 0.5
    evaluator = Evaluator(
        X, X[:, 0], symbol_library=library, seed=0, required_constraints=required, advisory_constraints=hints
    )
    dsr = DSR(**{"batch_size": 500, **options})
    # The dataset passes the limits of the evaluator's settings as constraints too.
    dsr.adapt(X, BackgroundKnowledge(library, constraints=hints), evaluator.required_constraints)
    state = dsr.start(evaluator, seed)
    if zero_network:  # the network then has no preference of its own
        for parameter in state.network.parameters():
            torch.nn.init.zeros_(parameter)
    return dsr, evaluator, state


def _sample(*args, **options):
    dsr, evaluator, state = _start(*args, **options)
    return [candidate.expr for candidate in dsr.ask(evaluator, state)]


def _num_symbols(expr):
    return sum(token not in "()" for token in expr.tokens)


def _nodes(node, parent=None, sibling=None):
    """Yield the symbol, parent and left sibling of every node, in prefix order."""
    yield node.symbol, parent, sibling
    if node.left is not None:
        yield from _nodes(node.left, node.symbol)
    if node.right is not None:
        yield from _nodes(node.right, node.symbol, node.left.symbol)


class TestOptions:
    @pytest.mark.parametrize(
        "options",
        [
            {"batch_size": 0},
            {"epsilon": 0},
            {"epsilon": 1.1},
            {"learning_rate": 0},
            {"entropy_weight": -1},
            {"entropy_gamma": 0},
            {"hidden_size": 0},
            {"max_length": 0},
            {"max_constants": -1},
            {"soft_length": (10, 0)},
            {"soft_length": "short"},
        ],
        ids=lambda options: next(iter(options)),
    )
    def test_invalid_options_raise(self, options):
        """The message names the option. (clause)"""
        with pytest.raises(ValueError, match=next(iter(options))):
            DSR(**options)

    def test_dict_round_trip_keeps_every_option(self):
        """A saved approach is rebuilt with the same options. (clause)"""
        options = {
            "batch_size": 50,
            "epsilon": 0.2,
            "learning_rate": 0.01,
            "entropy_weight": 0.1,
            "entropy_gamma": 0.9,
            "hidden_size": 8,
            "max_length": 20,
            "max_constants": 2,
            "use_advisory": False,
            "avoid_redundant": False,
            "soft_length": (7, 3),
            "uniform_arity": False,
            "name": "small",
        }
        assert set(options) == set(inspect.signature(DSR).parameters)  # none is forgotten here
        rebuilt = Approach.from_dict(json.loads(json.dumps(DSR(**options).to_dict())))
        assert {name: getattr(rebuilt, name) for name in options} == options


class TestConstraints:
    @pytest.mark.parametrize(
        "constraint",
        [
            MaxConstants(1),
            MaxSymbolCount(["+", "*"], 2),
            MaxTreeDepth(4),
            MaxTreeSize(7),
            NoNesting(["sin", "cos"]),
            RequiredVariables(),
            RequiredVariables(["X_1"]),
        ],
        ids=lambda constraint: type(constraint).__name__,
    )
    @pytest.mark.parametrize("role", ["required", "hints"])
    def test_known_constraints_hold_while_writing(self, constraint, role):
        """No expression breaks them; without the constraint, some do. (clause)"""
        constraint.setup(_LIB)
        assert all(constraint.pre_check(expr).passed for expr in _sample(**{role: [constraint]}))
        assert not all(constraint.pre_check(expr).passed for expr in _sample())

    def test_room_for_required_variables(self):
        """With a tight length, space is kept for the variables that are still missing. (regression)"""
        library = SymbolLibrary.from_symbol_list(["+", "sin", "C"], num_variables=4)
        constraint = RequiredVariables()
        constraint.setup(library)
        assert all(constraint.pre_check(expr).passed for expr in _sample(library, [constraint, MaxTreeSize(8)]))

    def test_hints_can_be_turned_off(self):
        """``use_advisory=False`` ignores the hints, not the required constraints. (clause)"""
        hint, required = NoNesting(["sin", "cos"]), MaxTreeSize(9)
        for constraint in (hint, required):
            constraint.setup(_LIB)
        exprs = _sample(required=[required], hints=[hint], use_advisory=False)
        assert not all(hint.pre_check(expr).passed for expr in exprs)
        assert all(required.pre_check(expr).passed for expr in exprs)

    @pytest.mark.parametrize(
        "required, options, length, constants",
        [
            ([MaxConstants(12)], {}, 64, 12),
            ([MaxTreeSize(30), MaxTreeSize(40)], {}, 30, 8),
            ([MaxTreeSize(90)], {}, 90, 8),
            ([RequiredVariables(max_size=20)], {}, 20, 8),
            ([MaxTreeSize(30), MaxConstants(5)], {"max_length": 20, "max_constants": 3}, 20, 3),
            ([MaxTreeSize(30), MaxConstants(5)], {"max_length": 50, "max_constants": 9}, 30, 5),
        ],
        ids=["fallback-length", "two-limits", "above-fallback", "required-variables", "own-smaller", "task-smaller"],
    )
    def test_limits_come_from_the_task(self, required, options, length, constants):
        """The smaller of the task's limit and the option holds, and is reached. (clause)"""
        # Only long expressions are likely, and only operators and constants if the limits allow them.
        library = SymbolLibrary.from_symbol_list(["+", "C"], num_variables=1)
        exprs = _sample(library, required, soft_length=(length, 0.1), avoid_redundant=False, **options)
        # Trees of operators have an odd number of symbols.
        assert max(map(_num_symbols, exprs)) == length - (length % 2 == 0)
        assert max(expr.tokens.count("C") for expr in exprs) == constants

    @pytest.mark.parametrize("avoid", [True, False])
    def test_redundant_symbols(self, avoid):
        """Left out unless turned off; inverses come from the library, custom ones too. (clause)"""
        library = SymbolLibrary.from_symbol_list(["+", "exp", "ln", "pi", "C"], num_variables=1)
        library.add_symbol("f", "fn", 5, "f({})", extras={"inverse": "g"})
        library.add_symbol("g", "fn", 5, "g({})")
        found = set()
        for expr in _sample(library, avoid_redundant=avoid, soft_length=None, batch_size=2000):
            nodes = list(_nodes(expr.tree))
            found |= {(parent, symbol) for symbol, parent, _ in nodes}
            found |= {"C+C" for symbol, _, sibling in nodes if symbol == sibling == "C"}
            found |= {"no variable"} if "X_0" not in expr.tokens else set()
        redundant = {("exp", "ln"), ("ln", "exp"), ("g", "f"), ("exp", "C"), ("f", "C"), "C+C", "no variable"}
        assert found & redundant == (set() if avoid else redundant)
        assert {("f", "g"), ("exp", "pi")} <= found  # only g undoes f, and pi is not a free constant

    def test_redundant_symbols_give_way_to_constraints(self):
        """If only redundant symbols are left, they are written rather than breaking a constraint. (regression)"""
        library = SymbolLibrary.from_symbol_list(["+", "*", "sin", "C"], num_variables=1)
        dsr, evaluator, state = _start(library, [MaxSymbolCount(["X_0"], 1), MaxTreeSize(10)])
        assert "rejected" not in {candidate.skip for candidate in dsr.ask(evaluator, state)}

    def test_no_symbol_left(self):
        """Where the constraints exclude everything, only the length holds and the evaluator rejects. (detail)"""
        library = SymbolLibrary.from_symbol_list(["sin"], num_variables=2)
        dsr, evaluator, state = _start(library, [RequiredVariables()], batch_size=20, max_length=5)
        candidates = dsr.ask(evaluator, state)
        assert {candidate.skip for candidate in candidates} == {"rejected"}
        assert max(_num_symbols(candidate.expr) for candidate in candidates) <= 5


class TestPreferences:
    def test_soft_length_moves_the_lengths(self):
        """Expressions end at the given length or a few symbols later, when their operands are complete. (clause)"""
        for length in (5, 20):
            lengths = [_num_symbols(expr) for expr in _sample(soft_length=(length, 0.5))]
            assert length <= np.mean(lengths) <= length + 8
            assert np.mean([number < length for number in lengths]) < 0.05

    @pytest.mark.parametrize("limit, length", [(5, 2.5), (64, 10)])
    def test_default_soft_length_follows_the_limit(self, limit, length):
        """The default aims for 10 symbols, or half of a small limit. (clause)"""
        exprs = _sample(required=[MaxTreeSize(limit)])
        expected = _sample(required=[MaxTreeSize(limit)], soft_length=(length, 5))
        assert [expr.tokens for expr in exprs] == [expr.tokens for expr in expected]

    @pytest.mark.parametrize("uniform, expected", [(True, [1 / 3, 1 / 3, 1 / 3]), (False, [1 / 6, 3 / 6, 2 / 6])])
    def test_uniform_arity(self, uniform, expected):
        """The first symbol is an operator, function or operand equally often, or any symbol is. (clause)"""
        library = SymbolLibrary.from_symbol_list(["+", "sin", "cos", "exp"], num_variables=2, const_symbol=None)
        exprs = _sample(library, uniform_arity=uniform, soft_length=None, zero_network=True, batch_size=3000)
        counts = Counter(library[expr.tree.symbol].type for expr in exprs)
        # The standard deviation of a share is about 0.01.
        assert [counts[kind] / 3000 for kind in ("op", "fn", "var")] == pytest.approx(expected, abs=0.04)


class TestAsk:
    def test_network_sees_parents_and_siblings(self):
        """Its inputs are the parent and left sibling of each symbol in the finished tree. (clause)"""
        dsr, evaluator, state = _start()
        names = [*dsr._symbols, None]
        for i, candidate in enumerate(dsr.ask(evaluator, state)):
            batch, length = state.batch, state.batch.lengths[i]
            rows = (batch.symbols[i, :length], batch.parents[i, :length], batch.siblings[i, :length])
            assert [tuple(names[k] for k in node) for node in zip(*rows)] == list(_nodes(candidate.expr.tree))

    def test_skips(self):
        """Repeats and expressions that fail a custom constraint are skipped, but not for a custom hint. (clause)"""
        dsr, evaluator, state = _start(required=[NoCosine()], hints=[NoExp()], max_length=3, soft_length=None)
        evaluator.evaluate_expr(["X_0"])
        candidates = dsr.ask(evaluator, state)
        assert len(candidates) == 500
        seen = {("X_0",)}
        for candidate in candidates:
            tokens = candidate.expr.tokens
            expected = "evaluated" if tokens in seen else "rejected" if "cos" in tokens else None
            assert candidate.skip == expected
            if expected is None:
                seen.add(tokens)
        assert {candidate.skip for candidate in candidates} == {None, "evaluated", "rejected"}

    def test_seed_and_saved_state(self):
        """A seed fixes the samples, a saved state continues them, and PyTorch's state is untouched. (clause)"""
        before = torch.get_rng_state()
        dsr, evaluator, state = _start(seed=1)
        first = [candidate.expr.tokens for candidate in dsr.ask(evaluator, state)]
        restored = dsr.load_search_state(dsr.dump_search_state(state))
        second, resumed = ([c.expr.tokens for c in dsr.ask(evaluator, s)] for s in (state, restored))
        assert torch.equal(torch.get_rng_state(), before)
        assert first == [expr.tokens for expr in _sample(seed=np.int64(1))] != [expr.tokens for expr in _sample(seed=2)]
        assert first != second == resumed
        unseeded = [[expr.tokens for expr in _sample(seed=None)] for _ in range(2)]
        assert unseeded[0] != unseeded[1]


class TestTell:
    @staticmethod
    def _loss(network, batch, rewards, epsilon, entropy_weight, entropy_gamma):
        """The loss of the paper, one expression and one symbol at a time."""
        kept = sorted(rewards, reverse=True)[: round(epsilon * len(rewards))]
        rows = [i for i, reward in enumerate(rewards) if reward >= kept[-1]]
        total = 0
        for i in rows:
            logits = network(torch.tensor(batch.parents[i : i + 1]), torch.tensor(batch.siblings[i : i + 1]))[0][0]
            for t in range(batch.lengths[i]):
                allowed = np.flatnonzero(np.isfinite(batch.priors[i, t]))
                scores = logits[t][allowed] + torch.tensor(batch.priors[i, t][allowed])
                p = torch.exp(scores) / torch.exp(scores).sum()
                chosen = list(allowed).index(batch.symbols[i, t])
                total = total - (rewards[i] - kept[-1]) * torch.log(p[chosen])
                total = total + entropy_weight * entropy_gamma**t * (p * torch.log(p)).sum()
        return total / len(rows)

    @pytest.mark.parametrize("ranking", [RMSERanking(), PenalisedRMSE()], ids=["rmse", "custom"])
    def test_training_steps(self, ranking):
        """The best share trains with the paper's loss, on the NRMSE or a custom ranking's error. (clause)"""
        options = {"epsilon": 0.2, "entropy_weight": 0.5, "entropy_gamma": 0.8}
        dsr, evaluator, state = _start(batch_size=20, learning_rate=0.01, max_length=3, **options)
        network = deepcopy(state.network)
        optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
        custom = type(ranking) is PenalisedRMSE
        for seed in range(2):
            candidates, batch = dsr.ask(evaluator, state), state.batch
            assert "evaluated" in {candidate.skip for candidate in candidates}  # repeats count again
            # The first three get the reward 0: no result, a failed model and an infinite error.
            errors = np.append([0, 0, np.inf], np.random.default_rng(seed).random(17) * 3 - 1.5 * custom)
            metric = {id(candidate.expr): 123.0 if custom else e for candidate, e in zip(candidates, errors)}
            stub = SimpleNamespace(ranking=ranking, get_metric=lambda expr, name: {"nrmse": metric[id(expr)]}[name])
            results = [None, ModelResult(["C"], 0.0, status="undefined")]
            results += [ModelResult(["C"], e if custom else 123.0) for e in errors[2:]]
            dsr.tell(stub, state, candidates, results)

            optimizer.zero_grad()
            # Below 0, the reward goes on rising, from 1 towards 2.
            rewards = [0.0, 0.0, *(1 / (1 + e) if e >= 0 else 1 - e / (1 - e) for e in errors[2:])]
            self._loss(network, batch, rewards, **options).backward()
            optimizer.step()
            for expected, parameter in zip(network.parameters(), state.network.parameters()):
                # A step changes a weight by about 0.01; Adam magnifies rounding where a gradient is almost 0.
                assert torch.allclose(parameter, expected, atol=1e-4)

    def test_learns_what_scores_well(self):
        """A symbol that lowers the error is used more. (clause)"""
        dsr, evaluator, state = _start(batch_size=100, learning_rate=0.02)
        uses = []
        for _ in range(25):
            candidates = dsr.ask(evaluator, state)
            uses.append([candidate.expr.tokens.count("exp") for candidate in candidates])
            errors = {id(candidate.expr): 20 / (1 + n) for candidate, n in zip(candidates, uses[-1])}
            stub = SimpleNamespace(ranking=RMSERanking(), get_metric=lambda expr, name: errors[id(expr)])
            dsr.tell(stub, state, candidates, [ModelResult(["C"], 7.0)] * 100)
        # Without learning, it stays at about 1 per expression.
        assert np.mean(uses[0]) < 1.5 and np.mean(uses[12:]) > 4


class TestRuns:
    @staticmethod
    def _dataset(budget):
        X = np.random.default_rng(0).uniform(-1, 1, (20, 1))
        library = SymbolLibrary.from_symbol_list(["+", "*", "sin", "C"], num_variables=1)
        dataset = Dataset(X, y=(X + np.sin(X * X))[:, 0], symbol_library=library, budget=budget, max_constants=2)
        return dataset.replace(settings=dataset.settings.replace(refit={"enabled": False}))

    def test_resumed_run_equals_uninterrupted(self, tmp_path):
        """A run stopped by its budget and extended gives the same models as one with the larger budget. (implied)"""
        kwargs = {"initial_seed": 0, "verbose": False}
        dsr = DSR(batch_size=20, learning_rate=0.01, soft_length=(6, 2))
        full = self._dataset(100).evaluate_approach(dsr, **kwargs)[0]
        short = self._dataset(50).evaluate_approach(dsr, checkpoint_dir=tmp_path, keep_checkpoint=True, **kwargs)[0]
        extended = self._dataset(50).extend_run(dsr, short.checkpoint["path"], budget=100)[0]
        assert short.evaluation_calls == 50
        models = [[(model.expr, model.error) for model in run.all_models] for run in (full, extended)]
        assert len(models[0]) == 100 and models[0] == models[1]

    def test_solves_a_small_problem(self):
        """It finds x + sin(x^2) for each of three seeds, without reading the targets. (implied)"""
        dsr = DSR(batch_size=100, learning_rate=0.01, soft_length=(6, 2))
        results = self._dataset(3000).evaluate_approach(dsr, num_experiments=3, initial_seed=0, verbose=False)
        assert [result.success for result in results] == [True] * 3
        assert not any(result.targets_accessed for result in results)


def test_errors_before_a_run():
    """``start`` needs ``adapt``, which needs a variable. (clause)"""
    with pytest.raises(RuntimeError, match="adapt"):
        DSR().start(None)
    library = SymbolLibrary.from_symbol_list(["+", "C"], num_variables=0)
    with pytest.raises(ValueError, match="no variables"):
        DSR().adapt(np.empty((5, 0)), BackgroundKnowledge(library), [])


def test_bundle_can_be_packed(tmp_path):
    """The approach is one file that packs into a bundle. (implied)"""
    pack([inspect.getfile(DSR)], tmp_path / "dsr.srtk", "dsr", "0.1.0", python_deps=["torch>=2.0"])
    assert read_manifest(tmp_path / "dsr.srtk").name == "dsr"
