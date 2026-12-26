"""Tests of the DSR bundle: what it writes and skips, how it learns and how runs repeat."""

import inspect
import json
import zipfile
from collections import Counter
from copy import deepcopy
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dsr import DSR

from SRToolkit.approaches import Approach, GeneticProgramming
from SRToolkit.dataset import Dataset
from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.ranking import RMSERanking
from SRToolkit.utils import Grammar, Rule, SymbolLibrary, units
from SRToolkit.utils.expression_constraints import (
    ConsistentUnits,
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
    """Another custom constraint, used as an advisory one."""

    def pre_check(self, expr):
        return CheckResult("exp" not in expr.tokens)


class NoExpWhileWriting(NoExp):
    """A custom constraint that can judge unfinished expressions."""

    def partial_check(self, partial):
        return CheckResult(partial.count("exp") == 0)


class NoX1WhileWriting(ExpressionConstraint):
    """A custom constraint that contradicts ``RequiredVariables``."""

    def pre_check(self, expr):
        return CheckResult("X_1" not in expr.tokens)

    def partial_check(self, partial):
        return CheckResult(partial.count("X_1") == 0)


def _start(library=_LIB, required=(), hints=(), seed=0, zero_network=False, **options):
    X = np.random.default_rng(0).random((20, len(library.get_symbols_of_type("var")))) + 0.5
    evaluator = Evaluator(
        X, X[:, 0], symbol_library=library, seed=0, required_constraints=required or (), advisory_constraints=hints
    )
    dsr = DSR(**{"batch_size": 500, **options})
    # The dataset passes the limits of the evaluator's settings as constraints too; ``None`` leaves them out.
    constraints = [] if required is None else evaluator.required_constraints
    dsr.adapt(X, BackgroundKnowledge(library, constraints=hints), constraints)
    state = dsr.start(evaluator, seed)
    if zero_network:  # the network then has no preference of its own
        for parameter in state.network.parameters():
            torch.nn.init.zeros_(parameter)
    return dsr, evaluator, state


def _tell(dsr, evaluator, state, candidates, errors):
    """Pass on the errors of a custom ranking; ``None`` is an expression without a result."""
    stub = SimpleNamespace(ranking=PenalisedRMSE(), stored_tokens=evaluator.stored_tokens)
    dsr.tell(stub, state, candidates, [None if e is None else ModelResult(["C"], e) for e in errors])


def _weights(state):
    return [parameter.detach().clone() for parameter in state.network.parameters()]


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
            {"generations": 0},
            {"training": "ppo"},
            {"gp": GeneticProgramming(constants="evolve")},
            {"gp": GeneticProgramming(elites=5), "batch_size": 5},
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
            "generations": 3,
            "training": "policy_gradient",
            "name": "small",
        }
        assert {*options, "gp"} == set(inspect.signature(DSR).parameters)  # none is forgotten here
        saved = DSR(**options, gp=GeneticProgramming(init_depth=(2, 4))).to_dict()
        rebuilt = Approach.from_dict(json.loads(json.dumps(saved)))
        assert type(rebuilt.gp) is GeneticProgramming and rebuilt.gp.init_depth == (2, 4)
        assert {name: getattr(rebuilt, name) for name in options} == options
        assert Approach.from_dict(DSR().to_dict()).gp is None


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
            NoExpWhileWriting(),
        ],
        ids=lambda constraint: type(constraint).__name__,
    )
    @pytest.mark.parametrize("role", ["required", "hints"])
    def test_constraints_hold_while_writing(self, constraint, role):
        """No expression breaks them; without the constraint, some do. (clause)"""
        constraint.setup(_LIB)
        assert all(constraint.pre_check(expr).passed for expr in _sample(**{role: [constraint]}))
        assert not all(constraint.pre_check(expr).passed for expr in _sample())

    def test_units_hold_while_writing(self):
        """Units guide the writing; with one product, a fitting symbol is always left. (clause)"""
        library = SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)
        constraint = ConsistentUnits({"X_0": units.m, "X_1": units.Unit()}, target_unit=units.m)
        constraint.setup(library)
        one_product = MaxSymbolCount(["*"], 1)
        assert all(constraint.pre_check(expr).passed for expr in _sample(library, [constraint, one_product]))
        assert not all(constraint.pre_check(expr).passed for expr in _sample(library, [one_product]))

    @pytest.mark.parametrize(
        "num_variables, required, hints",
        [
            (5, MaxTreeDepth(3), [RequiredVariables()]),
            (4, RequiredVariables(), [MaxTreeSize(5)]),  # four variables need 7 symbols
            (4, RequiredVariables(), [NoNesting(["sin"]), MaxTreeSize(5)]),
            (2, RequiredVariables(), [NoX1WhileWriting()]),
            (2, NoX1WhileWriting(), [RequiredVariables()]),
        ],
        ids=["built-in", "length", "one-of-two", "custom-advisory", "custom-required"],
    )
    def test_hints_give_way_to_required_constraints(self, num_variables, required, hints):
        """Only the last advisory constraint, which cannot be met, is broken, never the required one. (clause)"""
        library = SymbolLibrary.from_symbol_list(["+", "sin", "C"], num_variables=num_variables)
        dsr, evaluator, state = _start(library, [required], hints, batch_size=50)
        candidates = dsr.ask(evaluator, state)
        assert "rejected" not in {candidate.skip for candidate in candidates}
        for hint in hints[:-1]:
            hint.setup(library)
            assert all(hint.pre_check(candidate.expr).passed for candidate in candidates)

    @pytest.mark.parametrize("role, size", [("required", 8), ("hints", 9)])
    def test_room_for_required_variables(self, role, size):
        """Under a tight length limit, space is kept for the variables that are still missing. (regression)"""
        library = SymbolLibrary.from_symbol_list(["+", "sin", "C"], num_variables=4)
        constraints = {"required": [RequiredVariables()], "hints": []}
        constraints[role].append(MaxTreeSize(size))
        exprs = _sample(library, **constraints)
        assert all({"X_0", "X_1", "X_2", "X_3"} <= set(expr.tokens) for expr in exprs)
        assert max(map(_num_symbols, exprs)) <= size

    def test_hints_can_be_turned_off(self):
        """``use_advisory=False`` ignores the advisory constraints, not the required ones. (clause)"""
        hint, required = NoNesting(["sin", "cos"]), MaxTreeSize(9)
        for constraint in (hint, required):
            constraint.setup(_LIB)
        exprs = _sample(required=[required], hints=[hint], use_advisory=False)
        assert not all(hint.pre_check(expr).passed for expr in exprs)
        assert all(required.pre_check(expr).passed for expr in exprs)

    @pytest.mark.parametrize(
        "required, options, length, constants",
        [
            (None, {}, 64, 8),
            ([MaxConstants(12)], {}, 64, 12),
            ([MaxTreeSize(30), MaxTreeSize(40)], {}, 30, 8),
            ([MaxTreeSize(90)], {}, 90, 8),
            ([RequiredVariables(max_size=20)], {}, 20, 8),
            ([MaxTreeSize(30), MaxConstants(5)], {"max_length": 20, "max_constants": 3}, 20, 3),
            ([MaxTreeSize(30), MaxConstants(5)], {"max_length": 50, "max_constants": 9}, 30, 5),
        ],
        ids=[
            "no-limits",
            "fallback-length",
            "two-limits",
            "above-fallback",
            "required-variables",
            "own-smaller",
            "task-smaller",
        ],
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

    @pytest.mark.parametrize("role", ["required", "hints"])
    def test_redundant_symbols_give_way_to_constraints(self, role):
        """If only redundant symbols are left, they are written rather than breaking a constraint. (regression)"""
        library = SymbolLibrary.from_symbol_list(["+", "*", "sin", "C"], num_variables=1)
        exprs = _sample(library, **{role: [MaxSymbolCount(["X_0"], 1), MaxTreeSize(10)]})
        assert all(expr.tokens.count("X_0") <= 1 and _num_symbols(expr) <= 10 for expr in exprs)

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
        """Repeats and expressions that fail a custom constraint are skipped, but not for an advisory one. (clause)"""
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
        assert any("exp" in tokens for tokens in seen)

    def test_only_the_current_task_matters(self):
        """Neither an earlier task nor the reference grammar changes what is written. (clause)"""
        dsr, evaluator, _ = _start()
        reused = DSR(batch_size=500)
        library, limit = SymbolLibrary.from_symbol_list(["+", "tan"], num_variables=3), MaxTreeSize(3)
        limit.setup(library)
        reused.adapt(np.ones((5, 3)), BackgroundKnowledge(library, constraints=[RequiredVariables(["X_2"])]), [limit])
        grammar = Grammar(Rule.from_line("E -> 'X_0' [1.0]"), start="E")
        knowledge = BackgroundKnowledge(_LIB, reference_grammar=grammar)
        reused.adapt(np.ones((5, 2)), knowledge, evaluator.required_constraints)
        batches = [
            [candidate.expr.tokens for candidate in approach.ask(evaluator, approach.start(evaluator, 0))]
            for approach in (dsr, reused)
        ]
        assert batches[0] == batches[1]

    def test_seed_and_saved_state(self):
        """A seed fixes the samples, a saved state continues them, and PyTorch's state is untouched. (clause)"""
        before = torch.get_rng_state()
        dsr, evaluator, state = _start(seed=1)
        candidates = dsr.ask(evaluator, state)
        first = [candidate.expr.tokens for candidate in candidates]
        _tell(dsr, evaluator, state, candidates, range(500))
        restored = dsr.load_search_state(dsr.dump_search_state(state))
        second, resumed = ([c.expr.tokens for c in dsr.ask(evaluator, s)] for s in (state, restored))
        assert torch.equal(torch.get_rng_state(), before)
        assert first == [expr.tokens for expr in _sample(seed=np.int64(1))] != [expr.tokens for expr in _sample(seed=2)]
        assert first != second == resumed
        unseeded = [[expr.tokens for expr in _sample(seed=None)] for _ in range(2)]
        assert unseeded[0] != unseeded[1]


class TestTell:
    @staticmethod
    def _loss(network, batch, weights, entropy_weight, entropy_gamma):
        """The loss of the papers, one expression and one symbol at a time; ``weights`` are by row."""
        total = 0
        for i, weight in weights.items():
            logits = network(torch.tensor(batch.parents[i : i + 1]), torch.tensor(batch.siblings[i : i + 1]))[0][0]
            for t in range(batch.lengths[i]):
                allowed = np.flatnonzero(np.isfinite(batch.priors[i, t]))
                scores = logits[t][allowed] + torch.tensor(batch.priors[i, t][allowed])
                p = torch.exp(scores) / torch.exp(scores).sum()
                chosen = list(allowed).index(batch.symbols[i, t])
                total = total - weight * torch.log(p[chosen])
                total = total + entropy_weight * entropy_gamma**t * (p * torch.log(p)).sum()
        return total / len(weights)

    @staticmethod
    def _policy_gradient(rewards, epsilon):
        """The weights of the best share: how far they are above the worst of it."""
        kept = sorted(rewards, reverse=True)[: ceil(epsilon * len(rewards))]
        return {i: reward - kept[-1] for i, reward in enumerate(rewards) if reward >= kept[-1]}

    @pytest.mark.parametrize("ranking", [RMSERanking(), PenalisedRMSE()], ids=["rmse", "custom"])
    def test_training_steps(self, ranking):
        """The best share trains with the paper's loss, on the NRMSE or a custom ranking's error. (clause)"""
        options = {"entropy_weight": 0.5, "entropy_gamma": 0.8}
        dsr, evaluator, state = _start(batch_size=20, epsilon=0.2, learning_rate=0.01, max_length=3, **options)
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
            self._loss(network, batch, self._policy_gradient(rewards, 0.2), **options).backward()
            optimizer.step()
            for expected, parameter in zip(network.parameters(), state.network.parameters()):
                # A step changes a weight by about 0.01; Adam magnifies rounding where a gradient is almost 0.
                assert torch.allclose(parameter, expected, atol=1e-4)

    @pytest.mark.parametrize(
        "gp, training",
        [
            (None, "policy_gradient"),
            (None, "priority_queue"),
            (GeneticProgramming(p_crossover=0.5, p_random=0.5, p_subtree_mutation=0), "policy_gradient"),
            (GeneticProgramming(p_crossover=0.5, p_random=0.5, p_subtree_mutation=0), "auto"),  # the queue
        ],
        ids=["alone-gradient", "alone-queue", "gp-gradient", "gp-auto"],
    )
    def test_trains_on_the_best_of_the_run_or_batch(self, training, gp):
        """The policy gradient uses the batch and GP's 50 best, the queue draws from the run's 10 best. (clause)"""
        options = {"entropy_weight": 0.5, "entropy_gamma": 0.8}
        dsr, evaluator, state = _start(
            batch_size=60, epsilon=0.5, learning_rate=0.01, gp=gp, generations=2, training=training, **options
        )
        network = deepcopy(state.network)
        optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
        rng, queue, unwritable = np.random.default_rng(0), {}, 0
        for _ in range(2):
            written, from_gp = [], {}
            for step in range(1 if gp is None else 3):
                candidates = dsr.ask(evaluator, state)
                errors = {candidate.expr.tokens: rng.random() * 3 for candidate in candidates}
                # With GP, the task ranks by RMSE, so the NRMSE counts instead of the result's own error.
                stub = SimpleNamespace(
                    ranking=PenalisedRMSE() if gp is None else RMSERanking(),
                    stored_tokens=evaluator.stored_tokens,
                    get_metric=lambda expr, name, errors=errors: {"nrmse": errors[expr.tokens]}[name],
                )
                results = [ModelResult(["C"], errors[c.expr.tokens] if gp is None else 123.0) for c in candidates]
                for candidate in candidates:
                    prefix = candidate.expr.tree.to_list(_LIB, notation="prefix")
                    symbols, reward = tuple(map(dsr._symbols.index, prefix)), 1 / (1 + errors[candidate.expr.tokens])
                    if step == 0:
                        written.append((symbols, reward))
                    else:
                        from_gp[symbols] = reward
                before = _weights(state)
                generator = torch.Generator()
                generator.set_state(state.generator.get_state())
                dsr.tell(stub, state, candidates, results)
                trained = not all(map(torch.equal, before, state.network.parameters()))
                assert trained == (step == (0 if gp is None else 2))

            assert gp is None or len(from_gp) > 50
            found = [*written, *sorted(from_gp.items(), key=lambda item: -item[1])[:50]]
            batch = dsr._replay([symbols for symbols, _ in found])
            rows = [
                i
                for i, (symbols, _) in enumerate(found)
                if np.isfinite(batch.priors[i, range(len(symbols)), symbols]).all()
            ]
            unwritable += len(found) - len(rows)
            weights = self._policy_gradient([found[i][1] for i in rows], 0.5)
            weights = {rows[i]: weight for i, weight in weights.items()}
            if training != "policy_gradient":
                queue.update(found[i] for i in rows)
                queue = dict(sorted(queue.items(), key=lambda item: -item[1])[:10])
                drawn = list(queue)[torch.randint(10, (1,), generator=generator)]
                loss = self._loss(network, dsr._replay([drawn]), {0: 200}, 0, 1)
                loss = loss + self._loss(network, batch, dict.fromkeys(weights, 0), **options)  # only the entropy
            else:
                loss = self._loss(network, batch, weights, **options)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            for expected, parameter in zip(network.parameters(), state.network.parameters()):
                assert torch.allclose(parameter, expected, atol=1e-3)
        assert (unwritable > 0) == (gp is not None)  # GP made some that the network cannot write

    @pytest.mark.parametrize("training", ["policy_gradient", "priority_queue"])
    def test_unwritable_expressions_do_not_train(self, training):
        """The errors of GP's expressions that the network cannot write do not change the next batch. (clause)"""
        gp = GeneticProgramming(p_crossover=0, p_subtree_mutation=0, p_random=1, elites=0)

        def next_batch(exp_error, seed_of_others):
            # All 50 expressions of GP count as its 50 best, so their order does not matter.
            dsr, evaluator, state = _start(
                hints=[NoExpWhileWriting()], batch_size=50, learning_rate=0.1, gp=gp, generations=1, training=training
            )
            rng = np.random.default_rng(seed_of_others)
            for _ in range(2):
                candidates = dsr.ask(evaluator, state)
                has_exp = ["exp" in candidate.expr.tokens for candidate in candidates]
                _tell(dsr, evaluator, state, candidates, np.where(has_exp, exp_error, rng.random(50)))
            assert any(has_exp)
            return [candidate.expr.tokens for candidate in dsr.ask(evaluator, state)]

        assert next_batch(0, 0) == next_batch(1000, 0) != next_batch(0, 1)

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

    @pytest.mark.parametrize("batch_size, learns", [(20, False), (21, True)])
    def test_smallest_batch_that_learns(self, batch_size, learns):
        """The worst of the best 5% is only the baseline, so 20 expressions teach nothing. (boundary)"""
        dsr, evaluator, state = _start(batch_size=batch_size, epsilon=0.05, entropy_weight=0)
        before = _weights(state)
        _tell(dsr, evaluator, state, dsr.ask(evaluator, state), range(batch_size))
        assert learns != all(map(torch.equal, before, _weights(state)))

    @pytest.mark.parametrize(
        "gp, training, trains",
        [
            (None, "priority_queue", False),
            (GeneticProgramming(p_crossover=0, p_subtree_mutation=0, p_random=1), "priority_queue", False),
            (None, "policy_gradient", True),
        ],
        ids=["queue", "queue-only-unwritable", "gradient"],
    )
    def test_nothing_to_learn_from(self, gp, training, trains):
        """Without a valid result to learn from, the queue does not train; the gradient keeps the entropy. (detail)"""
        dsr, evaluator, state = _start(
            hints=[NoExpWhileWriting()], batch_size=50, gp=gp, generations=1, training=training
        )
        before = _weights(state)
        for _ in range(1 if gp is None else 2):
            candidates = dsr.ask(evaluator, state)
            # Only GP can write exp.
            errors = [1.0 if "exp" in candidate.expr.tokens else None for candidate in candidates]
            _tell(dsr, evaluator, state, candidates, errors)
        assert (1.0 in errors) == (gp is not None)
        assert trains != all(map(torch.equal, before, _weights(state)))


class TestGP:
    @pytest.mark.parametrize("replacement, size", [("generational", 30), ("steady_state", 1)])
    def test_gp_continues_from_each_batch(self, replacement, size):
        """Batches, not ``init``, start GP for ``generations`` steps; the given GP stays as is. (clause)"""
        gp = GeneticProgramming(
            init="full",
            p_crossover=0,
            p_subtree_mutation=0,
            population_size=7,
            elites=0,
            replacement=replacement,
        )
        dsr, evaluator, state = _start(required=[MaxTreeSize(12)], batch_size=30, gp=gp, generations=2)
        stub = SimpleNamespace(ranking=PenalisedRMSE(), stored_tokens=evaluator.stored_tokens)
        batches = []
        for step in range(6):
            candidates = dsr.ask(evaluator, state)
            tokens = {candidate.expr.tokens for candidate in candidates}
            if step % 3 == 0:
                batches.append(tokens)
            assert len(candidates) == (30 if step % 3 == 0 else size)
            assert tokens <= batches[-1]  # this GP only copies
            dsr.tell(stub, state, candidates, [ModelResult(["C"], 1.0)] * len(candidates))
        assert batches[0] != batches[1]
        assert gp.population_size == 7 and gp.max_length is None

    @pytest.mark.parametrize(
        "own, options, expected",
        [
            ({}, {"max_length": 9}, 9),
            ({"max_length": 20}, {"max_length": 9}, 9),
            ({"max_length": 5}, {"max_length": 9}, 5),
            ({}, {"required": [MaxTreeSize(9)]}, 9),
            ({}, {"hints": [MaxTreeSize(9)], "max_length": 15}, 15),
            ({"init": "full", "init_depth": (4, 6)}, {"max_length": 3}, 3),
        ],
        ids=["option", "option-smaller", "own-smaller", "required", "advisory", "deep-init"],
    )
    def test_gp_follows_the_maximum_length(self, own, options, expected):
        """GP keeps to the smaller of its own limit and that of DSR, but not to an advisory one. (clause)"""
        gp = GeneticProgramming(p_crossover=0, p_subtree_mutation=0, p_random=1, **own)
        dsr, evaluator, state = _start(gp=gp, batch_size=300, **options)
        dsr.tell(evaluator, state, dsr.ask(evaluator, state), [None] * 300)
        lengths = [_num_symbols(candidate.expr) for candidate in dsr.ask(evaluator, state)]
        assert expected - 1 <= max(lengths) <= expected

    def test_gp_follows_only_required_constraints(self):
        """Advisory constraints and ``max_constants`` limit the network, required constraints also GP. (clause)"""
        gp = GeneticProgramming(p_crossover=0, p_subtree_mutation=0, p_random=1)
        dsr, evaluator, state = _start(
            required=[NoCosine()], hints=[NoExpWhileWriting()], max_constants=0, gp=gp, batch_size=300
        )
        written = dsr.ask(evaluator, state)
        assert not any({"exp", "C"} & set(candidate.expr.tokens) for candidate in written)
        dsr.tell(evaluator, state, written, [None] * 300)
        bred = dsr.ask(evaluator, state)
        assert {candidate.skip for candidate in bred if "cos" in candidate.expr.tokens} == {"rejected"}
        evaluated = {token for candidate in bred if candidate.skip is None for token in candidate.expr.tokens}
        assert {"exp", "C"} <= evaluated

    def test_replay_equals_sampling(self):
        """Expressions written again give the network the same inputs and priors. (implied)"""
        constraints = [RequiredVariables(), NoNesting(["sin", "cos"]), MaxTreeSize(20), NoExpWhileWriting()]
        dsr, evaluator, state = _start(required=constraints, batch_size=100)
        dsr.ask(evaluator, state)
        batch = state.batch
        replayed = dsr._replay([tuple(row[:length]) for row, length in zip(batch.symbols, batch.lengths)])
        assert np.array_equal(replayed.lengths, batch.lengths)
        for name in ("symbols", "parents", "siblings", "priors"):
            for a, b, length in zip(getattr(replayed, name), getattr(batch, name), batch.lengths):
                assert np.array_equal(a[:length], b[:length])


class TestRuns:
    @staticmethod
    def _dataset(budget):
        X = np.random.default_rng(0).uniform(-1, 1, (20, 1))
        library = SymbolLibrary.from_symbol_list(["+", "*", "sin", "C"], num_variables=1)
        dataset = Dataset(X, y=(X + np.sin(X * X))[:, 0], symbol_library=library, budget=budget, max_constants=2)
        return dataset.replace(settings=dataset.settings.replace(refit={"enabled": False}))

    @pytest.mark.parametrize("gp", [None, GeneticProgramming()], ids=["alone", "gp"])
    def test_resumed_run_equals_uninterrupted(self, tmp_path, gp):
        """A run stopped by its budget and extended gives the same models as one with the larger budget. (implied)"""
        # The tiny interval saves the state before every step, so the run goes on from a trained network.
        kwargs = {"initial_seed": 0, "verbose": False, "snapshot_interval": 1e-9}
        dsr = DSR(batch_size=20, learning_rate=0.01, soft_length=(6, 2), gp=gp, generations=1)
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


def test_stored_bundle_is_current():
    """The ``.srtk`` file holds the current code; if not, run ``scripts/build_bundles.py``. (implied)"""
    code = Path(inspect.getfile(DSR))
    with zipfile.ZipFile(code.with_suffix(".srtk")) as bundle:
        assert bundle.read("src/dsr.py") == code.read_bytes()
