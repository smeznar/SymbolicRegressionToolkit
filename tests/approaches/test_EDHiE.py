"""Tests for SRToolkit.approaches.EDHiE (tiny configs: training is expensive)."""

import contextlib
import copy
import json
import os
import pickle
import random
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pymoo")


from SRToolkit.approaches.approach import Candidate  # noqa: E402
from SRToolkit.approaches.EDHiE import EDHiE, _create_batch, _LICrossover  # noqa: E402
from SRToolkit.dataset.background_knowledge import BackgroundKnowledge  # noqa: E402
from SRToolkit.evaluation import Evaluator  # noqa: E402
from SRToolkit.evaluation.results import Results  # noqa: E402
from SRToolkit.utils.expression import Expression  # noqa: E402
from SRToolkit.utils.expression_constraints import (  # noqa: E402
    CheckResult,
    ExpressionConstraint,
    MaxConstants,
    MaxTreeSize,
    NoNesting,
    RequiredVariables,
)
from SRToolkit.utils.expression_tree import tokens_to_tree  # noqa: E402
from SRToolkit.utils.grammar.grammar import Grammar, Rule  # noqa: E402
from SRToolkit.utils.settings import Settings  # noqa: E402
from SRToolkit.utils.symbol_library import SymbolLibrary  # noqa: E402

_LOGGER = "SRToolkit.dataset.background_knowledge"
_X = np.random.default_rng(0).random((10, 2)) + 0.5


def _lib():
    return SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)


def _products_of_x0():
    return Grammar(Rule.from_line("E -> E '*' 'X_0' [0.5] | 'X_0' [0.5]"), start="E")


def _set_up(constraint, lib):
    constraint.setup(lib)
    return constraint


def _tiny(**kwargs):
    settings = {"latent_size": 8, "max_expression_length": 10, "epochs": 1, "population_size": 10, "verbose": False}
    return EDHiE(**{**settings, **kwargs})


def _trainer(**kwargs):
    """The smallest training config: one batch of 8 expressions. Never decode its HVAE (too slow)."""
    return _tiny(**{"num_expressions": 8, "batch_size": 8, **kwargs})


def _same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# Products of X_0 from _products_of_x0: k factors have 2k-1 tokens and probability 0.5**k.
_P1, _P2, _P3 = ("X_0",), ("X_0", "*", "X_0"), ("X_0", "*", "X_0", "*", "X_0")


def _products_bk(lib=None):
    return BackgroundKnowledge(lib or _lib(), reference_grammar=_products_of_x0())


@pytest.mark.parametrize(
    "max_length, constraints, expected",
    [(3, lambda lib: (), {_P1, _P2}), (10, lambda lib: (_set_up(MaxTreeSize(1), lib),), {_P1})],
    ids=["length-cap", "constraint"],
)
def test_training_expressions_keep_short_valid_samples(max_length, constraints, expected):
    """Only samples within max_expression_length passing pre-checks. (clause)"""
    lib = _lib()
    approach = _tiny(num_expressions=4, batch_size=1, max_expression_length=max_length, max_training_skips=20)
    with pytest.warns(UserWarning):  # fewer distinct expressions than num_expressions
        expressions = approach.training_expressions(_products_bk(lib), constraints(lib))
    assert len(expressions) == 4
    assert {tuple(e) for e in expressions} == expected


@pytest.mark.parametrize(
    "n, warns",
    [
        pytest.param(3, contextlib.nullcontext, marks=pytest.mark.filterwarnings("error::UserWarning"), id="enough"),
        pytest.param(5, lambda: pytest.warns(UserWarning), id="exhausted"),
    ],
)
def test_training_expressions_distinct_until_exhausted(n, warns):
    """Distinct while new ones come; then repeats, with a warning. (clause)"""
    approach = _tiny(num_expressions=n, batch_size=1, max_expression_length=5, max_training_skips=200)
    with warns():
        expressions = approach.training_expressions(_products_bk(), ())
    assert len(expressions) == n
    assert {tuple(e) for e in expressions[:3]} == {_P1, _P2, _P3}
    assert {tuple(e) for e in expressions} == {_P1, _P2, _P3}


@pytest.mark.filterwarnings("error::UserWarning")
def test_training_expressions_keep_repeats_without_unique():
    """only_unique_expressions=False: repeats kept, likely ones more. (clause)"""
    # Kept products have k <= 5 factors: P(k = 1) = 0.5 / (1 - 0.5**5) = 0.516, sd 0.035 for n = 200.
    approach = _tiny(num_expressions=200, max_expression_length=9, only_unique_expressions=False)
    expressions = approach.training_expressions(_products_bk(), ())
    assert len(expressions) == 200
    assert 0.35 <= [tuple(e) for e in expressions].count(_P1) / 200 <= 0.68


def test_training_expressions_from_symbol_library_are_unique():
    """The default grammar gives distinct, short, in-vocabulary expressions. (boundary)"""
    lib = _lib()
    approach = _tiny(num_expressions=30, batch_size=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        expressions = approach.training_expressions(BackgroundKnowledge(lib), ())
    assert len({tuple(e) for e in expressions}) == 30 == len(expressions)
    assert all(sum(t not in "()" for t in e) <= 10 for e in expressions)
    allowed = set(lib.symbols2index()) | {"(", ")"}
    assert {t for e in expressions for t in e} <= allowed


def _three_tokens_only():
    return Grammar(Rule.from_line("E -> 'X_0' '*' 'X_0' [1.0]"), start="E")


@pytest.mark.parametrize(
    "settings, grammar, constraints, match",
    [
        pytest.param(
            {"max_training_skips": 50},
            _products_of_x0,
            lambda lib: (_set_up(RequiredVariables(["X_1"]), lib),),
            "50 sampled expressions in a row broke a required constraint",
            id="constraint-never-passes",
        ),
        pytest.param(
            {"max_expression_length": 1},
            _three_tokens_only,
            lambda lib: (),
            "max_expression_length",
            id="length-too-short",
        ),
    ],
)
def test_training_expressions_raise_when_nothing_passes(settings, grammar, constraints, match):
    """No valid training expression raises ValueError naming why. (clause)"""
    lib = _lib()
    bk = BackgroundKnowledge(lib, reference_grammar=grammar())
    approach = _tiny(**{"num_expressions": 20, "batch_size": 1, **settings})
    with pytest.raises(ValueError, match=match):
        approach.training_expressions(bk, constraints(lib))


def test_training_expressions_write_labelled_constants_bare_before_filtering():
    """Labelled constants are filtered as bare C. (regression)"""
    # Labelled constants from a reference grammar reached the one-hot vocabulary (KeyError).
    # They are written as bare C before the constraint filter, so C_0*X_0+C_0 becomes
    # C*X_0+C, which has 2 parameters and fails MaxConstants(1); C_0*X_0 becomes C*X_0 and passes.
    lib = _lib()
    grammar = Grammar(Rule.from_line("E -> 'C_0' '*' 'X_0' '+' 'C_0' [0.5] | 'C_0' '*' 'X_0' [0.5]"), start="E")
    approach = _tiny(num_expressions=5, batch_size=1, max_training_skips=20)
    with pytest.warns(UserWarning):
        expressions = approach.training_expressions(
            BackgroundKnowledge(lib, reference_grammar=grammar), (_set_up(MaxConstants(1), lib),)
        )
    assert {"".join(e) for e in expressions} == {"C*X_0"}
    assert len(expressions) == 5


@pytest.mark.filterwarnings("error::UserWarning")
def test_training_expressions_tell_apart_same_text_token_lists():
    """Distinct compares token lists, not their joined text. (clause)"""
    grammar = Grammar(Rule.from_line("E -> 'X_0' '^2' [0.5] | 'X_0' '^' '2' [0.5]"), start="E")
    approach = _tiny(num_expressions=2, batch_size=1, max_training_skips=50)
    lib = SymbolLibrary.from_symbol_list(["+", "*", "^", "^2", "C"], num_variables=2)
    expressions = approach.training_expressions(BackgroundKnowledge(lib, reference_grammar=grammar), ())
    assert {tuple(e) for e in expressions} == {("X_0", "^2"), ("X_0", "^", "2")}


def test_adapt_trains_and_keeps_scope_once():
    """After adapt a model exists and the scope is still "once". (regression)"""
    # A reused instance must train again for the next task, not keep this model.
    lib = _lib()
    approach = _trainer()
    approach.adapt(np.empty((0, 9)), BackgroundKnowledge(lib), (_set_up(MaxTreeSize(10), lib),), seed=1)
    assert approach.model is not None
    assert approach.adaptation_scope == "once"


def test_adapt_restores_global_random_states():
    """With a seed, adapt leaves the global random states as they were. (clause)"""
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    before = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone())
    _trainer().adapt(_X, BackgroundKnowledge(_lib()), (), seed=3)
    assert random.getstate() == before[0]
    assert np.array_equal(np.random.get_state()[1], before[1])
    assert torch.equal(torch.get_rng_state(), before[2])


def _trained_weights(X, seed, global_seed=0, **kwargs):
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    approach = _trainer(**kwargs)
    approach.adapt(X, BackgroundKnowledge(_lib()), (), seed=seed)
    return approach.model.state_dict()


def test_adapt_is_reproducible_with_seed():
    """Same seed, same HVAE whatever X and global state. (clause)"""
    first = _trained_weights(_X, seed=3)
    assert _same_weights(_trained_weights(_X[:4] * 2, global_seed=1, seed=3), first)
    assert not _same_weights(_trained_weights(_X, seed=4), first)


def test_adapt_without_seed_is_unseeded():
    """Without a seed, the HVAE depends on the global random states. (clause)"""
    first = _trained_weights(_X, seed=None, global_seed=0)
    assert not _same_weights(_trained_weights(_X, seed=None, global_seed=1), first)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_adapt_trains_with_exactly_batch_size_expressions():
    """num_expressions == batch_size, max_training_skips=1 train. (boundary)"""
    # Zero optimiser steps would leave both at the same seeded initial weights.
    one_epoch = _trained_weights(_X, seed=1, max_training_skips=1)
    two_epochs = _trained_weights(_X, seed=1, max_training_skips=1, epochs=2)
    assert not _same_weights(one_epoch, two_epochs)


@pytest.mark.parametrize("capacity", [2.0, 6.0])
def test_kl_capacity_is_the_kl_after_training(capacity):
    """The KL of the training expressions ends close to kl_capacity. (clause)"""
    lib = _lib()
    approach = _tiny(num_expressions=320, epochs=15, kl_capacity=capacity)
    approach.adapt(_X, BackgroundKnowledge(lib), (), seed=0)
    random.seed(0)  # training_expressions draws from the global random states
    np.random.seed(0)
    trees = [tokens_to_tree(expr, lib) for expr in approach.training_expressions(BackgroundKnowledge(lib), ())]
    mu, logvar = approach.model.encode(_create_batch(trees, lib.symbols2index()))
    kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1).mean()
    assert kl.item() == pytest.approx(capacity, rel=0.2)


@pytest.mark.parametrize("settings, unused", [({}, False), ({"kl_capacity": 2.0}, True)], ids=["none", "capacity"])
def test_max_beta_matters_only_without_kl_capacity(settings, unused):
    """max_beta changes the training, but not with kl_capacity. (clause)"""
    small, large = (_trained_weights(_X, seed=1, epochs=2, max_beta=b, **settings) for b in (0.01, 1.0))
    assert _same_weights(small, large) == unused


@pytest.mark.parametrize(
    "verbose",
    [
        pytest.param(True, id="on"),
        pytest.param(
            False,
            id="off",
        ),
    ],
)
def test_verbose_controls_training_output(capfd, verbose):
    """verbose shows training progress; False prints nothing. (clause)"""
    _trainer(verbose=verbose).adapt(_X, BackgroundKnowledge(_lib()), (), seed=1)
    out, err = capfd.readouterr()
    assert bool(out + err) == verbose


@pytest.fixture(scope="session")
def tiny_hvae_weights(tmp_path_factory):
    """Weights of the tiny HVAE, trained once and saved next to pytest's temp directories.

    Later sessions reuse the file: mutmut runs every mutant in a forked pytest session, which cannot
    train (autograd does not survive a fork). The name hashes this file, the EDHiE module and the
    torch version, so a change to any of them trains again.
    """
    import hashlib
    import inspect
    import os

    source = Path(__file__).read_bytes() + Path(inspect.getfile(EDHiE)).read_bytes() + torch.__version__.encode()
    path = tmp_path_factory.getbasetemp().parent / f"edhie-tiny-{hashlib.sha256(source).hexdigest()[:16]}.pt"
    if not path.exists():
        approach = _tiny(num_expressions=200)
        approach.adapt(_X, BackgroundKnowledge(_lib()), (), seed=0)
        partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
        approach.save_adapted_state(str(partial))
        os.replace(partial, path)  # atomic: a concurrent session never reads half a file
    return path


@pytest.fixture(scope="module")
def trained_model(tiny_hvae_weights):
    return _tiny(weights_path=str(tiny_hvae_weights)).model


@pytest.mark.parametrize(
    "weights, scope, has_model",
    [(lambda path: None, "once", False), (str, "never", True)],
    ids=["no-weights", "weights"],
)
def test_scope_and_model_follow_weights_path(tiny_hvae_weights, weights, scope, has_model):
    """Scope "never" and a loaded model with weights_path, else "once". (clause)"""
    approach = _tiny(weights_path=weights(tiny_hvae_weights))
    assert approach.adaptation_scope == scope
    assert (approach.model is not None) == has_model


def test_adapt_replaces_the_model(tiny_hvae_weights, trained_model):
    """adapt trains a new HVAE even when one was loaded from a file. (clause)"""
    loaded = _trainer(weights_path=str(tiny_hvae_weights))
    loaded.adapt(_X, BackgroundKnowledge(_lib()), (), seed=1)
    assert _same_weights(loaded.model.state_dict(), _trained_weights(_X, seed=1))
    assert not _same_weights(loaded.model.state_dict(), trained_model.state_dict())


def _evaluator(required_constraints=(MaxTreeSize(7),), **kwargs):
    return Evaluator(
        _X,
        _X[:, 0],
        symbol_library=_lib(),
        budget=30,
        success_threshold=-1,
        required_constraints=required_constraints,
        **kwargs,
    )


def _stepper(model, **kwargs):
    approach = _tiny(**kwargs)
    approach.model = model
    return approach


def _search(model, seed=0, max_consecutive_skips=10000, **kwargs):
    se = _evaluator(settings=Settings(evaluator={"max_consecutive_skips": max_consecutive_skips}))
    _stepper(model, **kwargs).search(se, seed=seed)
    return se


def test_later_options_are_keyword_only():
    """The skip options of 2.0, given by position, raise instead of setting another option. (regression)"""
    with pytest.raises(TypeError, match="positional"):
        EDHiE(32, 20000, 30, True, 20, 32, 0.035, 40, None, True, 10000, False)


def test_dict_round_trip_keeps_settings():
    """from_dict(to_dict()) keeps max_training_skips, the decoding, the capacity, the parent weight and the name. (clause)"""
    approach = _tiny(
        max_training_skips=7,
        constrained_decoding=False,
        kl_capacity=12.5,
        min_parent_weight=0.75,
        name="hvae-a",
    )
    rebuilt = EDHiE.from_dict(json.loads(json.dumps(approach.to_dict())))
    assert (rebuilt.constrained_decoding, rebuilt.kl_capacity, rebuilt.min_parent_weight) == (False, 12.5, 0.75)
    assert (rebuilt.max_training_skips, rebuilt.name) == (7, "hvae-a")


def test_dict_round_trip_with_weights_path_loads_the_same_hvae(tiny_hvae_weights, trained_model):
    """from_dict with weights_path loads the same HVAE, scope "never". (clause)"""
    path = str(tiny_hvae_weights)
    rebuilt = EDHiE.from_dict(json.loads(json.dumps(_tiny(weights_path=path).to_dict())))
    assert rebuilt.weights_path == path
    assert rebuilt.adaptation_scope == "never"
    assert _same_weights(rebuilt.model.state_dict(), trained_model.state_dict())


# --------------------------------------------------------------------------- #
# Step interface (checkpoint stage 4)
# --------------------------------------------------------------------------- #
def _proposals(candidates):
    """(tokens, evaluate) per proposed candidate, None for a None entry; bare expressions are evaluated."""
    wrapped = [c if c is None or isinstance(c, Candidate) else Candidate(c) for c in candidates]
    return [
        None if c is None else (tuple(c.expr if isinstance(c.expr, list) else c.expr.tokens), c.skip is None)
        for c in wrapped
    ]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ask_proposes_evaluated_and_repeated_expressions_as_lookups(trained_model):
    """Evaluated or repeated individuals are lookups, the rest evaluated. (clause)"""
    first, se = _stepper(trained_model), _evaluator()
    first_candidates = first.ask(se, first.start(se, seed=0))
    proposals = _proposals(first_candidates)
    assert any(not evaluate for _, evaluate in proposals)  # precondition: generation 1 repeats one
    assert _skips(first_candidates) == [None if evaluate else "evaluated" for _, evaluate in proposals]
    assert se.skips == {}  # counted by the step loop, not by ask
    assert se.total_evaluations == 0  # only the step loop evaluates
    # On an empty evaluator an expression is evaluated exactly at its first occurrence.
    assert [evaluate for _, evaluate in proposals] == [
        tokens not in [earlier for earlier, _ in proposals[:i]] for i, (tokens, _) in enumerate(proposals)
    ]
    # An expression evaluated before the generation becomes a lookup; nothing else changes.
    looked_up = next(tokens for tokens, evaluate in proposals if evaluate)
    se_with_model = _evaluator()
    se_with_model.evaluate_expr(list(looked_up))
    second = _stepper(trained_model)
    assert _proposals(second.ask(se_with_model, second.start(se_with_model, seed=0))) == [
        (t, e and t != looked_up) for t, e in proposals
    ]


@pytest.mark.parametrize(
    "build, error, match",
    [
        pytest.param(
            lambda missing: _tiny(weights_path=missing), FileNotFoundError, "missing.pt", id="missing-weights"
        ),
        pytest.param(lambda missing: _tiny(max_training_skips=0), ValueError, "max_training_skips", id="skips-0"),
        pytest.param(
            lambda missing: _tiny(num_expressions=7, batch_size=8),
            ValueError,
            "num_expressions",
            id="expressions-below-batch",
        ),
        pytest.param(lambda missing: _tiny(latent_size=0), ValueError, "latent_size", id="latent-0"),
        pytest.param(
            lambda missing: _tiny(population_size=0),
            ValueError,
            "population_size",
            id="population-0",
        ),
        pytest.param(lambda missing: _tiny(batch_size=0), ValueError, "batch_size", id="batch-0"),
        pytest.param(lambda missing: _tiny(epochs=0), ValueError, "epochs", id="epochs-0"),
        pytest.param(lambda missing: _tiny(kl_capacity=0), ValueError, "kl_capacity", id="capacity-0"),
        pytest.param(lambda missing: _tiny(kl_capacity=float("nan")), ValueError, "kl_capacity", id="capacity-nan"),
        pytest.param(lambda missing: _tiny(kl_capacity=float("inf")), ValueError, "kl_capacity", id="capacity-inf"),
        pytest.param(lambda missing: _tiny(min_parent_weight=-0.1), ValueError, "min_parent_weight", id="weight-low"),
        pytest.param(lambda missing: _tiny(min_parent_weight=1.1), ValueError, "min_parent_weight", id="weight-high"),
        pytest.param(
            lambda missing: _tiny(min_parent_weight=float("nan")), ValueError, "min_parent_weight", id="weight-nan"
        ),
        pytest.param(
            lambda missing: _tiny(max_expression_length=0),
            ValueError,
            "max_expression_length",
            id="max-length-0",
        ),
    ],
)
def test_invalid_settings_raise(tmp_path, build, error, match):
    """Invalid settings raise, naming the argument or file. (clause)"""
    with pytest.raises(error, match=match):
        build(str(tmp_path / "missing.pt"))


def _rejecting_evaluator(**kwargs):
    return Evaluator(
        _X,
        _X[:, 0],
        symbol_library=_lib(),
        budget=30,
        success_threshold=-1,
        required_constraints=[MaxTreeSize(0)],  # rejects everything
        **kwargs,
    )


def _skips(candidates):
    """The skip reason the step loop counts per proposal: "not_expression" for None, None if evaluated."""
    return ["not_expression" if c is None else c.skip if isinstance(c, Candidate) else None for c in candidates]


# Reason: clause (ask case 2: "proposed for evaluation earlier in this generation" means in the
# evaluator's stored form): with canonicalise_constants, C_1*X_0+C_1 repeats C_0*X_0+C_0.
@pytest.mark.parametrize(
    "canonicalise, expected", [(True, [None, "evaluated"]), (False, [None, None])], ids=["canonical", "raw"]
)
def test_repeats_within_a_generation_use_the_stored_form(trained_model, monkeypatch, canonicalise, expected):
    """Repeats in a generation are compared in the evaluator's stored form. (clause)"""
    approach, se = (
        _stepper(trained_model),
        _evaluator(settings=Settings(evaluator={"canonicalise_constants": canonicalise})),
    )
    exprs = [["C_0", "*", "X_0", "+", "C_0"], ["C_1", "*", "X_0", "+", "C_1"]]
    monkeypatch.setattr(
        trained_model, "decode", lambda z, max_nodes, constraints: [tokens_to_tree(e, _lib()) for e in exprs]
    )
    assert _skips(approach.ask(se, approach.start(se, seed=0))) == expected


def test_ask_marks_constraint_breakers(trained_model):
    """Breakers are "rejected" skips. (clause)"""
    approach = _stepper(trained_model)
    se = _rejecting_evaluator()
    assert set(_skips(approach.ask(se, approach.start(se, seed=0)))) - {"not_expression"} == {"rejected"}


def test_ask_prefers_evaluated_over_rejected(trained_model):
    """An evaluated breaker is an "evaluated" skip, not "rejected". (clause)"""
    approach, probe = _stepper(trained_model), _rejecting_evaluator()
    first = _proposals(approach.ask(probe, approach.start(probe, seed=0)))[0][0]
    se = _rejecting_evaluator()
    se.evaluate_expr(list(first))
    assert _skips(approach.ask(se, approach.start(se, seed=0)))[0] == "evaluated"


def test_repeated_constraint_breakers_are_all_rejected(trained_model):
    """A repeated breaker in one generation is "rejected" again. (detail)"""
    # Decided: only entries proposed for evaluation count as "proposed earlier in this generation".
    approach, se = _stepper(trained_model), _rejecting_evaluator()
    candidates = approach.ask(se, approach.start(se, seed=0))
    assert len({tokens for tokens, _ in _proposals(candidates)}) < 10  # precondition: a repeat
    assert _skips(candidates) == ["rejected"] * 10


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ask_proposes_none_for_trees_over_max_expression_length(trained_model):
    """A decoded tree longer than max_expression_length is None. (clause)"""
    approach, se = _stepper(trained_model, max_expression_length=1), _evaluator()
    proposals = _proposals(approach.ask(se, approach.start(se, seed=0)))
    assert len(proposals) == 10
    assert None in proposals
    assert {len(p[0]) for p in proposals if p is not None} <= {1}


def test_max_training_skips_does_not_limit_search(tiny_hvae_weights):
    """Search skips are limited by the evaluator only. (detail)"""
    # Decided: max_training_skips limits sampling the training set; the search's limit is the evaluator's.
    se = Evaluator(
        _X,
        _X[:, 0],
        symbol_library=_lib(),
        budget=10,
        success_threshold=-1,
        settings=Settings(evaluator={"max_consecutive_skips": 10000}),
    )
    _tiny(weights_path=str(tiny_hvae_weights), max_training_skips=1).search(se, seed=0)
    assert se.stop_reason == "budget:proposed"
    assert sum(se.skips.values()) >= 2


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_search_leaves_the_approach_unchanged(trained_model):
    """A search changes neither the approach nor its HVAE weights. (implied)"""
    # Clause (lifecycle): the search does not change the approach object; its state lives in the
    # state that start returns, so nothing carries over to the next run.
    approach = _stepper(trained_model)
    attributes = dict(vars(approach))
    weights = {k: v.clone() for k, v in trained_model.state_dict().items()}
    approach.search(_evaluator(settings=Settings(evaluator={"max_consecutive_skips": 50})), seed=0)
    assert vars(approach) == attributes
    assert all(torch.equal(v, weights[k]) for k, v in trained_model.state_dict().items())


def _global_rng_states():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _restore_global_rng_states(states):
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])


def _no_generation(approach, se, state):
    pass


def _one_generation(approach, se, state):
    candidates = approach.ask(se, state)
    approach.tell(se, state, candidates, [None] * len(candidates))  # all inf: survival ties use the GA's generator


@pytest.mark.parametrize(
    "before_dump", [_no_generation, _one_generation], ids=["before-first-ask", "after-a-generation"]
)
def test_search_state_round_trips_without_weights(trained_model, before_dump):
    """A dumped state omits the HVAE and reloads to propose the same. (clause)"""
    # Clause (dump/load): the HVAE is not in the dump; the loaded state is ready for ask and proposes
    # what the original would, with the snapshot's population size (10), not the restoring approach's (4).
    original, se = _stepper(trained_model), _evaluator()
    state = original.start(se, seed=0)
    before_dump(original, se, state)
    data = original.dump_search_state(state)
    largest = max(trained_model.parameters(), key=lambda p: p.numel())
    assert largest.detach().numpy().tobytes() not in data
    assert len(data) < len(pickle.dumps(trained_model.state_dict()))
    restored = _stepper(copy.deepcopy(trained_model), population_size=4)  # equal weights, another object
    restored_state = restored.load_search_state(data)
    rngs = _global_rng_states()
    expected = _proposals(original.ask(se, state))
    _restore_global_rng_states(rngs)
    assert len(expected) == 10
    assert _proposals(restored.ask(se, restored_state)) == expected


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_states_of_one_approach_are_independent(trained_model):
    """States of one approach do not affect each other. (implied)"""
    # Clause (lifecycle, start): each start returns a new state and the search keeps nothing on the
    # approach, so advancing one state leaves another of the same object unchanged. Regression:
    # pymoo's generator was unseeded (survival ties under all-inf errors use the state's generator).
    approach, se = _stepper(trained_model), _evaluator()
    state_a = approach.start(se, seed=0)
    first_a = approach.ask(se, state_a)
    approach.tell(se, state_a, first_a, [None] * len(first_a))
    state_b = approach.start(se, seed=0)  # after A advanced; reseeds the global random states
    first_b = approach.ask(se, state_b)
    approach.tell(se, state_b, first_b, [None] * len(first_b))
    before_second = _global_rng_states()
    second_b = _proposals(approach.ask(se, state_b))
    _restore_global_rng_states(before_second)
    assert _proposals(first_b) == _proposals(first_a)
    assert _proposals(approach.ask(se, state_a)) == second_b


def _started_state(model, seed=0):
    approach = _stepper(model)
    return approach.dump_search_state(approach.start(_evaluator(), seed=seed))


def test_start_state_depends_on_the_seed(trained_model):
    """Same seed, same start state; another seed or None differs. (clause)"""
    # Clause (start): the seed sets the algorithm's own generator (part of the dump); None draws fresh entropy.
    assert _started_state(trained_model, 0) == _started_state(trained_model, 0)
    assert _started_state(trained_model, 1) != _started_state(trained_model, 0)
    assert _started_state(trained_model, None) != _started_state(trained_model, None)


def _draws_after_start(model, earlier_seed):
    """One draw from each global generator after start(seed=0), with globals first set by earlier_seed."""
    random.seed(earlier_seed)
    np.random.seed(earlier_seed)
    torch.manual_seed(earlier_seed)
    _stepper(model).start(_evaluator(), seed=0)
    return random.random(), np.random.random(), torch.rand(1).item()


def test_start_seeds_the_global_random_states(trained_model):
    """start(seed) seeds the global generators without restoring them. (clause)"""
    # Clause (start): with a seed, it seeds the global random states (Python, NumPy, PyTorch) and does
    # not restore them, so what they draw next does not depend on their state before.
    assert _draws_after_start(trained_model, 1) == _draws_after_start(trained_model, 2)


def _model_of(se, candidate):
    """Evaluate a proposal as the step loop does and return its model."""
    candidate = candidate if isinstance(candidate, Candidate) else Candidate(candidate)
    if candidate.skip is None:
        se.evaluate_expr(candidate.expr)
    return se.get_model(candidate.expr)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_tell_selects_by_the_errors(trained_model):
    """tell keeps the individuals with the lower errors. (clause)"""
    # Clause (tell): a proposed individual gets its model's error. Metamorphic: from the same state
    # and global random states, telling the real models or none must lead to different next generations.
    # Compared as latent vectors: the tiny HVAE decodes most of them to the same few expressions.
    se = _evaluator(seed=0)
    with_errors, without = _stepper(trained_model), _stepper(trained_model)
    state_with = with_errors.start(se, seed=0)
    candidates = with_errors.ask(se, state_with)
    state_without = without.start(se, seed=0)
    assert _proposals(without.ask(se, state_without)) == _proposals(candidates)  # precondition: the same generation
    after_ask = _global_rng_states()
    models = [_model_of(se, c) for c in candidates]
    assert any(m is not None and np.isfinite(m.error) for m in models)  # precondition: something to select by
    _restore_global_rng_states(after_ask)
    with_errors.tell(se, state_with, candidates, models)
    with_errors.ask(se, state_with)
    _restore_global_rng_states(after_ask)
    without.tell(se, state_without, candidates, [None] * len(candidates))
    without.ask(se, state_without)
    assert not np.array_equal(state_with.pending.get("X"), state_without.pending.get("X"))


def _worse_than_all(models):
    """A copy of a told model with an error worse than any real one."""
    model = copy.copy(next(m for m in models if m is not None))
    model.error = 1e300
    return model


def _with_nan_error(model):
    if model is None:
        return None
    model = copy.copy(model)
    model.error = float("nan")
    return model


@pytest.mark.parametrize(
    "told, same_as",
    [
        (lambda c, m: (c[:5], m[:5]), lambda c, m: (c, m[:5] + [None] * (len(c) - 5))),
        (lambda c, m: (c[:5], m[:5]), lambda c, m: (c, m[:5] + [_worse_than_all(m)] * (len(c) - 5))),
        (lambda c, m: (c, [_with_nan_error(x) for x in m[:5]] + m[5:]), lambda c, m: (c, [None] * 5 + m[5:])),
    ],
    ids=["no-result-is-none", "no-result-is-worst", "nan-error-is-none"],
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_tell_treats_missing_and_nan_results_as_none(trained_model, told, same_as):
    """A missing, None or nan result is worst: the same selection as inf. (clause)"""
    # Clause (tell): an individual gets inf if its result is None, its error is nan, or it has no result.
    # Metamorphic: from the same state and global random states, both tells select the same next generation.
    se, approach = _evaluator(seed=0), _stepper(trained_model)
    state = approach.start(se, seed=0)
    candidates = approach.ask(se, state)
    twin = approach.start(se, seed=0)
    assert _proposals(approach.ask(se, twin)) == _proposals(candidates)  # precondition: the same generation
    after_ask = _global_rng_states()
    models = [_model_of(se, c) for c in candidates]
    assert any(m is not None and np.isfinite(m.error) for m in models[:5])  # precondition: errors to lose
    _restore_global_rng_states(after_ask)
    approach.tell(se, state, *told(candidates, models))
    expected = _proposals(approach.ask(se, state))
    _restore_global_rng_states(after_ask)
    approach.tell(se, twin, *same_as(candidates, models))
    assert _proposals(approach.ask(se, twin)) == expected


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_tell_ignores_candidates(trained_model):
    """tell selects the same with or without the candidates. (clause)"""
    se, approach = _evaluator(seed=0), _stepper(trained_model)
    state = approach.start(se, seed=0)
    candidates = approach.ask(se, state)
    twin = approach.start(se, seed=0)
    approach.ask(se, twin)
    after_ask = _global_rng_states()
    models = [_model_of(se, c) for c in candidates]
    assert any(m is not None and np.isfinite(m.error) for m in models)  # precondition: something to select by
    _restore_global_rng_states(after_ask)
    approach.tell(se, state, candidates, models)
    expected = _proposals(approach.ask(se, state))
    _restore_global_rng_states(after_ask)
    approach.tell(se, twin, [None] * len(candidates), models)
    assert _proposals(approach.ask(se, twin)) == expected


@pytest.mark.parametrize(
    "symbols, num_variables",
    [(["+", "-", "C"], 2), (["+", "*", "C"], 3)],
    ids=["other-symbols", "more-variables"],
)
def test_start_rejects_other_symbol_library(trained_model, symbols, num_variables):
    """start raises if the evaluator's symbol library differs. (clause)"""
    X = np.random.default_rng(0).random((10, num_variables)) + 0.5
    lib = SymbolLibrary.from_symbol_list(symbols, num_variables=num_variables)
    se = Evaluator(X, X[:, 0], symbol_library=lib, budget=10, success_threshold=-1)
    with pytest.raises(ValueError, match="symbol library"):
        _stepper(trained_model).start(se, seed=0)


def test_load_adapted_state_restores_saved_hvae(tiny_hvae_weights, trained_model):
    """Loading replaces the HVAE, library included, with the saved one. (clause)"""
    approach = _trainer()  # an HVAE of another architecture and library
    approach.adapt(_X[:, :1], BackgroundKnowledge(SymbolLibrary.from_symbol_list(["-", "sin", "C"], 1)), (), seed=1)
    approach.load_adapted_state(str(tiny_hvae_weights))
    assert _same_weights(approach.model.state_dict(), trained_model.state_dict())
    se, reference = _evaluator(), _stepper(trained_model)
    expected = _proposals(reference.ask(se, reference.start(se, seed=0)))
    assert _proposals(approach.ask(se, approach.start(se, seed=0))) == expected


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loaded_latent_size_overrides_constructor(tmp_path, tiny_hvae_weights, trained_model):
    """The file's latent size wins over latent_size, also when saving. (clause)"""
    approach, se = _tiny(latent_size=16, weights_path=str(tiny_hvae_weights)), _evaluator()
    state = approach.start(se, seed=0)
    candidates = approach.ask(se, state)
    approach.tell(se, state, candidates, [None] * len(candidates))
    assert len(candidates) == 10
    path = str(tmp_path / "saved_again.pt")
    approach.save_adapted_state(path)
    assert _same_weights(_tiny(weights_path=path).model.state_dict(), trained_model.state_dict())


class _CreatesDirectory:
    """Pickles to a call of os.mkdir: loading it with full unpickling creates ``path``."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


def test_load_adapted_state_does_not_run_pickled_code(tmp_path):
    """A file holding pickled code is refused without running it. (detail)"""
    # Decided: the error is torch's own for weights_only=True loads (pickle.UnpicklingError), unwrapped.
    marker, path = tmp_path / "created", tmp_path / "untrusted.pt"
    torch.save(_CreatesDirectory(str(marker)), path)
    with pytest.raises(pickle.UnpicklingError):
        _tiny().load_adapted_state(str(path))
    assert not marker.exists()


# _LICrossover is private but has its own contract, hard to observe through ask (Phase 3 rule).
def test_encoding_does_not_depend_on_the_batch(trained_model):
    """A tree has the same encoding alone and among trees of other shapes. (implied)"""
    lib = _lib()
    exprs = [["X_0"], ["X_0", "*", "X_1", "+", "C"], ["C", "*", "(", "X_0", "+", "X_1", "*", "X_0", ")"]]
    trees = [tokens_to_tree(expr, lib) for expr in exprs]
    together = torch.stack(trained_model.encode(_create_batch(trees, lib.symbols2index())), dim=1)
    for tree, encoding in zip(trees, together):
        alone = torch.stack(trained_model.encode(_create_batch([tree], lib.symbols2index())), dim=1)[0]
        torch.testing.assert_close(alone, encoding)


def test_training_and_search_decode_alike(trained_model):
    """The logits used in training are largest for the symbols the search decodes. (implied)"""
    z = 3 * torch.randn(200, 8, generator=torch.Generator().manual_seed(0))
    decoded = [(row, tree) for row, tree in zip(z, trained_model.decode(z, 10)) if tree is not None]
    trees = [tree for _, tree in decoded]
    assert len({tuple(tree.to_list(_lib())) for tree in trees}) > 5  # trees of several shapes
    batch = _create_batch(trees, _lib().symbols2index())
    logits = trained_model.decoder(torch.stack([row for row, _ in decoded]), batch)
    assert torch.equal(logits.argmax(dim=1), torch.cat([level.symbols for level in batch]))


class _VariableOnTheLeft(ExpressionConstraint):
    """The left operand of every ``+`` and ``*`` is a variable. It has no ``partial_check``."""

    def pre_check(self, expr):
        return CheckResult(passed=self._holds(expr.tree))

    def _holds(self, node):
        if node.left is None:
            return True
        return node.left.symbol in ("X_0", "X_1") and self._holds(node.right)


class _GuidingVariableOnTheLeft(_VariableOnTheLeft):
    def partial_check(self, partial):
        return CheckResult(passed=partial.aggregate(_left_variable, "?") is not False)


def _left_variable(symbol, operands):
    # False: broken; otherwise the symbol at the top.
    broken = False in operands or (operands and operands[0] not in ("?", "X_0", "X_1"))
    return False if broken else symbol


_LATENT = 3 * torch.randn(200, 8, generator=torch.Generator().manual_seed(0))


def _decode(model, constraints=()):
    lib = _lib()
    trees = model.decode(_LATENT, 10, [_set_up(c, lib) for c in constraints])
    return [None if tree is None else Expression.from_tree(tree, lib) for tree in trees]


def _tokens(exprs):
    return [None if expr is None else tuple(expr.tokens) for expr in exprs]


@pytest.mark.parametrize(
    "constraints",
    [
        [MaxTreeSize(5), RequiredVariables(max_size=5)],
        [NoNesting(["*"]), MaxTreeSize(7)],
        [_GuidingVariableOnTheLeft(), MaxTreeSize(7)],
    ],
    ids=["size-and-variables", "nesting", "custom"],
)
def test_constrained_decoding_changes_only_broken_expressions(trained_model, constraints):
    """Constraints with a partial_check hold; valid expressions stay as they were. (clause)"""
    free, constrained = _decode(trained_model), _decode(trained_model, constraints)

    def valid(expr):
        return expr is not None and all(c.pre_check(expr).passed for c in constraints)

    assert 0 < sum(map(valid, free)) < len(free)  # precondition: some are broken
    assert all(map(valid, constrained))
    kept = [(a, b) for a, b, v in zip(_tokens(free), _tokens(constrained), map(valid, free)) if v]
    assert all(a == b for a, b in kept)


@pytest.mark.parametrize(
    "constraint, guides", [(_GuidingVariableOnTheLeft, True), (_VariableOnTheLeft, False)], ids=["with", "without"]
)
def test_guidance_needs_a_partial_check(tiny_hvae_weights, constraint, guides):
    """By default constraints with a partial_check guide ask, others only reject. (clause)"""
    guided, unguided = (
        approach.ask(se, approach.start(se, seed=0))
        for approach, se in [
            (_tiny(weights_path=str(tiny_hvae_weights), **settings), _evaluator([constraint()]))
            for settings in ({}, {"constrained_decoding": False})
        ]
    )
    assert "rejected" in _skips(unguided)  # precondition: some break it without guidance
    assert ("rejected" not in _skips(guided)) == guides
    assert (_proposals(guided) != _proposals(unguided)) == guides


def _is_one_variable(tokens):
    return tokens in (("X_0",), ("X_1",))


def _has_both_variables_and_no_constant(tokens):
    return tokens is None or ({"X_0", "X_1"} <= set(tokens) and "C" not in tokens)


@pytest.mark.parametrize(
    "constraints, holds",
    [
        ([MaxTreeSize(1), RequiredVariables(), MaxConstants(0)], _is_one_variable),
        ([RequiredVariables(), MaxTreeSize(1), MaxConstants(0)], _has_both_variables_and_no_constant),
    ],
    ids=["size-first", "variables-first"],
)
def test_constraint_that_leaves_no_symbol_gives_way(trained_model, constraints, holds):
    """Of contradicting constraints the first holds, the rest still guide. (clause)"""
    # Decided: earlier constraints win. One symbol cannot be both variables, so one of the two gives way.
    decoded = _tokens(_decode(trained_model, constraints))
    assert any(tokens is not None for tokens in decoded)  # precondition: None is a tree over the length limit
    assert all(map(holds, decoded))


@pytest.mark.parametrize("constrained", [True, False], ids=["on", "off"])
def test_every_decoding_of_the_search_follows_the_constraints(trained_model, monkeypatch, constrained):
    """ask and the mutation follow the required constraints, also after a resume. (detail)"""
    # Decided: the mutation is guided like ask; advisory constraints never guide.
    approach, seen = _stepper(trained_model, constrained_decoding=constrained), []
    se = _evaluator(advisory_constraints=[MaxConstants(0)])
    decode = trained_model.decode
    monkeypatch.setattr(
        trained_model,
        "decode",
        lambda z, n, constraints: seen.append(list(constraints)) or decode(z, n, constraints),
    )
    state = approach.start(se, seed=0)
    _one_generation(approach, se, state)
    resumed = approach.load_search_state(approach.dump_search_state(state))
    approach.ask(se, resumed)
    # Three decodings: the first generation, then the mutation and ask of the second.
    assert seen == [list(se.required_constraints) if constrained else []] * 3


def _crossover(first, second):
    """Children of 3 matings of two parents with 4 latent dimensions."""
    np.random.seed(0)
    parents = np.stack([np.full((3, 4), first), np.full((3, 4), second)])
    return _LICrossover()._do(None, parents)[0]


def test_crossover_of_equal_parents_is_that_parent():
    """A convex combination of two equal parents is that parent. (clause)"""
    np.testing.assert_allclose(_crossover(2.5, 2.5), 2.5)


def test_crossover_weights_each_dimension():
    """Children lie between the parents, weighted per dimension. (clause)"""
    child = _crossover(0.0, 1.0)
    assert ((child >= 0) & (child <= 1)).all()
    assert len(set(child[0])) == 4


def test_crossover_draws_fresh_weights_per_mating():
    """Two matings of the same parents get different children. (clause)"""
    child = _crossover(0.0, 1.0)
    assert not np.array_equal(child[0], child[1])


@pytest.mark.parametrize("weight", [0.0, 0.75, 1.0])
def test_mutation_keeps_at_least_min_parent_weight(trained_model, weight):
    """The parent's share in a child lies between min_parent_weight and 1, also after a resume. (clause)"""
    approach, se = _stepper(trained_model, min_parent_weight=weight), _evaluator()
    state = approach.start(se, seed=0)
    resumed = approach.load_search_state(approach.dump_search_state(state))
    parents = np.full((500, 8), 1000.0)  # so far out that the noise hardly changes the share
    for ga in (state.ga, resumed.ga):
        shares = ga.mating.mutation._do(ga.problem, parents).mean(axis=1) / 1000
        assert shares.min() == pytest.approx(weight, abs=0.03)
        assert shares.max() == pytest.approx(1, abs=0.03)


def _start_without_model(model):
    _tiny().start(_evaluator(), seed=0)


def _save_without_model(model):
    # Regression: it warned and wrote nothing, so a later adapt_or_load found no file.
    _tiny().save_adapted_state("never_written.pt")


def _load_state_without_model(model):
    _tiny().load_search_state(_started_state(model))


def _load_missing_file(model):
    _tiny().load_adapted_state("never_written.pt")


def _load_state_of_another_model(model):
    other = copy.deepcopy(model)  # same architecture, one weight changed by one ulp
    with torch.no_grad():
        weights = next(other.parameters()).view(-1)
        weights[0] = torch.nextafter(weights[0], torch.tensor(float("inf")))
    assert not torch.equal(next(other.parameters()), next(model.parameters()))
    _stepper(other).load_search_state(_started_state(model))


@pytest.mark.parametrize(
    "call, error, match",
    [
        (_start_without_model, RuntimeError, "HVAE"),
        (_save_without_model, RuntimeError, "HVAE"),
        (_load_state_without_model, RuntimeError, "HVAE"),
        (_load_state_of_another_model, ValueError, "HVAE"),
        (_load_missing_file, FileNotFoundError, "never_written"),
    ],
    ids=["start-no-model", "save-no-model", "load-state-no-model", "load-state-other-model", "load-missing-file"],
)
def test_step_interface_errors(trained_model, call, error, match):
    """Step methods raise clear errors without a model or with a wrong file. (clause)"""
    with pytest.raises(error, match=match):
        call(trained_model)


# Acceptance: 2N calls straight == N calls, stop, resume to 2N (class docstring: resumable runs).
_SESSION = textwrap.dedent(
    """
    import sys

    import numpy as np

    sys.path.insert(0, sys.argv[1])
    from strategies import SignalAfter

    from SRToolkit.approaches.EDHiE import EDHiE
    from SRToolkit.evaluation.evaluator import Evaluator
    from SRToolkit.utils.symbol_library import SymbolLibrary


    def session(weights, checkpoint=None, resume=False, signals=(), snapshot_interval=300.0):
        X = np.random.default_rng(0).random((10, 2)) + 0.5
        lib = SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)
        approach = EDHiE(latent_size=8, max_expression_length=10, population_size=10, verbose=False,
                         weights_path=weights)  # a fresh object each session
        # No MaxTreeSize: with it the tiny model runs out of new expressions before the budget.
        se = Evaluator(X, X[:, 0], symbol_library=lib, budget=40, seed=0, success_threshold=-1,
                          checkpoint=checkpoint, resume=resume, snapshot_interval=snapshot_interval)
        for n in signals:
            se.register_callbacks(SignalAfter(n))
        try:
            with se.stop_on_signals():
                approach.run(se, seed=0)
        except KeyboardInterrupt:  # a crash: keep the checkpoint as it is
            se.close()
            raise
        return se


    if __name__ == "__main__":
        checkpoint, mode, signal_after, weights = sys.argv[2:6]
        signals = (int(signal_after),) if int(signal_after) else ()
        session(weights, checkpoint, resume=mode == "resume", signals=signals).close()
    """
)
# Inside a step: with seed 0, steps end after evaluations ..., 28, 29, 31, ... (most generations evaluate
# one new expression and look up the rest), so the step with the 30th evaluation also does the 31st.
_N = 30


def _session(*args, **kwargs):
    namespace = {"__name__": "session"}
    exec(_SESSION, namespace)
    return namespace["session"](*args, **kwargs)


def _run_session(script, weights, path, mode, signal_after):
    tests_dir = str(Path(__file__).resolve().parents[1])
    done = subprocess.run(
        [sys.executable, str(script), tests_dir, str(path), mode, str(signal_after), str(weights)],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.slow  # runs EDHiE three times (about 20 s)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_resume_equals_straight_run(tmp_path, trained_model):
    """An interrupted run resumed in a new process equals a straight run. (clause)"""
    weights, path = tmp_path / "hvae.pt", tmp_path / "run.sqlite"
    _stepper(trained_model).save_adapted_state(str(weights))
    script = tmp_path / "session.py"
    script.write_text(_SESSION)
    _run_session(script, weights, path, "new", _N)
    assert len(Results.from_checkpoint(path)[0].trace()) > _N  # the generation holding call N was completed
    _run_session(script, weights, path, "resume", 0)
    straight = _session(str(weights))
    resumed = Results.from_checkpoint(path)[0]
    assert [m.to_dict() for m in resumed.all_models] == [m.to_dict() for m in straight.models]
    assert resumed.trace() == straight.trace()
    assert resumed.skips == straight.skips


# --------------------------------------------------------------------------- #
# Lazy import in SRToolkit/approaches/__init__.py
# --------------------------------------------------------------------------- #
def _run_python(code):
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_edhie_is_imported_on_first_access():
    """import SRToolkit loads no torch/pymoo; EDHiE access does. (clause)"""
    code = """
        import sys
        import SRToolkit, SRToolkit.approaches
        print(sorted(m for m in ("torch", "pymoo") if m in sys.modules))
        from SRToolkit.approaches import EDHiE
        print(sorted(m for m in ("torch", "pymoo") if m in sys.modules), EDHiE.__module__, isinstance(EDHiE, type))
    """
    assert _run_python(code).splitlines() == ["[]", "['pymoo', 'torch'] SRToolkit.approaches.EDHiE True"]


def test_package_attribute_stays_the_class_after_submodule_import():
    """After importing the submodule, approaches.EDHiE is the class. (implied)"""
    import SRToolkit.approaches as package

    assert package.EDHiE is EDHiE


@pytest.mark.parametrize("missing", ["torch", "pymoo"])
def test_edhie_without_dependency_raises_on_instantiation(missing):
    """Without the extra, EDHiE imports; instantiating raises. (clause)"""
    # Decided: the ImportError names the approaches extra and chains the original ImportError.
    code = f"""
        import sys
        sys.modules[{missing!r}] = None
        from SRToolkit.approaches import EDHiE
        try:
            EDHiE()
        except ImportError as error:
            print("approaches" in str(error), isinstance(error.__cause__, ImportError))
    """
    assert _run_python(code) == "True True"


class _FakeEDHiE:
    pass


@pytest.mark.parametrize(
    "name, value", [("EDHiE", _FakeEDHiE), ("OtherName", object())], ids=["edhie-class", "other-name"]
)
def test_package_attributes_can_still_be_assigned(monkeypatch, name, value):
    """Assigning a package attribute (e.g. to mock EDHiE) works. (implied)"""
    import SRToolkit.approaches as package

    monkeypatch.setattr(package, name, value, raising=False)
    assert getattr(package, name) is value


def test_unknown_attribute_raises():
    """Any other missing package attribute raises AttributeError. (clause)"""
    import SRToolkit.approaches as package

    with pytest.raises(AttributeError, match="NoSuchApproach"):
        getattr(package, "NoSuchApproach")
