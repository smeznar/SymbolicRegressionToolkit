# Parts of this file are based on https://github.com/dso-org/deep-symbolic-optimization-pytorch,
# which has the following licence:
#
# BSD 3-Clause License
#
# Copyright (c) 2018, Lawrence Livermore National Security, LLC
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Deep Symbolic Regression (Petersen et al., ICLR 2021) for SRToolkit.

A small recurrent network writes expressions one symbol at a time, operators before their operands
(prefix order). Its input is the parent and the left sibling of the symbol to be written. After each
batch, the network is trained to make the best few percent of the expressions more likely (a
risk-seeking policy gradient)::

    from dsr import DSR  # as an installed bundle: from srtk_bundles.dsr_<version>.dsr import DSR
    from SRToolkit.dataset import Nguyen

    dataset = Nguyen().create_dataset("NG-1").replace(budget=20000)
    results = dataset.evaluate_approach(DSR(), num_experiments=1, initial_seed=0)

The symbols and the constraints come from the task; its reference grammar is not used. Every constraint
with a ``partial_check`` excludes symbols while an expression is written, custom ones included.
``ConsistentUnits`` and custom constraints make sampling about 30 times slower; the other built-in ones
are fast. A constraint that would leave no symbol gives way, advisory ones before required ones; the maximum
length always holds. Required constraints are also checked on the finished expression: one that fails is
rejected and gets the reward 0. Advisory constraints without a ``partial_check`` are ignored.

**With genetic programming** (Mundhenk et al., NeurIPS 2021), each batch of the network is the first
population of a few generations of GP. The network then learns from the best expressions of both and
writes the next batch. It is off by default, but in our experiments with small budgets (10,000 to 20,000
evaluations), DSR performed much better with it::

    from SRToolkit.approaches import GeneticProgramming

    gp = GeneticProgramming(p_crossover=0.5, p_subtree_mutation=0.5, tournament_size=5)
    approach = DSR(gp=gp, generations=20)

GP follows the required constraints and ``max_length``, but not the advisory constraints or the other
options of ``DSR``. So it can find expressions that the network could not write. They count as results,
but the network does not learn from them.

**Budget**: repeated expressions are skipped, and skipped expressions count only towards ``generated``.
A network that keeps writing the same expressions can therefore end the run on the evaluator's
``max_consecutive_skips``, unless the budget limits ``generated`` or ``steps``.

Based on the authors' PyTorch code (https://github.com/dso-org/deep-symbolic-optimization-pytorch),
BSD 3-Clause License, Copyright (c) 2018, Lawrence Livermore National Security, LLC. The main
differences in the defaults:

- ``batch_size`` is 100 instead of 1,000 and ``learning_rate`` 0.0025 instead of 0.0005, for smaller
  budgets.
- The task limits the constants, to 8 if it sets no limit (the authors allow 3), and trigonometric
  functions may be nested unless it has a ``NoNesting`` constraint.
- There is no minimum length (the authors use 4 symbols).
"""

import math
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
import torch
from torch import nn

from SRToolkit.approaches import Approach, Candidate, GeneticProgramming
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.ranking import RMSERanking
from SRToolkit.utils import Expression, Node, SymbolLibrary
from SRToolkit.utils.expression_constraints import (
    ExpressionConstraint,
    MaxConstants,
    MaxSymbolCount,
    MaxTreeDepth,
    MaxTreeSize,
    NoNesting,
    RequiredVariables,
    allowed_symbols,
)
from SRToolkit.utils.partial_expression import PartialExpression

if TYPE_CHECKING:
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
    from SRToolkit.utils.types import ModelResult

# Limits for a task that sets none.
_MAX_LENGTH, _MAX_CONSTANTS = 64, 8

# How many of GP's expressions the network can learn from per batch, and the length and weight of the
# priority queue.
_NUM_FROM_GP, _QUEUE_LENGTH, _QUEUE_WEIGHT = 50, 10, 200

# Constraints that _prior checks for the whole batch at once.
_BATCHED = (MaxConstants, MaxSymbolCount, MaxTreeDepth, MaxTreeSize, NoNesting, RequiredVariables)


class _Network(nn.Module):
    """An LSTM that gives a score (logit) to every symbol, from one-hot parents and siblings."""

    def __init__(self, num_symbols: int, hidden_size: int) -> None:
        super().__init__()
        self.num_symbols = num_symbols
        # One more than the symbols, for "no parent" and "no sibling".
        self.lstm = nn.LSTM(2 * (num_symbols + 1), hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, num_symbols)
        for parameter in self.parameters():
            limit = 0.1 if parameter.dim() == 1 else math.sqrt(3 / sum(parameter.shape))
            nn.init.uniform_(parameter, -limit, limit)

    def forward(self, parents: torch.Tensor, siblings: torch.Tensor, hidden=None):
        one_hot = nn.functional.one_hot(torch.stack([parents, siblings], dim=-1), self.num_symbols + 1)
        output, hidden = self.lstm(one_hot.flatten(-2).float(), hidden)
        return self.output(output), hidden


@dataclass
class _Rules:
    """What the required, or the advisory, constraints say about the symbols; the arrays have a column per symbol.

    ``limited`` has a row per group of symbols that may occur only ``limits`` times, and ``not_nested`` one
    per group that must not be nested. ``variables`` marks the required ones. ``others`` are the constraints
    that are asked about one expression at a time.
    """

    max_length: float
    max_depth: float
    limits: np.ndarray
    limited: np.ndarray
    not_nested: np.ndarray
    variables: np.ndarray
    others: list[ExpressionConstraint]


@dataclass
class _Batch:
    """Sampled expressions in prefix order, one per row, padded after their ``lengths``.

    ``symbols``, ``parents`` and ``siblings`` hold symbol indices, with the number of symbols for "none".
    ``priors`` holds what the rules added to the logits.
    """

    symbols: np.ndarray
    parents: np.ndarray
    siblings: np.ndarray
    priors: np.ndarray
    lengths: np.ndarray


@dataclass
class _Search:
    """The search state: the network, its optimizer and random generator, and what it will learn from.

    ``batch`` and its ``rewards`` are kept until the network is trained. ``gp`` is the state of GP while it
    runs, for ``generation`` steps so far. ``from_gp`` holds the rewards of its best expressions, and
    ``queue`` those of the best of the whole run, by their symbols in prefix order.
    """

    network: _Network
    optimizer: torch.optim.Optimizer
    generator: torch.Generator
    batch: _Batch | None = None
    rewards: np.ndarray | None = None
    gp: Any = None
    generation: int = 0
    from_gp: dict[tuple[int, ...], float] = field(default_factory=dict)
    queue: dict[tuple[int, ...], float] = field(default_factory=dict)


def _best(rewards: dict[tuple[int, ...], float], n: int) -> dict[tuple[int, ...], float]:
    # The n highest rewards, the highest first.
    return dict(sorted(rewards.items(), key=lambda item: -item[1])[:n])


class DSR(Approach):
    """Deep symbolic regression: a recurrent network that learns to write better expressions.

    Each step samples ``batch_size`` expressions, evaluates them and trains the network once on the
    best of them. With ``gp``, ``generations`` steps of genetic programming follow each batch before the
    network is trained. The seed makes runs reproducible, and a stopped run can be resumed. See the
    module docstring for an example and for how the task's constraints are followed.

    Args:
        batch_size: Expressions sampled per step. The authors use 1,000 with a ``learning_rate`` of
            0.0005, for 2,000,000 sampled expressions.
        epsilon: Share of the expressions that trains the network, those with the lowest errors. The worst
            of them only sets the baseline, so with 0.05 it takes more than 20 expressions to learn from
            the errors. With ``training="priority_queue"``, they only get the entropy bonus.
        learning_rate: Learning rate of the Adam optimizer.
        entropy_weight: Reward for staying undecided, which keeps the network from settling too early.
        entropy_gamma: Factor by which that reward shrinks from one symbol to the next. ``1`` for the
            same reward at every symbol.
        hidden_size: Units of the LSTM, the recurrent network.
        max_length: Largest number of symbols in an expression, brackets not counted. ``None`` for the
            limit the task requires (``MaxTreeSize`` or the ``max_size`` of ``RequiredVariables``), or 64
            if it requires none. If several are given, the smallest holds. An advisory limit is followed
            like the other advisory constraints.
        max_constants: Largest number of free constants in an expression. ``None`` for the task's limit
            (``MaxConstants``), or 8 if it has none. If both are given, the smaller holds. It does not limit
            ``gp``; a ``MaxConstants`` the task requires limits both.
        use_advisory: Whether to follow the task's advisory constraints too, not only the required
            ones. Those without a ``partial_check`` are ignored.
        avoid_redundant: Whether to leave out what only makes an expression longer: a function of its
            inverse (``exp(ln(x))``) or of a free constant (``sin(C)``), an operator between two free
            constants (``C + C``), and expressions without a variable.
        soft_length: ``(length, spread)``. Expressions are discouraged from ending before ``length``
            symbols and from growing after it, more strongly with a smaller ``spread``. Most end a little
            later, since open operands must still be written: with ``(10, 5)`` often around 15 to 20 symbols.
            ``"auto"`` is ``(10, 5)``, with half the largest length, advisory limits included, in place of
            10 if that is smaller. ``None`` turns this off.
        uniform_arity: Whether operators, functions and operands start out equally likely as groups,
            instead of all symbols being equally likely.
        gp: Genetic programming that continues from each batch of the network, or ``None`` for none. Its
            ``population_size`` is replaced by ``batch_size``, and the batch is the first population
            whatever its ``init``. It must have ``constants="fit"``, since the network cannot write numbers.
        generations: Steps of ``gp`` after each batch. With ``replacement="steady_state"``, a step is a
            single new expression. Only used with ``gp``.
        training: What the network learns from. ``"policy_gradient"``: the best ``epsilon`` of the batch and
            the 50 best expressions of ``gp`` together. ``"priority_queue"``: one of the 10 best
            expressions of the whole run, drawn at random. ``"auto"``: the queue with ``gp``, the policy
            gradient without.
        name: Name of the approach in the results.

    Raises:
        ValueError: If an option is invalid or ``gp`` does not fit the other options; the message names it.

    See Also:
        - ``SRToolkit.approaches.GP.GeneticProgramming``: evolves expressions instead of training a network.
        - ``SRToolkit.approaches.ProGED.ProGED``: samples from a grammar without learning from the errors.

    References:
        Petersen et al., Deep symbolic regression: Recovering mathematical expressions from data via
        risk-seeking policy gradients, ICLR 2021.

        Mundhenk et al., Symbolic Regression via Neural-Guided Genetic Programming Population
        Seeding, NeurIPS 2021.
    """

    def __init__(
        self,
        batch_size: int = 100,
        epsilon: float = 0.05,
        learning_rate: float = 0.0025,
        entropy_weight: float = 0.03,
        entropy_gamma: float = 0.7,
        hidden_size: int = 32,
        max_length: int | None = None,
        max_constants: int | None = None,
        use_advisory: bool = True,
        avoid_redundant: bool = True,
        soft_length: tuple[float, float] | Literal["auto"] | None = "auto",
        uniform_arity: bool = True,
        gp: GeneticProgramming | None = None,
        generations: int = 20,
        training: Literal["auto", "policy_gradient", "priority_queue"] = "auto",
        *,
        name: str = "DSR (SRToolkit)",
    ) -> None:
        super().__init__(name)
        at_least_one = {"batch_size": batch_size, "hidden_size": hidden_size, "generations": generations}
        for option, value in {**at_least_one, "max_length": max_length}.items():
            if value is not None and value < 1:
                raise ValueError(f"[DSR] {option} must be at least 1, got {value}.")
        for option, share in {"epsilon": epsilon, "entropy_gamma": entropy_gamma}.items():
            if not 0 < share <= 1:
                raise ValueError(f"[DSR] {option} must be above 0 and at most 1, got {share}.")
        if learning_rate <= 0:
            raise ValueError(f"[DSR] learning_rate must be positive, got {learning_rate}.")
        if entropy_weight < 0:
            raise ValueError(f"[DSR] entropy_weight must not be negative, got {entropy_weight}.")
        if max_constants is not None and max_constants < 0:
            raise ValueError(f"[DSR] max_constants must not be negative, got {max_constants}.")
        if isinstance(soft_length, str) and soft_length != "auto":
            raise ValueError(f"[DSR] soft_length must be 'auto', None or (length, spread), got {soft_length!r}.")
        if isinstance(soft_length, tuple) and soft_length[1] <= 0:
            raise ValueError(f"[DSR] The spread of soft_length must be positive, got {soft_length[1]}.")
        if training not in ("auto", "policy_gradient", "priority_queue"):
            raise ValueError(f"[DSR] training must be 'auto', 'policy_gradient' or 'priority_queue', got {training!r}.")
        if gp is not None and gp.constants == "evolve":
            raise ValueError("[DSR] gp must have constants='fit': the network cannot write numbers.")
        if gp is not None and gp.replacement == "generational" and gp.elites >= batch_size:
            raise ValueError(f"[DSR] gp must have fewer elites than batch_size ({batch_size}), got {gp.elites}.")
        self.batch_size = batch_size
        self.epsilon = epsilon
        self.learning_rate = learning_rate
        self.entropy_weight = entropy_weight
        self.entropy_gamma = entropy_gamma
        self.hidden_size = hidden_size
        self.max_length = max_length
        self.max_constants = max_constants
        self.use_advisory = use_advisory
        self.avoid_redundant = avoid_redundant
        self.soft_length = soft_length
        self.uniform_arity = uniform_arity
        self.gp = gp
        self.generations = generations
        self.training = training
        self._symbols: list[str] = []

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Rebuild the approach from its ``to_dict`` form, ``gp`` included.

        Returns:
            The approach.
        """
        if d.get("gp") is not None:
            d = {**d, "gp": Approach.from_dict(d["gp"])}
        return super().from_dict(d)

    @property
    def adaptation_scope(self) -> Literal["never", "once", "experiment"]:
        """``"experiment"``: the symbols are taken from the task before every search."""
        return "experiment"

    def adapt(
        self,
        X: np.ndarray,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
        seed: int | None = None,
    ) -> None:
        """Take the symbols and the constraints of the task. Nothing is random, so ``seed`` is not used.

        Raises:
            ValueError: If the symbol library has no variables.
        """
        library = background_knowledge.symbol_library
        groups = {kind: library.get_symbols_of_type(kind) for kind in ("op", "fn", "var", "const", "lit")}
        if not groups["var"]:
            raise ValueError("[DSR] The symbol library has no variables.")
        self._symbols = [symbol for group in groups.values() for symbol in group]
        self._arity = np.array([{"op": 2, "fn": 1}.get(kind, 0) for kind, group in groups.items() for _ in group])
        self._is_variable = np.isin(self._symbols, groups["var"])
        self._is_constant = np.isin(self._symbols, groups["const"])
        # Row p marks the functions that p undoes; the last row is for "no parent".
        inverses = [(library[s].extras or {}).get("inverse") for s in self._symbols]
        self._undoes = np.array([[inverse == p for inverse in inverses] for p in [*self._symbols, ""]])

        advisory = list(background_knowledge.constraints) if self.use_advisory else []
        constraints = [*required_constraints, *advisory]
        max_constants = self.max_constants
        if max_constants is None and not any(type(c) is MaxConstants for c in constraints):
            max_constants = _MAX_CONSTANTS
        own = [] if max_constants is None else [MaxConstants(max_constants)]

        def mark(groups: list) -> np.ndarray:
            rows = [np.isin(self._symbols, list(group)) for group in groups]
            return np.array(rows, dtype=bool).reshape(-1, len(self._symbols))

        def rules(constraints: Sequence[ExpressionConstraint]) -> _Rules:
            # Exact types: a subclass may check something else.
            limits: list[tuple[int, Iterable[str]]]
            limits = [(c.limit, groups["const"]) for c in constraints if type(c) is MaxConstants]
            limits += [(c.limit, c.symbols) for c in constraints if type(c) is MaxSymbolCount]
            required = [c.variables for c in constraints if type(c) is RequiredVariables]
            lengths = [c.limit for c in constraints if type(c) is MaxTreeSize]
            lengths += [c.max_size for c in constraints if type(c) is RequiredVariables and c.max_size is not None]
            return _Rules(
                max_length=min(lengths, default=math.inf),
                max_depth=min((c.limit for c in constraints if type(c) is MaxTreeDepth), default=math.inf),
                limits=np.array([limit for limit, _ in limits]),
                limited=mark([symbols for _, symbols in limits]),
                not_nested=mark([c.symbols for c in constraints if type(c) is NoNesting]),
                variables=np.any(mark([groups["var"] if v is None else v for v in required]), axis=0),
                others=[
                    c
                    for c in constraints
                    if type(c) not in _BATCHED and type(c).partial_check is not ExpressionConstraint.partial_check
                ],
            )

        self._library = library
        self._rules = [rules([*required_constraints, *own]), rules(advisory)]
        self._rules[1].variables |= self._rules[0].variables  # an advisory limit keeps room for all of them
        # The maximum that always holds. A shorter advisory limit is one of the rules that can give way.
        max_length = min(self._rules[0].max_length, self.max_length or math.inf)
        self._max_length = _MAX_LENGTH if max_length == math.inf else max(1, int(max_length))
        aim = min(10, self._max_length / 2, self._rules[1].max_length / 2)
        self._soft_length = (aim, 5) if self.soft_length == "auto" else self.soft_length
        if self.gp is not None:
            self._gp = copy(self.gp)  # the user's object stays as it is
            self._gp.population_size = self.batch_size
            self._gp.max_length = min(self._max_length, self.gp.max_length or self._max_length)
            # Trees of the smallest depth must fit; a full one of depth d has up to 2**d - 1 symbols.
            smallest, largest = self.gp.init_depth
            self._gp.init_depth = (min(smallest, int(math.log2(self._gp.max_length + 1))), largest)
            self._gp.adapt(X, background_knowledge, required_constraints, seed)

    def start(self, evaluator: Evaluator, seed: int | None = None) -> _Search:
        """Create a new, untrained network.

        Without a ``seed`` every search is different. PyTorch's global random state is not changed.

        Returns:
            The search state.

        Raises:
            RuntimeError: If ``adapt`` has not been called.
        """
        if not self._symbols:
            raise RuntimeError("DSR.start() must be called after adapt().")
        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(int(seed) % 2**64)  # PyTorch takes only 64-bit Python ints
        with torch.random.fork_rng(devices=[]):  # layers draw their weights from PyTorch's global state
            torch.default_generator.manual_seed(generator.initial_seed())  # leaves the GPU's state alone
            network = _Network(len(self._symbols), self.hidden_size)
        return _Search(network, torch.optim.Adam(network.parameters(), lr=self.learning_rate), generator)

    def ask(self, evaluator: Evaluator, state: _Search) -> "list[Candidate | list[str] | Expression | None]":
        """Sample ``batch_size`` expressions from the network, or make the next generation of ``gp``.

        An expression that was evaluated before or occurs earlier in the batch is skipped as
        ``"evaluated"``, and one that fails a pre-check of a required constraint as ``"rejected"``.

        Returns:
            One candidate per expression.
        """
        if state.gp is not None:
            return self._gp.ask(evaluator, state.gp)
        state.batch = self._sample(state)
        candidates: list[Candidate | list[str] | Expression | None] = []
        proposed = set()
        for symbols, length in zip(state.batch.symbols, state.batch.lengths):
            expr = self._expression(symbols[:length], evaluator.symbol_library)
            key = tuple(evaluator.stored_tokens(expr))
            if key in proposed or evaluator.get_model(expr) is not None:
                candidates.append(Candidate(expr, skip="evaluated"))
            elif evaluator.check_constraints(expr)[0]:
                candidates.append(Candidate(expr, skip="rejected"))
            else:
                candidates.append(Candidate(expr))
                proposed.add(key)
        return candidates

    def tell(
        self,
        evaluator: Evaluator,
        state: _Search,
        candidates: "list[Candidate | list[str] | Expression | None]",
        results: "list[ModelResult | None]",
    ) -> None:
        """Train the network on the best expressions; with ``gp``, only after its last generation.

        The reward of an expression is ``1 / (1 + error)``. The error is the NRMSE if the task ranks by
        RMSE, and otherwise the ranking's own; a negative one gets ``2 - 1 / (1 - error)``. Rejected and
        failed expressions get ``0``. An expression that was evaluated before counts again, with its
        earlier result.
        """
        rewards = np.zeros(len(results))
        for i, (candidate, result) in enumerate(zip(candidates, results)):
            if result is not None and result.status == "ok":
                error = result.error
                if type(evaluator.ranking) is RMSERanking:  # a subclass may rank by something else
                    error = evaluator.get_metric(candidate.expr, "nrmse")  # type: ignore[union-attr, arg-type]
                rewards[i] = 1 / (1 + error) if error >= 0 else 2 - 1 / (1 - error)
        if state.gp is None:
            state.rewards, state.generation, state.from_gp = rewards, 0, {}
            if self.gp is not None:
                seed = int(torch.randint(2**62, (1,), generator=state.generator))
                state.gp = self._gp.start(evaluator, seed)
        else:
            state.generation += 1
            index = {symbol: i for i, symbol in enumerate(self._symbols)}
            for candidate, reward in zip(candidates, rewards):
                symbols = candidate.expr.tree.to_list(self._library, notation="prefix")  # type: ignore[union-attr]
                if reward > 0 and len(symbols) <= self._max_length and all(symbol in index for symbol in symbols):
                    state.from_gp[tuple(index[symbol] for symbol in symbols)] = float(reward)
            state.from_gp = _best(state.from_gp, _NUM_FROM_GP)
        if state.gp is not None:
            self._gp.tell(evaluator, state.gp, candidates, results)  # the network's batch is its first population
            if state.generation < self.generations:
                return
            state.gp = None
        self._train(state)

    def _train(self, state: _Search) -> None:
        batch, rewards = state.batch, state.rewards
        state.batch = state.rewards = None
        assert batch is not None and rewards is not None  # set by ask and tell
        sequences = [tuple(row[:length].tolist()) for row, length in zip(batch.symbols, batch.lengths)]
        writable = np.arange(len(rewards))
        if state.from_gp:
            sequences += state.from_gp
            rewards = np.array([*rewards, *state.from_gp.values()])
            batch = self._replay(sequences)
            chosen = np.take_along_axis(batch.priors, batch.symbols[..., None], axis=2)[..., 0]
            unwritten = np.arange(chosen.shape[1]) >= batch.lengths[:, None]
            writable = np.flatnonzero((np.isfinite(chosen) | unwritten).all(axis=1))
        baseline = np.quantile(rewards[writable], 1 - self.epsilon, method="higher")
        best = writable[rewards[writable] >= baseline]
        log_likelihood, entropy = self._terms(state, batch, best)
        if self.training == "priority_queue" or (self.training == "auto" and self.gp is not None):
            found = {sequences[i]: float(rewards[i]) for i in writable if rewards[i] > 0}
            state.queue = _best({**state.queue, **found}, _QUEUE_LENGTH)
            if not state.queue:
                return
            drawn = int(torch.randint(len(state.queue), (1,), generator=state.generator))
            log_likelihood, _ = self._terms(state, self._replay([list(state.queue)[drawn]]), np.array([0]))
            gain = _QUEUE_WEIGHT * log_likelihood
        else:
            gain = torch.tensor(rewards[best] - baseline, dtype=torch.float32) * log_likelihood
        loss = -(gain.mean() + self.entropy_weight * entropy.mean())
        state.optimizer.zero_grad()
        loss.backward()
        state.optimizer.step()

    def _terms(self, state: _Search, batch: _Batch, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        # The log-likelihood and the discounted entropy of some expressions of a batch under the network.
        parents, siblings, symbols, priors = (
            torch.tensor(a[rows]) for a in (batch.parents, batch.siblings, batch.symbols, batch.priors)
        )
        logits, _ = state.network(parents, siblings)
        log_p = torch.log_softmax(logits + priors, dim=-1)
        written = torch.arange(symbols.shape[1]) < torch.tensor(batch.lengths[rows])[:, None]
        log_likelihood = (log_p.gather(-1, symbols[..., None])[..., 0] * written).sum(dim=1)
        # Excluded symbols have p = 0 and log_p = -inf; they add nothing to the entropy.
        entropy = -(log_p.exp() * log_p.masked_fill(log_p.isinf(), 0)).sum(dim=-1)
        entropy = (entropy * written * self.entropy_gamma ** torch.arange(symbols.shape[1])).sum(dim=1)
        return log_likelihood, entropy

    @torch.no_grad()
    def _sample(self, state: _Search) -> _Batch:
        hidden = None

        def choose(parents: np.ndarray, siblings: np.ndarray, prior: np.ndarray) -> np.ndarray:
            nonlocal hidden
            logits, hidden = state.network(torch.tensor(parents)[:, None], torch.tensor(siblings)[:, None], hidden)
            p = torch.softmax(logits[:, 0] + torch.tensor(prior), dim=-1)
            return torch.multinomial(p, 1, generator=state.generator)[:, 0].numpy()

        return self._write(self.batch_size, choose)

    def _replay(self, sequences: list[tuple[int, ...]]) -> _Batch:
        # The batch as if the network had sampled these expressions, given by their symbols in prefix order.
        length = max(map(len, sequences))
        columns = iter(np.array([[*symbols, *[0] * (length - len(symbols))] for symbols in sequences]).T)
        return self._write(len(sequences), lambda *_: next(columns))

    def _write(self, n: int, choose: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]) -> _Batch:
        # Write n expressions; choose gives the next symbol of each from the parents, siblings and priors.
        none = len(self._symbols)
        rows = np.arange(n)
        # A stack of open positions per expression, the next one to fill on top. Each has its parent, its left
        # sibling, its depth and which symbols are above it.
        parent = np.full((n, self._max_length + 1), none)
        sibling = np.full((n, self._max_length + 1), none)
        depth = np.ones((n, self._max_length + 1), dtype=int)
        above = np.zeros((n, self._max_length + 1, none), dtype=bool)
        num_open = np.ones(n, dtype=int)
        used = np.zeros((n, none), dtype=int)  # how often each symbol occurs
        # The unfinished expressions by row, if a constraint needs them.
        needed = any(rules.others for rules in self._rules)
        partials = {row: PartialExpression(self._library) for row in range(n if needed else 0)}
        columns: list[tuple[np.ndarray, ...]] = []
        while num_open.any():
            active, top = num_open > 0, np.maximum(num_open - 1, 0)
            parents, siblings, depths, ancestors = (a[rows, top] for a in (parent, sibling, depth, above))
            prior = self._prior(len(columns), parents, siblings, depths, ancestors, num_open, used, partials)
            symbols = choose(parents, siblings, prior)
            columns.append((symbols, parents, siblings, prior))

            used[rows[active], symbols[active]] += 1
            # A left operand becomes the sibling of the right one, which is open just below it.
            left = active & (np.append(self._arity, 0)[parents] == 2) & (siblings == none)
            sibling[rows[left], top[left] - 1] = symbols[left]
            # Open the operands of the new symbol, the left one on top.
            for operand in range(2):
                opens = active & (self._arity[symbols] > operand)
                at = rows[opens], top[opens] + operand
                parent[at], sibling[at], depth[at] = symbols[opens], none, depths[opens] + 1
                above[at] = ancestors[opens] | (np.arange(none) == symbols[opens, None])
            num_open += np.where(active, self._arity[symbols] - 1, 0)
            partials = {i: p.fill(self._symbols[symbols[i]]) for i, p in partials.items() if num_open[i]}
        symbols, parents, siblings, priors = (np.stack(column, axis=1) for column in zip(*columns))
        return _Batch(symbols, parents, siblings, priors, used.sum(axis=1))

    def _prior(
        self,
        position: int,
        parents: np.ndarray,
        siblings: np.ndarray,
        depths: np.ndarray,
        ancestors: np.ndarray,
        num_open: np.ndarray,
        used: np.ndarray,
        partials: dict[int, PartialExpression],
    ) -> np.ndarray:
        # What is added to the logits of the symbol at `position`: -inf excludes a symbol.
        arity = self._arity
        leaf, last = arity == 0, (num_open == 1)[:, None]  # a leaf at the last open position ends the expression
        still_open = num_open[:, None] - 1 + arity
        excluded = still_open > self._max_length - position - 1
        masks = []  # what each rule excludes: the required constraints, the advisory ones, then redundancy
        for rules in self._rules:
            # Every open position needs a symbol, and every required variable beyond those an operator too.
            missing = rules.variables & (used == 0)
            still_missing = missing.sum(axis=1, keepdims=True) - missing
            room = min(self._max_length, rules.max_length) - position - 1
            masks.append(still_open + 2 * np.maximum(still_missing - still_open, 0) > room)
            masks.append((depths >= rules.max_depth)[:, None] & ~leaf)
            masks.append((used @ rules.limited.T >= rules.limits) @ rules.limited)
            masks.append(ancestors @ rules.not_nested.T @ rules.not_nested)
            masks.append(last & leaf & (still_missing > 0))
            for constraint in rules.others:
                mask = np.zeros_like(excluded)
                for row, partial in partials.items():
                    allowed = allowed_symbols([constraint], partial)
                    mask[row] = [symbol not in allowed for symbol in self._symbols]
                masks.append(mask)
        if self.avoid_redundant:
            only_constants = (np.append(arity, 0)[parents] == 1) | np.append(self._is_constant, False)[siblings]
            no_variable = ~used[:, self._is_variable].any(axis=1, keepdims=True)
            masks.append(self._undoes[parents])
            masks.append(only_constants[:, None] & self._is_constant)
            masks.append(last & leaf & no_variable & ~self._is_variable)
        # A rule that would leave no symbol gives way. The evaluator still checks the constraints.
        for mask in masks:
            both = excluded | mask
            excluded = np.where(both.all(axis=1, keepdims=True), excluded, both)

        prior = np.where(excluded, -np.inf, 0.0)
        if self.uniform_arity:
            prior -= np.log(np.bincount(arity)[arity])
        if self._soft_length is not None:
            length, spread = self._soft_length
            prior -= (last & leaf if position < length else ~leaf) * (position - length) ** 2 / (2 * spread)
        return prior.astype(np.float32)

    def _expression(self, symbols: np.ndarray, library: SymbolLibrary) -> Expression:
        remaining = iter(symbols)

        def build() -> Node:
            index = next(remaining)
            left = build() if self._arity[index] > 0 else None
            right = build() if self._arity[index] == 2 else None
            return Node(self._symbols[index], left=left, right=right)

        return Expression.from_tree(build(), library)
