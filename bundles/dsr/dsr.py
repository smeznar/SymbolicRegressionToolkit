"""Deep Symbolic Regression (Petersen et al., ICLR 2021) for SRToolkit.

A small recurrent network writes expressions one symbol at a time, operators before their operands
(prefix order). Its input is the parent and the left sibling of the symbol to be written. After each
batch, the network is trained to make the best few percent of the expressions more likely (a
risk-seeking policy gradient)::

    from dsr import DSR
    from SRToolkit.dataset import Nguyen

    dataset = Nguyen().create_dataset("NG-1").replace(budget=20000)
    results = dataset.evaluate_approach(DSR(), num_experiments=1, initial_seed=0)

The symbols and the constraints come from the task; its reference grammar is not used. These
constraints exclude symbols while an expression is written: ``MaxConstants``, ``MaxSymbolCount``,
``MaxTokens`` (without counting brackets), ``MaxTreeDepth``, ``MaxTreeSize``, ``NoNesting`` and
``RequiredVariables``. The other required constraints, custom ones included, are checked on the
finished expression: one that fails is skipped and gets the reward 0. Other advisory constraints are
ignored.

Repeats are skipped too, and of a budget's counts only ``generated`` includes skipped expressions.
Unless the budget limits ``generated`` or ``steps``, a network that keeps writing the same expressions
can therefore end the run on the evaluator's ``max_consecutive_skips`` instead of on the budget.

Based on the authors' PyTorch code (https://github.com/dso-org/deep-symbolic-optimization-pytorch),
BSD 3-Clause License, Copyright (c) 2018, Lawrence Livermore National Security, LLC. The main
differences in the defaults:

- ``batch_size`` is 100 instead of 1,000 and ``learning_rate`` 0.0025 instead of 0.0005, for smaller
  budgets.
- The task limits the constants (the authors allow 3), and trigonometric functions may be nested
  unless it has a ``NoNesting`` constraint.
- There is no minimum length (the authors use 4 symbols).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from torch import nn

from SRToolkit.approaches import Approach, Candidate
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.ranking import RMSERanking
from SRToolkit.utils import Expression, Node, SymbolLibrary
from SRToolkit.utils.expression_constraints import (
    ExpressionConstraint,
    MaxConstants,
    MaxSymbolCount,
    MaxTokens,
    MaxTreeDepth,
    MaxTreeSize,
    NoNesting,
    RequiredVariables,
)

if TYPE_CHECKING:
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
    from SRToolkit.utils.types import ModelResult

# Limits for a task that sets none.
_MAX_LENGTH, _MAX_CONSTANTS = 64, 8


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
    """The search state: the network, its optimizer and random generator, and the batch from ``ask`` until ``tell``."""

    network: _Network
    optimizer: torch.optim.Optimizer
    generator: torch.Generator
    batch: _Batch | None = None


class DSR(Approach):
    """Deep symbolic regression: a recurrent network that learns to write better expressions.

    Each step samples ``batch_size`` expressions, evaluates them and trains the network once on the
    best of them. The seed makes runs reproducible, and a stopped run can be resumed.

    Args:
        batch_size: Expressions sampled per step. The authors use 1,000 with a ``learning_rate`` of
            0.0005, for 2,000,000 sampled expressions.
        epsilon: Share of the batch that trains the network, the expressions with the lowest errors.
            The worst of them only sets the baseline, so with 0.05 a batch of 20 or fewer learns
            nothing from the errors.
        learning_rate: Learning rate of the Adam optimizer.
        entropy_weight: Reward for staying undecided, which keeps the network from settling too early.
        entropy_gamma: Factor by which that reward shrinks from one symbol to the next. ``1`` for the
            same reward at every symbol.
        hidden_size: Units of the LSTM, the recurrent network.
        max_length: Largest number of symbols in an expression, brackets not counted. ``None`` for the
            task's limit (``MaxTreeSize`` or ``MaxTokens``), or 64 if it has none. If both are given,
            the smaller holds. ``MaxTokens`` also counts brackets, so an expression can still break it;
            prefer ``MaxTreeSize``.
        max_constants: Largest number of free constants in an expression. ``None`` for the task's limit
            (``MaxConstants``), or 8 if it has none. If both are given, the smaller holds.
        use_advisory: Whether to follow the task's advisory constraints too, not only the required
            ones. Only the kinds listed in the module docstring are followed.
        avoid_redundant: Whether to leave out what only makes an expression longer: a function of its
            inverse (``exp(ln(x))``) or of a free constant (``sin(C)``), an operator between two free
            constants (``C + C``), and expressions without a variable.
        soft_length: ``(length, spread)``. Expressions are discouraged from ending before ``length``
            symbols and from growing after it; a smaller ``spread`` discourages more. They end later,
            once all operands are written: with ``(10, 5)`` mostly after 14 to 19 symbols. ``"auto"`` is ``(10, 5)``, with half the
            maximum length in place of 10 if that is smaller. ``None`` turns this off.
        uniform_arity: Whether operators, functions and operands start out equally likely as groups,
            instead of all symbols being equally likely.
        name: Name of the approach in the results.

    Raises:
        ValueError: If an option is out of range; the message names it.

    See Also:
        - ``SRToolkit.approaches.GP.GeneticProgramming``: evolves expressions instead of training a network.
        - ``SRToolkit.approaches.ProGED.ProGED``: samples from a grammar without learning from the errors.

    References:
        Petersen et al., Deep symbolic regression: Recovering mathematical expressions from data via
        risk-seeking policy gradients, ICLR 2021.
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
        *,
        name: str = "DSR (SRToolkit)",
    ) -> None:
        super().__init__(name)
        for option, value in {"batch_size": batch_size, "hidden_size": hidden_size, "max_length": max_length}.items():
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
        self._symbols: list[str] = []

    @property
    def adaptation_scope(self) -> Literal["never", "once", "experiment"]:
        """``"experiment"``: the symbols are taken from the task before every search."""
        return "experiment"

    def adapt(
        self,
        X: np.ndarray,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
    ) -> None:
        """Take the symbols and the constraints of the task.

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

        constraints = [*required_constraints, *(background_knowledge.constraints if self.use_advisory else ())]

        def smallest(kinds: tuple[type, ...], own: int | None, fallback: int) -> int:
            limits = [c.limit for c in constraints if isinstance(c, kinds)]  # type: ignore[attr-defined]
            return min([*limits, *([] if own is None else [own])], default=fallback)

        # An expression has at least as many tokens as symbols, so MaxTokens limits the symbols too.
        self._max_length = max(1, smallest((MaxTreeSize, MaxTokens), self.max_length, _MAX_LENGTH))
        self._soft_length = (min(10, self._max_length / 2), 5) if self.soft_length == "auto" else self.soft_length
        self._max_depth = smallest((MaxTreeDepth,), None, self._max_length)
        max_constants = smallest((MaxConstants,), self.max_constants, _MAX_CONSTANTS)
        # One row per limited group of symbols, and per group that must not be nested.
        counts = [c for c in constraints if isinstance(c, MaxSymbolCount)]
        self._limits = np.array([max_constants, *(c.limit for c in counts)])
        self._limited = np.array([self._is_constant, *(np.isin(self._symbols, list(c.symbols)) for c in counts)])
        nesting = [np.isin(self._symbols, list(c.symbols)) for c in constraints if isinstance(c, NoNesting)]
        self._not_nested = np.array(nesting, dtype=bool).reshape(-1, len(self._symbols))
        self._is_required = np.zeros(len(self._symbols), dtype=bool)
        for c in constraints:
            if isinstance(c, RequiredVariables):
                self._is_required |= np.isin(self._symbols, groups["var"] if c.variables is None else c.variables)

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
        """Sample ``batch_size`` expressions from the network.

        An expression that was evaluated before or occurs earlier in the batch is skipped as
        ``"evaluated"``, and one that fails a pre-check of a required constraint as ``"rejected"``.
        Skipped expressions are not evaluated.

        Returns:
            One candidate per sampled expression.
        """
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
        """Train the network on the best expressions of the batch.

        The reward of an expression is ``1 / (1 + error)``. The error is the NRMSE if the task ranks by
        RMSE, and otherwise the ranking's own; a negative one gets ``2 - 1 / (1 - error)``. Rejected and failed expressions get ``0``. An expression that was
        evaluated before counts again, with its earlier result.
        """
        rewards = np.zeros(len(results))
        for i, (candidate, result) in enumerate(zip(candidates, results)):
            if result is not None and result.status == "ok":
                error = result.error
                if type(evaluator.ranking) is RMSERanking:  # a subclass may rank by something else
                    error = evaluator.get_metric(candidate.expr, "nrmse")  # type: ignore[union-attr, arg-type]
                rewards[i] = 1 / (1 + error) if error >= 0 else 2 - 1 / (1 - error)
        baseline = np.quantile(rewards, 1 - self.epsilon, method="higher")
        best = np.flatnonzero(rewards >= baseline)

        batch, state.batch = state.batch, None
        assert batch is not None  # set by ask
        parents, siblings, symbols, priors = (
            torch.tensor(a[best]) for a in (batch.parents, batch.siblings, batch.symbols, batch.priors)
        )
        logits, _ = state.network(parents, siblings)
        log_p = torch.log_softmax(logits + priors, dim=-1)
        written = torch.arange(symbols.shape[1]) < torch.tensor(batch.lengths[best])[:, None]
        log_likelihood = (log_p.gather(-1, symbols[..., None])[..., 0] * written).sum(dim=1)
        # Excluded symbols have p = 0 and log_p = -inf; they add nothing to the entropy.
        entropy = -(log_p.exp() * log_p.masked_fill(log_p.isinf(), 0)).sum(dim=-1)
        entropy = (entropy * written * self.entropy_gamma ** torch.arange(symbols.shape[1])).sum(dim=1)
        gain = torch.tensor(rewards[best] - baseline, dtype=torch.float32) * log_likelihood
        loss = -(gain + self.entropy_weight * entropy).mean()
        state.optimizer.zero_grad()
        loss.backward()
        state.optimizer.step()

    @torch.no_grad()
    def _sample(self, state: _Search) -> _Batch:
        n, none = self.batch_size, len(self._symbols)
        rows = np.arange(n)
        # A stack of open positions per expression, the next one to fill on top. Each has its parent, its left
        # sibling, its depth and which groups of self._not_nested it is inside.
        parent = np.full((n, self._max_length + 1), none)
        sibling = np.full((n, self._max_length + 1), none)
        depth = np.ones((n, self._max_length + 1), dtype=int)
        inside = np.zeros((n, self._max_length + 1, len(self._not_nested)), dtype=bool)
        num_open = np.ones(n, dtype=int)
        used = np.zeros((n, none), dtype=int)  # how often each symbol occurs
        columns: list[tuple[np.ndarray, ...]] = []
        hidden = None
        while num_open.any():
            active, top = num_open > 0, np.maximum(num_open - 1, 0)
            parents, siblings, depths, groups = (a[rows, top] for a in (parent, sibling, depth, inside))
            prior = self._prior(len(columns), parents, siblings, depths, groups, num_open, used)
            logits, hidden = state.network(torch.tensor(parents)[:, None], torch.tensor(siblings)[:, None], hidden)
            p = torch.softmax(logits[:, 0] + torch.tensor(prior), dim=-1)
            symbols = torch.multinomial(p, 1, generator=state.generator)[:, 0].numpy()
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
                inside[at] = groups[opens] | self._not_nested.T[symbols[opens]]
            num_open += np.where(active, self._arity[symbols] - 1, 0)
        symbols, parents, siblings, priors = (np.stack(column, axis=1) for column in zip(*columns))
        return _Batch(symbols, parents, siblings, priors, used.sum(axis=1))

    def _prior(
        self,
        position: int,
        parents: np.ndarray,
        siblings: np.ndarray,
        depths: np.ndarray,
        groups: np.ndarray,
        num_open: np.ndarray,
        used: np.ndarray,
    ) -> np.ndarray:
        # What is added to the logits of the symbol at `position`: -inf excludes a symbol.
        arity = self._arity
        leaf, last = arity == 0, (num_open == 1)[:, None]  # a leaf at the last open position ends the expression
        # What would be open and missing after each symbol. Every open position needs a symbol, and every
        # required variable beyond those an operator too.
        missing = self._is_required & (used == 0)
        still_missing = missing.sum(axis=1, keepdims=True) - missing
        still_open = num_open[:, None] - 1 + arity
        room = self._max_length - position - 1
        excluded = still_open + 2 * np.maximum(still_missing - still_open, 0) > room
        excluded |= (depths >= self._max_depth)[:, None] & ~leaf
        excluded |= (used @ self._limited.T >= self._limits) @ self._limited
        excluded |= groups @ self._not_nested
        excluded |= last & leaf & (still_missing > 0)
        constrained = excluded.copy()
        if self.avoid_redundant:
            only_constants = (np.append(arity, 0)[parents] == 1) | np.append(self._is_constant, False)[siblings]
            excluded |= self._undoes[parents] | (only_constants[:, None] & self._is_constant)
            no_variable = ~used[:, self._is_variable].any(axis=1, keepdims=True)
            excluded |= last & leaf & no_variable & ~self._is_variable
        # If no symbol is left, redundant ones are allowed. If there is still none, only the maximum length
        # holds; the evaluator still checks the constraints.
        excluded = np.where(excluded.all(axis=1, keepdims=True), constrained, excluded)
        excluded = np.where(excluded.all(axis=1, keepdims=True), still_open > room, excluded)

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
