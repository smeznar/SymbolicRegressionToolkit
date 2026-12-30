"""Genetic programming: evolving a population of expression trees (Koza, 1992).

[GeneticProgramming][SRToolkit.approaches.GP.GeneticProgramming] starts from a random population and
builds each next generation from it: expressions with a lower error are more likely to be chosen,
and crossover, mutation or copying turns the chosen ones into children. One step of the
[step interface][SRToolkit.approaches.approach] is one generation, or one child with
``replacement="steady_state"``. The search runs until the evaluator stops it.

The defaults follow Koza's genetic programming, except mainly that the constants of an expression are
fitted by the evaluator instead of evolved, and that the first population comes from the task's
grammar. ``constants="evolve"`` and ``init="half_and_half"`` give Koza's versions.

## Operations

An operation takes expressions and a random generator and returns one new expression or a tuple of
them. The number of its positional parameters is the number of expressions it needs:

- [sample][SRToolkit.approaches.GP.GeneticProgramming.sample]: none, a new random expression;
- [subtree_mutation][SRToolkit.approaches.GP.GeneticProgramming.subtree_mutation],
  [point_mutation][SRToolkit.approaches.GP.GeneticProgramming.point_mutation],
  [hoist_mutation][SRToolkit.approaches.GP.GeneticProgramming.hoist_mutation] and
  [shrink_mutation][SRToolkit.approaches.GP.GeneticProgramming.shrink_mutation]: one;
- [subtree_crossover][SRToolkit.approaches.GP.GeneticProgramming.subtree_crossover]: two.

[operations][SRToolkit.approaches.GP.GeneticProgramming.operations] names the ones that make
children. The attribute ``p_<name>`` is the probability that the operation ``name`` is picked. By
default one operation is picked at a time, so the probabilities sum to at most 1; the rest is the
probability of copying a parent. With ``combine_operations=True`` each operation has its own chance
instead.

A pick of crossover makes two children, so its share of the children can be larger than ``p_crossover``.
The second child is dropped with ``combine_operations=True``, with ``replacement="steady_state"``, or
when the generation has only one place left.

To change the search, subclass and override an operation or
[select][SRToolkit.approaches.GP.GeneticProgramming.select], or add an operation::

    class WithSwap(GeneticProgramming):
        def __init__(self, p_swap=0.1, name="GP-swap"):
            super().__init__(p_crossover=0.8, name=name)
            self.p_swap = p_swap

        def operations(self):
            return {**super().operations(), "swap": self.swap}

        def swap(self, expr, *, rng):
            ...  # return a new Expression

## Limits and skips

A child over ``max_depth`` or ``max_length`` is replaced by its parent (for crossover, the parent in
the same position; for an operation without operands, a selected parent). A child that was evaluated
before keeps its earlier error, and one that fails a pre-check of a required constraint gets the
error ``inf``; both are skipped, and of a budget's counts only ``generated`` includes them. Unless
the budget limits ``generated`` or ``steps``, a population that has converged can therefore end the
run on the evaluator's ``max_consecutive_skips`` instead of on the budget. ``retry_repeats=True``
makes another child in place of a repeat.
"""

import inspect
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from SRToolkit.evaluation import Evaluator
from SRToolkit.utils import Expression, Grammar, Node, SymbolLibrary
from SRToolkit.utils.expression_constraints import ExpressionConstraint
from SRToolkit.utils.expression_tree import is_float
from SRToolkit.utils.free_constants import uniform_default

from .approach import Approach, Candidate

if TYPE_CHECKING:
    # Imported for annotations only: SRToolkit.dataset imports the approaches.
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
    from SRToolkit.utils.types import ModelResult

_SAMPLING_ATTEMPTS = 1000  # give up after this many samples in a row that are invalid or over a limit
_RETRIES = 10  # repeats dropped per child, on average over a generation, before they are kept


@dataclass
class _GPSearch:
    """The search state: the random generator and the current population with its errors.

    ``identities`` holds the ``_identity`` of each expression, for ``replacement="steady_state"`` only.
    """

    rng: np.random.Generator
    population: list[Expression] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    identities: list[tuple] = field(default_factory=list)


def _identity(evaluator: Evaluator, expr: Expression) -> tuple:
    # Expressions with the same identity are one model to the evaluator.
    return tuple(evaluator.stored_tokens(expr)), expr.free_constants


def _num_operands(operation: Callable[..., Any]) -> int:
    return sum(p.kind != p.KEYWORD_ONLY for p in inspect.signature(operation).parameters.values())


class GeneticProgramming(Approach):
    """Genetic programming on expression trees.

    Random expressions come from the task's grammar by default. The seed makes runs reproducible, and
    a stopped run can be resumed. See the [module overview][SRToolkit.approaches.GP] for how a
    generation is made and how to add your own operations.

    Args:
        population_size: Number of expressions in a generation.
        init: Where random expressions come from, for the first population, ``p_random`` and new
            subtrees: ``"grammar"`` samples the task's grammar; ``"full"`` builds trees with every
            leaf at the same depth, ``"grow"`` trees of any shape up to that depth with an operator
            or function at the root, and ``"half_and_half"`` either with equal chance. The last three
            pick the symbols of the library uniformly and ignore the grammar.
        init_depth: Smallest and largest depth of these trees, drawn uniformly for each. A single
            variable has depth 1. Not used by ``"grammar"``.
        selection: How parents are chosen (see
            [select][SRToolkit.approaches.GP.GeneticProgramming.select]).
        tournament_size: Number of expressions drawn to choose one parent. A larger value favours
            good expressions more strongly. Only used by ``"tournament"``.
        replacement: ``"generational"`` replaces the whole population except the elites in each step.
            ``"steady_state"`` adds one child per step and drops the worst expression when there are
            too many. It keeps each expression once, so the population can start below
            ``population_size`` and grow to it.
        elites: Number of best expressions kept unchanged in the next generation. Not used by ``"steady_state"``.
        p_crossover: Probability of [subtree_crossover][SRToolkit.approaches.GP.GeneticProgramming.subtree_crossover].
        p_subtree_mutation: Probability of [subtree_mutation][SRToolkit.approaches.GP.GeneticProgramming.subtree_mutation].
        p_point_mutation: Probability of [point_mutation][SRToolkit.approaches.GP.GeneticProgramming.point_mutation].
        p_hoist_mutation: Probability of [hoist_mutation][SRToolkit.approaches.GP.GeneticProgramming.hoist_mutation].
        p_shrink_mutation: Probability of [shrink_mutation][SRToolkit.approaches.GP.GeneticProgramming.shrink_mutation].
        p_random: Probability of [sample][SRToolkit.approaches.GP.GeneticProgramming.sample], a new
            random expression.
        combine_operations: ``False`` picks one operation at a time. ``True`` applies the operations
            to a child one after another, each with its own probability, and uses only the first child
            of crossover; a new random expression replaces the parent before the others are applied.
        p_inner_node: Probability that an operation picks an operator or function rather than a
            variable or constant.
        max_depth: Largest depth of an expression, counted as for ``init_depth``.
        max_length: Largest number of symbols in an expression, brackets not counted
            (``(X_0+X_1)*X_0`` has 5), or ``None`` for no limit.
        parsimony: Penalty per symbol, added to the errors when parents are chosen. It favours short
            expressions; which ones survive depends on the errors alone. It is in the units of the
            error: for RMSE, start with 0.0001 to 0.001 times the standard deviation of ``y``.
        constants: ``"fit"`` lets the evaluator fit the constants of each expression. ``"evolve"``
            writes them as numbers, drawn from the prior of the task's
            [default_constant][SRToolkit.dataset.background_knowledge.BackgroundKnowledge]. Evaluation
            is cheaper, but only the operations change the values: use it with ``p_point_mutation``.
        retry_repeats: ``True`` makes another child in place of one that was evaluated before, up to a
            limit. The dropped children are not recorded.
        name: Name of the approach (see [Approach][SRToolkit.approaches.approach.Approach]).

    Raises:
        ValueError: If an option is unknown, a size, limit or probability is out of range, ``elites``
            is negative or, with ``"generational"``, not below ``population_size``, or the probabilities of the operations sum to more than
            1 without ``combine_operations``.

    See Also:
        - [ProGED][SRToolkit.approaches.ProGED.ProGED]: samples from the same grammar without learning
          from the errors.
        - [BackgroundKnowledge.sampling_grammar][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.sampling_grammar]:
          the grammar random expressions come from.

    Examples:
        >>> from SRToolkit.dataset import Nguyen
        >>> dataset = Nguyen().create_dataset("NG-1").replace(budget=2000)
        >>> results = dataset.evaluate_approach(
        ...     GeneticProgramming(population_size=100), num_experiments=1, initial_seed=0, verbose=False
        ... )
        >>> results[0].success
        True

    References:
        [Koza (1992)][cite-gp]
    """

    def __init__(
        self,
        population_size: int = 500,
        init: Literal["grammar", "half_and_half", "grow", "full"] = "grammar",
        init_depth: tuple[int, int] = (2, 6),
        selection: Literal["tournament", "roulette", "rank"] = "tournament",
        tournament_size: int = 7,
        replacement: Literal["generational", "steady_state"] = "generational",
        elites: int = 1,
        p_crossover: float = 0.9,
        p_subtree_mutation: float = 0.1,
        p_point_mutation: float = 0.0,
        p_hoist_mutation: float = 0.0,
        p_shrink_mutation: float = 0.0,
        p_random: float = 0.0,
        combine_operations: bool = False,
        p_inner_node: float = 0.9,
        max_depth: int = 17,
        max_length: int | None = None,
        parsimony: float = 0.0,
        constants: Literal["fit", "evolve"] = "fit",
        retry_repeats: bool = False,
        *,
        name: str = "GP",
    ) -> None:
        super().__init__(name)
        choices = {
            "init": (init, ("grammar", "half_and_half", "grow", "full")),
            "selection": (selection, ("tournament", "roulette", "rank")),
            "replacement": (replacement, ("generational", "steady_state")),
            "constants": (constants, ("fit", "evolve")),
        }
        for arg, (choice, allowed) in choices.items():
            if choice not in allowed:
                raise ValueError(f"[GeneticProgramming] {arg} must be one of {allowed}, got {choice!r}.")
        at_least_one = {"population_size": population_size, "tournament_size": tournament_size, "max_depth": max_depth}
        if max_length is not None:
            at_least_one["max_length"] = max_length
        for arg, value in at_least_one.items():
            if value < 1:
                raise ValueError(f"[GeneticProgramming] {arg} must be at least 1, got {value}.")
        if elites < 0 or (replacement == "generational" and elites >= population_size):
            raise ValueError(
                f"[GeneticProgramming] elites must be at least 0 and below population_size ({population_size}), "
                f"got {elites}."
            )
        if init != "grammar" and not 1 <= init_depth[0] <= init_depth[1] <= max_depth:
            raise ValueError(
                f"[GeneticProgramming] init_depth must be (smallest, largest) between 1 and max_depth ({max_depth}), "
                f"got {init_depth}."
            )
        if parsimony < 0:
            raise ValueError(f"[GeneticProgramming] parsimony must not be negative, got {parsimony}.")
        if not 0 <= p_inner_node <= 1:
            raise ValueError(f"[GeneticProgramming] p_inner_node must be between 0 and 1, got {p_inner_node}.")
        self.population_size = population_size
        self.init = init
        self.init_depth = init_depth
        self.selection = selection
        self.tournament_size = tournament_size
        self.replacement = replacement
        self.elites = elites
        self.p_crossover = p_crossover
        self.p_subtree_mutation = p_subtree_mutation
        self.p_point_mutation = p_point_mutation
        self.p_hoist_mutation = p_hoist_mutation
        self.p_shrink_mutation = p_shrink_mutation
        self.p_random = p_random
        self.combine_operations = combine_operations
        self.p_inner_node = p_inner_node
        self.max_depth = max_depth
        self.max_length = max_length
        self.parsimony = parsimony
        self.constants = constants
        self.retry_repeats = retry_repeats
        self._check_probabilities(GeneticProgramming.operations(self))  # a subclass's are checked in start()
        self._grammar: Grammar | None = None
        self._symbol_library: SymbolLibrary | None = None
        self._default_constant = uniform_default((-5.0, 5.0))

    def _check_probabilities(self, operations: dict[str, Callable[..., Any]]) -> None:
        probabilities = {f"p_{name}": getattr(self, f"p_{name}") for name in operations}
        for arg, p in probabilities.items():
            if not 0 <= p <= 1:
                raise ValueError(f"[GeneticProgramming] {arg} must be between 0 and 1, got {p}.")
        total = sum(probabilities.values())
        if total > 1 + 1e-9 and not self.combine_operations:
            raise ValueError(f"[GeneticProgramming] {', '.join(probabilities)} must sum to at most 1, got {total:g}.")

    @property
    def adaptation_scope(self) -> Literal["never", "once", "experiment"]:
        """``"experiment"``: the grammar is taken from the task before every search."""
        return "experiment"

    def adapt(
        self,
        X: np.ndarray,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
        seed: int | None = None,
    ) -> None:
        """Take the grammar for random expressions, the symbol library and the prior of constants.

        The grammar is
        [BackgroundKnowledge.sampling_grammar][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.sampling_grammar]:
        the reference grammar if set, else a generic grammar for the symbol library. Nothing is
        random, so ``seed`` is not used.
        """
        self._grammar = background_knowledge.sampling_grammar()
        self._symbol_library = background_knowledge.symbol_library
        self._default_constant = background_knowledge.default_constant  # type: ignore[assignment]

    # ---------------------------------------------- Operations ----------------------------------------------

    def operations(self) -> dict[str, Callable[..., Expression | tuple[Expression, ...]]]:
        """Return the operations that make children, by name.

        An operation is called as ``operation(*operands, rng=rng)``, with one expression per positional
        parameter, so ``rng`` must be keyword-only (``def swap(self, expr, *, rng)``). It returns an
        [Expression][SRToolkit.utils.expression.Expression] or a tuple of them and does not change its
        operands. A subclass that adds the operation ``name`` must also set its probability, the
        attribute ``p_<name>``.

        Returns:
            The operations ``"crossover"``, ``"subtree_mutation"``, ``"point_mutation"``,
            ``"hoist_mutation"``, ``"shrink_mutation"`` and ``"random"``.

        See Also:
            - [select][SRToolkit.approaches.GP.GeneticProgramming.select]: override it to change how
              parents are chosen.
        """
        return {
            "crossover": self.subtree_crossover,
            "subtree_mutation": self.subtree_mutation,
            "point_mutation": self.point_mutation,
            "hoist_mutation": self.hoist_mutation,
            "shrink_mutation": self.shrink_mutation,
            "random": self.sample,
        }

    def sample(self, *, rng: np.random.Generator) -> Expression:
        """Return a random expression within ``max_depth`` and ``max_length``, made as ``init`` says.

        Redundant brackets are dropped, and labelled constants of the grammar lose their labels. With
        ``constants="evolve"``, each constant becomes a number.

        Args:
            rng: Generator to draw from.

        Returns:
            The expression.

        Raises:
            RuntimeError: If ``adapt`` was not called.
            ValueError: If 1000 samples in a row were invalid or over a limit.
        """
        if self._grammar is None or self._symbol_library is None:
            raise RuntimeError("GeneticProgramming has no grammar: call adapt() first.")
        for _ in range(_SAMPLING_ATTEMPTS):
            if self.init == "grammar":
                tokens = self._grammar.generate_one(max_retries=1, rng=rng)  # this loop does the retrying
                if tokens is None:
                    continue
                tokens = [self._bare_constant(token, self._symbol_library, rng) for token in tokens]
                expr = Expression(tokens, self._symbol_library)
                if not expr.parses:
                    continue
                tree = expr.tree
            else:
                full = self.init == "full" or (self.init == "half_and_half" and rng.random() < 0.5)
                depth = int(rng.integers(self.init_depth[0], self.init_depth[1] + 1))
                tree = self._random_tree(depth, full, self._symbol_library, rng)
            expr = Expression.from_tree(tree, self._symbol_library)  # without the grammar's redundant brackets
            if self._fits(expr):
                return expr
        raise ValueError(
            f"[GeneticProgramming] init={self.init!r} gave no valid expression within max_depth={self.max_depth} and "
            f"max_length={self.max_length} in {_SAMPLING_ATTEMPTS} attempts."
        )

    def _random_tree(
        self, depth: int, full: bool, library: SymbolLibrary, rng: np.random.Generator, root: bool = True
    ) -> Node:
        # As in Koza's GP, a leaf is the root only at depth 1.
        inner, leaves = self._symbols(2, library) + self._symbols(1, library), self._symbols(0, library)
        if depth == 1 or not inner or not (full or root or rng.random() < len(inner) / (len(inner) + len(leaves))):
            return Node(self._bare_constant(str(rng.choice(leaves)), library, rng))
        symbol = str(rng.choice(inner))
        left = self._random_tree(depth - 1, full, library, rng, root=False)
        right = self._random_tree(depth - 1, full, library, rng, root=False) if library[symbol].type == "op" else None
        return Node(symbol, left=left, right=right)

    @staticmethod
    def _symbols(num_operands: int, library: SymbolLibrary) -> list[str]:
        types = (("var", "const", "lit"), ("fn",), ("op",))[num_operands]
        return [token for symbol_type in types for token in library.get_symbols_of_type(symbol_type)]

    def _bare_constant(self, token: str, library: SymbolLibrary, rng: np.random.Generator) -> str:
        # Other tokens stay as they are; a constant loses its label or, if constants evolve, becomes a number.
        symbol = library.get(token)
        if symbol is None or symbol.type != "const":
            return token
        if self.constants == "fit":
            return symbol.token
        return self._number(self._default_constant.prior(1, rng)[0])  # type: ignore[misc]

    def _number(self, value: float) -> str:
        return repr(float(np.clip(value, *self._default_constant.bounds)))  # type: ignore[misc]

    def subtree_mutation(self, expr: Expression, *, rng: np.random.Generator) -> Expression:
        """Replace a random subtree with a new random expression.

        Args:
            expr: The parent.
            rng: Generator to draw from.

        Returns:
            The child; it may exceed ``max_depth`` and ``max_length``.

        Raises:
            RuntimeError: If ``adapt`` was not called.
            ValueError: If no valid random expression was found (see
                [sample][SRToolkit.approaches.GP.GeneticProgramming.sample]).

        See Also:
            - [point_mutation][SRToolkit.approaches.GP.GeneticProgramming.point_mutation]: a smaller
              change, to one symbol.
        """
        tree = copy(expr.tree)  # the tree of an expression is shared, so change a copy
        node, new = self._random_node(tree, rng), self.sample(rng=rng).tree
        node.symbol, node.left, node.right = new.symbol, new.left, new.right
        return Expression.from_tree(tree, expr.symbol_library)

    def point_mutation(self, expr: Expression, *, rng: np.random.Generator) -> Expression:
        """Replace the symbol of a random node with another one with as many operands.

        Symbols come from the symbol library. With ``constants="evolve"``, a number that is not a symbol
        of the library, also one written in the grammar, changes its value instead: by a normally
        distributed step with a standard deviation of 10% of it, clipped to the bounds of the task's
        constants.

        Args:
            expr: The parent.
            rng: Generator to draw from.

        Returns:
            The child; equal to the parent if the library has no other symbol with as many operands.

        See Also:
            - [subtree_mutation][SRToolkit.approaches.GP.GeneticProgramming.subtree_mutation]: a larger
              change, to a whole subtree.
        """
        tree = copy(expr.tree)
        node, library = self._random_node(tree, rng), expr.symbol_library
        if self.constants == "evolve" and library.get(node.symbol) is None and is_float(node.symbol):
            node.symbol = self._number(float(node.symbol) * rng.normal(1, 0.1))
        else:
            num_operands = (node.left is not None) + (node.right is not None)
            others = [symbol for symbol in self._symbols(num_operands, library) if symbol != node.symbol]
            if others:
                node.symbol = self._bare_constant(str(rng.choice(others)), library, rng)
        return Expression.from_tree(tree, library)

    def hoist_mutation(self, expr: Expression, *, rng: np.random.Generator) -> Expression:
        """Return a random subtree of the parent as the child.

        Args:
            expr: The parent.
            rng: Generator to draw from.

        Returns:
            The child, which never has more nodes than the parent.

        See Also:
            - [shrink_mutation][SRToolkit.approaches.GP.GeneticProgramming.shrink_mutation]: cut a
              subtree down to one symbol.
        """
        return Expression.from_tree(self._random_node(expr.tree, rng), expr.symbol_library)

    def shrink_mutation(self, expr: Expression, *, rng: np.random.Generator) -> Expression:
        """Replace a random subtree with a random variable or constant of the symbol library.

        Args:
            expr: The parent.
            rng: Generator to draw from.

        Returns:
            The child, which never has more nodes than the parent.

        See Also:
            - [hoist_mutation][SRToolkit.approaches.GP.GeneticProgramming.hoist_mutation]: keep only a
              subtree of the parent.
        """
        tree, library = copy(expr.tree), expr.symbol_library
        node = self._random_node(tree, rng)
        node.symbol = self._bare_constant(str(rng.choice(self._symbols(0, library))), library, rng)
        node.left = node.right = None
        return Expression.from_tree(tree, library)

    def subtree_crossover(
        self, first: Expression, second: Expression, *, rng: np.random.Generator
    ) -> tuple[Expression, Expression]:
        """Swap a random subtree of one parent with a random subtree of the other.

        Args:
            first: One parent.
            second: The other parent.
            rng: Generator to draw from.

        Returns:
            Two children, in the order of the parents; they may exceed ``max_depth`` and ``max_length``.
        """
        first_tree, second_tree = copy(first.tree), copy(second.tree)
        a, b = self._random_node(first_tree, rng), self._random_node(second_tree, rng)
        a.symbol, a.left, a.right, b.symbol, b.left, b.right = b.symbol, b.left, b.right, a.symbol, a.left, a.right
        return (
            Expression.from_tree(first_tree, first.symbol_library),
            Expression.from_tree(second_tree, second.symbol_library),
        )

    def _random_node(self, tree: Node, rng: np.random.Generator) -> Node:
        inner: list[Node] = []
        leaves: list[Node] = []
        stack = [tree]
        while stack:
            node = stack.pop()
            (leaves if node.left is None else inner).append(node)
            stack += [child for child in (node.right, node.left) if child is not None]
        nodes = inner if inner and rng.random() < self.p_inner_node else leaves
        return nodes[rng.integers(len(nodes))]

    def _fits(self, expr: Expression) -> bool:
        if self.max_length is not None and len(expr.tree) > self.max_length:
            return False
        return expr.tree.height() <= self.max_depth

    # ------------------------------------------------ Search ------------------------------------------------

    def select(self, population: list[Expression], errors: list[float], *, rng: np.random.Generator) -> Expression:
        """Choose one parent as ``selection`` says.

        - ``"tournament"``: the best of ``tournament_size`` expressions, drawn at random with
          replacement.
        - ``"roulette"``: at random, in proportion to ``1 / (1 + error)`` (Koza's adjusted fitness).
        - ``"rank"``: at random, in proportion to the rank: of ``n`` expressions, the best has the
          weight ``n`` and the worst 1.

        Args:
            population: The current generation.
            errors: Their errors, plus the ``parsimony`` penalty; ``inf`` for expressions without one.
            rng: Generator to draw from.

        Returns:
            The parent.
        """
        if self.selection == "tournament":
            drawn = rng.integers(len(population), size=self.tournament_size)
            return population[min(drawn, key=lambda i: errors[i])]
        if self.selection == "roulette":
            weights = 1 / (1 + np.maximum(errors, 0))
        else:
            weights = np.empty(len(population))
            weights[np.argsort(errors, kind="stable")] = np.arange(len(population), 0, -1)
        total = weights.sum()
        return population[rng.choice(len(population), p=weights / total if total > 0 else None)]

    def start(self, evaluator: Evaluator, seed: int | None = None) -> _GPSearch:
        """Start a new search with its own random generator, seeded with ``seed``.

        With ``seed=None`` every search is different. NumPy's global random state is not used.

        Returns:
            The search state.

        Raises:
            RuntimeError: If ``adapt`` was not called.
            ValueError: If the probability of an operation, also one added by a subclass, is out of
                range, or they sum to more than 1 without ``combine_operations``.
        """
        if self._grammar is None:
            raise RuntimeError("GeneticProgramming.start() must be called after adapt().")
        self._check_probabilities(self.operations())
        return _GPSearch(np.random.default_rng(seed))

    def ask(self, evaluator: Evaluator, state: _GPSearch) -> list[Candidate | list[str] | Expression | None]:
        """Propose the first population or the children of the current one.

        Expressions that stay in the population are not proposed again. A child evaluated before, or
        proposed earlier in this generation, is a skip ``"evaluated"``; one that fails a pre-check of a
        required constraint is a skip ``"rejected"``.

        Returns:
            One [Candidate][SRToolkit.approaches.approach.Candidate] per expression.
        """
        size = self.population_size
        if state.population:
            size = 1 if self.replacement == "steady_state" else size - self.elites
        scores = [error + self.parsimony * len(expr.tree) for expr, error in zip(state.population, state.errors)]
        retries = _RETRIES * size if self.retry_repeats else 0
        candidates: list[Candidate | list[str] | Expression | None] = []
        proposed: set[tuple] = set()  # identities of the expressions to be evaluated
        while len(candidates) < size:
            made = self._children(state, scores) if state.population else [self.sample(rng=state.rng)]
            for expr in made[: size - len(candidates)]:
                key = _identity(evaluator, expr)
                if key in proposed or evaluator.get_model(expr) is not None:
                    if retries > 0:
                        retries -= 1
                    else:
                        candidates.append(Candidate(expr, skip="evaluated"))
                elif evaluator.check_constraints(expr)[0]:
                    candidates.append(Candidate(expr, skip="rejected"))
                else:
                    candidates.append(Candidate(expr))
                    proposed.add(key)
        return candidates

    def _children(self, state: _GPSearch, scores: list[float]) -> list[Expression]:
        rng, operations = state.rng, self.operations()
        p = [getattr(self, f"p_{name}") for name in operations]

        def apply(operation: Callable[..., Any], *parents: Expression) -> list[Expression]:
            missing = _num_operands(operation) - len(parents)
            operands = [*parents, *(self.select(state.population, scores, rng=rng) for _ in range(missing))]
            made = operation(*operands, rng=rng)
            children = made if isinstance(made, tuple) else (made,)
            if not operands:
                operands = [self.select(state.population, scores, rng=rng)]  # replaces a child over a limit
            return [
                child if self._fits(child) else operands[min(i, len(operands) - 1)] for i, child in enumerate(children)
            ]

        def copy_parent(expr: Expression, *, rng: np.random.Generator) -> Expression:
            return expr

        if not self.combine_operations:
            choices = [*operations.values(), copy_parent]
            return apply(choices[rng.choice(len(choices), p=[*p, max(0.0, 1 - sum(p))])])
        used = [operation for operation, chance in zip(operations.values(), p) if rng.random() < chance]
        used.sort(key=lambda operation: _num_operands(operation) > 0)  # those without operands start the child
        child = self.select(state.population, scores, rng=rng)
        for operation in used:
            child = apply(operation, child)[0] if _num_operands(operation) else apply(operation)[0]
        return [child]

    def tell(
        self,
        evaluator: Evaluator,
        state: _GPSearch,
        candidates: list[Candidate | list[str] | Expression | None],
        results: "list[ModelResult | None]",
    ) -> None:
        """Form the next population.

        With ``replacement="generational"`` it is the elites and the new expressions; with
        ``"steady_state"``, the best distinct ones of the old and new expressions. An expression
        without a result, or with the error ``nan``, gets the error ``inf``.
        """
        population: list[Any] = [candidate.expr for candidate in candidates]  # type: ignore[union-attr]
        errors = [float("inf") if r is None or np.isnan(r.error) else r.error for r in results]
        if self.replacement == "steady_state":
            identities = state.identities + [_identity(evaluator, expr) for expr in population]
            unique: dict[tuple, tuple[Any, float]] = {}
            for identity, expr, error in zip(identities, state.population + population, state.errors + errors):
                unique.setdefault(identity, (expr, error))
            best = sorted(unique.items(), key=lambda item: item[1][1])[: self.population_size]
            state.identities = [identity for identity, _ in best]
            merged = [pair for _, pair in best]
        else:
            old = sorted(zip(state.population, state.errors), key=lambda pair: pair[1])
            merged = old[: self.elites] + list(zip(population, errors))
        state.population, state.errors = [expr for expr, _ in merged], [error for _, error in merged]
