"""EDHiE: equation discovery with hierarchical variational autoencoders (Mežnar et al.).

[EDHiE][SRToolkit.approaches.EDHiE.EDHiE] works in two stages. In
[adapt][SRToolkit.approaches.EDHiE.EDHiE.adapt] it samples expressions from the task's grammar and
trains a hierarchical variational autoencoder (HVAE) on them, which gives a continuous latent space
where similar expressions lie close together. The search then runs a genetic algorithm over latent
vectors and evaluates the expression each one decodes to. One step of the
[step interface][SRToolkit.approaches.approach] is one generation, so the search runs until the
evaluator stops it.

Training dominates the cost. Save a trained HVAE with
[save_adapted_state][SRToolkit.approaches.EDHiE.EDHiE.save_adapted_state] and pass the file as
``weights_path`` to reuse it; it must have been trained on the symbol library of the tasks it is used
for.

Individuals whose expression was already evaluated, or fails a pre-check of a required constraint, are
skipped, and of a budget's counts only ``generated`` includes them. Unless the budget limits
``generated`` or ``steps``, a search that keeps decoding the same expressions can therefore end on the
evaluator's ``max_consecutive_skips`` instead of on the budget.

The task's required constraints guide the decoding: every position gets the most likely symbol that
they allow, so an expression that satisfies them anyway stays the same. This also works with a loaded
HVAE. A decoded expression can still break a constraint, e.g. one without a ``partial_check`` (see
[SRToolkit.utils.expression_constraints][]), or one that no symbol could satisfy at some position.

The ``seed`` of ``adapt`` makes training reproducible and the run's seed makes the search
reproducible. A stopped run resumes only with the same HVAE, bit for bit: load it from a file, or
train it again with the same seed on the same device and PyTorch version.

The [Approaches page][approach-edhie] lists the differences from the original implementation.

Requires the optional ``approaches`` extra (PyTorch and pymoo)::

    pip install 'symbolic-regression-toolkit[approaches]'
"""

import hashlib
import math
import pickle
import random
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

from tqdm import tqdm

from SRToolkit.evaluation import Evaluator
from SRToolkit.utils import Expression, Node, PartialExpression, SymbolLibrary, generate_n_expressions, tokens_to_tree
from SRToolkit.utils.expression_constraints import ExpressionConstraint

from . import _INSTALL_HINT
from .approach import Approach, Candidate

if TYPE_CHECKING:
    # Imported for annotations only: SRToolkit.dataset imports the approaches.
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
    from SRToolkit.utils.types import ModelResult

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.core.crossover import Crossover
    from pymoo.core.mutation import Mutation
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem
    from pymoo.core.sampling import Sampling
    from pymoo.core.termination import NoTermination
    from torch.optim import Adam
    from torch.utils.data import Dataset, Sampler
except ImportError as error:
    raise ImportError(f"EDHiE {_INSTALL_HINT}") from error


@dataclass
class _GASearch:
    """EDHiE's search state: the GA and, between ``ask`` and ``tell``, the asked generation."""

    ga: GA
    pending: Population | None = None


class EDHiE(Approach):
    """Genetic search in the latent space of an HVAE trained on expressions from the task's grammar.

    [adapt][SRToolkit.approaches.EDHiE.EDHiE.adapt] trains the HVAE for each task, unless one is
    loaded from ``weights_path``. Each step of the [step interface][SRToolkit.approaches.approach] is
    one GA generation, and a stopped run can be resumed with the same HVAE (see the
    [module overview][SRToolkit.approaches.EDHiE]).

    Args:
        latent_size: Dimension of the HVAE latent space. Ignored with ``weights_path``: the file
            fixes the architecture, also for a later ``adapt``.
        num_expressions: Number of training expressions; at least ``batch_size``.
        max_expression_length: Longest expression, in symbols without brackets, both for training and for decoding in
            the search (also with ``weights_path``); a longer decoded tree is proposed as ``None``.
        only_unique_expressions: Train on distinct expressions while the grammar yields new ones
            (see [training_expressions][SRToolkit.approaches.EDHiE.EDHiE.training_expressions]).
            ``False`` keeps repeats, so likely expressions weigh more.
        epochs: Number of HVAE training epochs.
        batch_size: HVAE training batch size.
        max_beta: Largest KL weight of the annealing schedule (regularisation strength). Not used with
            ``kl_capacity``.
        population_size: GA population size.
        weights_path: File written by [save_adapted_state][SRToolkit.approaches.EDHiE.EDHiE.save_adapted_state];
            the HVAE is loaded from it here and used for every task instead of training. It must
            have been trained on the tasks' symbol library.
        verbose: Show training progress and sample reconstructions (the search prints nothing).
        max_training_skips: Limit on consecutive rejected or repeated samples while sampling the
            training expressions; the search's limit is ``evaluator.max_consecutive_skips``.
        constrained_decoding: Let the task's required constraints guide the decoding (see the
            [module overview][SRToolkit.approaches.EDHiE]). ``False`` decodes without them.
        kl_capacity: Average KL divergence per expression, summed over the latent dimensions, that the
            HVAE should reach by the end of training; larger values keep more information about each
            expression. ``None`` trains with ``max_beta`` instead.
            [Šega (2026)][cite-using-srtoolkit] suggests ``0.224 * V**0.35 * L**1.4`` for ``V``
            variables and at most ``L`` symbols (fitted for 2-6 variables, 10-25 symbols and
            ``latent_size=48``).
        min_parent_weight: Smallest weight of the parent in a mutation, from 0 to 1. Each mutation draws its
            weight between this and 1: at 0 the child is a new random point, at 1 it stays close to the
            parent. Larger values make the search more local; 0 mutates as in the original.
        name: Name of the approach (see [Approach][SRToolkit.approaches.approach.Approach]).

    Attributes:
        model: The HVAE the search decodes with: trained by ``adapt`` or loaded from a file;
            ``None`` until then.

    Raises:
        ValueError: If ``latent_size``, ``population_size``, ``batch_size``, ``epochs`` or
            ``max_expression_length`` is not positive, ``num_expressions`` is below ``batch_size``,
            ``max_training_skips`` is below 1, ``kl_capacity`` is not positive, or ``min_parent_weight``
            is not between 0 and 1.
        FileNotFoundError: If ``weights_path`` does not exist.

    See Also:
        - [ProGED][SRToolkit.approaches.ProGED.ProGED]: the other built-in approach; it samples the
          grammar directly instead of searching a learned latent space.
        - [BackgroundKnowledge.sampling_grammar][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.sampling_grammar]:
          the grammar the training expressions come from.

    Examples:
        A small configuration for trying EDHiE out; the defaults suit real runs, and the
        [quickstart](../../guides/quickstart.md) shows a full experiment.

        >>> model = EDHiE(latent_size=8, num_expressions=200, epochs=1, verbose=False)
        >>> model.adaptation_scope
        'once'

    References:
        [Mežnar et al. (2023)][cite-edhie]
    """

    def __init__(
        self,
        latent_size: int = 32,
        num_expressions: int = 40000,
        max_expression_length: int = 30,
        only_unique_expressions: bool = True,
        epochs: int = 20,
        batch_size: int = 32,
        max_beta: float = 0.035,
        population_size: int = 40,
        weights_path: str | None = None,
        verbose: bool = True,
        max_training_skips: int = 10000,
        *,
        constrained_decoding: bool = True,
        kl_capacity: float | None = None,
        min_parent_weight: float = 0.75,
        name: str = "EDHiE",
    ) -> None:
        super().__init__(name)
        sizes = {
            "latent_size": latent_size,
            "max_expression_length": max_expression_length,
            "epochs": epochs,
            "batch_size": batch_size,
            "population_size": population_size,
            "max_training_skips": max_training_skips,
        }
        for arg, value in sizes.items():
            if value < 1:
                raise ValueError(f"[EDHiE] {arg} must be at least 1, got {value}.")
        if num_expressions < batch_size:
            raise ValueError(
                f"[EDHiE] num_expressions ({num_expressions}) must be at least batch_size ({batch_size}): "
                "training runs on full batches only."
            )
        if kl_capacity is not None and not 0 < kl_capacity < math.inf:
            raise ValueError(f"[EDHiE] kl_capacity must be positive and finite, got {kl_capacity}.")
        if not 0 <= min_parent_weight <= 1:
            raise ValueError(f"[EDHiE] min_parent_weight must be between 0 and 1, got {min_parent_weight}.")
        self.latent_size = latent_size
        self.num_expressions = num_expressions
        self.max_expression_length = max_expression_length
        self.only_unique_expressions = only_unique_expressions
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_beta = max_beta
        self.population_size = population_size
        self.weights_path = weights_path
        self.verbose = verbose
        self.max_training_skips = max_training_skips
        self.constrained_decoding = constrained_decoding
        self.kl_capacity = kl_capacity
        self.min_parent_weight = min_parent_weight

        self.model: _HVAE | None = None
        self._pretrained = weights_path is not None
        if weights_path is not None:
            self.load_adapted_state(weights_path)

    @property
    def adaptation_scope(self) -> Literal["never", "once", "experiment"]:
        """``"never"`` if ``weights_path`` was given, else ``"once"`` (train the HVAE for each task)."""
        return "never" if self._pretrained else "once"

    def adapt(
        self,
        X: np.ndarray,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
        seed: int | None = None,
    ) -> None:
        """Train a new HVAE on the task's training expressions, replacing any earlier one.

        With ``seed`` set, training is reproducible and the global random states are restored
        afterwards.

        Args:
            X: Not used.
            background_knowledge: Supplies the training expressions (see
                [training_expressions][SRToolkit.approaches.EDHiE.EDHiE.training_expressions]).
            required_constraints: Constraints whose pre-checks every training expression passes.
            seed: Seed of the training, or ``None`` for unseeded.

        Raises:
            ValueError: If ``max_training_skips`` sampled expressions in a row break a required
                constraint, or the grammar cannot produce expressions of at most
                ``max_expression_length`` symbols.
        """
        # Seed this training only: the global states are restored afterwards, so later unseeded
        # searches stay random.
        states = None
        if seed is not None:
            states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        try:
            symbol_library = background_knowledge.symbol_library
            expressions = self.training_expressions(background_knowledge, required_constraints)
            expr_trees = [tokens_to_tree(expr, symbol_library) for expr in expressions]
            self.model = _HVAE(len(symbol_library), self.latent_size, symbol_library)
            _train_hvae(
                self.model,
                _TreeDataset(expr_trees),
                symbol_library,
                epochs=self.epochs,
                batch_size=self.batch_size,
                max_beta=self.max_beta,
                kl_capacity=self.kl_capacity,
                max_nodes=self.max_expression_length,
                verbose=self.verbose,
            )
        finally:
            if states is not None:
                random.setstate(states[0])
                np.random.set_state(states[1])
                torch.set_rng_state(states[2])

    def training_expressions(
        self,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
    ) -> list[list[str]]:
        """Sample the expressions the HVAE is trained on.

        Samples from [sampling_grammar][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.sampling_grammar]
        and keeps those of at most ``max_expression_length`` symbols that pass the pre-checks of
        ``required_constraints``. With ``only_unique_expressions``, they are distinct until
        ``max_training_skips`` kept samples in a row are repeats; then repeats fill the rest, with a
        warning. Not seeded: use ``adapt`` with ``seed`` for a reproducible set.

        Args:
            background_knowledge: Supplies the grammar.
            required_constraints: Constraints every expression must pass.

        Returns:
            ``num_expressions`` token lists.

        Raises:
            ValueError: If ``max_training_skips`` samples in a row break a required constraint
                (too long samples are dropped and do not count), or if the grammar cannot produce
                expressions of at most ``max_expression_length`` symbols.
        """
        grammar = background_knowledge.sampling_grammar()
        symbol_library = background_knowledge.symbol_library
        constant = str(symbol_library.constant_symbol)

        expressions: list[list[str]] = []
        seen = set()
        allow_repeats = not self.only_unique_expressions
        rejected = repeats = 0  # consecutive samples of each kind
        while len(expressions) < self.num_expressions:
            # unique=False: uniqueness is checked below, across batches and after the constraint filter.
            try:
                batch = generate_n_expressions(
                    grammar,
                    max(self.num_expressions - len(expressions), 64),
                    unique=False,
                    max_expression_length=self.max_expression_length,
                    verbose=False,
                )
            except RuntimeError as error:  # every derivation in a row was too long
                raise ValueError(
                    f"[EDHiE] The grammar cannot produce expressions of at most max_expression_length="
                    f"{self.max_expression_length} symbols."
                ) from error
            for expr in batch:
                # The HVAE's vocabulary has only the library's symbols, so labelled constants become bare.
                expr = [constant if (s := symbol_library.get(t)) is not None and s.type == "const" else t for t in expr]
                if any(r.implemented and not r.passed for r in (c.pre_check(expr) for c in required_constraints)):
                    rejected += 1
                    if rejected >= self.max_training_skips:
                        raise ValueError(
                            f"[EDHiE] {rejected} sampled expressions in a row broke a required constraint; "
                            "the grammar cannot produce valid training expressions."
                        )
                    continue
                rejected = 0
                key = tuple(expr)
                if not allow_repeats and key in seen:
                    repeats += 1
                    if repeats >= self.max_training_skips:
                        allow_repeats = True
                        warnings.warn(
                            f"[EDHiE] Only {len(expressions)} distinct valid training expressions found; "
                            f"filling the remaining {self.num_expressions - len(expressions)} with repeats."
                        )
                    continue
                repeats = 0
                seen.add(key)
                expressions.append(expr)
                if len(expressions) == self.num_expressions:
                    break
        return expressions

    def save_adapted_state(self, path: str) -> None:
        """Save the HVAE (architecture, symbol library and weights) to ``path``.

        Args:
            path: File to write, e.g. ``model.pt``.

        Raises:
            RuntimeError: If there is no HVAE (no ``adapt`` and no ``weights_path``).
        """
        if self.model is None:
            raise RuntimeError("EDHiE has no HVAE to save: call adapt() or pass weights_path first.")
        torch.save(
            {
                "symbol_library": self.model.decoder.symbol_library.to_dict(),
                "latent_size": self.latent_size,
                "hidden_size": self.model.decoder.hidden_size,
                "max_height": self.model.decoder.max_height,
                "state_dict": self.model.state_dict(),
            },
            path,
        )

    def load_adapted_state(self, path: str) -> None:
        """Load the HVAE from ``path``, replacing any current one.

        The file fixes the architecture, including the latent size, which a later ``adapt`` also
        uses; ``latent_size`` is ignored.

        Args:
            path: File written by [save_adapted_state][SRToolkit.approaches.EDHiE.EDHiE.save_adapted_state].

        Raises:
            FileNotFoundError: If ``path`` does not exist.
        """
        checkpoint = torch.load(path, weights_only=True)
        symbol_library = SymbolLibrary.from_dict(checkpoint["symbol_library"])
        self.model = _HVAE(
            input_size=len(symbol_library),
            output_size=checkpoint["latent_size"],
            symbol_library=symbol_library,
            hidden_size=checkpoint["hidden_size"],
            max_height=checkpoint["max_height"],
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.latent_size = checkpoint["latent_size"]

    def start(self, evaluator: Evaluator, seed: int | None = None) -> _GASearch:
        """Seed the random states and start a new search.

        See [start][SRToolkit.approaches.approach.Approach.start]. With ``seed`` set, it seeds the
        global random states (Python, NumPy, PyTorch; not restored) and the GA's own generator, so
        the same seed, HVAE and settings give the same run.

        Args:
            evaluator: The evaluator of the run.
            seed: The run's seed, or ``None``.

        Returns:
            The search state.

        Raises:
            RuntimeError: If there is no HVAE (no ``adapt`` and no ``weights_path``).
            ValueError: If the HVAE's symbol library differs from the evaluator's (same symbols,
                in the same order, are required).
        """
        if self.model is None:
            raise RuntimeError("EDHiE needs an HVAE: call adapt() or pass weights_path before start().")
        if self.model.decoder.symbol2index != evaluator.symbol_library.symbols2index():
            raise ValueError(
                "EDHiE: the HVAE was trained on a different symbol library than the evaluator's (the same "
                "symbols in the same order are required)."
            )
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            random.seed(seed)
        return _GASearch(self._new_ga(seed))

    def ask(self, evaluator: Evaluator, state: _GASearch) -> list[Candidate | list[str] | Expression | None]:
        """Decode the next generation and propose one entry per individual, in order.

        See [ask][SRToolkit.approaches.approach.Approach.ask]. With ``constrained_decoding``, the
        required constraints of ``evaluator`` guide the decoding. Each individual is proposed as the
        first of these that applies:

        1. ``None`` if it decodes to more than ``max_expression_length`` symbols;
        2. a skip ``"evaluated"`` if its expression was evaluated before or proposed for evaluation
           earlier in this generation (compared by
           [stored_tokens][SRToolkit.evaluation.evaluator.Evaluator.stored_tokens]);
        3. a skip ``"rejected"`` if it still fails a pre-check of a required constraint;
        4. its expression, to be evaluated (also if it fails only a post-check, which needs a scored
           model).

        Args:
            evaluator: The evaluator of the run.
            state: The search state.

        Returns:
            One entry per individual; never empty.
        """
        assert self.model is not None  # checked by start and load_search_state
        constraints = evaluator.required_constraints if self.constrained_decoding else ()
        state.ga.problem.constraints = constraints  # for the mutation, which decodes too
        state.pending = state.ga.ask()
        X = state.pending.get("X")
        trees = self.model.decode(torch.tensor(X, dtype=torch.float32), self.max_expression_length, constraints)
        candidates: list[Candidate | list[str] | Expression | None] = []
        evaluated: set[tuple[str, ...]] = set()  # stored forms of the expressions proposed for evaluation
        for tree in trees:
            if tree is None:  # longer than max_expression_length
                candidates.append(None)
                continue
            # One Expression per individual, so the lookups below and the evaluation parse it once.
            expr = Expression.from_tree(tree, evaluator.symbol_library)
            key = tuple(evaluator.stored_tokens(expr))
            if key in evaluated or evaluator.get_model(expr) is not None:
                candidates.append(Candidate(expr, skip="evaluated"))
            elif evaluator.check_constraints(expr)[0]:
                candidates.append(Candidate(expr, skip="rejected"))
            else:
                candidates.append(expr)
                evaluated.add(key)
        return candidates

    def tell(
        self,
        evaluator: Evaluator,
        state: _GASearch,
        candidates: list[Candidate | list[str] | Expression | None],
        results: "list[ModelResult | None]",
    ) -> None:
        """Score the generation from ``ask`` and select the next population.

        See [tell][SRToolkit.approaches.approach.Approach.tell]. Individual *i* gets the error of
        ``results[i]`` (lower is better), or ``inf`` if that is ``None``, its error is ``nan``, or
        ``results`` has no entry *i*.

        Args:
            evaluator: The evaluator of the run.
            state: The search state.
            candidates: Not used.
            results: The models of the entries from ``ask`` that the step loop reached.
        """
        assert state.pending is not None  # set by ask
        errors = np.full(len(state.pending), np.inf)
        for i, result in enumerate(results):
            if result is not None and not np.isnan(result.error):
                errors[i] = result.error
        state.pending.set("F", errors[:, None])
        state.ga.tell(infills=state.pending)
        state.pending = None

    def dump_search_state(self, state: _GASearch) -> bytes:
        """Serialise the search state between two steps.

        See [dump_search_state][SRToolkit.approaches.approach.Approach.dump_search_state].

        Args:
            state: The search state.

        Returns:
            The search state without the HVAE; only its fingerprint, which ``load_search_state`` checks.
        """
        assert self.model is not None  # checked by start and load_search_state
        # The GA itself does not pickle (tournament selection holds a local function); mating is
        # configuration only and the problem holds the HVAE, so both are rebuilt on load.
        ga = {k: v for k, v in vars(state.ga).items() if k not in ("mating", "problem")}
        return pickle.dumps({"ga": ga, "model": _digest(self.model)})

    def load_search_state(self, data: bytes) -> _GASearch:
        """Rebuild a search state from ``dump_search_state``, on this approach's HVAE.

        See [load_search_state][SRToolkit.approaches.approach.Approach.load_search_state].

        Args:
            data: The serialised state.

        Returns:
            The search state.

        Raises:
            RuntimeError: If there is no HVAE (no ``adapt`` and no ``weights_path``).
            ValueError: If the HVAE differs from the one the state was saved with (weights compared
                bit for bit).
        """
        if self.model is None:
            raise RuntimeError("EDHiE needs an HVAE to restore a search state: call adapt() or pass weights_path.")
        saved = pickle.loads(data)
        if saved["model"] != _digest(self.model):
            raise ValueError(
                "EDHiE: the HVAE differs from the one the search state was saved with (weights must match "
                "bit for bit); load the same model (weights_path or a saved adapted state) or train it with "
                "the same seed on the same device and PyTorch version."
            )
        ga = self._new_ga(None)
        vars(ga).update(saved["ga"])
        return _GASearch(ga)

    def _new_ga(self, seed: int | None) -> GA:
        """Return a GA with this approach's settings, set up on the latent space."""
        assert self.model is not None
        ga = GA(
            pop_size=self.population_size,
            sampling=_TorchNormalSampling(),
            crossover=_LICrossover(),
            mutation=_RandomMutation(self.min_parent_weight),
            eliminate_duplicates=False,
            seed=seed,
        )
        ga.setup(_LatentSpace(self.model, self.latent_size, self.max_expression_length), termination=NoTermination())
        return ga


class _Level(NamedTuple):
    """The nodes at one depth of a batch of trees, one entry per node."""

    symbols: torch.Tensor  # index of the node's symbol
    left: torch.Tensor  # position of the left child in the next level; -1 if there is none
    right: torch.Tensor  # the same for the right child
    parents: torch.Tensor  # position of the node in all left, then all right operands of the level above


def _create_batch(trees: list[Node], symbol2index: dict[str, int]) -> list[_Level]:
    """Pack trees into levels, from the roots down, so the HVAE processes all nodes of one depth at once."""
    levels = []
    nodes, parents = trees, list(range(len(trees)))
    while nodes:
        children: list[Node] = []
        child_parents: list[int] = []
        positions: tuple[list[int], list[int]] = ([], [])
        for i, node in enumerate(nodes):
            for side, child in enumerate((node.left, node.right)):
                if child is None:
                    positions[side].append(-1)
                else:
                    positions[side].append(len(children))
                    children.append(child)
                    child_parents.append(i + side * len(nodes))
        symbols = [symbol2index[node.symbol] for node in nodes]
        levels.append(_Level(*(torch.tensor(column) for column in (symbols, *positions, parents))))
        nodes, parents = children, child_parents
    return levels


class _HVAE(nn.Module):
    """Hierarchical variational autoencoder mapping expression trees to latent vectors and back."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        symbol_library: SymbolLibrary,
        hidden_size: int | None = None,
        max_height: int = 20,
    ):
        super().__init__()

        if hidden_size is None:
            hidden_size = output_size

        self.encoder = _Encoder(input_size, hidden_size, output_size)
        self.decoder = _Decoder(output_size, hidden_size, input_size, symbol_library, max_height)

    def forward(self, batch: list[_Level]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode, sample a latent vector and decode with teacher forcing; return ``(mu, logvar, logits)``."""
        mu, logvar = self.encoder(batch)
        z = self.sample(mu, logvar)
        return mu, logvar, self.decoder(z, batch)

    def sample(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Draw a latent sample with the reparameterisation trick."""
        eps = torch.randn_like(mu)
        std = torch.exp(logvar / 2.0)
        return mu + eps * std

    def encode(self, batch: list[_Level]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior mean and log-variance of a batch of trees."""
        return self.encoder(batch)

    def decode(
        self, z: torch.Tensor, max_nodes: int, constraints: Sequence[ExpressionConstraint] = ()
    ) -> list[Node | None]:
        """Decode latent vectors of shape ``(batch, latent_size)`` to one tree per row (``None`` over ``max_nodes``)."""
        guides = [c for c in constraints if type(c).partial_check is not ExpressionConstraint.partial_check]
        return self.decoder.decode(z, max_nodes, guides)


class _Encoder(nn.Module):
    """Bottom-up GRU encoder from a batch of trees to posterior ``(mu, logvar)``."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = _GRU221(input_size=input_size, hidden_size=hidden_size)
        self.mu = nn.Linear(in_features=hidden_size, out_features=output_size)
        self.logvar = nn.Linear(in_features=hidden_size, out_features=output_size)

        torch.nn.init.xavier_uniform_(self.mu.weight)
        torch.nn.init.xavier_uniform_(self.logvar.weight)

    def forward(self, batch: list[_Level]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior ``(mu, logvar)``, each of shape ``(batch, latent_size)``."""
        missing = torch.zeros(1, self.hidden_size)  # hidden state of a missing child, at position -1
        hidden = missing
        for level in reversed(batch):
            x = F.one_hot(level.symbols, self.gru.wir.in_features).float()
            hidden = torch.cat([self.gru(x, hidden[level.left], hidden[level.right]), missing])
        roots = hidden[:-1]
        return self.mu(roots), self.logvar(roots)


class _Decoder(nn.Module):
    """Top-down GRU decoder from latent vectors to expression trees."""

    leaf_symbols_mask: torch.Tensor

    def __init__(
        self, input_size: int, hidden_size: int, output_size: int, symbol_library: SymbolLibrary, max_height: int = 20
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.z2h = nn.Linear(input_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, output_size)
        self.gru = _GRU122(input_size=output_size, hidden_size=hidden_size)

        self.max_height = max_height
        self.symbol_library = symbol_library
        self.symbol2index = symbol_library.symbols2index()
        self.index2symbol = {i: s for s, i in self.symbol2index.items()}
        types = [symbol_library[self.index2symbol[i]].type for i in range(len(self.index2symbol))]
        self.arity = torch.tensor([{"op": 2, "fn": 1}.get(t, 0) for t in types])
        self.register_buffer("leaf_symbols_mask", (self.arity == 0).float())

        torch.nn.init.xavier_uniform_(self.z2h.weight)
        torch.nn.init.xavier_uniform_(self.h2o.weight)

    def forward(self, z: torch.Tensor, batch: list[_Level]) -> torch.Tensor:
        """Return the teacher-forced logits of all nodes, level by level, shape ``(n_nodes, vocab)``."""
        hidden = self.z2h(z)
        logits = [self.h2o(hidden)]
        for level in batch[1:]:
            hidden = torch.cat(self.gru(F.softmax(logits[-1], dim=1), hidden))[level.parents]
            logits.append(self.h2o(hidden))
        return torch.cat(logits)

    @torch.no_grad()
    def decode(
        self, z: torch.Tensor, max_nodes: int, constraints: Sequence[ExpressionConstraint] = ()
    ) -> list[Node | None]:
        """Decode latent vectors greedily to one tree per row; ``None`` for trees over ``max_nodes`` nodes."""
        hidden = self.z2h(z)
        rows = torch.arange(len(z))  # the tree each node of the level belongs to
        sizes = torch.zeros(len(z), dtype=torch.long)
        partials = [PartialExpression(self.symbol_library) for _ in z] if constraints else []
        followed = [list(constraints) for _ in z]  # per tree, without the constraints that gave way
        # Per level, from left to right: the symbols and their numbers of children.
        levels: list[tuple[list[int], list[int]]] = []
        while len(rows) > 0:
            prediction = F.softmax(self.h2o(hidden), dim=1)
            leaves_only = len(levels) >= self.max_height
            if constraints:
                symbols = self.constrained_symbols(prediction, leaves_only, rows, partials, followed)
            else:
                symbols = (prediction * self.leaf_symbols_mask if leaves_only else prediction).argmax(dim=1)
            sizes += torch.bincount(rows, minlength=len(z))
            # A tree over the limit stops growing, so an untrained decoder cannot build huge trees.
            arity = self.arity[symbols] * (sizes[rows] <= max_nodes)
            has_left, has_right = arity > 0, arity > 1
            levels.append((symbols.tolist(), arity.tolist()))
            left, right = self.gru(prediction[has_left], hidden[has_left])
            parents = torch.cat([has_left.nonzero()[:, 0], has_right.nonzero()[:, 0]])
            order = parents.argsort(stable=True)  # children from left to right, as the holes of a partial expression
            hidden = torch.cat([left, right[has_right[has_left]]])[order]
            rows = rows[parents[order]]

        trees: list[Node] = []
        for indices, arities in reversed(levels):
            children = iter(trees)  # the subtrees of the level below
            trees = [
                Node(
                    self.index2symbol[index],
                    left=next(children) if n > 0 else None,
                    right=next(children) if n > 1 else None,
                )
                for index, n in zip(indices, arities)
            ]
        return [None if size > max_nodes else tree for tree, size in zip(trees, sizes.tolist())]

    def constrained_symbols(
        self,
        prediction: torch.Tensor,
        leaves_only: bool,
        rows: torch.Tensor,
        partials: list[PartialExpression],
        followed: list[list[ExpressionConstraint]],
    ) -> torch.Tensor:
        """Return the most likely symbol each node of a level may have.

        Writes the symbols into ``partials`` and removes the constraints that give way from ``followed``.
        """  # noqa: DOC201
        symbols = []
        arity = self.arity.tolist()
        holes = [0] * len(partials)  # per tree, the hole of its next node in this level
        for row, ranking in zip(rows.tolist(), prediction.argsort(dim=1, descending=True, stable=True).tolist()):
            candidates = []  # the symbols with the expression they give, from the most likely one down
            for index in ranking:
                if leaves_only and arity[index] > 0:
                    continue
                candidates.append((index, partials[row].fill(self.index2symbol[index], holes[row])))
                if all(c.partial_check(candidates[-1][1]).passed for c in followed[row]):
                    candidates = candidates[-1:]
                    break
            else:  # no symbol satisfies all constraints
                for constraint in list(followed[row]):
                    passed = [c for c in candidates if constraint.partial_check(c[1]).passed]
                    if passed:
                        candidates = passed
                    else:  # it fails whatever follows
                        followed[row].remove(constraint)
            index, partials[row] = candidates[0]
            symbols.append(index)
            holes[row] += arity[index]
        return torch.tensor(symbols)


class _GRU221(nn.Module):
    """GRU cell combining a node's input with its two children's hidden states (encoder)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.wir = nn.Linear(in_features=input_size, out_features=hidden_size)
        self.whr = nn.Linear(in_features=2 * hidden_size, out_features=hidden_size)
        self.wiz = nn.Linear(in_features=input_size, out_features=hidden_size)
        self.whz = nn.Linear(in_features=2 * hidden_size, out_features=hidden_size)
        self.win = nn.Linear(in_features=input_size, out_features=hidden_size)
        self.whn = nn.Linear(in_features=2 * hidden_size, out_features=hidden_size)
        torch.nn.init.xavier_uniform_(self.wir.weight)
        torch.nn.init.xavier_uniform_(self.whr.weight)
        torch.nn.init.xavier_uniform_(self.wiz.weight)
        torch.nn.init.xavier_uniform_(self.whz.weight)
        torch.nn.init.xavier_uniform_(self.win.weight)
        torch.nn.init.xavier_uniform_(self.whn.weight)

    def forward(self, x: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        """Return the parent hidden state."""
        h = torch.cat([h1, h2], dim=1)
        r = torch.sigmoid(self.wir(x) + self.whr(h))
        z = torch.sigmoid(self.wiz(x) + self.whz(h))
        n = torch.tanh(self.win(x) + r * self.whn(h))
        return (1 - z) * n + (z / 2) * h1 + (z / 2) * h2


class _GRU122(nn.Module):
    """GRU cell splitting a parent hidden state into two child hidden states (decoder)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.wir = nn.Linear(in_features=input_size, out_features=2 * hidden_size)
        self.whr = nn.Linear(in_features=hidden_size, out_features=2 * hidden_size)
        self.wiz = nn.Linear(in_features=input_size, out_features=2 * hidden_size)
        self.whz = nn.Linear(in_features=hidden_size, out_features=2 * hidden_size)
        self.win = nn.Linear(in_features=input_size, out_features=2 * hidden_size)
        self.whn = nn.Linear(in_features=hidden_size, out_features=2 * hidden_size)
        torch.nn.init.xavier_uniform_(self.wir.weight)
        torch.nn.init.xavier_uniform_(self.whr.weight)
        torch.nn.init.xavier_uniform_(self.wiz.weight)
        torch.nn.init.xavier_uniform_(self.whz.weight)
        torch.nn.init.xavier_uniform_(self.win.weight)
        torch.nn.init.xavier_uniform_(self.whn.weight)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the left and right child hidden states."""
        r = torch.sigmoid(self.wir(x) + self.whr(h))
        z = torch.sigmoid(self.wiz(x) + self.whz(h))
        n = torch.tanh(self.win(x) + r * self.whn(h))
        dh = h.repeat(1, 2)
        out = (1 - z) * n + z * dh
        h_left, h_right = torch.split(out, self.hidden_size, dim=1)
        return h_left, h_right


class _TreeBatchSampler(Sampler[list[int]]):
    """Sampler yielding shuffled mini-batches of indices; the last incomplete batch is dropped."""

    def __init__(self, batch_size: int, num_eq: int):
        self.batch_size = batch_size
        self.num_eq = num_eq

    def __iter__(self) -> Iterator[list[int]]:
        permutation = np.random.permutation(self.num_eq)
        for i in range(len(self)):
            yield permutation[i * self.batch_size : (i + 1) * self.batch_size].tolist()

    def __len__(self) -> int:
        return self.num_eq // self.batch_size


class _TreeDataset(Dataset):
    """Minimal PyTorch ``Dataset`` wrapping a list of expression trees."""

    def __init__(self, trees: list[Node]):
        self.trees = trees

    def __getitem__(self, idx: int) -> Node:
        return self.trees[idx]

    def __len__(self) -> int:
        return len(self.trees)


def _annealing_schedule(it: int, total_iters: int, supremum: float = 0.04) -> float:
    """Return the KL weight at iteration ``it``, rising linearly from 0 to ``supremum``."""
    x = it / total_iters
    return x * supremum


def _hvae_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    lmbda: float,
    kl_target: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(loss, reconstruction, kl)``.

    ``loss = reconstruction + lmbda * kl``, or with a ``kl_target`` ``reconstruction + lmbda * |kl - kl_target|``.
    """  # noqa: DOC201
    BCE = F.cross_entropy(logits, targets)
    KLD = (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())) / mu.size(0)
    return BCE + lmbda * (KLD if kl_target is None else (KLD - kl_target).abs()), BCE, KLD


def _train_hvae(
    model: _HVAE,
    trainset: _TreeDataset,
    symbol_library: SymbolLibrary,
    epochs: int = 20,
    batch_size: int = 32,
    max_beta: float = 0.04,
    kl_capacity: float | None = None,
    max_nodes: int = 30,
    verbose: bool = True,
) -> None:
    """Train ``model`` in place with Adam and a KL weight or target that rises; ``verbose`` shows progress and reconstructions."""
    symbol2index = symbol_library.symbols2index()
    optimizer = Adam(model.parameters())

    iter_counter = 0
    total_iters = epochs * (len(trainset) // batch_size)
    midpoint = len(trainset) // (2 * batch_size)
    sampler = _TreeBatchSampler(batch_size, len(trainset))

    for epoch in range(epochs):
        bce, kl, loss_sum, num_iters = 0.0, 0.0, 0.0, 0.0

        with tqdm(
            total=len(sampler) * batch_size,
            desc=f"Training HVAE - Epoch: {epoch + 1}/{epochs}",
            unit="chunks",
            disable=not verbose,
        ) as prog_bar:
            for i, tree_ids in enumerate(sampler):
                if kl_capacity is None:
                    lmbda, kl_target = _annealing_schedule(iter_counter, total_iters, max_beta), None
                else:  # weight and cosine schedule of Šega (2026)
                    lmbda = 0.1
                    kl_target = kl_capacity * (1 - math.cos(math.pi * iter_counter / total_iters)) / 2
                iter_counter += 1

                batch = _create_batch([trainset[j] for j in tree_ids], symbol2index)

                optimizer.zero_grad()
                mu, logvar, logits = model(batch)
                targets = torch.cat([level.symbols for level in batch])
                loss, bcel, kll = _hvae_loss(logits, targets, mu, logvar, lmbda, kl_target)
                loss.backward()
                optimizer.step()

                num_iters += 1
                bce += bcel.detach().item()
                kl += kll.detach().item()
                loss_sum += loss.detach().item()
                prog_bar.set_postfix(
                    **{"run:": "_HVAE", "loss": loss_sum / num_iters, "BCE": bce / num_iters, "KLD": kl / num_iters}
                )
                prog_bar.update(batch_size)

                if verbose and i == midpoint:
                    original = trainset[tree_ids[0]]
                    decoded = model.decode(mu[:1].detach(), max_nodes)[0]
                    print()
                    if decoded is not None:
                        print(f"O: {''.join(original.to_list(symbol_library=symbol_library))}")
                        print(f"P: {''.join(decoded.to_list(symbol_library=symbol_library))}")


def _digest(model: _HVAE) -> str:
    """Return the sha256 hex digest of the model's state dict (names and weights, read on the CPU)."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class _LatentSpace(Problem):
    """pymoo problem on the HVAE latent space; EDHiE scores individuals itself in ``ask``/``tell``."""

    def __init__(self, model: _HVAE, dim: int, max_nodes: int):
        self.model = model
        self.max_nodes = max_nodes
        self.constraints: Sequence[ExpressionConstraint] = ()  # set by ask
        self.symbol2index = model.decoder.symbol_library.symbols2index()
        super().__init__(n_var=dim, n_obj=1)


class _TorchNormalSampling(Sampling):
    """Initial population drawn from the standard normal distribution."""

    def _do(self, problem: _LatentSpace, n_samples: int, **kwargs) -> np.ndarray:
        return np.random.standard_normal((n_samples, problem.n_var))


class _LICrossover(Crossover):
    """Crossover: a random per-dimension convex combination of two parents."""

    def __init__(self):
        super().__init__(2, 1)

    def _do(self, problem, X, **kwargs):
        weights = np.random.random(X.shape[1:])  # per mating and variable, shape (n_matings, n_vars)
        return (X[0] * weights + X[1] * (1 - weights))[None]


class _RandomMutation(Mutation):
    """Mutation: shrink each individual by a random factor and add noise scaled by the posterior spread.

    The noise's standard deviation interpolates, by the same factor, between 1 and the HVAE's
    posterior standard deviation of the individual's re-encoded expression. The
    factor is at least ``min_parent_weight``.
    """

    def __init__(self, min_parent_weight: float):
        super().__init__()
        self.min_parent_weight = min_parent_weight

    def _do(self, problem: _LatentSpace, X, **kwargs):
        trees = problem.model.decode(torch.tensor(X, dtype=torch.float32), problem.max_nodes, problem.constraints)
        decoded = [i for i, tree in enumerate(trees) if tree is not None]
        var = np.zeros(X.shape, dtype=np.float32)  # stays 0 without an expression to re-encode: noise std 1
        if decoded:
            batch = _create_batch([tree for tree in trees if tree is not None], problem.symbol2index)
            var[decoded] = problem.model.encode(batch)[1].detach().cpu().numpy()
        low = self.min_parent_weight
        mutation_scale = low + (1 - low) * np.random.random((X.shape[0], 1))
        std = np.multiply(mutation_scale, (np.exp(var / 2.0) - 1)) + 1
        return np.random.normal(mutation_scale * X, std).astype(np.float32)
