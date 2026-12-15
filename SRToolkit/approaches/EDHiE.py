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

Individuals whose expression was already evaluated, or breaks a required constraint, are skipped by
default and cost no budget. A search that keeps decoding the same expressions can therefore end on
the evaluator's ``max_consecutive_skips`` instead of on the budget.

``training_seed`` makes training reproducible and the run's seed makes the search reproducible. A
stopped run resumes only with the same HVAE, bit for bit: load it from a file, or train it again
with the same ``training_seed`` on the same device and PyTorch version.

Requires the optional ``approaches`` extra (PyTorch and pymoo)::

    pip install 'symbolic-regression-toolkit[approaches]'
"""

import hashlib
import pickle
import random
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from tqdm import tqdm

from SRToolkit.evaluation import Evaluator
from SRToolkit.utils import Expression, Node, SymbolLibrary, generate_n_expressions, tokens_to_tree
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
    from torch.nn import CrossEntropyLoss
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
        max_expression_length: Longest expression, in tokens, both for training and for decoding in
            the search (also with ``weights_path``); a longer decoded tree is proposed as ``None``.
        only_unique_expressions: Train on distinct expressions while the grammar yields new ones
            (see [training_expressions][SRToolkit.approaches.EDHiE.EDHiE.training_expressions]).
            ``False`` keeps repeats, so likely expressions weigh more.
        epochs: Number of HVAE training epochs.
        batch_size: HVAE training batch size.
        max_beta: Largest KL weight of the annealing schedule (regularisation strength).
        population_size: GA population size.
        weights_path: File written by [save_adapted_state][SRToolkit.approaches.EDHiE.EDHiE.save_adapted_state];
            the HVAE is loaded from it here and used for every task instead of training. It must
            have been trained on the tasks' symbol library.
        verbose: Show training progress and sample reconstructions (the search prints nothing).
        max_training_skips: Limit on consecutive rejected or repeated samples while sampling the
            training expressions; the search's limit is ``evaluator.max_consecutive_skips``.
        skip_evaluated: Skip expressions evaluated before (see [ask][SRToolkit.approaches.EDHiE.EDHiE.ask]).
            ``False`` evaluates them again, as cache hits that use the budget.
        skip_rejected: Skip expressions that fail a pre-check of a required constraint. ``False``
            evaluates them, so they use the budget and appear in the results as ``"rejected"``.
        training_seed: Seed for ``adapt``, or ``None`` for unseeded.
        name: Name of the approach (see [Approach][SRToolkit.approaches.approach.Approach]).

    Attributes:
        model: The HVAE the search decodes with: trained by ``adapt`` or loaded from a file;
            ``None`` until then.

    Raises:
        ValueError: If ``latent_size``, ``population_size``, ``batch_size``, ``epochs`` or
            ``max_expression_length`` is not positive, ``num_expressions`` is below ``batch_size``,
            or ``max_training_skips`` is below 1.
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
        num_expressions: int = 20000,
        max_expression_length: int = 30,
        only_unique_expressions: bool = True,
        epochs: int = 20,
        batch_size: int = 32,
        max_beta: float = 0.035,
        population_size: int = 40,
        weights_path: str | None = None,
        verbose: bool = True,
        max_training_skips: int = 10000,
        skip_evaluated: bool = True,
        skip_rejected: bool = True,
        training_seed: int | None = None,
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
        self.skip_evaluated = skip_evaluated
        self.skip_rejected = skip_rejected
        self.training_seed = training_seed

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
    ) -> None:
        """Train a new HVAE on the task's training expressions, replacing any earlier one.

        With ``training_seed`` set, training is reproducible and the global random states are
        restored afterwards.

        Args:
            X: Not used.
            background_knowledge: Supplies the training expressions (see
                [training_expressions][SRToolkit.approaches.EDHiE.EDHiE.training_expressions]).
            required_constraints: Constraints whose pre-checks every training expression passes.

        Raises:
            ValueError: If ``max_training_skips`` sampled expressions in a row break a required
                constraint, or the grammar cannot produce expressions of at most
                ``max_expression_length`` tokens.
        """
        # Seed this training only: the global states are restored afterwards, so later unseeded
        # searches stay random.
        states = None
        if self.training_seed is not None:
            states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            random.seed(self.training_seed)
            np.random.seed(self.training_seed)
            torch.manual_seed(self.training_seed)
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
        and keeps those of at most ``max_expression_length`` tokens that pass the pre-checks of
        ``required_constraints``. With ``only_unique_expressions``, they are distinct until
        ``max_training_skips`` kept samples in a row are repeats; then repeats fill the rest, with a
        warning. Not seeded: use ``adapt`` with ``training_seed`` for a reproducible set.

        Args:
            background_knowledge: Supplies the grammar.
            required_constraints: Constraints every expression must pass.

        Returns:
            ``num_expressions`` token lists.

        Raises:
            ValueError: If ``max_training_skips`` samples in a row break a required constraint
                (too long samples are dropped and do not count), or if the grammar cannot produce
                expressions of at most ``max_expression_length`` tokens.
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
                    f"{self.max_expression_length} tokens."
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

        See [ask][SRToolkit.approaches.approach.Approach.ask]. Each individual is proposed as the first of
        these that applies:

        1. ``None`` if it decodes to no tree or to more than ``max_expression_length`` tokens;
        2. a skip ``"evaluated"`` if ``skip_evaluated`` is set and its expression was evaluated before
           or proposed for evaluation earlier in this generation (compared by
           [stored_tokens][SRToolkit.evaluation.evaluator.Evaluator.stored_tokens]);
        3. a skip ``"rejected"`` if ``skip_rejected`` is set and it fails a pre-check of a required
           constraint;
        4. its expression, to be evaluated.

        Args:
            evaluator: The evaluator of the run.
            state: The search state.

        Returns:
            One entry per individual; never empty.
        """
        assert self.model is not None  # checked by start and load_search_state
        state.pending = state.ga.ask()
        X = state.pending.get("X")
        device = next(self.model.parameters()).device
        trees = self.model.decode(torch.tensor(X, device=device, dtype=torch.float32), self.max_expression_length)
        candidates: list[Candidate | list[str] | Expression | None] = []
        evaluated: set[tuple[str, ...]] = set()  # stored forms of the expressions proposed for evaluation
        for tree in trees:
            if tree is None:  # longer than max_expression_length
                candidates.append(None)
                continue
            # One Expression per individual, so the lookups below and the evaluation parse it once.
            expr = Expression.from_tree(tree, evaluator.symbol_library)
            key = tuple(evaluator.stored_tokens(expr))
            if self.skip_evaluated and (key in evaluated or evaluator.get_model(expr) is not None):
                candidates.append(Candidate(expr, skip="evaluated"))
            elif self.skip_rejected and evaluator.check_constraints(expr)[0]:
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
                "the same training_seed on the same device and PyTorch version."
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
            mutation=_RandomMutation(),
            eliminate_duplicates=False,
            seed=seed,
        )
        ga.setup(_LatentSpace(self.model, self.latent_size, self.max_expression_length), termination=NoTermination())
        return ga


class _BatchedNode:
    """Batch of expression trees stored level by level; ``""`` marks an absent node."""

    def __init__(self, symbol2index: dict[str, int], size: int = 0, trees: list[Node | None] | None = None):
        self.symbols: list[str] = ["" for _ in range(size)]  # For when a new leaf node is added
        self.left: _BatchedNode | None = None
        self.right: _BatchedNode | None = None
        self.symbol2index: dict[str, int] = symbol2index
        self.mask: torch.Tensor | None = None
        self.target: torch.Tensor | None = None
        self.target_indices: torch.Tensor | None = None
        self.prediction: torch.Tensor | None = None

        if trees is not None:
            for tree in trees:
                self.add_tree(tree)

    def add_tree(self, tree: Node | None = None) -> None:
        """Append one tree, or an empty slot if ``tree`` is ``None``."""
        # Add an empty subtree to the batch. This is used to pad the batch so that it
        # has the same number of symbols in each node.
        if tree is None:
            self.symbols.append("")

            # Recursively fill subtrees if they exist
            if self.left is not None:
                self.left.add_tree()
            if self.right is not None:
                self.right.add_tree()
        # Add the given subtree to the batch
        else:
            self.symbols.append(tree.symbol)

            # Add the left subtree
            if isinstance(self.left, _BatchedNode) and isinstance(tree.left, Node):
                self.left.add_tree(tree.left)
            # Add the empty subtree to the right batched node
            elif isinstance(self.left, _BatchedNode):
                self.left.add_tree()
            # Add new batched nodes to the left
            elif isinstance(tree.left, Node):
                self.left = _BatchedNode(self.symbol2index, size=len(self.symbols) - 1)
                self.left.add_tree(tree.left)

            # Add the right subtree
            if isinstance(self.right, _BatchedNode) and isinstance(tree.right, Node):
                self.right.add_tree(tree.right)
            # Add the empty subtree to the right batched node
            elif isinstance(self.right, _BatchedNode):
                self.right.add_tree()
            # Add the new batched node to the right
            elif isinstance(tree.right, Node):
                self.right = _BatchedNode(self.symbol2index, size=len(self.symbols) - 1)
                self.right.add_tree(tree.right)

    def create_target(self) -> None:
        """Build the one-hot targets, target indices (``-1`` for empty) and masks, recursively."""
        target = torch.zeros((len(self.symbols), len(self.symbol2index)))
        mask = torch.ones(len(self.symbols))
        target_indices = torch.full((len(self.symbols),), -1, dtype=torch.long)

        for i, s in enumerate(self.symbols):
            if s == "":
                mask[i] = 0
            else:
                target[i, self.symbol2index[s]] = 1
                target_indices[i] = self.symbol2index[s]

        self.mask = mask
        self.target = target
        self.target_indices = target_indices

        if self.left is not None:
            self.left.create_target()
        if self.right is not None:
            self.right.create_target()

    def to_expr_list(self) -> list[Node | None]:
        """Return one tree per batch slot (``None`` for empty slots)."""
        return [self.get_expr_at_idx(i) for i in range(len(self.symbols))]

    def get_expr_at_idx(self, idx: int) -> Node | None:
        """Return the tree in batch slot ``idx``, or ``None`` if it is empty."""
        symbol = self.symbols[idx]
        if symbol == "":
            return None

        left = self.left.get_expr_at_idx(idx) if isinstance(self.left, _BatchedNode) else None
        right = self.right.get_expr_at_idx(idx) if isinstance(self.right, _BatchedNode) else None

        return Node(symbol, left=left, right=right)

    def get_prediction(self) -> torch.Tensor:
        """Return the decoder logits of all nodes in infix order, shape ``(batch, vocab, n_nodes)``."""
        predictions = self.get_prediction_rec()
        return torch.stack(predictions, dim=2)

    def get_prediction_rec(self) -> list[torch.Tensor]:
        """Return the logits of this subtree's nodes in infix order."""
        assert self.prediction is not None  # set on every node by _Decoder.forward
        reps = []
        if isinstance(self.left, _BatchedNode):
            reps += self.left.get_prediction_rec()

        reps.append(self.prediction)

        if isinstance(self.right, _BatchedNode):
            reps += self.right.get_prediction_rec()

        return reps

    def get_target(self) -> torch.Tensor:
        """Return the target indices of all nodes in infix order, shape ``(batch, n_nodes)``."""
        targets = self.get_target_rec()
        return torch.stack(targets, dim=1)

    def get_target_rec(self) -> list[torch.Tensor]:
        """Return the target indices of this subtree's nodes in infix order."""
        assert self.target_indices is not None  # set by _create_batch
        reps = []
        if isinstance(self.left, _BatchedNode):
            reps += self.left.get_target_rec()

        reps.append(self.target_indices)

        if isinstance(self.right, _BatchedNode):
            reps += self.right.get_target_rec()

        return reps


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

    def forward(self, tree: _BatchedNode) -> tuple[torch.Tensor, torch.Tensor, _BatchedNode]:
        """Encode, sample a latent vector and decode with teacher forcing; return ``(mu, logvar, tree)``."""
        mu, logvar = self.encoder(tree)
        z = self.sample(mu, logvar)
        out = self.decoder(z, tree)
        return mu, logvar, out

    def sample(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Draw a latent sample with the reparameterisation trick."""
        eps = torch.randn_like(mu)
        std = torch.exp(logvar / 2.0)
        return mu + eps * std

    def encode(self, tree: _BatchedNode) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior mean and log-variance of a batch of trees."""
        mu, logvar = self.encoder(tree)
        return mu, logvar

    def decode(self, z: torch.Tensor, max_nodes: int) -> list[Node | None]:
        """Decode latent vectors of shape ``(batch, latent_size)`` to one tree per row (``None`` over ``max_nodes``)."""
        return self.decoder.decode(z, max_nodes)


class _Encoder(nn.Module):
    """Tree-recursive GRU encoder from a batch of trees to posterior ``(mu, logvar)``."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = _GRU221(input_size=input_size, hidden_size=hidden_size)
        self.mu = nn.Linear(in_features=hidden_size, out_features=output_size)
        self.logvar = nn.Linear(in_features=hidden_size, out_features=output_size)

        torch.nn.init.xavier_uniform_(self.mu.weight)
        torch.nn.init.xavier_uniform_(self.logvar.weight)

    def forward(self, tree: _BatchedNode) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the posterior ``(mu, logvar)``, each of shape ``(batch, latent_size)``."""
        tree_encoding = self.recursive_forward(tree)
        mu = self.mu(tree_encoding)
        logvar = self.logvar(tree_encoding)
        return mu, logvar

    def recursive_forward(self, tree: _BatchedNode) -> torch.Tensor:
        """Encode a subtree bottom-up and return its hidden state."""
        if isinstance(tree.left, _BatchedNode):
            h_left = self.recursive_forward(tree.left)
        else:
            # target and mask are set on every node by _create_batch.
            h_left = torch.zeros(len(tree.symbols), self.hidden_size, device=tree.target.device)  # type: ignore[union-attr]

        if isinstance(tree.right, _BatchedNode):
            h_right = self.recursive_forward(tree.right)
        else:
            h_right = torch.zeros(len(tree.symbols), self.hidden_size, device=tree.target.device)  # type: ignore[union-attr]

        hidden = self.gru(tree.target, h_left, h_right)
        hidden = hidden.mul(tree.mask[:, None])  # type: ignore[index]
        return hidden


class _Decoder(nn.Module):
    """Tree-recursive GRU decoder from latent vectors to expression trees."""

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
        leaf_symbols_mask = torch.zeros(len(self.symbol2index))
        for s, i in self.symbol2index.items():
            if self.symbol_library[s].type in ["var", "const", "lit"]:
                leaf_symbols_mask[i] = 1
        self.register_buffer("leaf_symbols_mask", leaf_symbols_mask)

        torch.nn.init.xavier_uniform_(self.z2h.weight)
        torch.nn.init.xavier_uniform_(self.h2o.weight)

    def forward(self, z: torch.Tensor, tree: _BatchedNode) -> _BatchedNode:
        """Write teacher-forced logits into each node of ``tree`` and return it (training)."""
        hidden = self.z2h(z)
        self.recursive_forward(hidden, tree)
        return tree

    def recursive_forward(self, hidden: torch.Tensor, tree: _BatchedNode) -> None:  # type: ignore[override]
        """Write teacher-forced logits into a subtree."""
        prediction = self.h2o(hidden)
        tree.prediction = prediction
        symbol_probs = F.softmax(prediction, dim=1)
        # Only operators have a right child, and every node with children has a left one.
        if tree.left is not None:
            left, right = self.gru(symbol_probs, hidden)
            self.recursive_forward(left, tree.left)
            if tree.right is not None:
                self.recursive_forward(right, tree.right)

    def decode(self, z: torch.Tensor, max_nodes: int) -> list[Node | None]:
        """Decode latent vectors greedily to one tree per row; ``None`` for trees over ``max_nodes`` nodes."""
        with torch.no_grad():
            mask = torch.ones(z.size(0)).bool()
            nodes = torch.zeros(z.size(0), dtype=torch.long)  # nodes decoded so far, per row
            batch = self.recursive_decode(self.z2h(z), mask, nodes, max_nodes)
            trees = batch.to_expr_list()
            return [None if n > max_nodes else tree for tree, n in zip(trees, nodes.tolist())]

    def recursive_decode(
        self, hidden: torch.Tensor, mask: torch.Tensor, nodes: torch.Tensor, max_nodes: int, height: int = 0
    ) -> _BatchedNode:
        """Decode hidden states into a batched subtree, forcing leaves at ``max_height``.

        Counts the nodes of each row in ``nodes`` and stops expanding a row once it has more than
        ``max_nodes``, so an untrained decoder cannot build huge trees.

        Returns:
            The decoded subtrees, one row per row of ``hidden``.
        """
        prediction = F.softmax(self.h2o(hidden), dim=1)
        symbols, left_mask, right_mask = self.sample_symbol(prediction, mask, height)
        nodes += mask
        left_mask &= nodes <= max_nodes
        right_mask &= nodes <= max_nodes
        # Only operators have a right child, and every node with children has a left one.
        l_tree = r_tree = None
        if torch.any(left_mask):
            left, right = self.gru(prediction, hidden)
            l_tree = self.recursive_decode(left, left_mask, nodes, max_nodes, height + 1)
            if torch.any(right_mask):
                r_tree = self.recursive_decode(right, right_mask, nodes, max_nodes, height + 1)

        node = _BatchedNode(self.symbol2index)
        node.symbols = symbols
        node.left = l_tree
        node.right = r_tree
        return node

    def sample_symbol(
        self, prediction: torch.Tensor, mask: torch.Tensor, height: int
    ) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        """Pick the most likely symbol per active slot; return the symbols and the child masks."""
        symbols = []
        left_mask = mask.clone()
        right_mask = mask.clone()

        if height >= self.max_height:
            prediction = prediction * self.leaf_symbols_mask

        for i in range(prediction.size(0)):
            if mask[i]:
                symbol = self.index2symbol[int(torch.argmax(prediction[i, :]))]
                symbols.append(symbol)
                kind = self.symbol_library[symbol].type
                if kind == "fn":
                    right_mask[i] = False
                if kind in ["var", "const", "lit"]:
                    left_mask[i] = False
                    right_mask[i] = False
            else:
                symbols.append("")
        return symbols, left_mask, right_mask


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


def _create_batch(trees: list[Node | None], symbol2index: dict[str, int]) -> _BatchedNode:
    """Pack trees into a batch with targets and masks, ready for the HVAE."""
    t = _BatchedNode(symbol2index, trees=trees)
    t.create_target()
    return t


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
    outputs: "_BatchedNode",
    mu: torch.Tensor,
    logvar: torch.Tensor,
    lmbda: float,
    criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(loss, reconstruction, kl)`` with ``loss = reconstruction + lmbda * kl``."""
    BCE = criterion(outputs.get_prediction(), outputs.get_target())
    KLD = (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())) / mu.size(0)
    return BCE + lmbda * KLD, BCE, KLD


def _train_hvae(
    model: _HVAE,
    trainset: _TreeDataset,
    symbol_library: SymbolLibrary,
    epochs: int = 20,
    batch_size: int = 32,
    max_beta: float = 0.04,
    max_nodes: int = 30,
    verbose: bool = True,
) -> None:
    """Train ``model`` in place with Adam and KL annealing; ``verbose`` shows progress and reconstructions."""
    symbol2index = symbol_library.symbols2index()
    optimizer = Adam(model.parameters())
    criterion = CrossEntropyLoss(ignore_index=-1, reduction="mean")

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
                lmbda = _annealing_schedule(iter_counter, total_iters, max_beta)
                iter_counter += 1

                batch = _create_batch([trainset[j] for j in tree_ids], symbol2index)

                optimizer.zero_grad()
                mu, logvar, outputs = model(batch)
                loss, bcel, kll = _hvae_loss(outputs, mu, logvar, lmbda, criterion)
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
                    original = batch.get_expr_at_idx(0)
                    decoded = model.decode(mu[:1].detach(), max_nodes)[0]
                    print()
                    if original is not None and decoded is not None:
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
    posterior standard deviation of the individual's re-encoded expression.
    """

    def __init__(self):
        super().__init__()

    def _do(self, problem: _LatentSpace, X, **kwargs):
        device = next(problem.model.parameters()).device
        trees = problem.model.decode(torch.tensor(X, device=device, dtype=torch.float32), problem.max_nodes)
        batch = _create_batch(trees, problem.symbol2index)
        var = problem.model.encode(batch)[1].detach().cpu().numpy()
        var[[tree is None for tree in trees]] = 0.0  # no expression to re-encode: noise std 1
        mutation_scale = np.random.random((X.shape[0], 1))
        std = np.multiply(mutation_scale, (np.exp(var / 2.0) - 1)) + 1
        return np.random.normal(mutation_scale * X, std).astype(np.float32)
