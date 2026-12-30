"""ProGED: random search that samples expressions from a probabilistic grammar (Brence et al.).

[ProGED][SRToolkit.approaches.ProGED.ProGED] draws random expressions from a probabilistic
context-free grammar. The rule weights bias sampling toward likely expressions, and the grammar's
[GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint]s exclude invalid ones,
so a domain-specific grammar is how prior knowledge enters the search. Pass the grammar to the
constructor, or leave it out and let ``adapt`` choose one per task from the dataset's background
knowledge.

The task's required constraints guide the sampling: a rule is chosen only among those after which the
expression can still satisfy them. By default a task has one: at most 8 constants. When many samples
would fail otherwise, guiding gives more distinct valid ones. They do not follow the grammar's
probabilities, since the allowed rules share the weight of the excluded ones in proportion to their own.
``constrained_sampling=False`` samples from the grammar as it is.

A guided sample can still fail. Strict constraints, such as
[ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits], can leave no rule to choose,
and constraints without a ``partial_check`` (see [SRToolkit.utils.expression_constraints][]) are only
checked on the finished sample. A grammar of your own should write the brackets its expressions need:
without them, guiding can miss valid expressions (see
[Expression constraints][SRToolkit.utils.grammar.constraints]). Guiding costs about a millisecond per
sample, but up to seconds with a grammar whose samples grow to hundreds of rules, where
``constrained_sampling=False`` can be the better choice.

Repeated samples and samples that fail a pre-check of a required constraint are skipped. A skip
counts only toward a budget's limits on ``generated`` and on ``steps``, since each sample is a step.
Under other limits, a small grammar that keeps repeating itself can therefore end a run on the
evaluator's ``max_consecutive_skips`` instead of on the budget.
For a grammar with labelled constants, the evaluator setting ``canonicalise_constants`` counts
samples that differ only in constant labels (``C_0*X_0`` and ``C_1*X_0``) as repeats.

Runs are reproducible: the seed sets NumPy's global random state, and a stopped run can be resumed.
This is a slimmed-down version of ProGED; the full one is at https://github.com/brencej/ProGED, and
the [Approaches page][approach-proged] lists the differences.
"""

import copy
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from SRToolkit.evaluation import Evaluator
from SRToolkit.utils import Expression, Grammar, SymbolLibrary
from SRToolkit.utils.expression_constraints import ExpressionConstraint

from .approach import Approach, Candidate

if TYPE_CHECKING:
    # Imported for annotations only: SRToolkit.dataset imports the approaches.
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge


class ProGED(Approach):
    """Random search: samples expressions from a probabilistic grammar (a slimmed-down ProGED).

    Each step of the [step interface][SRToolkit.approaches.approach] proposes one sample from the
    grammar, and a stopped run can be resumed. Resume with the same grammar: a different one is not
    detected, and the resumed run samples from it.

    Args:
        grammar: Grammar to sample from: a [Grammar][SRToolkit.utils.grammar.grammar.Grammar], a
            string for [Grammar.from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string],
            a [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] (converted with
            [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library]),
            or ``None`` to let [adapt][SRToolkit.approaches.ProGED.ProGED.adapt] choose one per task.
        constrained_sampling: Let the task's required constraints guide the sampling (see the
            [module overview][SRToolkit.approaches.ProGED]); ``adapt`` adds them to a copy of the grammar.
            ``False`` only checks finished samples.
            So does ``True``, with a ``UserWarning``, if the grammar's rules do not fit the constraints
            (see [Expression constraints][SRToolkit.utils.grammar.constraints]).
        name: Name of the approach (see [Approach][SRToolkit.approaches.approach.Approach]).

    Attributes:
        grammar: The constructor's grammar as a [Grammar][SRToolkit.utils.grammar.grammar.Grammar],
            or ``None``; never the grammar ``adapt`` chose. Read-only: pass the grammar to the
            constructor instead.

    Raises:
        TypeError: If ``grammar`` has an unsupported type.
        ValueError: If a ``grammar`` string is not a valid grammar.

    See Also:
        - [Grammar][SRToolkit.utils.grammar.grammar.Grammar]: build or load the grammar to sample from.
        - [BackgroundKnowledge.sampling_grammar][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.sampling_grammar]:
          the grammar chosen when none is given.
        - [EDHiE][SRToolkit.approaches.EDHiE.EDHiE]: the other built-in approach; it also samples
          from a grammar but searches a learned latent space.

    Examples:
        >>> from SRToolkit.dataset import Nguyen
        >>> dataset = Nguyen().create_dataset("NG-1").replace(budget=100)
        >>> results = dataset.evaluate_approach(ProGED(), num_experiments=1, initial_seed=19, verbose=False)
        >>> results[0].best_expr
        '(X_0)^3'

    References:
        [Brence et al. (2021)][cite-proged]
    """

    def __init__(
        self,
        grammar: str | Grammar | SymbolLibrary | None = None,
        *,
        constrained_sampling: bool = True,
        name: str = "ProGED",
    ) -> None:
        super().__init__(name)
        if isinstance(grammar, SymbolLibrary):
            grammar = Grammar.from_symbol_library(grammar)
        elif isinstance(grammar, str):
            grammar = Grammar.from_grammar_string(grammar)
        elif grammar is not None and not isinstance(grammar, Grammar):
            raise TypeError(
                f"[ProGED] grammar must be a Grammar, str, SymbolLibrary or None, got {type(grammar).__name__}."
            )
        self.grammar: Grammar | None = grammar
        self.constrained_sampling = constrained_sampling
        # The grammar search samples from: the constructor's, or the one adapt prepared for this task.
        self._sampling_grammar: Grammar | None = grammar

    @property
    def adaptation_scope(self) -> Literal["never", "once", "experiment"]:
        """``"never"`` if a grammar was given and ``constrained_sampling`` is off, else ``"experiment"``."""
        return "experiment" if self.grammar is None or self.constrained_sampling else "never"

    def adapt(
        self,
        X: np.ndarray,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
        seed: int | None = None,
    ) -> None:
        """Prepare the grammar for this task. Call it for every task, also with a grammar of your own.

        Without a grammar from the constructor, uses [BackgroundKnowledge.sampling_grammar][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.sampling_grammar]:
        the reference grammar if set, else a generic grammar for the symbol library. With
        ``constrained_sampling``, a copy of the grammar gets the required constraints that have a
        ``partial_check``. If its rules do not fit them, gives a ``UserWarning`` and samples without them.
        Nothing is random, so ``seed`` is not used.
        """
        grammar = background_knowledge.sampling_grammar() if self.grammar is None else self.grammar
        self._sampling_grammar = grammar
        if not self.constrained_sampling:
            return
        constrained = copy.copy(grammar)  # shares the grammar's own constraints, which may not be copyable
        constrained._expression_constraints = list(grammar._expression_constraints)
        constrained._pieces = {}
        try:
            for c in required_constraints:
                guides = type(c).partial_check is not ExpressionConstraint.partial_check
                if guides and type(c).pre_check is not ExpressionConstraint.pre_check:
                    constrained.add_constraint(c)
            constrained.start_derivation()  # raises if a rule does not fit
        except ValueError as e:
            warnings.warn(
                f"[ProGED] The required constraints cannot guide the sampling, only reject finished samples: {e}",
                stacklevel=2,
            )
            return
        self._sampling_grammar = constrained

    def start(self, evaluator: Evaluator, seed: int | None = None) -> None:
        """Seed NumPy's global random state, unless ``seed`` is ``None``.

        The same seed, grammar and evaluator settings give the same samples.

        Raises:
            RuntimeError: If no grammar was given to the constructor and ``adapt`` was not called.
        """
        if self._sampling_grammar is None:
            raise RuntimeError("ProGED.start() must be called after adapt() if grammar is not provided.")
        if seed is not None:
            np.random.seed(seed)

    def ask(self, evaluator: Evaluator, state: None) -> list[Candidate | list[str] | Expression | None]:
        """Propose one sample from the grammar.

        With ``constrained_sampling``, the constraints given to ``adapt`` guide the sampling. The sample
        is proposed as the first of these that applies:

        1. ``None`` (the skip ``"not_expression"``) if the constraints, those of the grammar included,
           leave no rule to choose, or it needs more than 1000 rule applications (expansions of a
           non-terminal);
        2. a skip ``"evaluated"`` if it was evaluated before (with ``canonicalise_constants``, up to
           constant labels);
        3. a skip ``"rejected"`` if it fails a required constraint's pre-check. One that fails only a
           post-check is evaluated, since post-checks need a scored model;
        4. a candidate to evaluate.

        Returns:
            A one-element list: a [Candidate][SRToolkit.approaches.approach.Candidate] holding the
            sample, or ``None`` if the sample could not be finished.
        """
        assert self._sampling_grammar is not None  # set by the constructor or adapt; checked in start
        tokens = self._sampling_grammar.generate_one(max_retries=1)
        if tokens is None:
            return [None]
        # One Expression, so the lookups below and the evaluation parse it once.
        expr = Expression(tokens, evaluator.symbol_library)
        if evaluator.get_model(expr) is not None:
            return [Candidate(expr, skip="evaluated")]
        # An unparseable sample cannot be pre-checked; it is evaluated (as "invalid").
        if expr.parses and evaluator.check_constraints(expr)[0]:
            return [Candidate(expr, skip="rejected")]
        return [Candidate(expr)]

    @classmethod
    def from_dict(cls, d: dict) -> "ProGED":
        """Rebuild the approach, including its grammar, from its ``to_dict`` output.

        Args:
            d: A dict from [to_dict][SRToolkit.approaches.approach.Approach.to_dict].

        Returns:
            The approach.

        See Also:
            - [to_dict][SRToolkit.approaches.approach.Approach.to_dict]: save the approach.
        """
        if d.get("grammar") is not None:
            d = {**d, "grammar": Grammar.from_dict(d["grammar"])}
        return super().from_dict(d)
