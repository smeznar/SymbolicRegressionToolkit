"""ProGED: symbolic regression by sampling from a probabilistic grammar (Brence et al.).

[ProGED][SRToolkit.approaches.ProGED.ProGED] draws random expressions from a probabilistic
context-free grammar. The rule weights bias sampling toward likely expressions, and the grammar's
[GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint]s exclude invalid ones,
so a domain-specific grammar is how prior knowledge enters the search. Pass the grammar to the
constructor, or leave it out and let ``adapt`` choose one per task from the dataset's background
knowledge.

Repeated samples and samples that break a required constraint are skipped by default, so they cost
no budget. A small grammar that keeps repeating itself can therefore end a run on the evaluator's
``max_consecutive_skips`` (``stop_reason == "max_consecutive_skips"``) instead of on the budget.
For a grammar with labelled constants, the evaluator setting ``canonicalise_constants`` counts
samples that differ only in constant labels (``C_0*X_0`` and ``C_1*X_0``) as repeats.

Runs are reproducible: the seed sets NumPy's global random state, and a stopped run can be resumed.
This is a slimmed-down version of ProGED; the full one is at https://github.com/brencej/ProGED.
"""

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
    """Random sampling from a probabilistic context-free grammar (a slimmed-down ProGED).

    Each step of the [step interface][SRToolkit.approaches.approach] proposes one sample from the
    grammar, and a stopped run can be resumed. Resume with the same grammar: a different one is not
    detected, and the resumed run samples from it.

    Args:
        grammar: Grammar to sample from: a [Grammar][SRToolkit.utils.grammar.grammar.Grammar], a
            string for [Grammar.from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string],
            a [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] (converted with
            [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library]),
            or ``None`` to let [adapt][SRToolkit.approaches.ProGED.ProGED.adapt] choose one per task.
        skip_evaluated: Skip samples that were already evaluated. ``False`` evaluates repeats too,
            as cache hits that use the budget.
        skip_rejected: Skip samples that fail a pre-check of a required constraint. ``False``
            evaluates them, so they use the budget and appear in the results as ``"rejected"``. A
            sample that fails only a post-check is always evaluated, since post-checks need a
            scored model.
        name: Name of the approach (see [Approach][SRToolkit.approaches.approach.Approach]).

    Attributes:
        grammar: The constructor's grammar as a [Grammar][SRToolkit.utils.grammar.grammar.Grammar],
            or ``None``; never the grammar ``adapt`` chose. Read-only: pass the grammar to the
            constructor instead.
        skip_evaluated: The ``skip_evaluated`` argument.
        skip_rejected: The ``skip_rejected`` argument.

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
        >>> dataset = Nguyen().create_dataset("NG-1")
        >>> dataset.max_evaluations = 100
        >>> results = dataset.evaluate_approach(ProGED(), num_experiments=1, initial_seed=19, verbose=False)
        >>> results[0].best_expr
        '(X_0)^3'

    References:
        [Brence et al. (2021)][cite-proged]
    """

    def __init__(
        self,
        grammar: str | Grammar | SymbolLibrary | None = None,
        skip_evaluated: bool = True,
        skip_rejected: bool = True,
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
        self.skip_evaluated = skip_evaluated
        self.skip_rejected = skip_rejected
        # The grammar search samples from: the constructor's, or the one adapt chose for this task.
        self._sampling_grammar: Grammar | None = grammar

    @property
    def adaptation_scope(self) -> Literal["never", "once", "experiment"]:
        """``"never"`` if a grammar was given to the constructor, else ``"experiment"``."""
        return "experiment" if self.grammar is None else "never"

    def adapt(
        self,
        X: np.ndarray,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
    ) -> None:
        """Choose the grammar for this task, unless the constructor was given one.

        Uses [BackgroundKnowledge.sampling_grammar][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.sampling_grammar]:
        the reference grammar if set, else a generic grammar for the symbol library.
        """
        if self.grammar is not None:
            return
        self._sampling_grammar = background_knowledge.sampling_grammar()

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

        A derivation that needs more than 1000 rule applications (expansions of a non-terminal), or
        in which the grammar's constraints allow no rule, fails and is proposed as ``None`` (the
        skip ``"not_expression"``). With ``skip_evaluated``, a sample evaluated before (with
        ``canonicalise_constants``, up to constant labels) is proposed as the skip ``"evaluated"``;
        with ``skip_rejected``, one that fails a required constraint's pre-check as the skip
        ``"rejected"``.

        Returns:
            A one-element list: a [Candidate][SRToolkit.approaches.approach.Candidate] holding the
            sample, or ``None`` if the derivation failed.
        """
        assert self._sampling_grammar is not None  # set by the constructor or adapt; checked in start
        tokens = self._sampling_grammar.generate_one(max_retries=1)
        if tokens is None:
            return [None]
        # One Expression, so the lookups below and the evaluation parse it once.
        expr = Expression(tokens, evaluator.symbol_library)
        if self.skip_evaluated and evaluator.get_model(expr) is not None:
            return [Candidate(expr, skip="evaluated")]
        # An unparseable sample cannot be pre-checked; it is evaluated (as "invalid").
        if self.skip_rejected and expr.parses and evaluator.check_constraints(expr)[0]:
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
