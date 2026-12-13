"""ProGED approach — probabilistic grammar-based equation discovery by Brence et al."""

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
    def __init__(
        self,
        grammar: str | Grammar | SymbolLibrary | None = None,
        skip_evaluated: bool = True,
        skip_rejected: bool = True,
        name: str = "ProGED",
    ) -> None:
        r"""Random sampling from a probabilistic context-free grammar (a slimmed-down ProGED).

        The grammar's rule weights bias sampling toward likely expressions and its registered
        [GrammarConstraint][SRToolkit.utils.grammar.GrammarConstraint]s exclude invalid ones; a
        domain-specific grammar is how this approach uses prior knowledge. Full version:
        https://github.com/brencej/ProGED.

        Each step of the [step interface][SRToolkit.approaches.approach] proposes one sample, and
        a stopped run can be resumed. Resuming needs the same grammar (the same constructor
        argument, or the same task for ``adapt``); a different one is not detected.

        Args:
            grammar: Grammar to sample from: a [Grammar][SRToolkit.utils.grammar.Grammar], a string
                for [Grammar.from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string],
                a [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] (converted with
                [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library]),
                or ``None`` to let [adapt][SRToolkit.approaches.ProGED.ProGED.adapt] choose one per
                task. Sample length is bounded only by the derivation limit of
                [ask][SRToolkit.approaches.ProGED.ProGED.ask]; a ``MaxTokens`` required constraint
                rejects long samples. For a grammar with labelled constants as terminals, the
                evaluator setting ``evaluator.canonicalise_constants`` (see
                [EvaluatorSettings][SRToolkit.utils.settings.EvaluatorSettings]) treats samples that differ
                only in constant labels (``C_0*X_0 + C_0`` and ``C_1*X_0 + C_1``) as one expression,
                so they count as repeats for ``skip_evaluated``.
            skip_evaluated: Skip samples that were already evaluated (see
                [ask][SRToolkit.approaches.ProGED.ProGED.ask]). ``False`` evaluates repeats too, as
                cache hits that use the budget.
            skip_rejected: Skip samples that break a required constraint. ``False`` evaluates them,
                so they use the budget and appear in the results as ``"rejected"``.
            name: Name of the approach (see [Approach][SRToolkit.approaches.approach.Approach]).

        Attributes:
            name: Name of the approach.
            grammar: The constructor's grammar as a [Grammar][SRToolkit.utils.grammar.Grammar], or
                ``None``; never the grammar ``adapt`` chose.
            skip_evaluated: Whether samples that were already evaluated are skipped.
            skip_rejected: Whether samples that break a required constraint are skipped.

        Raises:
            TypeError: If ``grammar`` is not a [Grammar][SRToolkit.utils.grammar.Grammar], ``str``,
                [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] or ``None``.

        Examples:
            >>> from SRToolkit.dataset import Feynman
            >>> dataset = Feynman().create_dataset('I.16.6')
            >>> dataset.max_evaluations = 100
            >>> results = dataset.evaluate_approach(ProGED(), num_experiments=1, initial_seed=19, verbose=False)
            >>> results[0].best_expr
            'C-X_0/C-X_0'

        References:
            [Brence et al. (2021)][cite-proged]
        """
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
        the reference grammar if set, else a generic grammar for the symbol library. ``X`` and
        ``required_constraints`` are not used.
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

        A derivation that needs more than 1000 rule applications, or in which no rule fits, fails
        and is proposed as ``None`` (the skip ``"not_expression"``), not redrawn. A sample is
        proposed with the skip reason ``"evaluated"`` if ``skip_evaluated`` is set and its stored
        form was evaluated before (see
        [get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model]), else
        ``"rejected"`` if ``skip_rejected`` is set and it breaks a required constraint.

        Returns:
            A one-element list: a [Candidate][SRToolkit.approaches.approach.Candidate], or
            ``None`` if the derivation failed.
        """
        assert self._sampling_grammar is not None  # set by the constructor or adapt; checked in start
        tokens = self._sampling_grammar.generate_one(max_retries=1)
        if tokens is None:
            return [None]
        # One Expression, so the lookups below and the evaluation parse it once.
        expr = Expression(tokens, evaluator.symbol_library)
        if self.skip_evaluated and evaluator.get_model(expr) is not None:
            return [Candidate(expr, skip="evaluated")]
        if self.skip_rejected and evaluator.check_constraints(expr)[0]:
            return [Candidate(expr, skip="rejected")]
        return [Candidate(expr)]

    @classmethod
    def from_dict(cls, d: dict) -> "ProGED":
        """Rebuild the approach from its ``to_dict`` output.

        Converts the saved grammar back to a [Grammar][SRToolkit.utils.grammar.Grammar], then
        works as [Approach.from_dict][SRToolkit.approaches.approach.Approach.from_dict].

        Args:
            d: A dict from [to_dict][SRToolkit.approaches.approach.Approach.to_dict]; its
                ``"grammar"`` is a [Grammar.to_dict][SRToolkit.utils.grammar.grammar.Grammar.to_dict]
                dict or ``None``.

        Returns:
            The approach.
        """
        if d.get("grammar") is not None:
            d = {**d, "grammar": Grammar.from_dict(d["grammar"])}
        return super().from_dict(d)
