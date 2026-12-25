"""Random sampling of a batch of expressions from a grammar or symbol library.

[generate_n_expressions][SRToolkit.utils.expression_generator.generate_n_expressions] draws many
expressions as token lists (e.g. for a random-search baseline or as training data), with uniqueness, a
length cap and failure limits. For a single expression use
[Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one]; to control each rule choice
use a [Derivation][SRToolkit.utils.grammar.derivation.Derivation]. Sampling uses NumPy's global random
state. See [SRToolkit.utils.grammar.grammar][] and [SRToolkit.utils.grammar.constraints][] for writing
grammars and constraints.
"""

import warnings

from tqdm import tqdm

from .grammar import Grammar
from .symbol_library import SymbolLibrary

_INVALID_RATIO_THRESHOLD = 0.8
_MIN_ATTEMPTS_BEFORE_WARNING = 500


def generate_n_expressions(
    expression_description: str | SymbolLibrary | Grammar,
    num_expressions: int,
    unique: bool = True,
    max_expression_length: int = 50,
    verbose: bool = True,
    max_consecutive_generation_failures: int = 100,
    max_consecutive_uniqueness_failures: int = 200,
    max_derivation_steps: int = 1000,
    start: str | None = None,
) -> list[list[str]]:
    """Sample ``num_expressions`` random expressions from a grammar or symbol library.

    Seed NumPy's global random state (``np.random.seed``) for reproducible samples.

    Args:
        expression_description: A [Grammar][SRToolkit.utils.grammar.grammar.Grammar], a grammar string
            (see [Grammar.from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string])
            or a [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] (sampled with the grammar of
            [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library];
            build that grammar yourself to change its weights or add constraints).
        num_expressions: Number of expressions to return.
        unique: If ``True``, no two returned expressions have the same token list (equivalent
            expressions such as ``x+y`` and ``y+x`` may still both appear).
        max_expression_length: Maximum number of tokens per expression, brackets not counted; ``<= 0`` means
            unbounded.
        verbose: Show a progress bar.
        max_consecutive_generation_failures: Number of derivation attempts in a row that fail or
            exceed ``max_expression_length`` after which generation is aborted.
        max_consecutive_uniqueness_failures: Number of duplicates in a row after which generation
            stops early (only when ``unique=True``).
        max_derivation_steps: Maximum number of rule applications per derivation attempt.
        start: Start non-terminal. ``None`` uses the grammar's own (for a grammar string, its
            ``# start:`` line); a value overrides it for every input.

    Returns:
        The expressions, each a list of tokens in order (infix for a ``SymbolLibrary``). Fewer than
        ``num_expressions`` only if ``unique=True`` and the duplicate limit was hit; a ``UserWarning``
        is then emitted.

    Raises:
        TypeError: If ``expression_description`` is not a ``Grammar``, ``SymbolLibrary`` or ``str``.
        ValueError: If the grammar string is invalid, or the start symbol is missing or not a
            non-terminal.
        RuntimeError: If ``max_consecutive_generation_failures`` attempts in a row are invalid.

    Examples:
        >>> len(generate_n_expressions(SymbolLibrary.default_symbols(5), 100, verbose=False))
        100
        >>> import numpy as np
        >>> np.random.seed(0)
        >>> generate_n_expressions("E -> E '+' 'x' [0.3] | 'x' [0.7]", 3, start="E", verbose=False)
        [['x'], ['x', '+', 'x', '+', 'x', '+', 'x'], ['x', '+', 'x']]
    """  # noqa: DOC502 (ValueError comes from Grammar)
    if isinstance(expression_description, Grammar):
        grammar = expression_description
    elif isinstance(expression_description, SymbolLibrary):
        grammar = Grammar.from_symbol_library(expression_description)
    elif isinstance(expression_description, str):
        grammar = Grammar.from_grammar_string(expression_description, start=start)
    else:
        raise TypeError(
            "expression_description must be a Grammar, SymbolLibrary, or grammar string, "
            f"not {type(expression_description).__name__}."
        )

    expressions: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    total_attempts = 0
    total_invalid = 0
    total_duplicates = 0
    consecutive_generation_failures = 0
    consecutive_uniqueness_failures = 0
    ratio_warning_sent = False

    with tqdm(total=num_expressions, disable=not verbose) as pbar:

        def update_postfix() -> None:
            if not verbose:
                return
            fail_pct = total_invalid / total_attempts if total_attempts > 0 else 0.0
            postfix: dict = {"attempts": total_attempts, "fail%": f"{fail_pct:.0%}"}
            if unique:
                total_valid = total_attempts - total_invalid
                dup_pct = total_duplicates / total_valid if total_valid > 0 else 0.0
                postfix["dup%"] = f"{dup_pct:.0%}"
            pbar.set_postfix(postfix)

        while len(expressions) < num_expressions:
            expr = grammar.generate_one(start=start, max_retries=1, max_steps=max_derivation_steps)
            total_attempts += 1

            if expr is None or (
                max_expression_length > 0 and sum(t not in ("(", ")") for t in expr) > max_expression_length
            ):
                total_invalid += 1
                consecutive_generation_failures += 1

                if (
                    not ratio_warning_sent
                    and total_attempts >= _MIN_ATTEMPTS_BEFORE_WARNING
                    and total_invalid / total_attempts > _INVALID_RATIO_THRESHOLD
                ):
                    warnings.warn(
                        f"[Expression generation] {total_invalid / total_attempts:.0%} of "
                        f"{total_attempts} attempts produced an invalid expression (derivation "
                        "failed or exceeded max_expression_length). Consider relaxing grammar "
                        "constraints or increasing max_expression_length.",
                        stacklevel=2,
                    )
                    ratio_warning_sent = True

                if consecutive_generation_failures >= max_consecutive_generation_failures:
                    raise RuntimeError(
                        f"[Expression generation] {consecutive_generation_failures} derivation attempts in a "
                        f"row were invalid (max_consecutive_generation_failures; {total_invalid} invalid out "
                        f"of {total_attempts} attempts). The grammar or max_expression_length may be too "
                        "restrictive."
                    )
                update_postfix()
                continue

            consecutive_generation_failures = 0

            key = tuple(expr)
            if unique and key in seen:
                total_duplicates += 1
                consecutive_uniqueness_failures += 1
                if consecutive_uniqueness_failures >= max_consecutive_uniqueness_failures:
                    warnings.warn(
                        f"[Expression generation] Failed to find a new unique expression "
                        f"{consecutive_uniqueness_failures} times in a row — stopping early "
                        f"with {len(expressions)} of {num_expressions} expressions collected. "
                        "The expression search space may be exhausted.",
                        stacklevel=2,
                    )
                    break
                update_postfix()
                continue

            consecutive_uniqueness_failures = 0
            expressions.append(expr)
            if unique:
                seen.add(key)
            pbar.update(1)
            update_postfix()

    return expressions
