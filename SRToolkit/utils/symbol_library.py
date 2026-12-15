"""The token vocabulary of symbolic expressions.

A [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] maps each token to a
[Symbol][SRToolkit.utils.symbol_library.Symbol] holding its properties: type, precedence, the
Python code it compiles to (e.g. ``np.sin({})``) and its LaTeX template, Cython dispatch ID and
[UnitRule][SRToolkit.utils.units.UnitRule].
[SymbolLibrary.default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols]
lists the predefined tokens. Pick tokens with ``SymbolLibrary([...], num_variables)`` and add custom
ones with [add_symbol][SRToolkit.utils.symbol_library.SymbolLibrary.add_symbol].

**Symbol types.**

- ``"op"``: binary operator (e.g. ``+``, ``*``).
- ``"fn"``: unary function (e.g. ``sin``, ``sqrt``), prefix or postfix (``^2``).
- ``"lit"``: named constant, a symbol with a fixed value (e.g. ``pi``, ``e``).
- ``"const"``: the free constant, whose value is fitted during parameter estimation.
- ``"var"``: input variable, a column of the data array ``X``.

**Free, labelled and named constants.** A library has at most one free constant, a ``"const"``
symbol ``s`` (``C`` by default). Each occurrence of ``s`` in an expression is a separate
parameter. The library also knows the *labelled constants* ``<s>_<n>``, ``n`` one or more digits
(``C_0``, ``C_17``): all occurrences of one labelled constant are one parameter. The label is the
whole token, so ``C_1`` and ``C_01`` are different parameters. Labelled constants are not entries
of ``symbols``; [get][SRToolkit.utils.symbol_library.SymbolLibrary.get] returns the symbol of
``s`` for them. A known value with a name of its own (e.g. ``g``) is a named constant (``"lit"``),
not a parameter.

**Active library.** Functions that take an optional library use the active one: the innermost
``with library:`` block (blocks can be nested, also with the same library), else the default set by
[set_default][SRToolkit.utils.symbol_library.SymbolLibrary.set_default] (see
[get_active][SRToolkit.utils.symbol_library.SymbolLibrary.get_active] and
[get_or_default][SRToolkit.utils.symbol_library.SymbolLibrary.get_or_default]). A ``with`` block
applies only to the current thread or asyncio task; the default set by ``set_default`` is global.
"""

import importlib
import re
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from SRToolkit.utils.types import (
    FN_POSTFIX,
    FN_PREFIX,
    LEAF,
    OP_ADDITIVE,
    OP_MULTIPLICATIVE,
    OP_POWER,
    VALID_SYMBOL_TYPES,
)
from SRToolkit.utils.units import UnitRule

# Unit rules of the predefined symbols, keyed by (token, type); see default_symbols.
_PREDEFINED_UNIT_RULES: dict[tuple, UnitRule] = {
    **{(t, "op"): UnitRule.SAME for t in ("+", "-")},
    ("*", "op"): UnitRule.MULTIPLY,
    ("/", "op"): UnitRule.DIVIDE,
    ("^", "op"): UnitRule.EXPONENT,
    **{(t, "fn"): UnitRule.SAME for t in ("u-", "floor", "ceil")},
    ("sqrt", "fn"): UnitRule.power(Fraction(1, 2)),
    **{(f"^{k}", "fn"): UnitRule.power(k) for k in (-1, 2, 3, 4, 5)},
}


@dataclass(frozen=True)
class Symbol:
    r"""Immutable record of one token of a [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary].

    Usually built by [SymbolLibrary.add_symbol][SRToolkit.utils.symbol_library.SymbolLibrary.add_symbol]
    and returned by [SymbolLibrary.get][SRToolkit.utils.symbol_library.SymbolLibrary.get].

    Attributes:
        token: The token string.
        type: ``"op"``, ``"fn"``, ``"lit"``, ``"const"`` or ``"var"`` (see the
            [module docstring][SRToolkit.utils.symbol_library]).
        precedence: For ``"op"``, the binding strength, ``>= 0``: ``OP_ADDITIVE`` (100),
            ``OP_MULTIPLICATIVE`` (200), ``OP_POWER`` (300) or a custom value. For ``"fn"``,
            ``FN_PREFIX`` for a prefix function or ``FN_POSTFIX`` for a postfix one (in general,
            positive for prefix, zero or negative for postfix). Must be ``LEAF`` for ``"var"``,
            ``"lit"`` and ``"const"``.
        python_str: Python code the token compiles to, e.g. ``"np.sin({})"``.
            ``{}`` (or ``{0}``, ``{1}``) placeholders take the operands as source text, so a
            repeated or embedded argument should be bracketed. It may use NumPy as ``np`` and the
            library's ``modules``.
        latex_str: LaTeX ``str.format`` template (literal braces doubled) with ``{}`` placeholders
            for the arguments; for ``"var"`` and ``"lit"``, plain LaTeX used as is (e.g. ``X_{0}``).
            ``""`` generates a plain default; give one for anything shown to users.
        cython_id: Dispatch ID of the Cython evaluator; ``-1`` means no C implementation
            (evaluated through a Python callable).
        unit_rule: How an ``"op"`` or ``"fn"`` combines the physical units of its arguments
            (see [UnitRule][SRToolkit.utils.units.UnitRule]). ``None`` gives the rule of the
            predefined symbol with the same token and type (see
            [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols]),
            otherwise ``UnitRule.DIMENSIONLESS``. Always ``None`` for the other types.

    Raises:
        ValueError: If ``type`` is invalid, an ``"op"`` has a negative ``precedence``, the
            ``latex_str`` of an ``"op"``, ``"fn"`` or ``"const"`` does not use each argument (or is
            not a valid template, e.g. with single literal braces), or ``unit_rule`` does not fit the
            type (given for a leaf, or wrong number of arguments).
        TypeError: If ``unit_rule`` is not a [UnitRule][SRToolkit.utils.units.UnitRule] or ``None``.

    Examples:
        >>> s = SymbolLibrary.default_symbols(1).get("sqrt")
        >>> s.type, s.precedence, s.python_str, s.cython_id
        ('fn', 1000, 'np.sqrt({})', 14)
        >>> s.unit_rule
        UnitRule.power(Fraction(1, 2))
    """

    token: str
    type: str
    precedence: int
    python_str: str
    latex_str: str = ""
    cython_id: int = -1
    unit_rule: UnitRule | None = None

    def __post_init__(self) -> None:
        if self.type not in VALID_SYMBOL_TYPES:
            raise ValueError(f"Invalid symbol type '{self.type}'. Must be one of: {sorted(VALID_SYMBOL_TYPES)}")
        if self.type == "op" and self.precedence < 0:
            raise ValueError(
                f"Operator '{self.token}' has precedence {self.precedence}; operators need a precedence >= 0."
            )

        if not self.latex_str:
            if self.type == "op":
                latex_str = r"{} \text{{" + self.token + r"}} {}"
            elif self.type == "fn":
                latex_str = r"\text{{" + self.token + r"}} {}"
            elif self.type == "const":
                latex_str = ("{{" + self.token + "}}" if "_" in self.token else self.token) + "_{{{}}}"
            elif "_" in self.token:  # "var" and "lit" use latex_str as is, not as a template
                base, _, sub = self.token.partition("_")
                latex_str = base + "_{" + sub + "}"
            else:
                latex_str = r"\text{" + self.token + "}"
            object.__setattr__(self, "latex_str", latex_str)
        elif self.type in ("op", "fn", "const"):
            # Each argument (the operands; a constant's number) must appear in the formatted template.
            n_args = 2 if self.type == "op" else 1
            args = [f"\x00{i}\x00" for i in range(n_args)]
            try:
                formatted = self.latex_str.format(*args)
            except (IndexError, KeyError, ValueError):
                formatted = ""
            if not all(arg in formatted for arg in args):
                raise ValueError(
                    f"Symbol '{self.token}': latex_str {self.latex_str!r} must be a str.format template using "
                    f"each of its {n_args} argument(s) ({{}} or {{0}}{', {1}' if n_args == 2 else ''}), with "
                    "literal braces doubled (e.g. \\mathrm{{foo}} {})."
                )

        rule = self.unit_rule
        if rule is not None and not isinstance(rule, UnitRule):
            raise TypeError(f"Symbol '{self.token}': unit_rule must be a UnitRule or None, got {type(rule).__name__}.")
        if self.type in ("op", "fn"):
            arity = 2 if self.type == "op" else 1
            if rule is None:
                rule = _PREDEFINED_UNIT_RULES.get((self.token, self.type), UnitRule.DIMENSIONLESS)
            elif arity not in rule.arities:
                raise ValueError(f"Symbol '{self.token}': {rule!r} does not accept {arity} argument(s).")
            object.__setattr__(self, "unit_rule", rule)
        elif rule is not None:
            raise ValueError(f"Symbol '{self.token}' of type '{self.type}' cannot have a unit rule.")

    def to_dict(self) -> dict:
        """Serialize the symbol to a JSON-safe dictionary.

        Returns:
            The keys ``symbol`` (the token), ``type``, ``precedence``, ``np_fn`` (``python_str``),
            ``latex_str``, ``cython_id`` and, for ``"op"`` and ``"fn"``, ``unit_rule``.
        """
        d: dict[str, Any] = {
            "symbol": self.token,
            "type": self.type,
            "precedence": self.precedence,
            "np_fn": self.python_str,
            "latex_str": self.latex_str,
            "cython_id": self.cython_id,
        }
        if self.unit_rule is not None:
            d["unit_rule"] = self.unit_rule.to_dict()
        return d

    @staticmethod
    def from_dict(d: dict) -> "Symbol":
        """Reconstruct a [Symbol][SRToolkit.utils.symbol_library.Symbol] from its dictionary form.

        Args:
            d: Dictionary with the keys of [to_dict][SRToolkit.utils.symbol_library.Symbol.to_dict].

        Returns:
            The reconstructed symbol.

        Raises:
            KeyError: If a required key is missing.
            ValueError: If the symbol or its unit rule is invalid.
        """
        rule = d.get("unit_rule")
        return Symbol(
            d["symbol"],
            d["type"],
            d["precedence"],
            d["np_fn"],
            d["latex_str"],
            d.get("cython_id", -1),
            None if rule is None else UnitRule.from_dict(rule),
        )


# The predefined symbols, without the free constant and the variables; see default_symbols.
_DEFAULT_SYMBOLS: tuple[Symbol, ...] = (
    Symbol("+", "op", OP_ADDITIVE, "{} + {}", r"{} + {}", 0),
    Symbol("-", "op", OP_ADDITIVE, "{} - {}", r"{} - {}", 1),
    Symbol("*", "op", OP_MULTIPLICATIVE, "{} * {}", r"{} \cdot {}", 2),
    Symbol("/", "op", OP_MULTIPLICATIVE, "{} / {}", r"\frac{{{}}}{{{}}}", 3),
    Symbol("^", "op", OP_POWER, "np.power({},{})", r"{}^{{{}}}", 4),
    Symbol("u-", "fn", FN_PREFIX, "-{}", r"- {}", 25),
    Symbol("sqrt", "fn", FN_PREFIX, "np.sqrt({})", r"\sqrt {{{}}}", 14),
    Symbol("sin", "fn", FN_PREFIX, "np.sin({})", r"\sin {}", 10),
    Symbol("cos", "fn", FN_PREFIX, "np.cos({})", r"\cos {}", 11),
    Symbol("exp", "fn", FN_PREFIX, "np.exp({})", r"e^{{{}}}", 13),
    Symbol("tan", "fn", FN_PREFIX, "np.tan({})", r"\tan {}", 12),
    Symbol("arcsin", "fn", FN_PREFIX, "np.arcsin({})", r"\arcsin {}", 17),
    Symbol("arccos", "fn", FN_PREFIX, "np.arccos({})", r"\arccos {}", 18),
    Symbol("arctan", "fn", FN_PREFIX, "np.arctan({})", r"\arctan {}", 19),
    Symbol("sinh", "fn", FN_PREFIX, "np.sinh({})", r"\sinh {}", 20),
    Symbol("cosh", "fn", FN_PREFIX, "np.cosh({})", r"\cosh {}", 21),
    Symbol("tanh", "fn", FN_PREFIX, "np.tanh({})", r"\tanh {}", 22),
    Symbol("floor", "fn", FN_PREFIX, "np.floor({})", r"\lfloor {} \rfloor", 23),
    Symbol("ceil", "fn", FN_PREFIX, "np.ceil({})", r"\lceil {} \rceil", 24),
    Symbol("ln", "fn", FN_PREFIX, "np.log({})", r"\ln {}", 15),
    Symbol("log", "fn", FN_PREFIX, "np.log10({})", r"\log_{{10}} {}", 16),
    Symbol("^-1", "fn", FN_POSTFIX, "1/{}", r"{}^{{-1}}", 26),
    Symbol("^2", "fn", FN_POSTFIX, "{}**2", r"{}^2", 27),
    Symbol("^3", "fn", FN_POSTFIX, "{}**3", r"{}^3", 28),
    Symbol("^4", "fn", FN_POSTFIX, "{}**4", r"{}^4", 29),
    Symbol("^5", "fn", FN_POSTFIX, "{}**5", r"{}^5", 30),
    Symbol("pi", "lit", LEAF, "np.pi", r"\pi"),
    Symbol("e", "lit", LEAF, "np.e", r"e"),
)

# Libraries of the enclosing with blocks, innermost last; per thread / asyncio task.
_active_stack: ContextVar[tuple["SymbolLibrary", ...]] = ContextVar("active_symbol_libraries", default=())
_default_sl: "SymbolLibrary | None" = None


class SymbolLibrary:
    r"""Registry of the tokens of symbolic expressions and their properties.

    The toolkit uses it to parse, compile, display and generate expressions. Symbols are selected
    from the predefined set and added with
    [add_symbol][SRToolkit.utils.symbol_library.SymbolLibrary.add_symbol]. A ``with library:``
    block makes it the active library; blocks can be nested (see the
    [module docstring][SRToolkit.utils.symbol_library]).

    Args:
        symbols: Predefined tokens to include. ``None`` adds none besides the variables and the
            free constant. The library keeps the order of the
            [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols]
            catalogue, not the listed one.
        num_variables: Number of variables, ``X_0`` through ``X_{num_variables-1}``, reading the
            columns of ``X`` in order.
        modules: Modules that ``python_str`` templates of custom symbols may use, as alias → module
            path (e.g. ``{"sp": "scipy.special"}``). They are imported here. NumPy is always
            available as ``np``, an alias that is reserved.
        const_symbol: Token of the free constant; ``None`` for a library without one.

    Attributes:
        symbols: Mapping from token to its [Symbol][SRToolkit.utils.symbol_library.Symbol], in
            insertion order. Change it only through ``add_symbol`` and ``remove_symbol``.
        modules: Mapping from alias to module path (``{}`` for ``None``).

    Raises:
        ValueError: If ``symbols`` contains a token that is not predefined, ``num_variables`` is
            negative, ``const_symbol`` is empty, a predefined token or a variable, or ``modules``
            uses the alias ``"np"``.
        ImportError: If a module in ``modules`` cannot be imported.

    See Also:
        - [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols]: the
          predefined tokens.

    Examples:
        >>> library = SymbolLibrary(["+", "*", "sin"], num_variables=2)
        >>> library.symbols.keys()
        dict_keys(['+', '*', 'sin', 'C', 'X_0', 'X_1'])
        >>> library = SymbolLibrary(["+"], 1, modules={"sp": "scipy.special"})
        >>> library.add_symbol("gamma", "fn", FN_PREFIX, "sp.gamma({})", r"\Gamma({})")
        >>> with SymbolLibrary.default_symbols(num_variables=2):
        ...     SymbolLibrary.get_active().get("X_1").python_str
        'X[:, 1]'
    """

    def __init__(
        self,
        symbols: list[str] | None = None,
        num_variables: int = 0,
        modules: dict[str, str] | None = None,
        const_symbol: str | None = "C",
    ) -> None:
        self.modules = dict(modules or {})
        if "np" in self.modules:
            raise ValueError("The alias 'np' is reserved for NumPy and cannot be used in modules.")
        self.module_namespace()

        if num_variables < 0:
            raise ValueError(f"num_variables must be >= 0, got {num_variables}.")
        variables = [f"X_{i}" for i in range(num_variables)]
        predefined = {s.token for s in _DEFAULT_SYMBOLS}
        if const_symbol is not None and (not const_symbol or const_symbol in predefined or const_symbol in variables):
            raise ValueError(
                f"const_symbol {const_symbol!r} must be a non-empty token that is not predefined or a variable; "
                "use None for a library without a free constant."
            )
        unknown = [s for s in symbols or [] if s not in predefined and s not in variables and s != const_symbol]
        if unknown:
            if any(re.fullmatch(r"X_\d+", s) for s in unknown):
                hint = (
                    f"Only variables X_0..X_{num_variables - 1} exist; increase num_variables."
                    if num_variables
                    else "The library has no variables (num_variables=0); increase num_variables."
                )
            elif "C" in unknown:
                hint = f"The free constant is named by const_symbol (here {const_symbol!r})."
            else:
                hint = (
                    "Build expressions such as 'X/(C + X)' from tokens ('/', '+', 'C', variables), "
                    "restrict their shape with a custom Grammar, or add custom tokens with add_symbol."
                )
            raise ValueError(
                f"Unknown symbols {unknown}: only default tokens are accepted "
                f"(see SymbolLibrary.default_symbols). {hint}"
            )

        selected = set(symbols or [])
        self.symbols: dict[str, Symbol] = {s.token: s for s in _DEFAULT_SYMBOLS if s.token in selected}
        self._constant_symbol: str | None = None
        self._num_variables = 0
        if const_symbol is not None:
            self.add_symbol(const_symbol, "const", LEAF, "np.full(X.shape[0], C[{}])")
        for i, token in enumerate(variables):
            self.add_symbol(token, "var", LEAF, f"X[:, {i}]", f"X_{{{i}}}")

    def add_symbol(
        self,
        symbol: str,
        symbol_type: str,
        precedence: int,
        python_str: str,
        latex_str: str | None = None,
        cython_id: int = -1,
        unit_rule: UnitRule | None = None,
    ):
        r"""Add a token to the library.

        A symbol with the same token is replaced and keeps its position. The arguments are the
        fields of [Symbol][SRToolkit.utils.symbol_library.Symbol], which documents them; only the
        differences are listed here. Custom symbols are evaluated through Python callables, so they
        are slower than the predefined ones.

        Args:
            symbol: Token to register.
            symbol_type: ``"op"``, ``"fn"``, ``"lit"``, ``"const"`` or ``"var"``.
            precedence: Precedence; ``LEAF`` for ``"var"``, ``"lit"`` and ``"const"``.
            python_str: Python code the token compiles to. For a ``"var"``, ``None`` or ``""`` reads
                the next unused column of ``X``, or keeps the column of a var being replaced.
            latex_str: LaTeX template; ``None`` or ``""`` generates a default.
            cython_id: Dispatch ID of the Cython evaluator. To keep a predefined symbol's
                acceleration, pass ``SymbolLibrary.default_symbols()[token].cython_id``.
            unit_rule: Unit rule of an ``"op"`` or ``"fn"``, e.g. ``UnitRule.power(Fraction(1, 3))``
                for a cube root. A custom symbol defaults to ``UnitRule.DIMENSIONLESS``, so give
                its rule if it accepts physical units.

        Raises:
            ValueError: If the symbol is invalid, ``python_str`` is ``None`` for a type other than
                ``"var"``, or it would give the library a second free constant, or it redefines the
                free constant as another type.
            TypeError: If ``unit_rule`` is not a [UnitRule][SRToolkit.utils.units.UnitRule] or
                ``None``.

        See Also:
            - [UnitRule][SRToolkit.utils.units.UnitRule]: unit rules for custom symbols.

        Examples:
            >>> library = SymbolLibrary(["+"], num_variables=1)
            >>> library.add_symbol("sat", "fn", FN_PREFIX, "({0}) / (1 + ({0}))", r"\frac{{{0}}}{{1 + {0}}}")
            >>> from SRToolkit.utils import compile_expr
            >>> f = compile_expr(["sat", "(", "X_0", ")"], library)
            >>> f(np.array([[1.0], [3.0]]), None)
            array([0.5 , 0.75])
        """
        existing = self.symbols.get(symbol)
        new_var = symbol_type == "var" and (existing is None or existing.type != "var")
        if symbol_type == "var" and not python_str:
            python_str = f"X[:, {self._num_variables}]" if new_var else existing.python_str  # type: ignore[union-attr]
        if python_str is None:
            raise ValueError(f"Symbol '{symbol}' of type '{symbol_type}' needs a python_str.")
        new = Symbol(symbol, symbol_type, precedence, python_str, latex_str or "", cython_id, unit_rule)
        if symbol_type == "const" and self.constant_symbol not in (None, symbol):
            raise ValueError(
                f"Cannot add free constant '{symbol}': the library already has '{self.constant_symbol}', "
                "and a library has at most one. Use labelled constants (C_0, C_1, ...) for shared parameters."
            )
        if symbol_type != "const" and symbol == self.constant_symbol:
            raise ValueError(
                f"Cannot redefine '{symbol}' as '{symbol_type}': it is the library's free constant. Call "
                f"remove_symbol('{symbol}') first, or build the library with const_symbol=None or another name."
            )
        if new_var:
            self._num_variables += 1
        self.symbols[symbol] = new
        if symbol_type == "const":
            self._constant_symbol = symbol

    def remove_symbol(self, symbol: str):
        """Remove a token from the library.

        Removing the free constant leaves the library without one (``constant_symbol`` is ``None``).

        Args:
            symbol: Token to remove.

        Raises:
            KeyError: If ``symbol`` is not in the library.

        Examples:
            >>> library = SymbolLibrary.default_symbols(1)
            >>> library.remove_symbol("sin")
            >>> "sin" in library
            False
        """
        del self.symbols[symbol]
        if symbol == self._constant_symbol:
            self._constant_symbol = None

    @property
    def constant_symbol(self) -> str | None:
        """The token of the free constant, or ``None`` if the library has none.

        Examples:
            >>> SymbolLibrary.default_symbols().constant_symbol
            'C'
        """
        return self._constant_symbol

    def get(self, token: str) -> Symbol | None:
        """Return the [Symbol][SRToolkit.utils.symbol_library.Symbol] of a token.

        Args:
            token: Token to look up.

        Returns:
            The symbol registered for ``token``; otherwise, for a labelled constant of the free
            constant (see the [module docstring][SRToolkit.utils.symbol_library]), the free
            constant's symbol; otherwise ``None`` (brackets, numbers, unknown names).

        Examples:
            >>> library = SymbolLibrary.default_symbols(1)
            >>> library.get("+").precedence
            100
            >>> library.get("C_3").token
            'C'
            >>> print(library.get("("))
            None
        """
        if not isinstance(token, str):
            return None
        symbol = self.symbols.get(token)
        if symbol is not None:
            return symbol
        base, _, label = token.rpartition("_")
        symbol = self.symbols.get(base)
        if symbol is not None and symbol.type == "const" and label.isascii() and label.isdigit():
            return symbol
        return None

    def __getitem__(self, token: str) -> Symbol:
        """Return the [Symbol][SRToolkit.utils.symbol_library.Symbol] of a token, or raise if there is none.

        Args:
            token: Token to look up, as in [get][SRToolkit.utils.symbol_library.SymbolLibrary.get].

        Raises:
            KeyError: If [get][SRToolkit.utils.symbol_library.SymbolLibrary.get] returns ``None``.

        Examples:
            >>> SymbolLibrary.default_symbols(1)["C_3"].type
            'const'
        """
        symbol = self.get(token)
        if symbol is None:
            raise KeyError(token)
        return symbol

    def __contains__(self, token: object) -> bool:
        """Return whether [get][SRToolkit.utils.symbol_library.SymbolLibrary.get] finds a symbol for ``token``.

        Examples:
            >>> library = SymbolLibrary.default_symbols(1)
            >>> "X_0" in library, "C_3" in library, "(" in library
            (True, True, False)
        """
        return self.get(token) is not None  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the registered tokens, in insertion order.

        Returns:
            An iterator over the tokens.

        Examples:
            >>> list(SymbolLibrary(["+"], 1))
            ['+', 'C', 'X_0']
        """
        return iter(self.symbols)

    def get_symbols_of_type(self, symbol_type: str) -> list[str]:
        """Return the tokens of all symbols of a type, in insertion order.

        Args:
            symbol_type: ``"op"``, ``"fn"``, ``"lit"``, ``"const"`` or ``"var"``.

        Returns:
            The matching tokens; empty if there are none.

        Raises:
            ValueError: If ``symbol_type`` is not a valid symbol type.

        Examples:
            >>> SymbolLibrary(["+", "sin"], num_variables=2).get_symbols_of_type("var")
            ['X_0', 'X_1']
        """
        if symbol_type not in VALID_SYMBOL_TYPES:
            raise ValueError(f"Invalid symbol type '{symbol_type}'. Must be one of: {sorted(VALID_SYMBOL_TYPES)}")
        return [token for token, s in self.symbols.items() if s.type == symbol_type]

    def module_namespace(self) -> dict[str, Any]:
        """Return the global names available to ``python_str`` templates.

        Returns:
            A new dict mapping ``"np"`` to NumPy and each alias in ``modules`` to its imported
            module.

        Raises:
            ImportError: If a module in ``modules`` cannot be imported.

        See Also:
            - [compile_expr][SRToolkit.utils.expression_compiler.compile_expr]: compiles expressions
              with these names.

        Examples:
            >>> sorted(SymbolLibrary(modules={"m": "math"}).module_namespace())
            ['m', 'np']
        """
        return {"np": np, **{alias: importlib.import_module(path) for alias, path in self.modules.items()}}

    def symbols2index(self) -> dict[str, int]:
        """Return a mapping from each token to its index in insertion order.

        Indices change when symbols are added or removed.

        Returns:
            Dict mapping each token to its zero-based position in the library.

        Examples:
            >>> SymbolLibrary(["+", "sin"], num_variables=1).symbols2index()
            {'+': 0, 'sin': 1, 'C': 2, 'X_0': 3}
        """
        return {s: i for i, s in enumerate(self.symbols.keys())}

    @staticmethod
    def from_symbol_list(
        symbols: list[str], num_variables: int = 25, const_symbol: str | None = "C"
    ) -> "SymbolLibrary":
        """Return a library with the listed predefined tokens, the variables and the free constant.

        The library keeps the order of the
        [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols] catalogue,
        not the listed one.

        Args:
            symbols: Predefined tokens to include (see
                [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols]).
            num_variables: Number of variables, ``X_0`` through ``X_{num_variables-1}``.
            const_symbol: Token of the free constant; ``None`` for a library without one.

        Returns:
            A new library.

        Raises:
            ValueError: If ``symbols`` contains a token that is not predefined, such as a whole
                expression (the message suggests alternatives), ``num_variables`` is negative, or
                ``const_symbol`` is empty, a predefined token or a variable.

        See Also:
            - [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols]: all
              predefined tokens.

        Examples:
            >>> SymbolLibrary.from_symbol_list(["*", "+"], num_variables=2).symbols.keys()
            dict_keys(['+', '*', 'C', 'X_0', 'X_1'])
        """
        return SymbolLibrary(symbols, num_variables, const_symbol=const_symbol)

    @staticmethod
    def default_symbols(num_variables: int = 25, const_symbol: str | None = "C") -> "SymbolLibrary":
        """Return a [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] with all predefined symbols.

        The predefined tokens:

        - **Operators** (``"op"``): ``+``, ``-`` (``OP_ADDITIVE``), ``*``, ``/``
          (``OP_MULTIPLICATIVE``), ``^`` (``OP_POWER``).
        - **Functions** (``"fn"``): ``u-`` (negation), ``sqrt``, ``sin``, ``cos``, ``exp``, ``tan``,
          ``arcsin``, ``arccos``, ``arctan``, ``sinh``, ``cosh``, ``tanh``, ``floor``, ``ceil``,
          ``ln``, ``log`` (base 10), and the postfix ``^-1``, ``^2``, ``^3``, ``^4``, ``^5``.
        - **Named constants** (``"lit"``): ``pi``, ``e``.
        - **Free constant** (``"const"``): ``const_symbol``.
        - **Variables** (``"var"``): ``X_0`` through ``X_{num_variables-1}``, reading the columns
          of ``X`` in order.

        [Unit rules][SRToolkit.utils.units.UnitRule]: ``+``, ``-``, ``u-``, ``floor``, ``ceil``:
        ``SAME``; ``*``: ``MULTIPLY``; ``/``: ``DIVIDE``; ``^``: ``EXPONENT``; ``sqrt``:
        ``power(1/2)``; ``^-1``, ``^2`` ... ``^5``: ``power(-1)``, ``power(2)`` ... ``power(5)``;
        all other functions: ``DIMENSIONLESS``.

        Args:
            num_variables: Number of variables.
            const_symbol: Token of the free constant; ``None`` for a library without one.

        Returns:
            A new library with the symbols listed above, in this order.

        Raises:
            ValueError: If ``num_variables`` is negative or ``const_symbol`` is empty, a predefined
                token or a variable.

        See Also:
            - [from_symbol_list][SRToolkit.utils.symbol_library.SymbolLibrary.from_symbol_list]: a
              library with a subset of these tokens.

        Examples:
            >>> len(SymbolLibrary.default_symbols(num_variables=2))
            31
        """
        return SymbolLibrary([s.token for s in _DEFAULT_SYMBOLS], num_variables, const_symbol=const_symbol)

    def __enter__(self) -> "SymbolLibrary":
        """Make this library the active one until the ``with`` block ends.

        Returns:
            This library.
        """
        _active_stack.set((*_active_stack.get(), self))
        return self

    def __exit__(self, *args) -> None:
        """Restore the library that was active before the ``with`` block."""
        _active_stack.set(_active_stack.get()[:-1])

    @staticmethod
    def get_active() -> "SymbolLibrary":
        """Return the active library (see the [module docstring][SRToolkit.utils.symbol_library]).

        Returns:
            The library of the innermost ``with`` block, else the default set by ``set_default``.

        Raises:
            RuntimeError: If no library is active and no default has been set.

        See Also:
            - [get_or_default][SRToolkit.utils.symbol_library.SymbolLibrary.get_or_default]: falls
              back to the predefined symbols instead of raising.
            - [set_default][SRToolkit.utils.symbol_library.SymbolLibrary.set_default]: set the
              fallback library.
        """
        stack = _active_stack.get()
        if stack:
            return stack[-1]
        if _default_sl is not None:
            return _default_sl
        raise RuntimeError(
            "No active SymbolLibrary. Either pass one explicitly, use "
            "'with SymbolLibrary(...) as sl:', or call SymbolLibrary.set_default(sl)."
        )

    @staticmethod
    def get_or_default() -> "SymbolLibrary":
        """Return the active library, or all predefined symbols if none is active.

        Returns:
            The library [get_active][SRToolkit.utils.symbol_library.SymbolLibrary.get_active]
            returns; if there is none, a new
            [default_symbols()][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols]
            library (25 variables) on each call, so changes to it are not kept.

        See Also:
            - [get_active][SRToolkit.utils.symbol_library.SymbolLibrary.get_active]: raises
              instead of falling back.
        """
        try:
            return SymbolLibrary.get_active()
        except RuntimeError:
            return SymbolLibrary.default_symbols()

    @staticmethod
    def set_default(sl: "SymbolLibrary | None") -> None:
        """Set the library used when no ``with`` block is active.

        The default is global (shared by all threads), meant for scripts and notebooks that use
        one library throughout.

        Args:
            sl: Library to use as the default, or ``None`` to clear it.

        See Also:
            - [get_active][SRToolkit.utils.symbol_library.SymbolLibrary.get_active]: return the
              active library.
        """
        global _default_sl
        _default_sl = sl

    def to_dict(self) -> dict:
        """Serialize the library to a JSON-safe dictionary.

        Returns:
            A dictionary for [from_dict][SRToolkit.utils.symbol_library.SymbolLibrary.from_dict]
            with the keys ``format_version`` (``1``), ``type`` (``"SymbolLibrary"``), ``symbols``
            (token → [Symbol.to_dict][SRToolkit.utils.symbol_library.Symbol.to_dict]), ``modules``
            and ``num_variables``.

        Examples:
            >>> d = SymbolLibrary.from_symbol_list(["+"], num_variables=1).to_dict()
            >>> d["symbols"]["+"]["unit_rule"]
            {'kind': 'same'}
        """
        return {
            "format_version": 1,
            "type": "SymbolLibrary",
            "symbols": {token: s.to_dict() for token, s in self.symbols.items()},
            "modules": dict(self.modules),
            "num_variables": self._num_variables,
        }

    @staticmethod
    def from_dict(d: dict) -> "SymbolLibrary":
        """Reconstruct a [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] from its dictionary form.

        Args:
            d: Dictionary with the keys of
                [to_dict][SRToolkit.utils.symbol_library.SymbolLibrary.to_dict].

        Returns:
            The reconstructed library.

        Raises:
            KeyError: If a required key is missing.
            ValueError: If ``format_version`` is not ``1`` or the saved library is invalid.
            ImportError: If a module in ``modules`` cannot be imported.
        """
        if d.get("format_version", 1) != 1:
            raise ValueError(
                f"[SymbolLibrary.from_dict] Unsupported format_version: {d.get('format_version')!r}. Expected 1."
            )
        if d.get("type", "SymbolLibrary") != "SymbolLibrary":
            raise ValueError(f"[SymbolLibrary.from_dict] Expected type 'SymbolLibrary', got {d['type']!r}.")
        modules = d.get("modules")
        if modules is None:
            other = [line for line in d.get("preamble", []) if line.strip() != "import numpy as np"]
            if other:
                raise ValueError(
                    f"[SymbolLibrary.from_dict] Cannot convert preamble lines {other} to modules; only "
                    "'import numpy as np' is supported (other modules never worked with preamble)."
                )
            modules = {}
        saved = d["symbols"]
        if not isinstance(saved, dict) or not all(isinstance(entry, dict) for entry in saved.values()):
            raise ValueError(
                "[SymbolLibrary.from_dict] 'symbols' must be a dict mapping each token to its saved symbol."
            )
        symbols = {token: Symbol.from_dict(entry) for token, entry in saved.items()}
        mismatched = [token for token, s in symbols.items() if s.token != token]
        if mismatched:
            raise ValueError(f"[SymbolLibrary.from_dict] Symbols saved under another token's key: {mismatched}.")
        consts = [token for token, s in symbols.items() if s.type == "const"]
        if len(consts) > 1:
            raise ValueError(f"[SymbolLibrary.from_dict] At most one free constant is allowed, got {consts}.")
        sl = SymbolLibrary(modules=modules, const_symbol=None)
        sl.symbols = symbols
        sl._constant_symbol = consts[0] if consts else None
        sl._num_variables = d["num_variables"]
        return sl

    def __len__(self) -> int:
        """Return the number of registered tokens.

        Examples:
            >>> len(SymbolLibrary(["+", "sin"], num_variables=2))
            5
        """
        return len(self.symbols)

    def __str__(self) -> str:
        """Return the registered tokens joined by ``", "``, in insertion order.

        Examples:
            >>> str(SymbolLibrary(["+", "sin"], num_variables=1))
            '+, sin, C, X_0'
        """
        return ", ".join(self.symbols.keys())

    def __copy__(self) -> "SymbolLibrary":
        """Return a copy of the library that can be changed independently of the original.

        Returns:
            A new [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] with the same
            symbols.

        Examples:
            >>> import copy
            >>> library = SymbolLibrary(["+"], num_variables=1)
            >>> new = copy.copy(library)
            >>> new.add_symbol("sin", "fn", FN_PREFIX, "np.sin({})")
            >>> str(library), str(new)
            ('+, C, X_0', '+, C, X_0, sin')
        """
        sl = SymbolLibrary(modules=self.modules, const_symbol=None)
        sl.symbols = dict(self.symbols)
        sl._constant_symbol = self._constant_symbol
        sl._num_variables = self._num_variables
        return sl

    def __deepcopy__(self, memo=None) -> "SymbolLibrary":
        """Return an independent copy of the library, as ``copy.copy`` does."""
        return self.__copy__()
