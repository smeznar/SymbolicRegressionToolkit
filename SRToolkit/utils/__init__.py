"""Expressions and the tools around them: grammars, constraints, units, measures, settings, and result types.

Modules:
    symbol_library: The [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] class — manages the token vocabulary and
        token properties.
    expression_tree: The [Node][SRToolkit.utils.expression_tree.Node] binary-tree representation and conversion utilities
        for expressions.
    expression: [Expression][SRToolkit.utils.expression.Expression]: an expression with its
        free-constant specs.
    differentiation: Symbolic derivatives of expressions, from the derivative rules of the symbols.
    expression_compiler: Compiles token-list or tree expressions into executable Python
        callables.
    expression_simplifier: Algebraic simplification and constant folding with e-graphs, and the rewrite rules.
    expression_constraints: Constraints on candidate expressions:
        [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint] and
        the built-in ones.
    partial_expression: [PartialExpression][SRToolkit.utils.partial_expression.PartialExpression]:
        an unfinished expression, for approaches that write one symbol at a time.
    expression_generator: Monte-Carlo sampling of expressions from a grammar or symbol library.
    grammar: CFG/PCFG representation, constraint protocol, and stateful derivation —
        [Rule][SRToolkit.utils.grammar.grammar.Rule],
        [Grammar][SRToolkit.utils.grammar.grammar.Grammar],
        [GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint],
        [Derivation][SRToolkit.utils.grammar.derivation.Derivation], and more.
    free_constants: Specifications of free constants:
        [Constant][SRToolkit.utils.free_constants.Constant] (prior, bounds, fixed value) and the
        default applied to constants without one.
    measures: Distance and similarity measures: edit distance, tree edit distance,
        and Behavior-aware Expression Distance (BED).
    serialization: Which values can be saved in results and configs, and how they are stored as
        JSON ([to_json_safe][SRToolkit.utils.serialization.to_json_safe],
        [from_json_safe][SRToolkit.utils.serialization.from_json_safe]).
    settings: The settings of a run, as named sections —
        [Settings][SRToolkit.utils.settings.Settings] and the built-in sections.
    types: Shared result types ([EvalResult][SRToolkit.utils.types.EvalResult],
        [ModelResult][SRToolkit.utils.types.ModelResult], [RunSummary][SRToolkit.utils.types.RunSummary],
        [Status][SRToolkit.utils.types.Status]) and the symbol-type constants.
    units: Physical units ([Unit][SRToolkit.utils.units.Unit]) and how symbols combine them
        ([UnitRule][SRToolkit.utils.units.UnitRule]).
"""

from .differentiation import differentiate
from .expression import Expression, canonicalise
from .expression_compiler import compile_expr, compile_expr_rmse
from .expression_constraints import (
    ConsistentUnits,
    ExpressionConstraint,
    MaxConstants,
    MaxSymbolCount,
    MaxTreeDepth,
    MaxTreeSize,
    NoNesting,
    OutputBounds,
    RequiredVariables,
    allowed_symbols,
)
from .expression_generator import generate_n_expressions
from .expression_simplifier import (
    ConstTree,
    DefaultRules,
    EggExpr,
    SimplificationRules,
    fold,
    simplify,
)
from .expression_tree import (
    ExpressionParseError,
    Node,
    is_float,
    tokens_to_tree,
)
from .free_constants import Constant, uniform_default
from .grammar import (
    AncestorInfo,
    Derivation,
    DerivationError,
    DimensionalConsistency,
    ExpansionContext,
    Grammar,
    GrammarConstraint,
    MaxDepth,
    MaxNodes,
    MaxOccurrences,
    NoNested,
    ParseTree,
    ParseTreeNode,
    Rule,
)
from .measures import (
    REGRESSION_METRICS,
    PredictFn,
    bed,
    create_behavior_matrix,
    edit_distance,
    mae,
    mse,
    nrmse,
    r2,
    rmse,
    tree_edit_distance,
)
from .partial_expression import PartialExpression
from .serialization import from_json_safe, to_json_safe
from .settings import (
    BEDSettings,
    EstimationSettings,
    EvaluatorSettings,
    HoldoutSettings,
    LeastSquaresSettings,
    LevenbergMarquardtSettings,
    MinimizeSettings,
    RefitSettings,
    RMSESettings,
    Settings,
    SettingsSection,
)
from .symbol_library import Symbol, SymbolLibrary
from .types import (
    CONST,
    COUNTS,
    FN,
    FN_POSTFIX,
    FN_PREFIX,
    LEAF,
    LIT,
    OP,
    OP_ADDITIVE,
    OP_MULTIPLICATIVE,
    OP_POWER,
    STATUSES,
    VALID_SYMBOL_TYPES,
    VAR,
    Budget,
    CheckResult,
    Count,
    EvalResult,
    ModelResult,
    RunHistory,
    RunSummary,
    Status,
)
from .units import Unit, UnitRule

__all__ = [
    "Grammar",
    "Rule",
    "ParseTree",
    "ParseTreeNode",
    "Derivation",
    "DerivationError",
    "GrammarConstraint",
    "ExpansionContext",
    "AncestorInfo",
    "MaxDepth",
    "MaxNodes",
    "MaxOccurrences",
    "NoNested",
    "DimensionalConsistency",
    "ExpressionConstraint",
    "MaxConstants",
    "MaxTreeDepth",
    "MaxTreeSize",
    "MaxSymbolCount",
    "NoNesting",
    "OutputBounds",
    "RequiredVariables",
    "ConsistentUnits",
    "allowed_symbols",
    "PartialExpression",
    "Unit",
    "UnitRule",
    "CheckResult",
    "Symbol",
    "SymbolLibrary",
    "Node",
    "Expression",
    "tokens_to_tree",
    "ExpressionParseError",
    "is_float",
    "Constant",
    "uniform_default",
    "canonicalise",
    "differentiate",
    "compile_expr",
    "compile_expr_rmse",
    "simplify",
    "fold",
    "SimplificationRules",
    "DefaultRules",
    "EggExpr",
    "ConstTree",
    "generate_n_expressions",
    "bed",
    "create_behavior_matrix",
    "edit_distance",
    "tree_edit_distance",
    "mse",
    "rmse",
    "mae",
    "r2",
    "nrmse",
    "REGRESSION_METRICS",
    "PredictFn",
    "Settings",
    "SettingsSection",
    "EvaluatorSettings",
    "HoldoutSettings",
    "EstimationSettings",
    "LevenbergMarquardtSettings",
    "RefitSettings",
    "MinimizeSettings",
    "LeastSquaresSettings",
    "RMSESettings",
    "BEDSettings",
    "VAR",
    "CONST",
    "FN",
    "FN_PREFIX",
    "FN_POSTFIX",
    "OP",
    "OP_ADDITIVE",
    "OP_MULTIPLICATIVE",
    "OP_POWER",
    "LIT",
    "LEAF",
    "VALID_SYMBOL_TYPES",
    "EvalResult",
    "ModelResult",
    "Budget",
    "RunHistory",
    "RunSummary",
    "Status",
    "STATUSES",
    "Count",
    "COUNTS",
    "to_json_safe",
    "from_json_safe",
]
