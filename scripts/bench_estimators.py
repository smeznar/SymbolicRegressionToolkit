"""
Benchmark the parameter estimators: how often they recover the constants, and at what cost.

Commands (results go to ``results/bench_estimators/``, which git ignores):
    python scripts/bench_estimators.py build                    # problems.json (downloads the NIST data)
    python scripts/bench_estimators.py reference                # reference.json: LS x50, then DE + LS
    python scripts/bench_estimators.py run NAME CONFIG [...]    # runs/NAME.pkl; today's default is always added
    python scripts/bench_estimators.py report NAME              # reports/NAME/: report.md and graphs
    python scripts/bench_estimators.py search NAME STARTS@CONFIG [...]   # ProGED at equal wall time
    python scripts/bench_estimators.py check                    # is the harness itself right?

A CONFIG is ``label:estimator[:key=value,...]`` with keys of the estimator's settings section, e.g.
``ls_tight:least_squares:ftol=1e-10,xtol=1e-10``; the estimator may be one of ``bench_candidates.py``. ``--quick`` uses a tenth of the problems.

Run it memory-capped:
    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 python scripts/bench_estimators.py ...

How it measures:
  - Every config is run with 20 starts per problem and each start is logged on its own, so the
    result for any smaller ``num_starts`` is read off the log instead of being rerun.
  - The time of a fit is its setup (parsing, compiling) plus its starts. The configs of one problem
    run right after each other in one process, in random order, and are compared as ratios to today's
    default (``BASELINE``), so clock throttling mostly cancels out.
  - ``recovered``: RMSE / std(y) < 1e-6. ``near best``: recovered, or within 1% of the lowest loss
    known for the problem (over all runs, the true constants and the reference run).
  - Defaults are chosen on the grammar and wrong-form sets only. The others (formulas, stress, NIST) are
    reported per subset; NIST is an outside check with certified answers, unlike what a search fits.
  - Problems are split 60/40 into tuning and validation by form, within each family.
"""

# ruff: noqa: E402  (the thread limits must be set before NumPy is imported)
import argparse
import functools
import hashlib
import json
import os
import pickle
import subprocess
import time
import urllib.request
import warnings
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # before NumPy is imported: one thread per worker

import numpy as np
from scipy.optimize import differential_evolution

from SRToolkit.approaches import ProGED
from SRToolkit.dataset import Feynman, Nguyen, UniformSampling
from SRToolkit.dataset.sampling import Sampler
from SRToolkit.evaluation.callbacks import Callback, EarlyStoppingCallback
from SRToolkit.evaluation.parameter_estimator import FitProblem, ParameterEstimator, StartResult, estimator_class
from SRToolkit.utils import Constant, Expression, SymbolLibrary
from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.expression_generator import generate_n_expressions
from SRToolkit.utils.expression_tree import is_float
from SRToolkit.utils.free_constants import uniform_default
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.types import Budget

ROOT = Path(__file__).resolve().parent.parent / "results" / "bench_estimators"
# Today's default, spelled out so that it stays the baseline after the defaults change.
BASELINE = ("baseline", "minimize", {"method": "L-BFGS-B", "tol": 1e-6, "gtol": 1e-3, "max_iter": 100})
NUM_STARTS = 20
WORKERS = 6
ROWS = 1000
RECOVERED = 1e-6
INF = float("inf")
# Share of expressions with 1, 2, 3 and 4-6 constants among those with any in data/test_exprs.txt.
COUNT_WEIGHTS = {"1": 0.523, "2": 0.307, "3": 0.123, "4-6": 0.047}


# --------------------------------------------------------------------------------------
# Problems
# --------------------------------------------------------------------------------------
# A problem is a JSON dict:
#   tokens, n_vars, bounds (the default spec's), specs (labelled constants), family, form, split, seed,
#   samplers (of X), target {tokens, constants}, noise (relative to std(y)); or nist (data file name).


@functools.cache
def library(n_vars: int) -> SymbolLibrary:
    return SymbolLibrary.default_symbols(n_vars)


def expression(p: dict) -> Expression:
    return Expression(
        p["tokens"], symbol_library=library(p["n_vars"]), free_constants=[Constant.from_dict(s) for s in p["specs"]]
    )


def default_constant(p: dict) -> Constant:
    lower, upper = p["bounds"]
    if np.isfinite(lower) and np.isfinite(upper):
        return uniform_default((lower, upper))
    return Constant(prior=UniformSampling(-5, 5), bounds=(lower, upper))


def data(p: dict, rows: int) -> tuple[np.ndarray, np.ndarray]:
    if "nist" in p:
        return nist_data(p["nist"])
    rng = np.random.default_rng(p["seed"])
    X = np.column_stack([Sampler.from_dict(s)(rows, rng=rng) for s in p["samplers"]])
    target = Expression(p["target"]["tokens"], symbol_library=library(p["n_vars"]))
    with np.errstate(all="ignore"):
        y = compile_expr(target)(X, np.array(p["target"]["constants"], dtype=float))
    if p["noise"]:
        y = y + rng.normal(0, p["noise"] * np.std(y), len(y))
    return X, y


def problem(family, tokens, target, constants, samplers, seed, bounds=(-5.0, 5.0), specs=(), noise=0.0) -> dict:
    return {
        "family": family, "form": " ".join(tokens), "tokens": list(tokens), "n_vars": len(samplers),
        "bounds": list(bounds), "specs": [s.to_dict() for s in specs], "seed": int(seed),
        "samplers": [s.to_dict() for s in samplers], "noise": noise,
        "target": {"tokens": list(target), "constants": [float(c) for c in constants]},
    }  # fmt: skip


def usable(p: dict) -> bool:
    """Whether y is finite and varies (judged without running any optimizer)."""
    _, y = data(p, ROWS)
    return bool(np.all(np.isfinite(y)) and np.std(y) > 1e-6 * np.max(np.abs(y)) and np.max(np.abs(y)) < 1e100)


def identifiable(p: dict) -> bool:
    """Whether the constants all matter and none is redundant at the true values (full-rank Jacobian)."""
    X, _ = data(p, ROWS)
    f, c = compile_expr(expression(p)), np.array(p["target"]["constants"])
    J = np.empty((len(X), len(c)))
    with np.errstate(all="ignore"):
        for j in range(len(c)):
            h = np.zeros(len(c))
            h[j] = 1e-5 * max(1.0, abs(c[j]))
            J[:, j] = (f(X, c + h) - f(X, c - h)) / (2 * h[j])
        norms = np.linalg.norm(J, axis=0)
    if not np.all(np.isfinite(J)) or np.any(norms == 0):
        return False
    s = np.linalg.svd(J / norms, compute_uv=False)
    return bool(s[-1] > 1e-7 * s[0])


def count_group(n: int) -> str:
    return str(n) if n <= 3 else "4-6"


X_RANGES = [(1, 5), (-3, 3), (0.1, 10)]
GRAMMAR_SYMBOLS = ["+", "-", "*", "/", "^", "u-", "sqrt", "sin", "cos", "exp", "tanh", "arctan", "ln", "^2", "^3", "C"]


def grammar_forms(per_group: int, rng: np.random.Generator) -> dict[str, list[dict]]:
    """Return recoverable problems by number of constants, from the default grammar of 1-3 variables.

    Random expressions rarely have 3 or more constants that all matter (about 1 in 1500 for 4-6), so
    larger forms are also made by joining two accepted ones with a random operator.
    """
    groups: dict[str, list[dict]] = {g: [] for g in COUNT_WEIGHTS}
    seen = set()
    while any(len(g) < per_group for g in groups.values()):
        n_vars = int(rng.integers(1, 4))
        np.random.seed(int(rng.integers(2**31)))
        library_ = SymbolLibrary.from_symbol_list(GRAMMAR_SYMBOLS, n_vars)
        candidates = [
            (tokens, [UniformSampling(*X_RANGES[rng.integers(3)]) for _ in range(n_vars)])
            for tokens in generate_n_expressions(library_, 100, max_expression_length=30, verbose=False)
        ]
        accepted = [p for g in groups.values() for p in g]
        for _ in range(100 if len(accepted) > 50 else 0):
            left, right = (accepted[i] for i in rng.integers(len(accepted), size=2))
            wider = left if left["n_vars"] >= right["n_vars"] else right
            op = ["+", "-", "*", "/"][rng.integers(4)]
            tokens = ["(", *left["tokens"], ")", op, "(", *right["tokens"], ")"]
            candidates.append((tokens, [Sampler.from_dict(s) for s in wider["samplers"]]))
        for tokens, samplers in candidates:
            n, form = tokens.count("C"), " ".join(tokens)
            if not 1 <= n <= 6 or len(tokens) > 40 or len(groups[count_group(n)]) >= per_group or form in seen:
                continue
            seen.add(form)
            for _ in range(5):  # a few draws of the constants, as many forms are undefined for some
                p = problem("grammar", tokens, tokens, rng.uniform(-5, 5, n), samplers, rng.integers(2**31))
                if usable(p) and identifiable(p):
                    p["group"] = count_group(n)
                    groups[count_group(n)].append(p)
                    break
    return groups


def benchmark_forms(rng: np.random.Generator) -> list[dict]:
    """Return the Feynman and Nguyen formulas with their numbers turned into free constants."""
    out = []
    for benchmark in (Feynman(), Nguyen()):
        for d in benchmark.datasets.values():
            truth = d["ground_truth"]
            values = [float(t) for t in truth if is_float(t)]
            if values:
                bound = max(5.0, 2 * max(abs(v) for v in values))
                samplers = [Sampler.from_dict(s) for s in d["background_knowledge"]["samplers"]]
                tokens = ["C" if is_float(t) else t for t in truth]
                p = problem("formula", tokens, truth, [], samplers, rng.integers(2**31), (-bound, bound))
                if usable(p):
                    out.append(p)
    return out


def wrong_forms(count: int, rng: np.random.Generator) -> list[dict]:
    """Return random expressions with constants, each to be fitted to a Feynman target of another form."""
    datasets = list(Feynman().datasets.values())
    out: list[dict] = []
    seen = set()
    while len(out) < count:
        d = datasets[len(out) % len(datasets)]
        bk = d["background_knowledge"]
        np.random.seed(int(rng.integers(2**31)))
        candidates = generate_n_expressions(
            SymbolLibrary.from_dict(bk["symbol_library"]), 30, max_expression_length=30, verbose=False
        )
        samplers = [Sampler.from_dict(s) for s in bk["samplers"]]
        for tokens in candidates:
            if not 1 <= tokens.count("C") <= 6 or " ".join(tokens) in seen:
                continue
            p = problem("wrong form", tokens, d["ground_truth"], [], samplers, rng.integers(2**31))
            # Expressions undefined for every one of 100 draws cannot be fitted by anything.
            X, _ = data(p, 200)
            f = compile_expr(expression(p))
            with np.errstate(all="ignore"):
                defined = any(np.all(np.isfinite(f(X, c))) for c in rng.uniform(-5, 5, (100, tokens.count("C"))))
            if defined and usable(p):
                p["group"] = count_group(tokens.count("C"))
                seen.add(p["form"])
                out.append(p)
                break
    return out


# (family, X range, forms): hard shapes, several draws of the constants each.
STRESS_FORMS = [
    ("poles", (1, 5), ["( C * X_0 + C ) / ( X_0 + C )", "C / ( X_0 * X_1 + C ) + C", "C / ( X_0 ^2 + C * X_0 + C )",
                       "C * X_0 / ( X_1 + C ) + C * X_1", "( X_0 + C ) / ( C * X_0 + X_1 )"]),
    ("oscillation", (0, 20), ["C * sin ( C * X_0 + C )", "C * sin ( C * X_0 ) + C * cos ( C * X_0 )",
                              "sin ( C * X_0 ) * exp ( C * X_1 / 20 )", "C * cos ( C * X_0 + C * X_1 ) + C",
                              "C * sin ( C * X_0 ^2 / 20 )"]),
    ("partial domain", (1, 5), ["C * sqrt ( X_0 - C ) + C", "C * ln ( C * X_0 + C )", "C * ( X_0 - C ) ^ C",
                                "sqrt ( C * X_0 - C * X_1 + C )", "ln ( X_0 - C ) + C * ln ( X_1 + C )"]),
    ("shared labels", (1, 5), ["C_0 * X_0 + sin ( C_0 * X_1 )", "C_0 * exp ( C_1 * X_0 ) + C_1 * X_1",
                               "( X_0 + C_0 ) / ( X_1 + C_0 ) + C_1", "C_0 * X_0 / ( C_0 + C_1 * X_1 )",
                               "C_0 * ( X_0 - C_1 ) ^2 + C_1 ^2"]),
]  # fmt: skip


def stress_forms(per_family: int, sources: list[dict], rng: np.random.Generator) -> list[dict]:
    """Return the stress problems; ``sources`` are recoverable problems whose setting is made harder."""
    out = []
    for family, x_range, forms in STRESS_FORMS:
        for i in range(per_family):
            tokens = forms[i % len(forms)].split()
            n = len(Expression(tokens, symbol_library=library(2)).parameter_labels)
            while True:
                samplers = [UniformSampling(*x_range)] * 2
                p = problem(family, tokens, tokens, rng.uniform(-5, 5, n), samplers, rng.integers(2**31))
                if usable(p):
                    break
            out.append(p)
    picks = iter(rng.permutation(len(sources)))
    for family in ("noise", "wide bounds", "no bounds", "extreme scale"):
        for i in range(per_family):
            src = sources[next(picks)]
            p = {**src, "family": family}
            if family == "noise":
                p["noise"] = (0.01, 0.1)[i % 2]
            elif family == "wide bounds":
                p["bounds"] = [-1000.0, 1000.0]
            elif family == "no bounds":
                p["bounds"] = [-INF, INF]
            else:
                # y and the leading constant in the units of SRSD: scale * (form), bounds open.
                scale = 10.0 ** (-20, -8, 8, 20)[i % 4]
                spec = Constant(
                    label="C_0", prior=UniformSampling(0.0, 10 * scale), bounds=(-INF, INF)
                )  # prior on the right order of magnitude, as a user would give
                p["tokens"] = ["C_0", "*", "(", *src["tokens"], ")"]
                p["specs"] = [spec.to_dict()]
                p["target"] = {
                    "tokens": ["C", "*", "(", *src["target"]["tokens"], ")"],
                    "constants": [3.7 * scale, *src["target"]["constants"]],
                }
            p["form"] = " ".join(p["tokens"])
            p.pop("group", None)
            out.append(p)
    return out


# NIST StRD nonlinear regression (https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml), with b1 -> C_0, ...
# ENSO is left out: it has 9 constants, above the library's default limit of 8.
_GAUSS = ("C_0 * exp ( u- ( C_1 * X_0 ) ) + C_2 * exp ( u- ( ( X_0 - C_3 ) ^2 / C_4 ^2 ) ) + "
          "C_5 * exp ( u- ( ( X_0 - C_6 ) ^2 / C_7 ^2 ) )")  # fmt: skip
_LANCZOS = "C_0 * exp ( u- ( C_1 * X_0 ) ) + C_2 * exp ( u- ( C_3 * X_0 ) ) + C_4 * exp ( u- ( C_5 * X_0 ) )"
_CUBIC = "( C_0 + C_1 * X_0 + C_2 * X_0 ^2 + C_3 * X_0 ^3 ) / ( 1 + C_4 * X_0 + C_5 * X_0 ^2 + C_6 * X_0 ^3 )"
_CHWIRUT = "exp ( u- ( C_0 * X_0 ) ) / ( C_1 + C_2 * X_0 )"
_SATURATION = "C_0 * ( 1 - exp ( u- ( C_1 * X_0 ) ) )"
NIST_FORMS = {
    "Misra1a": _SATURATION, "BoxBOD": _SATURATION, "Chwirut1": _CHWIRUT, "Chwirut2": _CHWIRUT,
    "Lanczos1": _LANCZOS, "Lanczos2": _LANCZOS, "Lanczos3": _LANCZOS,
    "Gauss1": _GAUSS, "Gauss2": _GAUSS, "Gauss3": _GAUSS, "Hahn1": _CUBIC, "Thurber": _CUBIC,
    "DanWood": "C_0 * X_0 ^ C_1",
    "Misra1b": "C_0 * ( 1 - 1 / ( 1 + C_1 * X_0 / 2 ) ^2 )",
    "Misra1c": "C_0 * ( 1 - 1 / sqrt ( 1 + 2 * C_1 * X_0 ) )",
    "Misra1d": "C_0 * C_1 * X_0 / ( 1 + C_1 * X_0 )",
    "Kirby2": "( C_0 + C_1 * X_0 + C_2 * X_0 ^2 ) / ( 1 + C_3 * X_0 + C_4 * X_0 ^2 )",
    "Nelson": "C_0 - C_1 * X_0 * exp ( u- ( C_2 * X_1 ) )",
    "MGH17": "C_0 + C_1 * exp ( u- ( X_0 * C_3 ) ) + C_2 * exp ( u- ( X_0 * C_4 ) )",
    "Roszman1": "C_0 - C_1 * X_0 - arctan ( C_2 / ( X_0 - C_3 ) ) / pi",
    "MGH09": "C_0 * ( X_0 ^2 + X_0 * C_1 ) / ( X_0 ^2 + X_0 * C_2 + C_3 )",
    "Rat42": "C_0 / ( 1 + exp ( C_1 - C_2 * X_0 ) )",
    "MGH10": "C_0 * exp ( C_1 / ( X_0 + C_2 ) )",
    "Eckerle4": "C_0 / C_1 * exp ( u- ( ( ( X_0 - C_2 ) / C_1 ) ^2 / 2 ) )",
    "Rat43": "C_0 / ( ( 1 + exp ( C_1 - C_2 * X_0 ) ) ^ ( 1 / C_3 ) )",
    "Bennett5": "C_0 / ( ( C_1 + X_0 ) ^ ( 1 / C_2 ) )",
}  # fmt: skip


def nist_lines(name: str) -> list[str]:
    path = ROOT / "nist" / f"{name}.dat"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/{name}.dat"
        with urllib.request.urlopen(url, timeout=30) as response:
            path.write_bytes(response.read())
    return path.read_text(errors="replace").splitlines()


def nist_data(name: str) -> tuple[np.ndarray, np.ndarray]:
    rows = np.array([[float(v) for v in line.split()] for line in nist_lines(name)[60:] if line.strip()])
    y, X = rows[:, 0], rows[:, 1:]
    return X, np.log(y) if name == "Nelson" else y


def nist_forms() -> list[dict]:
    """Return the NIST problems; each constant's range is 10x the order of its first published start and value."""
    out = []
    for name, form in NIST_FORMS.items():
        lines = nist_lines(name)
        table = [line.split("=")[1].split() for line in lines[40:58] if line.strip().startswith("b") and "=" in line]
        starts, values = [float(r[0]) for r in table], [float(r[2]) for r in table]
        specs = []
        for i, (start, value) in enumerate(zip(starts, values)):
            bound = 10.0 ** (np.ceil(np.log10(max(abs(start), abs(value)))) + 1)
            specs.append(Constant(label=f"C_{i}", prior=UniformSampling(-bound, bound), bounds=(-bound, bound)))
        rss = next(float(line.split(":")[1]) for line in lines[40:58] if "Residual Sum of Squares" in line)
        samplers = [UniformSampling(0, 1)] * (2 if name == "Nelson" else 1)  # unused; gives n_vars
        p = problem("nist", form.split(), form.split(), values, samplers, 0, specs=specs)
        out.append({**p, "nist": name, "certified_rss": rss})
    return out


def truth_nrmse(p: dict, X: np.ndarray, y: np.ndarray) -> float:
    """Return RMSE / std(y) at the known answer; inf if there is none (a wrong form)."""
    if p["family"] == "wrong form":
        return INF
    target = Expression(p["target"]["tokens"], symbol_library=library(p["n_vars"]))
    c = np.array(p["target"]["constants"], dtype=float)
    if "nist" in p:  # certified values are listed as b1, b2, ...; parameters are ordered by appearance
        c = c[[int(label.split("_")[1]) for label in target.parameter_labels]]
    with np.errstate(all="ignore"):
        return float(np.sqrt(np.mean((compile_expr(target)(X, c) - y) ** 2)) / np.std(y))


def build(args) -> None:
    rng = np.random.default_rng(args.seed)
    groups = grammar_forms(200, rng)
    grammar = [p for g in groups.values() for p in g]
    # Stress variants use forms of their own, so they do not repeat the recoverable set.
    sources = [p for g in grammar_forms(20, np.random.default_rng(args.seed + 1)).values() for p in g]
    problems = [*grammar, *benchmark_forms(rng), *wrong_forms(400, rng), *stress_forms(16, sources, rng), *nist_forms()]
    # Split by form within each family (and group of constants), so no form is in both parts.
    strata: dict[tuple, set] = {}
    for p in problems:
        strata.setdefault((p["family"], p.get("group")), set()).add(p["form"])
    tuning = set()
    for key, forms in strata.items():
        ordered = sorted(forms, key=lambda f: hashlib.sha256(f.encode()).hexdigest())
        tuning |= {(*key, f) for f in ordered[: round(0.6 * len(ordered))]}
    for i, p in enumerate(problems):
        p["id"] = i
        p["split"] = "tuning" if (p["family"], p.get("group"), p["form"]) in tuning else "validation"
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "problems.json").write_text(json.dumps(problems))
    for family in dict.fromkeys(p["family"] for p in problems):
        part = [p for p in problems if p["family"] == family]
        print(f"{family:15} {len(part):4} problems, {sum(p['split'] == 'tuning' for p in part):4} tuning")
    print(f"{'total':15} {len(problems):4} problems, hash {problems_hash()}")


def load_problems(split: str = "all", quick: bool = False) -> list[dict]:
    problems = json.loads((ROOT / "problems.json").read_text())
    if split != "all":
        problems = [p for p in problems if p["split"] == split]
    return problems[::10] if quick else problems


def problems_hash() -> str:
    return hashlib.sha256((ROOT / "problems.json").read_bytes()).hexdigest()[:12]


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------


def logged(cls: type) -> type:
    """Return ``cls`` with every start logged: the time and parameters of each evaluation, off the library's path."""
    whole = cls.fit_one is ParameterEstimator.fit_one  # implements only fit: call it once per start

    class Logged(cls):
        fit = ParameterEstimator.fit

        def fit_one(self, problem, x0, rng):
            clock, calls = time.perf_counter, []

            def log(function):
                def wrapped(c):
                    value = function(c)
                    calls.append((clock(), c.copy()))
                    return value

                return wrapped

            # Instance attributes shadow the methods; removed again so that the losses below are not logged.
            problem.objective, problem.residuals = log(problem.objective), log(problem.residuals)
            began = clock()
            try:
                result = cls.fit(self, problem, x0[None], [rng])[0] if whole else super().fit_one(problem, x0, rng)
            except Exception as error:  # counted as a failed start (in the library it fails the whole fit)
                self.errors.append(f"{type(error).__name__}: {error}")
                result = StartResult(x0, np.nan)
            finally:
                seconds = clock() - began
                del problem.objective, problem.residuals
            # The improvements only: (evaluation, seconds, loss) whenever the best loss went down.
            best, trajectory = INF, []
            with np.errstate(all="ignore"):
                for i, (t, c) in enumerate(calls):
                    loss = problem.objective(c)
                    if loss < best and problem.in_bounds(c):
                        best = loss
                        trajectory.append((i + 1, t - began, loss))
                loss = problem.objective(result.parameters)
            ok = np.isfinite(result.loss) and np.isfinite(loss) and problem.in_bounds(result.parameters)
            self.starts.append((loss if ok else INF, seconds, len(calls), trajectory))
            return result

    return Logged


def settings_of(estimator: str, options: dict, num_starts: int) -> Settings:
    section = estimator_class(estimator).section if "." in estimator else estimator
    if not isinstance(section, str):
        section, options = section.name, section(**options)
    return Settings(**{"estimation": {"estimator_class": estimator, "num_starts": num_starts}, section: options})


def fit(p: dict, X, y, estimator: str, options: dict, num_starts: int, wrap: bool = True):
    """Fit one problem; return (loss, seconds of the whole fit, estimator)."""
    cls = estimator_class(estimator)
    est = (logged(cls) if wrap else cls)(
        X, y, library(p["n_vars"]), p["seed"], settings_of(estimator, options, num_starts), default_constant(p)
    )
    est.starts, est.errors = [], []
    expr = expression(p)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        began = time.perf_counter()
        loss, _, _ = est.estimate_parameters_with_info(expr)
        return loss, time.perf_counter() - began, est


def setup_seconds(p: dict, X, y) -> float:
    """Return the time a fit spends outside its starts: parsing, resolving the specs and compiling."""
    began = time.perf_counter()
    expr = expression(p)
    FitProblem(expr, expr.resolve(default_constant(p)), X, y, "stack", "rmse")
    return time.perf_counter() - began


def run_problem(job: tuple) -> dict:
    p, configs, rows, starts = job
    X, y = data(p, rows)
    std = np.std(y)
    out = {"id": p["id"], "truth": truth_nrmse(p, X, y), "configs": {}, "errors": {}}
    with np.errstate(all="ignore"):
        setup_seconds(p, X, y)  # warm up
        out["setup"] = min(setup_seconds(p, X, y) for _ in range(3))
    for i in np.random.default_rng(p["id"]).permutation(len(configs)):
        label, estimator, options = configs[i]
        _, _, est = fit(p, X, y, estimator, options, starts)
        out["errors"][label] = est.errors
        out["configs"][label] = [
            (loss / std, seconds, n, [(e, t, v / std) for e, t, v in trajectory])
            for loss, seconds, n, trajectory in est.starts
        ]
    return out


def reference_problem(p: dict) -> tuple[int, float]:
    """Return the lowest RMSE / std(y) that least squares x50 and differential evolution + LS find."""
    X, y = data(p, ROWS)
    std = np.std(y)
    tight = {"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12, "max_nfev": 300}
    best, _, _ = fit(p, X, y, "least_squares", tight, 50, wrap=False)
    best = best if np.isfinite(best) else INF
    if best / std < 1e-10:
        return p["id"], best / std
    expr = expression(p)
    specs = expr.resolve(default_constant(p))
    fp = FitProblem(expr, specs, X, y, "stack", "rmse")
    box = [
        (float(np.clip(q[0], *s.bounds)), float(np.clip(q[1], *s.bounds)))
        for s in specs
        for q in [s.prior.ppf(np.array([0.0, 1 - 1e-12]))]
    ]

    def objective(c):
        v = fp.objective(c)
        return v / std if np.isfinite(v) else 1e300

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        res = differential_evolution(objective, box, maxiter=200, seed=p["id"], polish=False, tol=1e-10)
        est = estimator_class("least_squares")(X, y, library(p["n_vars"]), 0, settings_of("least_squares", tight, 1))
        polished = est.fit_one(fp, res.x, np.random.default_rng(0))
    return p["id"], float(min(best / std, res.fun, polished.loss / std if np.isfinite(polished.loss) else INF))


def pool_map(function, jobs: list, workers: int) -> list:
    out, began = [], time.time()
    with Pool(workers) as pool:
        for result in pool.imap_unordered(function, jobs, chunksize=2):
            out.append(result)
            if len(out) % max(1, len(jobs) // 10) == 0:
                print(f"  {len(out)}/{len(jobs)} problems, {time.time() - began:.0f} s", flush=True)
    return out


def shuffled(items: list) -> list:
    return [items[i] for i in np.random.default_rng(0).permutation(len(items))]


def reference(args) -> None:
    results = dict(pool_map(reference_problem, shuffled(load_problems()), args.workers))
    (ROOT / "reference.json").write_text(json.dumps({"problems": problems_hash(), "loss": results}))


def parse_config(text: str) -> tuple[str, str, dict]:
    label, estimator, *rest = text.split(":")
    options = {}
    for item in rest[0].split(",") if rest else []:
        key, value = item.split("=")
        try:
            options[key] = json.loads(value)
        except json.JSONDecodeError:
            options[key] = value
    settings_of(estimator, options, 1)  # fail now, not in a worker
    return label, estimator, options


def run(args) -> None:
    configs = [BASELINE, *(parse_config(c) for c in args.configs)]
    if len({c[0] for c in configs}) != len(configs):
        raise SystemExit("Config labels must be unique, and 'baseline' is taken.")
    jobs = [(p, configs, args.rows, args.starts) for p in shuffled(load_problems(args.split, args.quick))]
    results = pool_map(run_problem, jobs, args.workers)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT.parent).stdout
    meta = {
        "configs": configs, "starts": args.starts, "rows": args.rows, "split": args.split, "quick": args.quick, "workers": args.workers,
        "commit": commit.strip(), "problems": problems_hash(),
    }  # fmt: skip
    path = ROOT / "runs" / f"{args.name}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps({"meta": meta, "results": results}))
    print(path)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------

KS = (1, 2, 3, 5, 10, 20)


def best_known(rows: int) -> dict[int, float]:
    """Return the lowest loss known per problem: every saved run on these rows, the truth and the reference."""
    best: dict[int, float] = {}
    path = ROOT / "reference.json"
    if rows == ROWS and path.exists():
        saved = json.loads(path.read_text())
        if saved["problems"] == problems_hash():
            best = {int(k): v for k, v in saved["loss"].items()}
    for file in (ROOT / "runs").glob("*.pkl"):
        saved = pickle.loads(file.read_bytes())
        if saved["meta"]["problems"] == problems_hash() and saved["meta"]["rows"] == rows:
            for r in saved["results"]:
                losses = [s[0] for starts in r["configs"].values() for s in starts]
                best[r["id"]] = min([best.get(r["id"], INF), r["truth"], *losses])
    return best


class Table:
    """The results of one run as arrays: problems x KS per config."""

    def __init__(self, saved: dict):
        problems = {p["id"]: p for p in load_problems()}
        self.ks = tuple(k for k in KS if k <= saved["meta"].get("starts", NUM_STARTS))
        self.results = sorted(saved["results"], key=lambda r: r["id"])
        self.problems = [problems[r["id"]] for r in self.results]
        best = best_known(saved["meta"]["rows"])
        limit = np.array([max(RECOVERED, 1.01 * best[r["id"]]) for r in self.results])
        setup = np.array([r["setup"] for r in self.results])
        self.labels = [c[0] for c in saved["meta"]["configs"]]
        self.recovered, self.near, self.seconds, self.evaluations = {}, {}, {}, {}
        for label in self.labels:
            loss = np.array([[s[0] for s in r["configs"][label]] for r in self.results])
            seconds = np.array([[s[1] for s in r["configs"][label]] for r in self.results])
            evaluations = np.array([[s[2] for s in r["configs"][label]] for r in self.results])
            upto = np.minimum.accumulate(loss, axis=1)
            columns = [k - 1 for k in self.ks]
            self.recovered[label] = (upto < RECOVERED)[:, columns]
            self.near[label] = (upto <= limit[:, None])[:, columns]
            self.seconds[label] = (setup[:, None] + np.cumsum(seconds, axis=1))[:, columns]
            self.evaluations[label] = np.cumsum(evaluations, axis=1)[:, columns]
        self.form = np.unique([p["form"] for p in self.problems], return_inverse=True)[1]
        self.family = np.array([p["family"] for p in self.problems])
        self.group = np.array([p.get("group", "") for p in self.problems])

    def weights(self, family: str) -> np.ndarray:
        """Return problem weights that make each number of constants count as often as in random expressions."""
        w = np.zeros(len(self.problems))
        for group, share in COUNT_WEIGHTS.items():
            mask = (self.family == family) & (self.group == group)
            if mask.any():
                w[mask] = share / mask.sum()
        return w / w.sum() if w.sum() else w

    def interval(self, values: np.ndarray, w: np.ndarray) -> tuple[float, float]:
        """Return the 95% bootstrap interval of the weighted mean, resampling forms."""
        used = w > 0
        _, form = np.unique(self.form[used], return_inverse=True)
        total = np.bincount(form, w[used] * values[used])
        weight = np.bincount(form, w[used])
        draws = np.random.default_rng(0).integers(len(total), size=(1000, len(total)))
        low, high = np.percentile(total[draws].sum(1) / weight[draws].sum(1), [2.5, 97.5])
        return float(low), float(high)


def report(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved = pickle.loads((ROOT / "runs" / f"{args.name}.pkl").read_bytes())
    if saved["meta"]["problems"] != problems_hash():
        raise SystemExit("The problems were rebuilt after this run; run it again.")
    t = Table(saved)
    out = ROOT / "reports" / args.name
    out.mkdir(parents=True, exist_ok=True)
    # The cost of a search: the time over its mix of expressions, mostly wrong forms.
    wrong, grammar = t.weights("wrong form"), t.weights("grammar")
    base = float(wrong @ t.seconds["baseline"][:, 0])
    lines = [
        f"# {args.name}", "",
        f"{len(t.problems)} problems ({saved['meta']['split']}), {saved['meta']['rows']} rows, commit "
        f"{saved['meta']['commit'][:8]}, problem set {saved['meta']['problems']}.",
        f"Time is relative to today's default ({1e3 * base:.1f} ms per fit), over the wrong forms, weighted by number "
        "of constants. Brackets: difference to today's default on the same problems, in points, 95% interval over forms.", "",
        "| config | starts | time | p95 ms | evals | recovered (grammar) | near best (wrong forms) |",
        "|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for label in t.labels:
        for j, k in enumerate(t.ks):
            r, n = t.recovered[label][:, j], t.near[label][:, j]
            (rl, rh), (nl, nh) = (
                t.interval(table[label][:, j].astype(float) - table["baseline"][:, 0], w)
                for table, w in ((t.recovered, grammar), (t.near, wrong))
            )
            lines.append(
                f"| {label} | {k} | {wrong @ t.seconds[label][:, j] / base:.2f}x "
                f"| {1e3 * np.percentile(t.seconds[label][wrong > 0, j], 95):.0f} | {wrong @ t.evaluations[label][:, j]:.0f} "
                f"| {100 * grammar @ r:.1f}% ({100 * rl:+.0f} to {100 * rh:+.0f}) | {100 * wrong @ n:.1f}% ({100 * nl:+.0f} to {100 * nh:+.0f}) |"
            )

    shown = [k for k in (1, 5, 20) if k in t.ks]
    # Recovery where the answer is known and exact; near best where it is not.
    subsets = [(f"grammar, {g} const", (t.family == "grammar") & (t.group == g), t.recovered) for g in COUNT_WEIGHTS]
    subsets += [(f"wrong form, {g} const", (t.family == "wrong form") & (t.group == g), t.near) for g in COUNT_WEIGHTS]
    for family in dict.fromkeys(t.family):
        if family not in ("grammar", "wrong form"):
            table = t.near if family in ("noise", "nist") else t.recovered
            subsets.append((family, t.family == family, table))
    lines += [
        "",
        f"Per subset, share solved with {' / '.join(map(str, shown))} starts (recovered; near best for wrong forms, noise and NIST):",
        "",
    ]
    lines += ["| subset | problems | " + " | ".join(t.labels) + " |", "|---" * (len(t.labels) + 2) + "|"]
    for name, mask, table in subsets:
        if mask.any():
            cells = [
                " / ".join(f"{100 * table[label][mask, t.ks.index(k)].mean():.0f}" for k in shown) for label in t.labels
            ]
            lines.append(f"| {name} | {mask.sum()} | " + " | ".join(cells) + " |")

    for label in t.labels:
        errors = [e for r in t.results for e in r.get("errors", {}).get(label, [])]
        if errors:
            lines += ["", f"{label}: {len(errors)} starts raised, e.g. {max(set(errors), key=errors.count)}"]

    # The forms that fail most: known answers no config reached within 20 starts.
    failed = [
        i for i, p in enumerate(t.problems)
        if p["family"] not in ("wrong form", "noise", "nist") and not any(t.recovered[c][i, -1] for c in t.labels)
    ]  # fmt: skip
    lines += ["", f"Not recovered by any config in {t.ks[-1]} starts ({len(failed)}):", ""]
    lines += [f"- {t.problems[i]['family']}: `{t.problems[i]['form']}`" for i in failed]
    (out / "report.md").write_text("\n".join(lines) + "\n")

    def curve(ax, table, weights, title, time_weights=None):
        w = weights / weights.sum()
        tw = w if time_weights is None else time_weights
        reference_time = tw @ t.seconds["baseline"][:, 0]
        for i, label in enumerate(t.labels):
            x = [tw @ t.seconds[label][:, j] / reference_time for j in range(len(t.ks))]
            ax.plot(
                x,
                [100 * w @ table[label][:, j] for j in range(len(t.ks))],
                "o-" if i < 10 else "o--",  # the colours repeat after 10
                ms=4,
                lw=1.5,
                label=label,
                color=f"C{i % 10}",
            )
        for x in (1, 2):
            ax.axvline(x, color="0.6", lw=1, ls="--", zorder=0)
        ax.set(
            xscale="log", title=title, xlabel="time per fit / today's default", ylabel="% of problems", ylim=(0, 102)
        )
        ax.xaxis.set_major_formatter("{x:g}x")
        ax.xaxis.set_minor_formatter("")
        ax.grid(alpha=0.25)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    # Both against the cost on wrong forms, which is what a search mostly pays.
    curve(axes[0], t.recovered, grammar, "Recovered: right form", time_weights=wrong)
    curve(axes[1], t.near, wrong, "Within 1% of best known: wrong form")
    axes[0].legend(title=f"starts: {', '.join(map(str, t.ks))}", fontsize=8)
    fig.savefig(out / "overview.png", dpi=130)
    present = [s for s in subsets if s[1].any()]
    fig, axes = plt.subplots(
        -(-len(present) // 4), 4, figsize=(17, 3.6 * -(-len(present) // 4)), layout="constrained", squeeze=False
    )
    for ax, (name, mask, table) in zip(axes.flat, present):
        curve(ax, table, mask.astype(float), f"{name} (n={mask.sum()})")
    for ax in axes.flat[len(present) :]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.savefig(out / "subsets.png", dpi=110)
    print("\n".join(lines[: lines.index("", 8)]))
    print(f"\n{out}/report.md, overview.png, subsets.png")


# --------------------------------------------------------------------------------------
# Does the search itself get better?
# --------------------------------------------------------------------------------------

# Feynman formulas with a constant that random search can reach.
SEARCH_DATASETS = ("I.14.4", "II.34.2", "I.34.27", "II.3.24", "I.34.1", "II.37.1", "II.38.14", "III.17.37")


class Improvements(Callback):
    """Records (seconds, evaluations, error) of every new best expression."""

    def on_experiment_start(self, event):
        self.began, self.log = time.perf_counter(), []

    def on_best_expression(self, event):
        self.log.append((time.perf_counter() - self.began, event.evaluation_number, event.error))


def search_job(job: tuple) -> dict:
    name, seed, (label, estimator, options), num_starts, seconds = job
    dataset = Feynman().create_dataset(name)
    dataset.settings = settings_of(estimator, options, num_starts)
    dataset.max_evaluations = 10**8
    improvements = Improvements()
    limit = EarlyStoppingCallback(budget=Budget(time=seconds))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        result = dataset.evaluate_approach(
            ProGED(), 1, initial_seed=seed, callbacks=[limit, improvements], verbose=False
        )[0]
    return {
        "dataset": name, "seed": seed, "label": label, "std": float(np.std(dataset.y)), "log": improvements.log,
        "evaluations": result.num_evaluated, "best": result.best_expr, "success": bool(result.success),
    }  # fmt: skip


def search(args) -> None:
    """Run ProGED for the same wall time with each estimator: same seed, same stream of expressions."""
    for name in SEARCH_DATASETS:  # download the data before the clock runs
        Feynman().create_dataset(name)
    configs = [(BASELINE, 1)]
    for text in args.configs:  # STARTS@CONFIG
        starts, config = text.split("@", 1)
        configs.append((parse_config(config), int(starts)))
    jobs = [
        (name, seed, config, starts, args.seconds)
        for seed in range(args.seeds)
        for name in SEARCH_DATASETS
        for config, starts in configs
    ]
    results = pool_map(search_job, jobs, args.workers)
    path = ROOT / "runs" / f"{args.name}.search.json"
    path.write_text(json.dumps({"seconds": args.seconds, "results": results}))
    labels = [c[0] for c, _ in configs]
    print(f"\n{args.seeds} seeds, {args.seconds:g} s each, {len(jobs) // len(labels)} runs per setting")
    for label in labels:
        runs = [r for r in results if r["label"] == label]
        solved = [r["log"][-1][0] for r in runs if r["success"]]
        nrmse = [r["log"][-1][2] / r["std"] if r["log"] else INF for r in runs]
        print(
            f"{label:14} solved {len(solved):3}/{len(runs)}, median time when solved {np.median(solved or [np.nan]):.1f} s, "
            f"median best RMSE / std(y) {np.median(nrmse):.3g}, median evaluations {np.median([r['evaluations'] for r in runs]):.0f}"
        )
    print("\nsolved per dataset: " + " / ".join(labels))
    for name in SEARCH_DATASETS:
        counts = [
            sum(r["success"] for r in results if r["dataset"] == name and r["label"] == label) for label in labels
        ]
        print(f"  {name:10} " + " / ".join(map(str, counts)))


# --------------------------------------------------------------------------------------
# Checks of the harness
# --------------------------------------------------------------------------------------


def check_problem(p: dict) -> dict:
    X, y = data(p, ROWS)
    out = {"mismatch": [], "logged": 0.0, "plain": 0.0, "repeat": True}
    for estimator in ("minimize", "least_squares"):
        _, _, est = fit(p, X, y, estimator, {}, NUM_STARTS)
        losses = [s[0] for s in est.starts]
        _, _, again = fit(p, X, y, estimator, {}, NUM_STARTS)
        out["repeat"] &= losses == [s[0] for s in again.starts]
        for k in (1, 5, 20):
            real, _, _ = fit(p, X, y, estimator, {}, k, wrap=False)
            # Rounding may decide between equally good starts; 1e-9 is far below RECOVERED.
            same = np.isclose(min(losses[:k]), real, rtol=1e-9, atol=1e-9 * np.std(y))
            if np.isfinite(min(losses[:k])) and not same:
                out["mismatch"].append((p["form"], estimator, k, min(losses[:k]), real))
        for _ in range(3):  # alternate, so that drift in clock speed hits both alike
            out["plain"] += fit(p, X, y, estimator, {}, 3, wrap=False)[1]
            out["logged"] += sum(s[1] for s in fit(p, X, y, estimator, {}, 3)[2].starts)
    out["setup"] = 6 * min(setup_seconds(p, X, y) for _ in range(3))
    return out


def check(args) -> None:
    problems = load_problems()
    # 1. The NIST forms and data are transcribed correctly: the certified values give the certified RSS.
    for p in problems:
        if "nist" in p:
            X, y = nist_data(p["nist"])
            rss = (truth_nrmse(p, X, y) * np.std(y)) ** 2 * len(y)
            if not np.isclose(rss, p["certified_rss"], rtol=1e-4, atol=1e-18):
                print(f"FAIL NIST {p['nist']}: RSS {rss:.6e}, certified {p['certified_rss']:.6e}")
    # 2. The log agrees with real fits, repeats exactly and is cheap.
    results = pool_map(check_problem, shuffled(problems)[:120], args.workers)
    mismatches = [m for r in results for m in r["mismatch"]]
    print(f"log equals a real run with 1, 5 and 20 starts: {len(mismatches)} mismatches of {len(results) * 6}")
    for m in mismatches[:5]:
        print("   ", m)
    print(f"identical when repeated: {all(r['repeat'] for r in results)}")
    logged_s, plain_s, setup_s = (sum(r[k] for r in results) for k in ("logged", "plain", "setup"))
    print(f"logged starts + setup take {100 * ((logged_s + setup_s) / plain_s - 1):+.1f}% against real fits")
    # 3. Easy problems are solved: independent linear constants.
    rng, solved = np.random.default_rng(0), {"minimize": 0, "least_squares": 0}
    for i in range(50):
        tokens = "C * X_0 + C * X_1 + C".split()
        p = problem("check", tokens, tokens, rng.uniform(-5, 5, 3), [UniformSampling(1, 5)] * 2, i)
        X, y = data(p, ROWS)
        for estimator in solved:
            solved[estimator] += fit(p, X, y, estimator, {}, 5, wrap=False)[0] / np.std(y) < RECOVERED
    print(f"linear problems recovered with 5 starts, of 50: {solved}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=WORKERS)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("--seed", type=int, default=0)
    commands.add_parser("reference")
    commands.add_parser("check")
    r = commands.add_parser("run")
    r.add_argument("name")
    r.add_argument("configs", nargs="+")
    r.add_argument("--split", choices=("tuning", "validation", "all"), default="tuning")
    r.add_argument("--starts", type=int, default=NUM_STARTS)
    r.add_argument("--rows", type=int, default=ROWS)
    r.add_argument("--quick", action="store_true")
    commands.add_parser("report").add_argument("name")
    q = commands.add_parser("search")
    q.add_argument("name")
    q.add_argument("configs", nargs="+")
    q.add_argument("--seconds", type=float, default=30)
    q.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    {"build": build, "reference": reference, "check": check, "run": run, "report": report, "search": search}[
        args.command
    ](args)


if __name__ == "__main__":
    main()
