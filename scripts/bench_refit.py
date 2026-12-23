"""
Which expressions of a finished run to refit, and in which form.

For problems of ``bench_estimators.py`` whose right form is known, a run is imitated by fitting the
right form and many competitors (random expressions and small changes of the right form) with the
default estimator. Reported: how often the right form is among the refitted expressions when the
quick fit missed its constants, and the cost and result of refitting expressions as found,
simplified, and simplified with folded constants.

    python scripts/bench_refit.py [--problems 120] [--competitors 400] [--detailed 32] [--workers 4]
"""

import argparse
import pickle
import time
import warnings

import numpy as np
from bench_estimators import RECOVERED, ROOT, data, default_constant, expression, library, load_problems, pool_map

from SRToolkit.evaluation.parameter_estimator import estimator_class
from SRToolkit.utils import simplify
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_generator import generate_n_expressions
from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory

BINARY = ["+", "-", "*", "/"]
FUNCTIONS = ["sin", "cos", "exp", "sqrt", "tanh", "arctan", "ln"]
SEEDS = 10
KS = (1, 5, 10, 20, 50, 100)


def variant(tokens, n_vars, rng):
    """Return ``tokens`` with one to three small random changes."""
    leaves = ["C", *(f"X_{i}" for i in range(n_vars))]
    tokens = list(tokens)
    for _ in range(rng.integers(1, 4)):
        spots = [i for i, t in enumerate(tokens) if t in BINARY or t in FUNCTIONS or t in leaves]
        i = spots[rng.integers(len(spots))]
        if tokens[i] in BINARY:
            tokens[i] = str(rng.choice(BINARY))
        elif tokens[i] in FUNCTIONS:
            tokens[i] = str(rng.choice(FUNCTIONS))
        elif rng.random() < 0.5:
            tokens[i] = str(rng.choice(leaves))
        else:
            tokens[i : i + 1] = ["(", tokens[i], str(rng.choice(BINARY)), str(rng.choice(leaves)), ")"]
    return tokens


def one(job):
    p, competitors, detailed = job
    warnings.simplefilter("ignore")
    X, y = data(p, 1000)
    std, lib, default = np.std(y), library(p["n_vars"]), default_constant(p)
    rng = np.random.default_rng(p["id"])
    np.random.seed(p["id"])
    forms = generate_n_expressions(lib, competitors // 2, max_expression_length=30, verbose=False)
    forms += [variant(p["tokens"], p["n_vars"], rng) for _ in range(competitors - len(forms))]

    def fit(alias, expr, seed=0):
        est = estimator_class(alias)(X, y, lib, seed, default_constant=default)
        began = time.perf_counter()
        error, _ = est.estimate_parameters(expr)
        return (error / std if np.isfinite(error) else np.inf), time.perf_counter() - began

    models, seen = [], {tuple(p["tokens"])}
    for tokens in forms:
        if tuple(tokens) in seen or tokens.count("C") > 8 or len(tokens) > 60:
            continue
        seen.add(tuple(tokens))
        try:
            error = fit("levenberg_marquardt", tokens)[0]
        except Exception:
            continue
        if np.isfinite(error):
            models.append(ModelResult(expr=list(tokens), error=error))
    out = {"group": p["group"], "models": len(models), "seeds": [], "detailed": []}
    right_best = fit("thorough", expression(p))[0]
    for seed in range(SEEDS):
        error = fit("levenberg_marquardt", expression(p), seed)[0]
        right = ModelResult(expr=list(p["tokens"]), error=error)
        result = EvalResult(all_models=[*models, right], history=RunHistory(), approach_name="", top_k=20)
        rank = next(i for i, m in enumerate(result.top_models(-1)) if m is right)
        front = result.pareto_front()
        out["seeds"].append((error, rank, any(m is right for m in front), len(front)))
    out["right_best"] = right_best
    if detailed:
        chosen = {id(m): m for m in [*result.top_models(20), *result.pareto_front()]}
        for m in chosen.values():
            row = {"quick": m.error, "found": fit("thorough", m.expr), "constants": m.expr.count("C")}
            for name, mode in (("simplified", "none"), ("folded", "default")):
                try:
                    began = time.perf_counter()
                    simple = simplify(m.expr, lib, fold=mode)
                    spent = time.perf_counter() - began
                    row[name] = (*fit("thorough", Expression(simple.tokens, symbol_library=lib)), spent)
                    row[name + " form"] = " ".join(simple.tokens)
                except Exception as e:
                    row[name + " failed"] = repr(e)
            out["detailed"].append(row)
    return p["id"], out


def report(results):
    rows = [(r["group"], *s, r["right_best"]) for r in results.values() for s in r["seeds"]]
    missed = [r for r in rows if r[1] > RECOVERED and r[5] <= RECOVERED]
    n_models = np.mean([r["models"] for r in results.values()])
    print(f"{len(results)} problems, {n_models:.0f} competitors on average, {SEEDS} quick fits of each right form")
    print(f"quick fit missed the constants, thorough finds them: {len(missed)} of {len(rows)}")
    print("| among those, the right form is in | all | 1-2 constants | 3+ constants |\n|---|---|---|---|")
    split = ([r for r in missed], [r for r in missed if r[0] in "12"], [r for r in missed if r[0] not in "12"])

    def line(name, inside):
        print(
            f"| {name} | " + " | ".join(f"{100 * np.mean([inside(r) for r in s]):.0f} %" if s else "-" for s in split)
        )

    for k in KS:
        line(f"top {k}", lambda r, k=k: r[2] < k)
    line("Pareto front", lambda r: r[3])
    for k in (10, 20, 50):
        line(f"top {k} + front", lambda r, k=k: r[2] < k or r[3])
    print(f"front size: mean {np.mean([r[4] for r in rows]):.1f}")

    runs = [r["detailed"] for r in results.values() if r["detailed"]]
    models = [m for r in runs for m in r]
    print(f"\n{len(runs)} runs refitted in detail (top 20 + front), {len(models)} expressions")
    print("| form | refit s per run (mean, max) | simplify s per run | better than as found | worse | failed |")
    print("|---" * 6 + "|")
    for name in ("found", "simplified", "folded"):
        have = [m for m in models if name in m]
        spent = [sum(m[name][1] for m in r if name in m) for r in runs]
        extra = np.mean([sum(m[name][2] for m in r if name in m) for r in runs]) if name != "found" else 0.0
        # Losses at rounding level count as equal.
        a = np.array([max(m[name][0], 1e-9) for m in have])
        b = np.array([max(m["found"][0], 1e-9) for m in have])
        print(
            f"| {name} | {np.mean(spent):.1f}, {np.max(spent):.1f} | {extra:.1f} | {100 * np.mean(a < 0.99 * b):.1f} % "
            f"| {100 * np.mean(a > 1.01 * b):.1f} % | {len(models) - len(have)} |"
        )
    better = np.mean([m["found"][0] < 0.99 * max(m["quick"], 1e-9) for m in models])
    worse = np.mean([m["found"][0] > 1.01 * max(m["quick"], 1e-9) for m in models])
    print(f"thorough against the quick fit: better {100 * better:.1f} %, worse {100 * worse:.1f} %")
    for name in ("simplified form", "folded form"):
        same = [1 - len({m.get(name, i) for i, m in enumerate(r)}) / len(r) for r in runs]
        print(f"duplicates by {name}: {100 * np.mean(same):.0f} % of a run's expressions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", type=int, default=120)
    parser.add_argument("--competitors", type=int, default=400)
    parser.add_argument("--detailed", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    grammar = [p for p in load_problems() if p["family"] == "grammar"]
    chosen = [grammar[i] for i in np.random.default_rng(0).permutation(len(grammar))[: args.problems]]
    jobs = [(p, args.competitors, i < args.detailed) for i, p in enumerate(chosen)]
    results = dict(pool_map(one, jobs, args.workers))
    (ROOT / "refit.pkl").write_bytes(pickle.dumps(results))
    report(results)


if __name__ == "__main__":
    main()
