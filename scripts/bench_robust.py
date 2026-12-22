"""
Benchmark of ways to choose starting points for a robust estimator, at equal time.

Each strategy keeps starting fits until one reaches the best known loss of the problem or the time
is up, so one run gives the share of problems solved for every time budget:

    python scripts/bench_robust.py run NAME STRATEGY... [--split tuning] [--seconds 2] [--seeds 1]
    python scripts/bench_robust.py report NAME

``trace`` instead runs the chosen strategy to a fixed limit, without knowing the answer, and logs every
start; ``stopping`` replays stopping rules on that log:

    python scripts/bench_robust.py trace NAME [--split tuning] [--seconds 2] [--seeds 3]
    python scripts/bench_robust.py stopping NAME

Uses the problems and reference losses of ``bench_estimators.py`` (run its ``build`` first).
"""

import argparse
import dataclasses
import functools
import json
import pickle
import time

import numpy as np
from bench_candidates import linear_constants, solve_linear
from bench_estimators import (
    RECOVERED,
    ROOT,
    data,
    default_constant,
    expression,
    library,
    load_problems,
    pool_map,
    shuffled,
)
from bench_estimators import best_known as compute_best_known

from SRToolkit.evaluation.parameter_estimator import FitProblem, LevenbergMarquardt
from SRToolkit.utils.settings import Settings

DIR = ROOT / "robust"


def best_known(rows):
    """Return the lowest loss known per problem, saved on first use: reading all old runs takes over 1 GB."""
    path = DIR / f"best_{rows}.json"
    if not path.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(compute_best_known(rows)))
    return {int(k): v for k, v in json.loads(path.read_text()).items()}


class Search:
    """The state of one fit: the problem, its screening subset and the best result so far."""

    def __init__(self, est, problem, rng):
        self.est, self.problem, self.rng, self.n = est, problem, rng, problem.n_free
        rows = np.linspace(0, len(problem.y) - 1, min(200, len(problem.y))).astype(int)
        X, y = np.ascontiguousarray(problem.X[rows]), problem.y[rows]
        self.screen = FitProblem(problem.expr, problem.specs, X, y, problem.backend, "rmse")
        self.linear = linear_constants(problem)
        self.spread = 1.4826 * float(np.median(np.abs(y - np.median(y)))) or float(np.std(y)) or 1.0
        width = [np.diff(problem.specs[i].prior.ppf(np.array([0.1, 0.9])))[0] for i in problem.free]
        self.scale = np.array([w or 1.0 for w in width])
        self.best, self.best_loss, self.starts = None, np.inf, 0

    def draw(self, k):
        u = self.rng.random((k, self.n))
        p = self.problem
        c = np.column_stack([p.specs[i].prior.ppf(u[:, j]) for j, i in enumerate(p.free)])
        return np.clip(c, p.lower, p.upper)

    def rmse(self, c):
        return self.screen.objective(c)

    def median(self, c):
        return float(np.median(np.abs(self.screen.residuals(c))))

    def cauchy(self, c):
        return float(np.mean(np.log1p((self.screen.residuals(c) / self.spread) ** 2)))

    def pick(self, points, measure):
        values = np.array([measure(c) for c in points])
        order = np.argsort(np.where(np.isfinite(values), values, np.inf))
        return next((points[i] for i in order if np.isfinite(self.problem.objective(points[i]))), points[order[0]])

    def polish(self, x):
        """Fit from ``x`` and keep the result if it is the best."""
        self.starts += 1
        result = self.est._minimise(self.problem, x, self.scale)
        self.last = result.loss if np.isfinite(result.loss) else np.inf
        if np.isfinite(result.loss) and result.loss < self.best_loss:
            self.best, self.best_loss = result.parameters, result.loss
        return result


def screened(s, k, measure="rmse", linear=False, points=50):
    """The default estimator's start: the best of ``points`` draws."""
    c = s.draw(points)
    if linear and s.linear:
        c = [solve_linear(s.screen, x, s.linear) for x in c]
    s.polish(s.pick(c, getattr(s, measure)))


def alternate(s, k, first, second):
    (first if k % 2 == 0 else second)(s, k)


def soft_fit(s, k, measure="cauchy"):
    """Fit a loss that large errors cannot dominate, then the squared error from there."""
    x, problem = s.pick(s.draw(50), getattr(s, measure)), s.problem
    plain = problem.residuals

    def soft(c):
        r = plain(c) / s.spread
        return np.sign(r) * np.sqrt(np.log1p(r * r))

    problem.residuals = soft
    try:
        x = s.est._minimise(problem, x, s.scale).parameters
    finally:
        del problem.residuals
    s.polish(x)


def near_best(s, k):
    """Every other start: the best result so far with some constants moved, by a random share of their range."""
    if k % 2 == 0 or s.best is None:
        return screened(s, k)
    size = 10 ** s.rng.uniform(-2, 0, (50, 1))
    moved = s.rng.random((50, s.n)) < 0.5
    moved[np.arange(50), s.rng.integers(s.n, size=50)] = True
    c = s.best + moved * size * s.scale * s.rng.normal(size=(50, s.n))
    s.polish(s.pick(np.clip(c, s.problem.lower, s.problem.upper), s.rmse))


def evolution(s, k, measure="rmse", generations=40):
    """Differential evolution (rand-to-best/1/bin) on the screening rows, then a fit from its best point."""
    measure, size = getattr(s, measure), 10 * s.n
    c = s.draw(size)
    f = np.array([measure(x) for x in c])
    f[~np.isfinite(f)] = np.inf
    for _ in range(generations):
        if time.perf_counter() > s.deadline:
            break
        best = c[np.argmin(f)]
        for i in range(size):
            a, b, d = c[s.rng.integers(size, size=3)]
            F = s.rng.uniform(0.5, 1.0)
            cross = s.rng.random(s.n) < 0.9
            cross[s.rng.integers(s.n)] = True
            trial = np.where(cross, a + F * (best - a) * (s.rng.random() < 0.5) + F * (b - d), c[i])
            trial = np.clip(trial, s.problem.lower, s.problem.upper)
            value = measure(trial)
            if value < f[i]:
                c[i], f[i] = trial, value
    s.polish(c[np.argmin(f)])


part = functools.partial
STRATEGIES = {
    "base": screened,
    "median": part(screened, measure="median"),
    "cauchy": part(screened, measure="cauchy"),
    "mixed": part(alternate, first=screened, second=part(screened, measure="cauchy")),
    "soft": soft_fit,
    "soft-rmse": part(soft_fit, measure="rmse"),
    "base+soft": part(alternate, first=screened, second=soft_fit),
    "linear": part(screened, linear=True),
    "linear/2": part(alternate, first=screened, second=part(screened, linear=True)),
    "near": near_best,
    "soft+near": part(alternate, first=soft_fit, second=lambda s, k: near_best(s, 1)),
    "evolution": evolution,
    "evolution-cauchy": part(evolution, measure="cauchy"),
}


class Estimator(LevenbergMarquardt):
    """Runs one strategy until ``target`` or ``seconds``; ``record`` holds (solved, seconds, starts, loss)."""

    def fit(self, problem, x0s, rngs):
        strategy, target, seconds = self.job
        began = time.perf_counter()
        s = Search(self, problem, rngs[0])
        s.deadline = began + seconds
        k = 0
        with np.errstate(all="ignore"):
            while s.best_loss > target and time.perf_counter() < s.deadline:
                STRATEGIES[strategy](s, k)
                k += 1
        self.record = (s.best_loss <= target, time.perf_counter() - began, s.starts, s.best_loss)
        return [self._minimise(problem, x0s[0] if s.best is None else s.best, s.scale)]


PERFECT = 1e-9  # RMSE / std(y) of a fit that needs no further start


class Tracer(LevenbergMarquardt):
    """The chosen strategy: a plain start, then outlier-proof starts and starts near the best in turn.

    A new best result is polished with tight tolerances. ``log`` holds per start its kind, its loss,
    the seconds and the evaluations so far.
    """

    def fit(self, problem, x0s, rngs):
        began, s, self.log = time.perf_counter(), Search(self, problem, rngs[0]), []
        loose = self._section
        tight = dataclasses.replace(loose, ftol=1e-12, xtol=1e-12)
        calls = [0]
        minimise = self._minimise

        def counted(*args):
            result = minimise(*args)
            calls[0] += result.info["evaluations"]
            return result

        self._minimise = counted
        spread = float(np.std(problem.y))
        with np.errstate(all="ignore"):
            k = 0
            while k < self.starts and time.perf_counter() - began < self.seconds and s.best_loss > PERFECT * spread:
                before = s.best_loss
                kind = "plain" if k == 0 else ("soft", "near")[(k - 1) % 2]
                s.last = np.inf
                {"plain": screened, "soft": soft_fit, "near": lambda s, k: near_best(s, 1)}[kind](s, k)
                loss = s.last
                if s.best_loss < before:
                    self._section = tight
                    s.polish(s.best)
                    self._section = loose
                    loss = s.best_loss
                self.log.append((kind, loss / spread, time.perf_counter() - began, calls[0]))
                k += 1
        del self._minimise
        return [minimise(problem, x0s[0] if s.best is None else s.best, s.scale)]


def trace_one(job):
    p, seconds, starts, seeds, rows = job
    X, y = data(p, rows)
    out = []
    for seed in range(seeds):
        one = Settings(estimation={"num_starts": 1})
        est = Tracer(X, y, library(p["n_vars"]), p["seed"] + 1000 * seed, one, default_constant(p))
        est.seconds, est.starts, est.log = seconds, starts, []
        est.estimate_parameters(expression(p))
        out.append(est.log)
    return p["id"], out


def trace(args):
    problems = shuffled(load_problems(args.split))
    jobs = [(p, args.seconds, args.starts, args.seeds, args.rows) for p in problems]
    results = dict(pool_map(trace_one, jobs, args.workers))
    DIR.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in vars(args).items() if k != "function"}
    (DIR / f"{args.name}.trace.pkl").write_bytes(
        pickle.dumps({"meta": meta, "best": best_known(args.rows), "results": results})
    )
    stopping(args)


def replay(log, agree, patience, factor, limit, within=0.01):
    """Return (loss, seconds, starts, reason) if a fit had stopped by these rules.

    ``agree``: this many plain or outlier-proof starts ended within ``within`` of the best loss.
    ``patience`` and ``factor``: no better result for ``max(patience, factor * starts it took)`` starts.
    ``limit``: starts. A rule that is None is not used.
    """
    best, at, independent = np.inf, 0, []
    for i, (kind, loss, seconds, _) in enumerate(log, 1):
        if loss < best * (1 - within):
            at = i
        best = min(best, loss)
        if kind != "near":
            independent.append(loss)
        if best <= PERFECT:
            return best, seconds, i, "perfect"
        if agree and np.isfinite(best) and sum(x <= best * (1 + within) for x in independent) >= agree:
            return best, seconds, i, "agree"
        if patience and i - at >= max(patience, factor * at):
            return best, seconds, i, "patience"
        if i >= limit:
            return best, seconds, i, "limit"
    return best, log[-1][2], len(log), "limit"


def stopping(args):
    saved = pickle.loads((DIR / f"{args.name}.trace.pkl").read_bytes())
    results, best = saved["results"], dict(saved["best"])
    problems = [p for p in load_problems() if results.get(p["id"]) and all(results[p["id"]])]
    for p in problems:
        lowest = min(loss for log in results[p["id"]] for _, loss, _, _ in log)
        best[p["id"]] = min(best.get(p["id"], np.inf), lowest)
    right = np.array([p["family"] != "wrong form" and best[p["id"]] <= RECOVERED for p in problems])
    target = np.array([max(RECOVERED, 1.01 * best[p["id"]]) for p in problems])
    rules = {"no rule": (None, None, 0)}
    rules |= {f"agree {a}": (a, None, 0) for a in (3, 5, 8, 12)}
    rules |= {f"patience {n}": (None, n, 0) for n in (10, 20, 40, 80)}
    rules |= {f"patience {n}, x{f}": (None, n, f) for n, f in ((10, 3), (20, 3), (20, 5), (40, 5))}
    rules |= {f"agree {a} and patience {n}": (a, n, 0) for a, n in ((5, 40), (8, 40), (8, 80), (12, 80))}
    print(f"{len(problems)} problems, {len(next(iter(results.values())))} seeds, up to {saved['meta']['seconds']} s")
    print("| stop at | right: solved | mean s | other: solved | mean s | p95 s | mean starts | hit the limit |")
    print("|---" * 8 + "|")
    for name, (agree, patience, factor) in rules.items():
        r = [[replay(log, agree, patience, factor, 10**9) for log in results[p["id"]]] for p in problems]
        ok = np.array([[x[0] for x in row] for row in r]) <= target[:, None]
        seconds, starts = (np.array([[x[i] for x in row] for row in r]) for i in (1, 2))
        limit = np.array([[x[3] == "limit" for x in row] for row in r])
        print(
            f"| {name} | {100 * ok[right].mean():.1f} | {seconds[right].mean():.3f} | {100 * ok[~right].mean():.1f} "
            f"| {seconds[~right].mean():.3f} | {np.quantile(seconds[~right], 0.95):.2f} | {starts[~right].mean():.0f} "
            f"| {100 * limit[~right].mean():.0f} % |"
        )


def run_one(job):
    p, strategies, seconds, seeds, rows, best = job
    X, y = data(p, rows)
    std, out = np.std(y), {}
    target = std * max(RECOVERED, 1.01 * best)
    for i in np.random.default_rng(p["id"]).permutation(len(strategies) * seeds):
        name, seed = strategies[i // seeds], i % seeds
        lib = library(p["n_vars"])
        one = Settings(estimation={"num_starts": 1})
        est = Estimator(X, y, lib, p["seed"] + 1000 * int(seed), one, default_constant(p))
        est.job = (name, target, seconds)
        est.estimate_parameters(expression(p))
        solved, spent, starts, loss = est.record
        out[name, int(seed)] = (solved, spent, starts, loss / std)
    return p["id"], out


def run(args):
    for name in args.strategies:
        STRATEGIES[name]  # KeyError now, not in a worker
    best = best_known(args.rows)
    problems = [p for p in shuffled(load_problems(args.split)) if p["id"] in best]
    jobs = [(p, args.strategies, args.seconds, args.seeds, args.rows, best[p["id"]]) for p in problems]
    results = dict(pool_map(run_one, jobs, args.workers))
    DIR.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in vars(args).items() if k != "function"}
    (DIR / f"{args.name}.pkl").write_bytes(pickle.dumps({"meta": meta, "best": best, "results": results}))
    report(args)


def report(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved = pickle.loads((DIR / f"{args.name}.pkl").read_bytes())
    meta, results = saved["meta"], saved["results"]
    problems = [p for p in load_problems() if p["id"] in results]
    names, seeds = meta["strategies"], range(meta["seeds"])
    # Seconds to solve, inf if not solved: problems x seeds per strategy.
    t = {}
    for n in names:
        found = [[results[p["id"]][n, s] for s in seeds] for p in problems]
        t[n] = np.array([[seconds if solved else np.inf for solved, seconds, *_ in row] for row in found])
    right = np.array([p["family"] != "wrong form" and saved["best"][p["id"]] <= RECOVERED for p in problems])
    constants = np.array([len(expression(p).parameter_labels) for p in problems])
    groups = {"right forms": right, "right, 3+ constants": right & (constants > 2), "other": ~right}
    for family in ("poles", "oscillation", "wide bounds", "nist"):
        groups[family] = np.array([p["family"] == family for p in problems])
    budgets = [b for b in (0.01, 0.03, 0.1, 0.3, 1, 2, 5) if b <= meta["seconds"]]
    lines = [f"# {args.name}: share solved within a time budget", ""]
    for title, mask in groups.items():
        lines += [f"## {title} ({mask.sum()} problems)", "", "| strategy | " + " | ".join(f"{b} s" for b in budgets)]
        lines[-1] += " | mean s |"
        lines.append("|---" * (len(budgets) + 2) + "|")
        for n in names:
            x = t[n][mask]
            shares = " | ".join(f"{100 * np.mean(x <= b):.1f}" for b in budgets)
            lines.append(f"| {n} | {shares} | {np.mean(np.minimum(x, meta['seconds'])):.3f} |")
        lines.append("")
    unsolved = {n: ~np.isfinite(t[n]).any(axis=1) for n in names}
    lines += [f"No strategy solved {np.all(list(unsolved.values()), axis=0).sum()} problems.", ""]
    (DIR / f"{args.name}.md").write_text("\n".join(lines))
    print("\n".join(lines))
    grid = np.geomspace(0.003, meta["seconds"], 80)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, title in zip(axes, list(groups)[:3], strict=True):
        for i, n in enumerate(names):
            share = [100 * np.mean(t[n][groups[title]] <= g) for g in grid]
            ax.plot(grid, share, "-" if i < 10 else "--", color=f"C{i % 10}", label=n)
        ax.set(xscale="log", xlabel="seconds per fit", title=f"{title} ({groups[title].sum()} problems)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("solved, %")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR / f"{args.name}.png", dpi=130)
    print(DIR / f"{args.name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    r = commands.add_parser("run")
    r.add_argument("name")
    r.add_argument("strategies", nargs="+", help=", ".join(STRATEGIES))
    r.add_argument("--split", choices=("tuning", "validation", "all"), default="tuning")
    r.add_argument("--seconds", type=float, default=2.0)
    r.add_argument("--seeds", type=int, default=1)
    r.add_argument("--rows", type=int, default=1000)
    r.add_argument("--workers", type=int, default=3)
    r.set_defaults(function=run)
    t = commands.add_parser("trace")
    t.add_argument("name")
    t.add_argument("--split", choices=("tuning", "validation", "all"), default="tuning")
    t.add_argument("--seconds", type=float, default=2.0)
    t.add_argument("--starts", type=int, default=10**9)
    t.add_argument("--seeds", type=int, default=3)
    t.add_argument("--rows", type=int, default=1000)
    t.add_argument("--workers", type=int, default=3)
    t.set_defaults(function=trace)
    u = commands.add_parser("stopping")
    u.add_argument("name")
    u.set_defaults(function=stopping)
    q = commands.add_parser("report")
    q.add_argument("name")
    q.set_defaults(function=report)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
