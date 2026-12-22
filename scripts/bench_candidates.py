"""
Experimental parameter estimators, compared with the library's by ``bench_estimators.py``.

Name one in a config by its import path, e.g. ``mse:bench_candidates.MinimizeMSE:gtol=1e-4``. Its
``section`` is the settings section that the config's options go to: a built-in's name or a class.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import minimize

from SRToolkit.evaluation.parameter_estimator import (
    BestPoint,
    FitProblem,
    ParameterEstimator,
    ScipyMinimize,
    StartResult,
)
from SRToolkit.utils.settings import SettingsSection


class MinimizeMSE(ScipyMinimize):
    """``ScipyMinimize`` on MSE / var(y): smooth at a perfect fit, where the RMSE has no gradient."""

    name = ""
    section = "minimize"
    power = 2

    def prepare(self):
        super().prepare()
        self._scale = 1 / (np.std(self.y) or 1.0)

    def fit_one(self, problem, x0, rng):
        best = BestPoint(problem)

        def objective(c):
            value = (problem.objective(c) * self._scale) ** self.power
            best.offer(c, value)
            return value

        with np.errstate(all="ignore"):
            res = minimize(
                objective, x0, method=self._method, tol=self._tol, options=self._options, bounds=problem.bounds()
            )
        return StartResult(res.x if best.x is None else best.x, best.value, {"converged": bool(res.success)})


class MinimizeScaledRMSE(MinimizeMSE):
    """``ScipyMinimize`` on RMSE / std(y), so that the tolerances mean the same at every scale of ``y``."""

    power = 1


@dataclass(frozen=True, eq=False)
class LMSettings(SettingsSection):
    """Settings of ``LevenbergMarquardt``."""

    name: ClassVar[str] = "lm"

    ftol: float = 1e-3  # stop when a step lowers the sum of squares by less than this share
    xtol: float = 1e-8  # stop when a step changes every constant by less than this share
    max_steps: int = 100  # steps tried, rejected ones included
    damping: float = 1e-3  # of the first step, relative to the largest sensitivity
    shrink: float = 10.0  # damping is divided by this after a step that helps
    grow: float = 10.0  # and multiplied by this after one that does not
    points: int = 1  # each start is the best of this many random points
    rows: int = 0  # rows the points are compared on; 0: all
    linear: bool = False  # solve the constants the expression is linear in, given the others


def _dot(a, b):
    """Return the dot product without BLAS, which may start a thread per core even for tiny products."""
    return float(np.einsum("i,i->", a, b))


class LevenbergMarquardt(ParameterEstimator):
    """Least squares with bounds for a few constants, without SciPy's overhead per iteration.

    Each step solves the damped normal equations (at most 8 x 8) over the constants that are not
    held at a bound, and is clipped to the bounds.

    Constants are measured in the width of their prior and damped equally. Damping each by its own
    sensitivity (Marquardt's scaling) sends a product ``C*C`` that starts with the wrong sign to the
    saddle point at zero, where the fit gets stuck.
    """

    section = LMSettings

    def prepare(self):
        self._s = self.settings.get(LMSettings)
        self._floor = 1e-30 * float(np.sum((self.y - np.mean(self.y)) ** 2))

    def fit_one(self, problem, x0, rng):
        with np.errstate(all="ignore"):
            if self._s.points == 1 and not self._s.linear:
                return self._fit(problem, x0)
            return self._fit_from_best_point(problem, x0, rng)

    def _fit_from_best_point(self, problem, x0, rng):
        s = self._s
        # Work shared by the starts of one fit, kept on the problem, which lives as long as the fit.
        if not hasattr(problem, "shared"):
            linear = linear_constants(problem) if s.linear else []
            step = max(1, len(problem.y) // s.rows) if s.rows else 1
            screen = problem
            if step > 1 and s.points > 1:
                X, y = np.ascontiguousarray(problem.X[::step]), problem.y[::step].copy()
                screen = FitProblem(problem.expr, problem.specs, X, y, problem.backend, problem.metric)
            problem.shared = {"linear": linear, "screen": screen, "result": None}
        linear, screen = problem.shared["linear"], problem.shared["screen"]
        if problem.shared["result"] is not None:  # linear in every constant: all starts end at the same point
            return problem.shared["result"]
        all_linear = len(linear) == problem.n_free
        points = [x0]
        if s.points > 1 and not all_linear:
            u = rng.random((s.points - 1, problem.n_free))
            draws = np.column_stack([problem.specs[i].prior.ppf(u[:, j]) for j, i in enumerate(problem.free)])
            points.extend(np.clip(draws, problem.lower, problem.upper))
        best, best_value = x0, np.inf
        for x in points:
            if linear:
                x = solve_linear(screen, x, linear)
            if len(points) == 1:
                best = x
                break
            value = screen.objective(x)
            if value < best_value:
                best, best_value = x, value
        result = self._fit(problem, best)
        if all_linear and np.isfinite(result.loss):
            problem.shared["result"] = result
        return result

    def _fit(self, problem, x):
        n = len(x)
        scale = np.array([self._width(problem.specs[i]) for i in problem.free])
        lower, upper = problem.lower, problem.upper
        r = problem.residuals(x)
        cost = _dot(r, r)
        if not np.isfinite(cost):
            return StartResult(x, np.nan, {"converged": False})
        s = self._s
        damping, steps, converged = s.damping, 0, False
        while steps < s.max_steps and not converged and cost > self._floor:
            J = np.empty((n, len(r)))
            for j in range(n):
                h = 1.5e-8 * max(1.0, abs(x[j]))
                for step in (h, -h) if x[j] + h <= upper[j] else (-h, h):
                    moved = x.copy()
                    moved[j] += step
                    if lower[j] <= moved[j] <= upper[j]:
                        J[j] = (problem.residuals(moved) - r) / (moved[j] - x[j])
                        if np.isfinite(_dot(J[j], J[j])):
                            break
                else:
                    J[j] = 0.0  # undefined on both sides: leave this constant alone
            J *= scale[:, None]
            A, g = np.einsum("ij,kj->ik", J, J), np.einsum("ij,j->i", J, r)
            diagonal = np.diag(A).copy()
            free = (diagonal > 0) & ~((x <= lower) & (g > 0)) & ~((x >= upper) & (g < 0))
            if not free.any():
                converged = True
                break
            A, b, damped = A[np.ix_(free, free)], -g[free], diagonal[free].max() * np.eye(int(free.sum()))
            while steps < s.max_steps:
                steps += 1
                try:
                    delta = np.linalg.solve(A + damping * damped, b)
                except np.linalg.LinAlgError:
                    damping = max(s.grow * damping, 1e-8)
                    continue
                new = x.copy()
                new[free] += scale[free] * delta
                new = np.minimum(np.maximum(new, lower), upper)
                if np.all(np.abs(new - x) <= s.xtol * (s.xtol + np.abs(x))):
                    converged = True
                    break
                r_new = problem.residuals(new)
                cost_new = _dot(r_new, r_new)
                if cost_new < cost:  # False for nan
                    converged = cost - cost_new <= s.ftol * cost
                    x, r, cost = new, r_new, cost_new
                    damping = max(damping / s.shrink, 1e-12)
                    break
                damping *= s.grow
        return StartResult(x, float(np.sqrt(cost / len(r))), {"converged": converged})

    @staticmethod
    def _width(spec):
        try:
            low, high = spec.prior.ppf(np.array([0.1, 0.9]))
        except NotImplementedError:
            return 1.0
        return float(high - low) or 1.0


def linear_constants(problem):
    """Return positions in the free vector of constants that the expression is jointly linear in, given the others.

    A walk over the tree: sums keep the linear constants of both sides, products those of one side
    (so of ``C*C`` only one is linear), quotients those of the numerator, functions none. A label
    that occurs more than once is left out.
    """
    labels = problem.expr.parameter_labels
    library = problem.expr.symbol_library
    constant = str(library.constant_symbol)
    counts, position = {}, {label: i for i, label in enumerate(labels) if label is not None}
    bare = iter([i for i, label in enumerate(labels) if label is None])

    def walk(node):
        if node.left is None and node.right is None:
            if node.symbol == constant:
                index = next(bare)
            elif node.symbol in position:
                index = position[node.symbol]
            else:
                return frozenset()
            counts[index] = counts.get(index, 0) + 1
            return frozenset([index])
        left = walk(node.left)
        right = walk(node.right) if node.right is not None else frozenset()
        if node.symbol in ("+", "-"):
            return left | right
        if node.symbol == "u-" or node.symbol == "/":
            return left
        if node.symbol == "*":
            return left if len(left) >= len(right) else right
        return frozenset()

    found = walk(problem.expr.tree)
    return [j for j, i in enumerate(problem.free) if i in found and counts[i] == 1]


def solve_linear(problem, x, linear):
    """Return ``x`` with its ``linear`` constants at the least-squares optimum given the others, clipped to the bounds."""
    c = x.copy()
    c[linear] = 0.0
    base = problem.predict(c)
    columns = np.empty((len(linear), len(base)))
    for k, j in enumerate(linear):
        c[j] = 1.0
        columns[k] = problem.predict(c) - base
        c[j] = 0.0
    norms = np.sqrt(np.einsum("ij,ij->i", columns, columns))
    if not (np.all(np.isfinite(norms)) and np.all(norms > 0)):
        return x
    columns /= norms[:, None]
    A = np.einsum("ij,kj->ik", columns, columns) + 1e-12 * np.eye(
        len(linear)
    )  # the small term keeps redundant constants solvable
    try:
        solution = np.linalg.solve(A, np.einsum("ij,j->i", columns, problem.y - base)) / norms
    except np.linalg.LinAlgError:
        return x
    if not np.all(np.isfinite(solution)):
        return x
    c[linear] = np.clip(solution, problem.lower[linear], problem.upper[linear])
    return c
