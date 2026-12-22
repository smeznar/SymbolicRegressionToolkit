import json
import re
import warnings
from dataclasses import dataclass

import numpy as np
import pytest

from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.evaluation.parameter_estimator import (
    ParameterEstimator,
    ScipyLeastSquares,
    ScipyMinimize,
    StartResult,
)
from SRToolkit.evaluation.ranking import (
    BEDRanking,
    RankingFunction,
    RankingResult,
    RMSERanking,
    build_ranking,
)
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.measures import bed, create_behavior_matrix
from SRToolkit.utils.settings import Settings, SettingsSection
from SRToolkit.utils.symbol_library import SymbolLibrary


def _setup(ranking, X, y, ground_truth, lib=None, seed=0, gt_specs=None, settings=None, **task):
    # setup with the background knowledge built from lib and the task facts in **task; the ground truth
    # becomes an Expression in its library with the specs gt_specs, as the evaluator passes it.
    bk = BackgroundKnowledge(SymbolLibrary.default_symbols(X.shape[1]) if lib is None else lib, **task)
    gt = None if ground_truth is None else Expression(ground_truth, bk.symbol_library, gt_specs)
    ranking.setup(X, y, gt, bk, seed, Settings() if settings is None else settings)
    return ranking


def _raw_setup(ranking, X, y, ground_truth, settings=None, **task):
    # setup with ground_truth passed as given (token list, Expression or anything else).
    bk = BackgroundKnowledge(SymbolLibrary.default_symbols(X.shape[1]), **task)
    ranking.setup(X, y, ground_truth, bk, 0, Settings() if settings is None else settings)
    return ranking


def _fixed(value):
    return Constant("C_0", value=value, fixed=True)


_GT_C0 = ["X_0", "+", "C_0"]
_X10 = np.linspace(0.0, 1.0, 10).reshape(-1, 1)
_X3 = np.array([[1.0], [2.0], [3.0]])
_DEFAULT_100 = {"default_constant": Constant(prior=UniformSampling(100, 101), bounds=(100, 101))}
_ALL_POINTS = Settings(bed={"num_points_sampled": -1})
_U01 = Constant(prior=UniformSampling(0, 1), bounds=(0, 1))


class _CustomRanking(RMSERanking):
    """A user-defined ranking, resolvable by its import path."""

    name = "custom"


class _MinimalRanking(RankingFunction):
    """A subclass overriding only the abstract methods."""

    name = "minimal"

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        pass

    def score(self, expr):
        return RankingResult(score=0.0)


class _FixedEstimator(ParameterEstimator):
    """Puts every free parameter at 2 and reports an own loss that is not the objective."""

    def fit_one(self, problem, x0, rng):
        return StartResult(np.full(problem.n_free, 2.0), loss=-1.0)


class _PrepareNonDeterministic(ScipyMinimize):
    """ScipyMinimize that declares itself not deterministic per instance, in prepare."""

    def prepare(self):
        super().prepare()
        self.deterministic = False


def _estimator(cls):
    return Settings(estimation={"estimator_class": f"{cls.__module__}.{cls.__qualname__}"})


@dataclass(frozen=True, eq=False)
class _CustomSection(SettingsSection):
    name = "custom_kwarg"
    my_param: float = 1.0


class _CustomKwargRanking(RankingFunction):
    """A custom ranking that reads its own settings section."""

    name = "custom_kwarg"

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        self.my_param = settings.get(_CustomSection).my_param

    def score(self, expr):
        return RankingResult(score=float(self.my_param))


class TestRankingResult:
    def test_ranking_result_defaults(self):
        """parameters defaults to None, extra to a fresh {}. (detail)"""
        a, b = RankingResult(score=1.0), RankingResult(score=2.0)
        assert a.parameters is None
        assert a.extra == {}
        assert a.extra is not b.extra
        assert (a.status, a.status_detail) == (None, None)


class TestRankingFunction:
    @pytest.mark.parametrize(
        "ranking, expected",
        [(RMSERanking, ("rmse", True, False)), (BEDRanking, ("bed", False, False))],
        ids=["rmse", "bed"],
    )
    def test_builtin_attributes(self, ranking, expected):
        """Built-ins declare their name and needs. (clause)"""
        r = ranking()
        assert (r.name, r.needs_targets, r.needs_ground_truth) == expected

    def test_base_has_no_default_threshold(self):
        """The base class gives no default success threshold. (clause)"""
        assert _MinimalRanking().default_success_threshold() is None

    @pytest.mark.parametrize(
        "ranking",
        [
            RMSERanking,
            BEDRanking,
            _MinimalRanking,
        ],
        ids=["rmse", "bed", "base"],
    )
    def test_describe_mentions_threshold_only_when_given(self, ranking):
        """describe names the ranking, and the threshold only if given. (clause)"""
        with_threshold, without = ranking().describe(0.123), ranking().describe(None)
        assert ranking.name in with_threshold.lower()
        assert "0.123" in with_threshold
        assert "0.123" not in without
        assert with_threshold != without

    @pytest.mark.parametrize("ranking", [RMSERanking, BEDRanking, _CustomRanking], ids=["rmse", "bed", "custom"])
    def test_to_dict_round_trips(self, ranking):
        """to_dict is JSON-safe, the class path; from_dict rebuilds it. (clause)"""
        d = ranking().to_dict()
        assert json.loads(json.dumps(d)) == {"ranking_class": f"{ranking.__module__}.{ranking.__qualname__}"}
        assert type(RankingFunction.from_dict(d)) is ranking

    @pytest.mark.parametrize("ranking", [_MinimalRanking, BEDRanking], ids=["custom", "bed"])
    def test_rankings_are_deterministic_by_default(self, ranking):
        """A ranking that does not override deterministic says True. (clause)"""
        assert ranking().deterministic is True

    def test_from_dict_accepts_alias(self):
        """from_dict also takes a built-in alias. (clause)"""
        assert type(RankingFunction.from_dict({"ranking_class": "bed"})) is BEDRanking

    def test_custom_section_reaches_setup(self):
        """A custom ranking reads its own section via settings.get. (clause)"""
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        path = f"{_CustomKwargRanking.__module__}.{_CustomKwargRanking.__qualname__}"
        se = Evaluator(
            X, ranking_function=path, success_threshold=-1, settings=Settings(custom_kwarg=_CustomSection(0.5))
        )
        assert se.evaluate_expr(["X_0"]).error == 0.5


class TestRMSERanking:
    def test_rmse_exact_fit(self):
        """y = 2x + 1 is fitted exactly by C*X_0+C: [2, 1], RMSE 0. (clause)"""
        ranking = _setup(RMSERanking(), _X3, 2 * _X3[:, 0] + 1, None)
        result = ranking.score(Expression(["C", "*", "X_0", "+", "C"]))
        np.testing.assert_allclose(result.parameters, [2.0, 1.0], atol=1e-6)
        assert result.score == pytest.approx(0.0, abs=1e-6)

    def test_rmse_parameters_include_fixed_values(self):
        """Fixed values appear in parameters, in label order. (clause)"""
        # 3x + C_1 vs 2x + 1: best C_1 = 1 - mean(x) = -1, residuals [-1, 0, 1], RMSE sqrt(2/3).
        ranking = _setup(RMSERanking(), _X3, 2 * _X3[:, 0] + 1, None)
        result = ranking.score(Expression(["C_0", "*", "X_0", "+", "C_1"], free_constants=[_fixed(3.0)]))
        np.testing.assert_allclose(result.parameters, [3.0, -1.0], atol=1e-4)  # fitted value: optimizer precision
        assert result.score == pytest.approx(np.sqrt(2 / 3), rel=1e-6)

    def test_rmse_without_constants_is_plain_rmse(self):
        """No parameters: plain RMSE, empty parameters and extra. (clause)"""
        # X_0 vs 2x on [1, 2, 3]: residuals -x, RMSE sqrt(14/3).
        result = _setup(RMSERanking(), _X3, 2 * _X3[:, 0], None).score(Expression(["X_0"]))
        assert result.score == pytest.approx(np.sqrt(14 / 3), rel=1e-12)
        assert result.parameters is not None and result.parameters.shape == (0,)
        assert result.extra == {}

    @pytest.mark.parametrize(
        "specs, task",
        [
            ([Constant("C_0", bounds=(0.0, 1.0))], {}),
            (None, {"default_constant": Constant(prior=UniformSampling(0, 1), bounds=(0.0, 1.0))}),
        ],
        ids=["expression-spec", "default-constant"],
    )
    def test_rmse_score_fits_within_spec_bounds(self, specs, task):
        """The fit respects the spec bounds, else default_constant's. (clause)"""
        # y = 2x, C_0 in (0, 1): best fit at the bound, residual x, RMSE sqrt(14/3).
        ranking = _setup(RMSERanking(), _X3, 2 * _X3[:, 0], None, **task)
        result = ranking.score(Expression(["C_0", "*", "X_0"], free_constants=specs))
        np.testing.assert_allclose(result.parameters, [1.0], atol=1e-6)
        assert result.score == pytest.approx(np.sqrt(14 / 3), rel=1e-6)

    def test_rmse_score_matches_estimator(self):
        """Score, parameters and extra equal the estimator's fit. (clause)"""
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 1.0]])
        y = np.sin(X[:, 0]) + 0.3 * X[:, 1]
        lib = SymbolLibrary.default_symbols(2)
        settings = Settings(estimation={"estimator_class": "minimize"}, minimize={"max_iter": 5})
        expr = ["C", "*", "X_0", "+", "C", "*", "X_1"]
        result = _setup(RMSERanking(), X, y, None, lib, seed=1, settings=settings).score(Expression(expr, lib))
        rmse, params, info = ScipyMinimize(X, y, lib, seed=1, settings=settings).estimate_parameters_with_info(expr)
        assert result.score == rmse
        np.testing.assert_array_equal(result.parameters, params)
        assert result.extra == info

    # X = [1, 2, 3], y = 3x, C*X_0: least squares fits C = 3 exactly (RMSE 0); _FixedEstimator puts
    # C = 2, residuals -x, RMSE sqrt(14/3), and its own loss -1 is not the score.
    @pytest.mark.parametrize(
        "settings, cls, score, parameters",
        [
            (Settings(estimation={"estimator_class": "least_squares"}), ScipyLeastSquares, 0.0, [3.0]),
            (_estimator(_FixedEstimator), _FixedEstimator, np.sqrt(14 / 3), [2.0]),
        ],
        ids=["alias-least_squares", "import-path"],
    )
    def test_rmse_setup_uses_named_estimator(self, settings, cls, score, parameters):
        """setup builds the estimator the settings name; score is the RMSE. (clause)"""
        y = 3 * _X3[:, 0]
        result = _setup(RMSERanking(), _X3, y, None, seed=1, settings=settings).score(Expression(["C", "*", "X_0"]))
        _, _, info = cls(_X3, y, seed=1, settings=settings).estimate_parameters_with_info(["C", "*", "X_0"])
        assert result.score == pytest.approx(score, abs=1e-6)
        np.testing.assert_allclose(result.parameters, parameters, atol=1e-6)
        assert result.extra == info

    @pytest.mark.parametrize(
        "settings, expected",
        [(Settings(), True), (_estimator(_PrepareNonDeterministic), False)],
        ids=["default", "set-in-prepare"],
    )
    def test_rmse_deterministic_follows_estimator(self, settings, expected):
        """deterministic is the estimator's, also when set in prepare. (clause)"""
        ranking = _setup(RMSERanking(), _X3, 2 * _X3[:, 0], None, settings=settings)
        assert ranking.deterministic is expected

    def test_rmse_seed_fixes_fit_starts(self, fit_starts):
        """Same seed and expression: same starts; another seed: others. (clause)"""
        expr = Expression(["C", "*", "X_0", "+", "C"])
        settings = Settings(estimation={"estimator_class": "minimize", "num_starts": 1})
        for seed in (1, 1, 2):
            _setup(RMSERanking(), _X10, _X10[:, 0], None, seed=seed, settings=settings).score(expr)
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])
        assert not np.array_equal(fit_starts[0], fit_starts[2])

    def test_rmse_setup_generates_y_with_fixed_values(self):
        """Without y, it is generated from the fixed ground truth. (clause)"""
        # y = 2x, so the best fit of C*X_0 is C = 2 with RMSE 0.
        ranking = _setup(RMSERanking(), _X10, None, ["C_0", "*", "X_0"], gt_specs=[_fixed(2.0)])
        result = ranking.score(Expression(["C", "*", "X_0"]))
        np.testing.assert_allclose(result.parameters, [2.0], atol=1e-6)
        assert result.score == pytest.approx(0.0, abs=1e-6)

    def test_rmse_default_threshold(self):
        """The default success threshold is the absolute 1e-7. (clause)"""
        assert RMSERanking().default_success_threshold() == 1e-7

    @pytest.mark.parametrize(
        "y, ground_truth, exc, match",
        [
            (None, None, ValueError, "ground truth"),
            (None, Expression(["X_0", "+", "C"]), ValueError, r"\bC\b"),
            (
                None,
                Expression(_GT_C0, free_constants=[Constant("C_0", prior=UniformSampling(0, 1))]),
                ValueError,
                "C_0",
            ),
            (None, 42, TypeError, r"\bground_truth\b"),
            (None, ["X_0", "+"], ExpressionParseError, None),
            (np.zeros(9), None, ValueError, r"\by\b"),
        ],
        ids=["no-y-no-gt", "gt-bare-constant", "gt-constant-not-fixed", "gt-not-expression", "gt-unparsable", "y-rows"],
    )
    def test_rmse_setup_invalid_raises(self, y, ground_truth, exc, match):
        """Unusable y / ground truth raise a clear error. (clause)"""
        with pytest.raises(exc, match=match):
            _raw_setup(RMSERanking(), _X10, y, ground_truth)

    @pytest.mark.parametrize(
        "estimator, error, match",
        [
            ("no_such_pkg.Est", ImportError, "no_such_pkg"),
        ],
        ids=["unimportable"],
    )
    def test_rmse_setup_bad_estimator_raises(self, estimator, error, match):
        """An estimator path that is not importable raises. (clause)"""
        with pytest.raises(error, match=match):
            _setup(RMSERanking(), _X3, _X3[:, 0], None, settings=Settings(estimation={"estimator_class": estimator}))

    def test_rmse_ignores_ground_truth_when_y_given(self):
        """With y given, ground_truth is not used or parsed. (detail)"""
        expected = _setup(RMSERanking(), _X10, 2 * _X10[:, 0], None).score(Expression(["X_0"])).score
        ranking = _raw_setup(RMSERanking(), _X10, 2 * _X10[:, 0], ["X_0", "+"])
        assert ranking.score(Expression(["X_0"])).score == expected


class TestBEDRanking:
    def test_bed_scores_against_observed_y(self):
        """Without bed_gt or ground truth, y is a deterministic target. (clause)"""
        # y = x + 3 at every point: the W1 distance of point masses X_0 and x + 3 is 3.
        ranking = _setup(BEDRanking(), _X10, _X10[:, 0] + 3, None)
        result = ranking.score(Expression(["X_0"]))
        assert result.score == pytest.approx(3.0, rel=1e-12)
        assert result.parameters is None
        assert ranking.score(Expression(_GT_C0, free_constants=[_fixed(3.0)])).score == pytest.approx(0.0, abs=1e-12)
        assert ranking.default_success_threshold() is None

    @pytest.mark.parametrize(
        "bed_gt, expected",
        [(np.tile(_X10 + 3, (1, 8)), 3.0), (None, 7.0)],
        ids=["bed-gt-over-gt-and-y", "gt-over-y"],
    )
    def test_bed_target_source_priority(self, bed_gt, expected):
        """bed_gt wins over ground_truth, which wins over y. (clause)"""
        # bed_gt = x + 3, ground truth x + 7, y = x + 5; candidate X_0 is a shift by 3, 7 or 5.
        settings = Settings(bed={"num_consts_sampled": 8, "bed_gt": bed_gt})
        ranking = _setup(BEDRanking(), _X10, _X10[:, 0] + 5, _GT_C0, gt_specs=[_fixed(7.0)], settings=settings)
        assert ranking.score(Expression(["X_0"])).score == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("nps", [-1, 4], ids=["all-rows", "subsample"])
    @pytest.mark.parametrize("bed_gt, y", [(np.tile(_X10, (1, 8)), None), (None, _X10[:, 0])], ids=["bed-gt", "y"])
    def test_bed_matrix_targets_keep_subsampled_rows(self, bed_gt, y, nps):
        """bed_gt / y: points are rows of X, matched in the target. (clause)"""
        # Target x, candidate X_0: 0 only if every point is compared with its own row (not sampler points).
        settings = Settings(bed={"num_points_sampled": nps, "num_consts_sampled": 8, "bed_gt": bed_gt})
        ranking = _setup(BEDRanking(), _X10, y, None, settings=settings, samplers=[UniformSampling(5, 6)])
        assert ranking.score(Expression(["X_0"])).score == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("nps, low, high", [(1, 5.0, 6.0), (2000, 5.47, 5.53)], ids=["one-point", "many-points"])
    def test_bed_ground_truth_points_from_samplers(self, nps, low, high):
        """Ground truth with samplers: num_points_sampled draws from them. (clause)"""
        # gt X_0, candidate 2 X_0: BED is the mean point, rows of X would give <= 1. Points ~ U(5, 6):
        # one lies in [5, 6]; the mean of 2000 is 5.5 +- 0.0065 (sd), so +-0.03 is ~4.6 sd.
        settings = Settings(bed={"num_points_sampled": nps})
        ranking = _setup(BEDRanking(), _X10, None, ["X_0"], settings=settings, samplers=[UniformSampling(5, 6)])
        assert low <= ranking.score(Expression(["X_0", "+", "X_0"])).score <= high

    @pytest.mark.parametrize(
        "nps, samplers, y, ground_truth",
        [
            (-5, [UniformSampling(5, 6)], None, ["X_0"]),
            (-1, None, None, ["X_0"]),
            (10, None, None, ["X_0"]),
            (100, None, None, ["X_0"]),
            (-1, None, _X10[:, 0], None),
        ],
        ids=["negative-with-samplers", "minus-one", "equal-to-rows", "above-rows", "y-target"],
    )
    def test_bed_uses_every_row(self, nps, samplers, y, ground_truth):
        """Negative or >= len(X) num_points_sampled uses all rows. (boundary)"""
        # Target x (gt X_0 or y), candidate 2 X_0: BED is mean(x) over the rows used, 0.5 over all of
        # linspace(0, 1, 10). The negative case with samplers is the regression: only -1 used to mean every row.
        settings = Settings(bed={"num_points_sampled": nps})
        ranking = _setup(BEDRanking(), _X10, y, ground_truth, settings=settings, samplers=samplers)
        assert ranking.score(Expression(["X_0", "+", "X_0"])).score == pytest.approx(0.5, rel=1e-12)

    def test_bed_subsamples_rows_without_replacement(self):
        """Rows of X are drawn without replacement. (clause)"""
        # gt X_0, candidate 2 X_0: BED is the mean x of the 9 rows drawn. sum(x) = 5, so without
        # replacement 5 - 9 * BED is the x of the one row left out.
        settings = Settings(bed={"num_points_sampled": 9})
        score = _setup(BEDRanking(), _X10, None, ["X_0"], settings=settings).score(Expression(["X_0", "+", "X_0"]))
        assert np.isclose(_X10[:, 0], 5.0 - 9 * score.score).sum() == 1

    def test_bed_fixed_ground_truth_constant(self):
        """Fixed ground-truth values are kept; threshold floor 1e-7. (clause)"""
        # Deterministic gt x + 9.81: noise floor 0; the W1 distance of point masses is their difference.
        ranking = _setup(BEDRanking(), _X10, None, _GT_C0, gt_specs=[_fixed(9.81)], settings=_ALL_POINTS)
        assert ranking.default_success_threshold() == 1e-7
        assert ranking.score(Expression(_GT_C0, free_constants=[_fixed(9.81)])).score < 1e-7
        assert ranking.score(Expression(_GT_C0, free_constants=[_fixed(0.0)])).score == pytest.approx(9.81)

    @pytest.mark.parametrize(
        "default, ground_truth, gt_specs, candidate, candidate_specs",
        [
            (_DEFAULT_100, ["X_0", "+", "C"], None, _GT_C0, [_fixed(100.5)]),
            (_DEFAULT_100, _GT_C0, [_fixed(100.5)], ["X_0", "+", "C"], None),
            ({"constant_bounds": (100, 101)}, ["X_0", "+", "C"], None, _GT_C0, [_fixed(100.5)]),
            ({}, _GT_C0, [Constant("C_0", prior=UniformSampling(100, 101))], _GT_C0, [_fixed(100.5)]),
        ],
        ids=["ground-truth-side", "candidate-side", "constant-bounds-fallback", "ground-truth-spec-prior"],
    )
    def test_bed_priors_shape_columns(self, default, ground_truth, gt_specs, candidate, candidate_specs):
        """Free parameters follow their spec's prior, else default_constant. (clause)"""
        # C ~ U(100, 101) against a constant fixed at 100.5: E|U - 0.5| = 1/4; the (-5, 5) default gives ~100.
        ranking = _setup(BEDRanking(), _X10, None, ground_truth, gt_specs=gt_specs, settings=_ALL_POINTS, **default)
        assert ranking.score(Expression(candidate, free_constants=candidate_specs)).score == pytest.approx(
            0.25, abs=0.02
        )

    def test_bed_threshold_scales_with_prior(self):
        """The threshold is 1.1 x the noise floor: it scales with the prior. (clause)"""
        # Same seed, C ~ U(0, 10) vs U(0, 1): every draw and so every BED is 10 times larger.
        narrow, wide = (
            _setup(
                BEDRanking(),
                _X10,
                None,
                ["X_0", "+", "C"],
                settings=_ALL_POINTS,
                default_constant=Constant(prior=UniformSampling(0, high), bounds=(0, high)),
            ).default_success_threshold()
            for high in (1, 10)
        )
        assert narrow > 1e-7
        assert wide == pytest.approx(10 * narrow, rel=1e-9)

    def test_bed_threshold_with_bed_gt(self):
        """With bed_gt, the threshold is 1.1 x the gt's BED to it. (detail)"""
        # bed_gt = x + 3, gt fixed x + 7: BED 4 on every resampling, threshold 4.4.
        settings = Settings(bed={"num_consts_sampled": 8, "bed_gt": np.tile(_X10 + 3, (1, 8))})
        ranking = _setup(BEDRanking(), _X10, None, _GT_C0, gt_specs=[_fixed(7.0)], settings=settings)
        assert ranking.default_success_threshold() == pytest.approx(4.4, rel=1e-9)

    @pytest.mark.parametrize(
        "y, ground_truth, target",
        [
            (_X10[:, 0], None, np.tile(_X10, (1, 4))),
            (
                None,
                ["X_0", "+", "C"],
                create_behavior_matrix(["X_0", "+", "C"], _X10, 4, seed=3, default_constant=_U01),
            ),
        ],
        ids=["y-target", "ground-truth-target"],
    )
    def test_bed_score_is_bed_to_target(self, y, ground_truth, target):
        """score is bed() to the target, num_consts_sampled draws each. (clause)"""
        settings = Settings(bed={"num_points_sampled": -1, "num_consts_sampled": 4})
        ranking = _setup(BEDRanking(), _X10, y, ground_truth, seed=3, settings=settings, default_constant=_U01)
        candidate = Expression(["X_0", "*", "C"])
        expected = bed(candidate, target, _X10, num_consts_sampled=4, seed=3, default_constant=_U01)
        assert ranking.score(candidate).score == expected

    @pytest.mark.parametrize(
        "nps, samplers",
        [(64, None), (4, None), (8, [UniformSampling(0, 1)])],
        ids=["all-rows", "row-subsample", "sampler-points"],
    )
    def test_bed_is_deterministic_under_seed(self, nps, samplers):
        """Same seed: same points, score and threshold, also on rescoring. (clause)"""
        candidate = Expression(["X_0", "*", "C"])
        settings = Settings(bed={"num_points_sampled": nps})
        a, b, other = (
            _setup(BEDRanking(), _X10, None, ["X_0", "+", "C"], seed=s, settings=settings, samplers=samplers)
            for s in (1, 1, 0)
        )
        first = a.score(candidate).score
        assert a.score(candidate).score == first
        assert b.score(candidate).score == first
        assert a.default_success_threshold() == b.default_success_threshold()
        assert other.score(candidate).score != first

    def test_bed_unseeded_threshold_varies(self):
        """seed=None gives a random default threshold. (detail)"""
        a, b = (_setup(BEDRanking(), _X10, None, ["X_0", "+", "C"], seed=None) for _ in range(2))
        assert a.default_success_threshold() != b.default_success_threshold()

    @pytest.mark.parametrize(
        "y, ground_truth, bed, samplers, exc, match",
        [
            (None, None, {}, None, ValueError, "ground truth"),
            (np.zeros(9), None, {}, None, ValueError, r"\by\b.*\b10\b"),
            (None, None, {"bed_gt": np.zeros((3, 32))}, None, ValueError, r"bed_gt\b.*\b3\b.*\b10\b"),
            (None, Expression(_GT_C0, free_constants=[Constant("C_0", value=9.0)]), {}, None, ValueError, "C_0"),
            (None, 42, {}, None, TypeError, r"\bground_truth\b"),
            (None, ["X_0", "+"], {}, None, ExpressionParseError, None),
        ],
        ids=[
            "no-target",
            "y-rows",
            "bed-gt-rows",
            "spec-value-outside-default-bounds",
            "gt-not-expression",
            "gt-unparsable",
        ],
    )
    def test_bed_setup_invalid_raises(self, y, ground_truth, bed, samplers, exc, match):
        """Unusable targets, samplers or ground truth raise a clear error. (clause)"""
        with pytest.raises(exc, match=match):
            _raw_setup(BEDRanking(), _X10, y, ground_truth, Settings(bed=bed), samplers=samplers)

    def test_bed_setup_leaves_global_random_state(self):
        """setup with samplers leaves np.random's global state alone. (implied)"""
        np.random.seed(123)
        expected = np.random.random(3)
        np.random.seed(123)
        settings = Settings(bed={"num_points_sampled": 8})
        _setup(BEDRanking(), _X10, None, _GT_C0, settings=settings, samplers=[UniformSampling(0, 1)])
        np.testing.assert_array_equal(np.random.random(3), expected)


class TestRankingSetup:
    @pytest.mark.parametrize("ranking", [RMSERanking, BEDRanking], ids=["rmse", "bed"])
    def test_setup_reads_a_token_list_ground_truth_in_its_library(self, ranking):
        """A token-list ground truth is read in the bk library. (regression)"""
        # C_1 is the named constant 50 there, so X_0 + 50 matches the ground truth exactly.
        lib = SymbolLibrary.default_symbols(1)
        lib.add_symbol("C_1", "lit", 5, "50.0")
        scored = ranking()
        scored.setup(_X10, None, ["X_0", "+", "C_1"], BackgroundKnowledge(lib), 0, _ALL_POINTS)
        assert scored.score(Expression(["X_0", "+", "50"], lib)).score == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize("ranking", [RMSERanking, BEDRanking], ids=["rmse", "bed"])
    def test_non_finite_score_leaves_status_unset(self, ranking):
        """An undefined expression: non-finite score, status None. (detail)"""
        # sqrt(X_0 - 5) on x in [1, 3] is undefined everywhere; the evaluator then marks it "undefined".
        scored = _setup(ranking(), _X3, 2 * _X3[:, 0], None)
        result = scored.score(Expression(["sqrt", "(", "X_0", "-", "5", ")"]))
        assert not np.isfinite(result.score)
        assert result.status is None

    @pytest.mark.parametrize(
        "ranking, y, ground_truth",
        [
            (RMSERanking, np.where(_X10[:, 0] > 0.5, np.nan, 1.0), None),
            (RMSERanking, None, ["sqrt", "(", "X_0", "-", "0.5", ")"]),
            (BEDRanking, np.where(_X10[:, 0] > 0.5, np.inf, 1.0), None),
        ],
        ids=["rmse-given-y", "rmse-generated-y", "bed-y"],
    )
    def test_non_finite_targets_raise(self, ranking, y, ground_truth):
        """Targets y with non-finite rows raise ValueError naming 5. (detail)"""
        # 5 of the 10 rows of _X10 are above 0.5 (and below it for sqrt(X_0 - 0.5)).
        with pytest.raises(ValueError, match=r"\b5\b.*finite"):
            _setup(ranking(), _X10, y, ground_truth, settings=_ALL_POINTS)


class TestBuildRanking:
    @pytest.mark.parametrize(
        "spec, expected",
        [
            ("rmse", RMSERanking),
            ("BED", BEDRanking),
            ("Rmse", RMSERanking),
            (f"{_CustomRanking.__module__}.{_CustomRanking.__qualname__}", _CustomRanking),
        ],
        ids=["alias", "alias-upper", "alias-mixed-case", "import-path"],
    )
    def test_build_ranking_resolves_spec(self, spec, expected):
        """Aliases (any case) and import paths give a new instance. (clause)"""
        built = build_ranking(spec)
        assert type(built) is expected
        assert build_ranking(spec) is not built

    def test_build_ranking_returns_instance_as_is(self):
        """An instance is returned as-is. (clause)"""
        r = RMSERanking()
        assert build_ranking(r) is r

    @pytest.mark.parametrize(
        "spec, exc, match",
        [
            ("nonexistent.module.Foo", ImportError, re.escape("nonexistent.module.Foo")),
            ("SRToolkit.evaluation.ranking.NoSuch", ImportError, "NoSuch"),
            ("SRToolkit.evaluation.ranking.rmseranking", ImportError, "rmseranking"),
            ("builtins.dict", TypeError, "RankingFunction"),
            (42, TypeError, r"RankingFunction.*\bint\b"),
        ],
        ids=["missing-module", "missing-class", "path-is-case-sensitive", "not-a-ranking", "not-a-string"],
    )
    def test_build_ranking_invalid_raises(self, spec, exc, match):
        """Unimportable or wrong-type specs raise a clear error. (clause)"""
        with pytest.raises(exc, match=match):
            build_ranking(spec)

    def test_build_ranking_unknown_name_raises(self):
        """An unknown bare name raises ValueError, without fallback. (clause)"""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="bde"):
                build_ranking("bde")
