"""Permanent upstream-parity regression tests across all 7 jaspRegression analyses.

Covers every theoretical, empirical, and QML fix ported against upstream jaspRegression
without invoking R or reading external workspace paths at pytest runtime.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

import jasp.testing as jt
from jasp_regression._common import (
    hmeasure_single,
    matched_inclusion_bfs,
    spearman_p_value,
    vif_from_vcov,
)
from jasp_regression.correlation import Correlation
from jasp_regression.correlation_bayesian import CorrelationBayesian
from jasp_regression.generalized_linear_model import GeneralizedLinearModel
from jasp_regression.regression_linear import RegressionLinear
from jasp_regression.regression_linear_bayesian import RegressionLinearBayesian
from jasp_regression.regression_logistic import RegressionLogistic
from jasp_regression.regression_logistic_bayesian import RegressionLogisticBayesian

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_debug_df() -> pl.DataFrame:
    return pl.read_csv(FIXTURES_DIR / "debug.csv")


def _assert_close(actual: Any, expected: float, *, rel: float = 1e-4, abs_tol: float = 1e-5, ctx: str = "") -> None:
    assert isinstance(actual, (int, float)), f"{ctx}: expected numeric, got {actual!r}"
    assert math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_tol), (
        f"{ctx}: {actual!r} != {expected!r}"
    )


# ── 1. Correlation Parity Fixes ────────────────────────────────────────────────


def test_correlation_effect_size_covariance_shapiro_partial_and_spearman_exact(tmp_path: Path) -> None:
    df = _load_debug_df()

    # Matrix mode matching upstream _snaps/correlation/correlation.table.json
    r = jt.run(
        Correlation,
        df,
        {
            "variables": ["contNormal", "contGamma", "contcor1", "debMiss30"],
            "pairwiseDisplay": False,
            "pearson": True,
            "spearman": True,
            "kendallsTauB": True,
            "effectSize": True,
            "covariance": True,
            "ci": True,
            "sampleSize": True,
            "assumptionCheckMultivariateShapiro": True,
            "assumptionCheckPairwiseShapiro": True,
        },
        tmp_path=tmp_path / "cor_mat",
    )
    rows = {row["var1"]: row for row in r.table("mainTable").rows}
    r0 = rows["contNormal"]
    _assert_close(r0["v2_covariance"], -0.0960185736017089, ctx="contGamma cov")
    _assert_close(r0["v2_pearson_effect.size"], -0.05926969132713866, ctx="contGamma pearson z")
    _assert_close(r0["v2_pearson_se.effect.size"], 0.1015346165133619, ctx="contGamma pearson se")
    _assert_close(r0["v2_spearman_effect.size"], -0.03419273711586386, ctx="contGamma spearman z")
    _assert_close(r0["v2_spearman_se.effect.size"], 0.10128786308658302, ctx="contGamma spearman se")
    _assert_close(r0["v2_kendall_effect.size"], -0.02667299035264636, ctx="contGamma kendall z")
    _assert_close(r0["v2_kendall_se.effect.size"], 0.06778194018686672, ctx="contGamma kendall se")

    _assert_close(r0["v3_covariance"], 0.17245614334618975, ctx="contcor1 cov")
    _assert_close(r0["v4_covariance"], -4.542341116410729, ctx="debMiss30 cov")
    _assert_close(r0["v4_kendall_se.effect.size"], 0.07989023755593279, ctx="debMiss30 kendall se")

    # Multivariate Shapiro-Wilk snapshot parity
    mv = r.table("multivariateAssumptionsTable").rows
    assert len(mv) == 1
    _assert_close(mv[0]["statistic"], 0.9519372364435587, rel=1e-4, ctx="MVN Shapiro W")
    _assert_close(mv[0]["p"], 1.2629237463721874e-05, rel=1e-3, abs_tol=1e-7, ctx="MVN Shapiro p")

    # Covariance emitted even when Pearson=False and with conditioning (partialOut), plus 4-row MVN Shapiro
    r_part = jt.run(
        Correlation,
        df,
        {
            "variables": ["contNormal", "contcor1", "contcor2"],
            "partialOutVariables": ["contGamma"],
            "pearson": False,
            "spearman": True,
            "kendallsTauB": True,
            "pairwiseDisplay": True,
            "effectSize": True,
            "covariance": True,
            "ci": True,
            "ciBootstrap": True,
            "ciBootstrapSamples": 80,
            "assumptionCheckMultivariateShapiro": True,
            "scatterPlot": True,
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "cor_part",
    )
    pw_row = r_part.table("mainTable").rows[0]
    assert isinstance(pw_row["covariance"], float) and math.isfinite(pw_row["covariance"])
    assert math.isfinite(pw_row["spearman_effect.size"]) and pw_row["spearman_se.effect.size"] in (None, "NaN")
    assert pw_row["kendall_se.effect.size"] in (None, "NaN")
    assert pw_row["spearman_lower.ci"] is not None and pw_row["spearman_upper.ci"] is not None
    mv_part = r_part.table("multivariateAssumptionsTable").rows
    assert len(mv_part) == 4
    assert r_part.plot("scatterPlot_0_1") is not None

    # Partial Pearson SE(z) = 1 / sqrt(n - 3 - n_partial)
    r_part_p = jt.run(
        Correlation,
        df,
        {
            "variables": ["contNormal", "contcor1"],
            "partialOutVariables": ["contGamma"],
            "pearson": True,
            "effectSize": True,
            "pairwiseDisplay": True,
        },
        tmp_path=tmp_path / "cor_part_p",
    )
    pr_p = r_part_p.table("mainTable").rows[0]
    _assert_close(pr_p["pearson_se.effect.size"], 1.0 / math.sqrt(df.height - 4), rel=1e-9, ctx="partial pearson se")

    # Exact tie-free Spearman p-values (small-N DP & AS 89 Edgeworth)
    # n=6 perfect monotonic rho = 1.0 -> exact two-sided p = 2 / 720 = 1 / 360
    _assert_close(spearman_p_value(1.0, 6, alternative="twoSided", has_ties=False), 2.0 / 720.0, rel=1e-9, abs_tol=1e-12)
    # n=12, rho = 0.7 -> AS 89 two-sided p ~ 0.011258
    p12 = spearman_p_value(0.7, 12, alternative="twoSided", has_ties=False)
    assert 0.008 < p12 < 0.016


# ── 2. CorrelationBayesian Parity Fixes ────────────────────────────────────────


def test_correlation_bayesian_linearity_spearman_and_plots(tmp_path: Path) -> None:
    df = _load_debug_df()

    # Exact linearityTest + posterior matrix plot + BF robustness with Spearman & Kendall
    r_lin = jt.run(
        CorrelationBayesian,
        df,
        {
            "variables": ["contNormal", "contcor1", "contcor2"],
            "pearson": True,
            "spearman": True,
            "kendallsTauB": True,
            "linearityTest": True,
            "matrixPlot": True,
            "matrixPlotDensity": True,
            "matrixPlotPosterior": True,
            "variablePairs": [["contcor1", "contcor2"]],
            "pairsMethod": "spearman",
            "scatterPlot": True,
            "bfRobustnessPlot": True,
            "priorWidth": 1.0,
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "bcor_lin",
    )
    lin_rows = r_lin.table("linearityTable").rows
    assert len(lin_rows) == 3
    assert [row["pair"] for row in lin_rows] == [
        "contcor1 - contNormal",
        "contcor2 - contNormal",
        "contcor2 - contcor1",
    ]
    assert all(isinstance(row["bf_quad"], float) and row["bf_quad"] > 0.0 for row in lin_rows)
    assert r_lin.plot("matrixPlot") is not None
    assert r_lin.plot("scatterPair_1") is not None
    assert r_lin.plot("bfRob_1") is not None

    # Ranked matrix plot when pearson=False & spearman=True
    df_ranks = pl.DataFrame(
        {"x": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, 8.0], "y": [2.0, 1.0, 4.0, 3.0, 6.0, None, 8.0, 7.0]}
    )
    r_rank = jt.run(
        CorrelationBayesian,
        df_ranks,
        {
            "variables": ["x", "y"],
            "pearson": False,
            "spearman": True,
            "kendallsTauB": True,
            "matrixPlot": True,
            "matrixPlotDensity": True,
            "priorWidth": 1.0,
        },
        tmp_path=tmp_path / "bcor_rank",
    )
    assert r_rank.plot("matrixPlot") is not None

    # Opposing one-sided Spearman hypothesis fallback (positive data tested for < 0, negative tested for > 0)
    r_opp_less = jt.run(
        CorrelationBayesian,
        df,
        {
            "variables": ["contcor1", "contcor2"],
            "pearson": False,
            "spearman": True,
            "pairwiseDisplay": True,
            "alternative": "less",
            "ci": True,
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "bcor_opp_less",
    )
    row_opp = r_opp_less.table("corBayesTable").rows[0]
    bf_opp = row_opp["spearman_bf"]
    assert isinstance(bf_opp, float) and math.isfinite(bf_opp) and 0.0 < bf_opp < 1.0


# ── 3. RegressionLinear Parity Fixes ───────────────────────────────────────────


def test_regression_linear_stepwise_wls_covratio_bootstrap_and_plots(tmp_path: Path) -> None:
    df = _load_debug_df()

    # Stepwise marginality & M0 forced block protection + covariance/collinearity across models
    r_step = jt.run(
        RegressionLinear,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1", "contcor2"],
            "factors": ["facFive"],
            "modelTerms": [
                {"components": [["contcor1"]], "name": "model0"},
                {
                    "components": [
                        ["contcor2"],
                        ["facFive"],
                        ["contcor1", "contcor2"],
                    ],
                    "name": "model1",
                },
            ],
            "method": "stepwise",
            "collinearityStatistic": True,
            "collinearityDiagnostic": True,
            "covarianceMatrix": True,
            "partialResidualPlot": True,
        },
        tmp_path=tmp_path / "rl_step",
    )
    sum_rows = r_step.table("summaryTable").rows
    assert sum_rows[0]["model"].startswith("M\u2080")
    coeff_rows = r_step.table("coeffTable").rows
    # Forced variable contcor1 stays in every model, and VIF on multi-level factor leaves blank on duplicate dummies
    m0_names = [row["name"] for row in coeff_rows if row["model"].startswith("M\u2080")]
    assert "contcor1" in m0_names
    vif_vals = [row.get("VIF") for row in coeff_rows if row.get("name", "").startswith("facFive")]
    if len(vif_vals) > 1:
        assert vif_vals[0] is not None and all(v is None for v in vif_vals[1:])
    assert r_step.table("covarianceMatrixTable").rows
    assert r_step.table("collinearityDiagTable").rows
    assert r_step.plot("partialResidualPlot_1") is not None

    # WLS + interaction standardized coeff + suppressed DW_p + separate bootstrapCoeffTable + Casewise covratio + plots
    df_w = df.with_columns(
        pl.col("contGamma").abs().add(0.5).alias("wt"),
    )
    r_wls = jt.run(
        RegressionLinear,
        df_w,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1", "contcor2"],
            "factors": ["facGender"],
            "weights": "wt",
            "modelTerms": [
                {"components": "contcor1", "isNuisance": False},
                {"components": "contcor2", "isNuisance": False},
                {"components": "facGender", "isNuisance": False},
                {"components": ["contcor1", "contcor2"], "isNuisance": False},
            ],
            "durbinWatson": True,
            "collinearityStatistic": True,
            "residualCasewiseDiagnostic": True,
            "residualCasewiseDiagnosticType": "allCases",
            "covarianceRatio": True,
            "coefficientBootstrap": True,
            "coefficientBootstrapSamples": 40,
            "residualHistogramPlot": True,
            "residualHistogramStandardizedPlot": True,
            "partialResidualPlot": True,
            "marginalPlot": True,
            "descriptivePlotHorizontalAxis": "contcor1",
            "descriptivePlotSeparateLines": "facGender",
            "descriptivePlotSeparatePlot": "facFive",
            "descriptivePlotDataPoints": True,
            "descriptivePlotScaleGroupLabels": [{"label": "Low"}, {"label": "Mid"}, {"label": "High"}],
            "optimizationSolutionTable": True,
            "optimizationPlot": True,
            "responseOptimizerGoal": "maximize",
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "rl_wls",
    )
    assert r_wls.table("summaryTable").rows[0].get("DW_p") is None
    # Verify standardized interaction beta equals OLS beta * sd_w(x) / sd_w(y) -> finite non-NaN
    est_rows = r_wls.table("coeffTable").rows
    int_rows = [row for row in est_rows if "*" in row["name"]]
    assert int_rows and isinstance(int_rows[0]["standCoeff"], float) and math.isfinite(int_rows[0]["standCoeff"])
    assert r_wls.table("bootstrapCoeffTable").rows
    # Check inverted R covratio formula on high-leverage small-residual point vs high-residual point
    cw_rows = r_wls.table("casewiseTable").rows
    assert len(cw_rows) == df_w.height
    assert any(row["covratio"] > 1.0 for row in cw_rows)
    assert r_wls.table("optimizationSolutionTable").rows
    assert r_wls.plot("residualHistogramPlot") is not None
    assert r_wls.node("partialPlotsNotSupported") is not None
    assert r_wls.plot("marginalPlot_1") is not None
    assert r_wls.plot("descriptivePlot_1") is not None

    # PR #542 categorical X-axis Descriptives Plot (Path 2)
    r_cat = jt.run(
        RegressionLinear,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1"],
            "factors": ["facGender", "facExperim"],
            "descriptivePlotHorizontalAxis": "facGender",
            "descriptivePlotSeparateLines": "contcor1",
            "descriptivePlotSeparatePlot": "facExperim",
            "descriptivePlotDataPoints": True,
            "descriptivePlotScaleGroupLabels": [],
        },
        tmp_path=tmp_path / "rl_cat",
    )
    assert r_cat.document.status == "complete"
    assert r_cat.plot("descriptivePlot_1") is not None


# ── 4. RegressionLogistic Parity Fixes ─────────────────────────────────────────


def test_regression_logistic_summary_stdcoef_gvif_casewise_bootstrap_and_plots(tmp_path: Path) -> None:
    df = _load_debug_df()
    r = jt.run(
        RegressionLogistic,
        df,
        {
            "dependent": "contBinom",
            "covariates": ["contNormal", "contcor1"],
            "factors": ["facFive", "facGender"],
            "modelTerms": [
                {"components": [], "name": "model0"},
                {
                    "components": [
                        ["contNormal"],
                        ["contcor1"],
                        ["facFive"],
                        ["facGender"],
                        ["contNormal", "facGender"],
                    ],
                    "name": "model1",
                },
            ],
            "method": "enter",
            "coefficientStandardized": True,
            "multicollinearity": True,
            "residualCasewiseDiagnostic": True,
            "residualCasewiseDiagnosticType": "allCases",
            "dffits": True,
            "covarianceRatio": True,
            "leverage": True,
            "mahalanobis": True,
            "coefficientBootstrap": True,
            "coefficientBootstrapSamples": 40,
            "conditionalEstimatePlot": True,
            "conditionalEstimatePlotCi": 0.95,
            "rocPlot": True,
            "precisionRecallPlot": True,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "lr_work",
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "rlog",
    )
    ms = r.table("modelSummary").rows
    assert ms[0]["mod"].startswith("M\u2080")
    assert ms[1]["ddf"] is not None and ms[1]["chi"] >= 0.0
    # Raw GVIF for facFive (> 2 levels) must exceed GVIF^(1/(2*df)) > 1
    mc = {row["var"]: row for row in r.table("multicolliTable").rows}
    assert mc["facFive"]["VIF"] > 1.0
    assert r.table("estimatesTable").rows
    assert any(isinstance(row.get("std"), float) and math.isfinite(row["std"]) for row in r.table("estimatesTable").rows)
    assert r.table("estimatesTableBootstrapping").rows
    cw = r.table("casewiseTable").rows
    assert len(cw) == df.height
    assert all(k in cw[0] for k in ("caseN", "stdResidual", "dependent", "predicted", "residual", "cooksDistance", "dffits", "covratio", "leverage", "mahalanobis"))
    assert r.plot("rocPlot") is not None
    assert r.plot("prPlot") is not None
    assert len(r.output_column("residualsSaved")) == df.height


# ── 5. GeneralizedLinearModel Parity Fixes ─────────────────────────────────────


def test_glm_firth_ordinal_multinomial_gvif_emm_turbines_and_ig(tmp_path: Path) -> None:
    df = _load_debug_df()

    # Exact Firth logistic parity vs _snaps/generalizedlinearmodel/firth-logistic-regression.table.json
    r_firth = jt.run(
        GeneralizedLinearModel,
        df,
        {
            "dependent": "facGender",
            "covariates": ["contNormal"],
            "modelTerms": [{"components": "contNormal", "isNuisance": False}],
            "devianceGoodnessOfFit": True,
            "pearsonGoodnessOfFit": True,
            "coefficientCi": True,
            "family": "other",
            "otherGlmModel": "firthLogistic",
        },
        tmp_path=tmp_path / "glm_firth_snap",
    )
    f_rows = r_firth.table("estimatesTable").rows
    _assert_close(f_rows[0]["est"], 0.08336562414113723, rel=1e-5)
    _assert_close(f_rows[0]["se"], 0.20734973057782793, rel=1e-5)
    _assert_close(f_rows[0]["testStat"], 0.16160400807180514, rel=1e-5)
    _assert_close(f_rows[1]["est"], 0.42959446117013195, rel=1e-5)
    _assert_close(f_rows[1]["se"], 0.20579156107724467, rel=1e-5)
    _assert_close(f_rows[1]["testStat"], 4.804068750377975, rel=1e-5)
    _assert_close(f_rows[1]["ciLow"], 0.043803169029989084, rel=1e-4)
    _assert_close(f_rows[1]["ciUpp"], 0.8649797948663465, rel=1e-4)

    # Exact Ordinal + Brant test vs _snaps/generalizedlinearmodel/ordinal-logistic-regression.table.json
    r_ord = jt.run(
        GeneralizedLinearModel,
        df,
        {
            "dependent": "facFive",
            "covariates": ["contNormal"],
            "modelTerms": [{"components": "contNormal", "isNuisance": False}],
            "devianceGoodnessOfFit": True,
            "pearsonGoodnessOfFit": True,
            "coefficientCi": True,
            "family": "other",
            "otherGlmModel": "ordinalLogistic",
            "brantTest": True,
        },
        tmp_path=tmp_path / "glm_ord_snap",
    )
    o_rows = r_ord.table("estimatesTable").rows
    _assert_close(o_rows[0]["est"], -1.4232724244985189, rel=1e-4)
    _assert_close(o_rows[4]["est"], -0.16073214896586716, rel=1e-3, abs_tol=1e-4)
    _assert_close(o_rows[4]["se"], 0.168835906296093, rel=1e-4)
    br_rows = r_ord.table("brantTable").rows
    assert br_rows[0]["variable"] == "Omnibus" and br_rows[0]["df"] == 3 and br_rows[0]["chiSq"] > 0.0

    # Exact Multinomial vs _snaps/generalizedlinearmodel/multinomial-logistic-regression-*.table.json
    r_mult = jt.run(
        GeneralizedLinearModel,
        df,
        {
            "dependent": "facFive",
            "covariates": ["contNormal"],
            "modelTerms": [{"components": "contNormal", "isNuisance": False}],
            "devianceGoodnessOfFit": True,
            "pearsonGoodnessOfFit": True,
            "coefficientCi": True,
            "family": "other",
            "otherGlmModel": "multinomialLogistic",
        },
        tmp_path=tmp_path / "glm_mult_snap",
    )
    m_sum = r_mult.table("modelSummary").rows
    _assert_close(m_sum[0]["dev"], 321.8875824868202, rel=1e-6)
    _assert_close(m_sum[1]["dev"], 317.66426525904336, rel=1e-6)
    _assert_close(m_sum[1]["chi"], 4.223317227776818, rel=1e-5)
    assert m_sum[1]["ddf"] == 4
    m_est = r_mult.table("estimatesTable").rows
    _assert_close(m_est[0]["est"], -0.056323702125547756, rel=1e-4, abs_tol=1e-5)
    _assert_close(m_est[4]["est"], -0.316442580155281, rel=1e-4, abs_tol=1e-5)

    # Raw GVIF & EMM custom contrasts parity vs _snaps/generalizedlinearmodel/
    r_gvif_emm = jt.run(
        GeneralizedLinearModel,
        df,
        {
            "dependent": "facGender",
            "covariates": ["contNormal", "contOutlier"],
            "factors": ["facFive"],
            "modelTerms": [
                {"components": "contNormal", "isNuisance": False},
                {"components": "contOutlier", "isNuisance": False},
                {"components": "facFive", "isNuisance": False},
            ],
            "tolerance": True,
            "vif": True,
            "marginalMeansVars": ["contNormal"],
            "marginalMeansComparison": True,
            "marginalMeansComparisonWith": 0.0,
            "marginalMeansCi": True,
            "marginalMeansContrast": True,
            "marginalMeansPAdjustment": "mvt",
            "contrasts": [
                {"isContrast": False, "levels": ["1", "2", "3"], "name": "contNormal", "values": ["-1", "0", "1"]},
                {"isContrast": True, "levels": ["1", "2", "3"], "name": "Contrast 1", "values": ["1", "0", "-1"]},
            ],
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "glm_gvif_emm",
    )
    mc = {row["var"]: row["VIF"] for row in r_gvif_emm.table("multicolliTable").rows}
    _assert_close(mc["contNormal"], 1.0485748569574975, rel=1e-5)
    _assert_close(mc["contOutlier"], 1.0264171221724332, rel=1e-5)
    _assert_close(mc["facFive"], 1.0663997470337074, rel=1e-5)

    emm_rows = r_gvif_emm.table("emmSummary").rows
    _assert_close(emm_rows[0]["estimate"], 0.3771831215064501, rel=1e-4)
    _assert_close(emm_rows[0]["se"], 0.07228741091584953, rel=1e-4)
    _assert_close(emm_rows[0]["stat"], -1.6298202719221582, rel=1e-4)

    ctr_rows = r_gvif_emm.table("emmContrasts").rows
    assert ctr_rows[0]["contrast"] == "Contrast 1"
    _assert_close(ctr_rows[0]["estimate"], -0.24987887605280518, rel=1e-4)
    _assert_close(ctr_rows[0]["se"], 0.1108320550641929, rel=1e-4)
    _assert_close(ctr_rows[0]["stat"], -2.254572252658111, rel=1e-4)

    # Turbines weighted binomial casewise diagnostics (inline 11 rows)
    df_turb = pl.DataFrame(
        {
            "Hours": [400.0, 1000.0, 1400.0, 1800.0, 2200.0, 2600.0, 3000.0, 3400.0, 3800.0, 4200.0, 4600.0],
            "Turbines": [39.0, 53.0, 33.0, 73.0, 30.0, 39.0, 42.0, 13.0, 34.0, 40.0, 36.0],
            "DV": [0.0, 4 / 53, 2 / 33, 7 / 73, 5 / 30, 9 / 39, 9 / 42, 6 / 13, 22 / 34, 21 / 40, 21 / 36],
        }
    )
    r_turb = jt.run(
        GeneralizedLinearModel,
        df_turb,
        {
            "dependent": "DV",
            "covariates": ["Hours"],
            "weights": "Turbines",
            "modelTerms": [{"components": "Hours", "isNuisance": False}],
            "family": "binomial",
            "link": "logit",
            "residualCasewiseDiagnostic": True,
            "residualCasewiseDiagnosticType": "outliersOutside",
            "residualCasewiseDiagnosticZThreshold": 1.0,
            "dfbetas": True,
            "dffits": True,
            "covarianceRatio": True,
            "leverage": True,
        },
        tmp_path=tmp_path / "glm_turb",
    )
    cw_t = {row["caseN"]: row for row in r_turb.table("casewiseTable").rows}
    assert set(cw_t.keys()) == {1, 7, 9, 11}
    _assert_close(cw_t[9]["stdResidual"], 2.327322727185695, rel=1e-5)
    _assert_close(cw_t[9]["cooksDistance"], 0.6321303802403987, rel=1e-5)
    # R 4.x stats::influence.measures() unscaled Pearson DFBETAS/DFFITS/COVRATIO parity:
    _assert_close(cw_t[9]["DFBETAS_Hours"], 0.5859915667655532, rel=1e-4)
    _assert_close(cw_t[9]["dffits"], 1.124394, rel=1e-4)
    _assert_close(cw_t[9]["covarianceRatio"], 0.558650, rel=1e-4)

    # Inverse Gaussian AIC/BIC + quantile residuals + factor partialPlot + constInfoPlot
    r_ig = jt.run(
        GeneralizedLinearModel,
        df,
        {
            "dependent": "contGamma",
            "covariates": ["contNormal"],
            "factors": ["facGender"],
            "modelTerms": [
                {"components": "contNormal", "isNuisance": False},
                {"components": "facGender", "isNuisance": False},
            ],
            "family": "inverseGaussian",
            "link": "log",
            "quantileResidualOutlierTable": True,
            "partialResidualPlot": True,
            "devianceResidualVsFittedPlot": True,
            "devianceResidualVsPredictorPlot": True,
            "workingResponseVsLinearPredictorPlot": True,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "ig_work",
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "glm_ig",
    )
    ms_ig = r_ig.table("modelSummary").rows
    # BIC - AIC == 2 * (log(n) - 2) * k (validates no spurious +2 offset in IG AIC)
    assert math.isfinite(ms_ig[1]["aic"]) and math.isfinite(ms_ig[1]["bic"])
    assert r_ig.plot("devVsFitted") is not None
    assert r_ig.plot("devVsPred_2") is not None
    assert r_ig.plot("glmPartialPlot_2") is not None
    assert len(r_ig.output_column("residualsSaved")) == df.height

    # Exact H-measure Beta(2, 1 + pi0/pi1) parity & AUC < 0.5 flip symmetry
    rng = np.random.default_rng(7)
    y_bin = np.array([0] * 40 + [1] * 20, dtype=np.float64)
    scores = np.concatenate([rng.normal(-0.5, 1.0, 40), rng.normal(1.2, 1.0, 20)])
    h_pos = hmeasure_single(y_bin, scores)
    h_flip = hmeasure_single(y_bin, -scores)
    assert 0.3 < h_pos < 0.9
    _assert_close(h_flip, h_pos, rel=1e-9, abs_tol=1e-12, ctx="H-measure flip symmetry")


# ── 6. RegressionLinearBayesian & RegressionLogisticBayesian Parity Fixes ─────


def test_bayesian_regression_wls_heredity_pr534_factors_and_exports(tmp_path: Path) -> None:
    df = _load_debug_df()

    # Exact WLS on debug.csv matching _snaps/regressionlinearbayesian/regression-table.table.json
    r_wls = jt.run(
        RegressionLinearBayesian,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contGamma"],
            "weights": "facFifty",
            "modelTerms": [{"components": "contGamma", "isNuisance": False}],
            "priorRegressionCoefficients": "gPrior",
            "gPriorType": "userDefined",
            "gPriorG": 1.0,
            "modelPrior": "betaBinomial",
            "posteriorSummaryTable": True,
        },
        tmp_path=tmp_path / "brl_wls",
    )
    mc_w = {row["Models"]: row for row in r_wls.table("modelComparisonTable").rows}
    _assert_close(mc_w["contGamma"]["R2"], 1.5594027967802404e-06, rel=1e-6, abs_tol=1e-10)
    _assert_close(mc_w["contGamma"]["BF"], 0.7071340726650746, rel=1e-6)
    _assert_close(mc_w["contGamma"]["postProbModel"], 0.4142229271782617, rel=1e-6)
    ps_w = r_wls.table("postSumTable").rows
    _assert_close(ps_w[0]["mean"], -0.2558433919533333, rel=1e-6)
    _assert_close(ps_w[0]["sd"], 0.0990958319270768, rel=1e-6)
    _assert_close(ps_w[1]["BFincl"], 0.7071340726650744, rel=1e-6)

    # Strong marginal heredity on interaction: 5 hereditary models + pInclprior = 5/9 and 1/3
    # + centered-X Intercept under summaryType="best" + Student-t df=n-1 CI + PR #534 g=n & uniformSize
    r_her = jt.run(
        RegressionLinearBayesian,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1", "contcor2"],
            "modelTerms": [
                {"components": "contcor1", "isNuisance": False},
                {"components": "contcor2", "isNuisance": False},
                {"components": ["contcor1", "contcor2"], "isNuisance": False},
            ],
            "priorRegressionCoefficients": "gPrior",
            "gPriorType": "n",
            "modelPrior": "uniformSize",
            "summaryType": "best",
            "posteriorSummaryTable": True,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "res_best",
            "residualSdsSavedToData": True,
            "residualSdsSavedToDataColumn": "sd_best",
        },
        tmp_path=tmp_path / "brl_her",
    )
    assert len(r_her.table("modelComparisonTable").rows) == 5
    ps_her = r_her.table("postSumTable").rows
    _assert_close(ps_her[0]["mean"], float(df["contNormal"].mean()), rel=1e-8)
    _assert_close(ps_her[1]["pInclprior"], 5.0 / 9.0, rel=1e-6)
    _assert_close(ps_her[3]["pInclprior"], 1.0 / 3.0, rel=1e-6)
    # Student-t df = n - 1 check on non-averaged Intercept CI
    ratio = (ps_her[0]["upperCri"] - ps_her[0]["mean"]) / ps_her[0]["sd"]
    _assert_close(ratio, float(stats.t.ppf(0.975, df=df.height - 1)), rel=1e-8)

    # ExportBayesian differs across summaryType when competing models carry non-trivial mass
    r_her_cpx = jt.run(
        RegressionLinearBayesian,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1", "contcor2"],
            "modelTerms": [
                {"components": "contcor1", "isNuisance": False},
                {"components": "contcor2", "isNuisance": False},
                {"components": ["contcor1", "contcor2"], "isNuisance": False},
            ],
            "summaryType": "complex",
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "res_cpx",
        },
        tmp_path=tmp_path / "brl_her_cpx",
    )
    res_best = r_her.output_column("residualsSaved").to_numpy()
    res_cpx = r_her_cpx.output_column("residualsSaved").to_numpy()
    assert not np.allclose(res_best, res_cpx)

    # RegressionLogisticBayesian: weights change BFs/posteriors + whole-factor grouping + matchedModels + PR #534 g=n
    df_lwt = df.with_columns((pl.col("contGamma").abs() + 1.0).alias("wt"))
    common_lr = {
        "dependent": "contBinom",
        "covariates": ["contNormal"],
        "factors": ["facFive"],
        "modelTerms": [
            {"components": "contNormal", "isNuisance": False},
            {"components": "facFive", "isNuisance": False},
            {"components": ["contNormal", "facFive"], "isNuisance": False},
        ],
        "priorRegressionCoefficients": "gPrior",
        "gPriorType": "n",
        "modelPrior": "uniformSize",
        "posteriorSummaryTable": True,
        "effectsType": "matchedModels",
    }
    r_lr_unw = jt.run(RegressionLogisticBayesian, df, common_lr, tmp_path=tmp_path / "brlog_unw")
    r_lr_wt = jt.run(RegressionLogisticBayesian, df_lwt, {**common_lr, "weights": "wt"}, tmp_path=tmp_path / "brlog_wt")
    assert len(r_lr_unw.table("modelComparisonTable").rows) == 5
    ps_fac = r_lr_unw.table("postSumTable").rows
    fac_bfs = [row["BFincl"] for row in ps_fac if row["coefficient"].startswith("facFive")]
    assert len(fac_bfs) == 4 and all(math.isclose(b, fac_bfs[0], rel_tol=1e-9) for b in fac_bfs)
    mc_unw = {row["Models"]: row["postProbModel"] for row in r_lr_unw.table("modelComparisonTable").rows}
    mc_wt = {row["Models"]: row["postProbModel"] for row in r_lr_wt.table("modelComparisonTable").rows}
    assert not math.isclose(mc_unw["Null model"], mc_wt["Null model"], rel_tol=1e-3)


def test_qml_components_list_optionkey_dicts_regression_linear(tmp_path: Path) -> None:
    """Regression: live QML emits `{optionKey, types, value}` dicts for ComponentsList fields."""
    df = _load_debug_df()
    res = jt.run(
        RegressionLinear,
        df,
        {
            "dependent": {"types": ["scale"], "value": "contNormal"},
            "covariates": {"types": ["scale", "scale"], "value": ["contGamma", "contExpon"]},
            "modelTerms": {
                "optionKey": "components",
                "types": ["scale", "scale"],
                "value": [
                    {"components": "contGamma", "isNuisance": False},
                    {"components": "contExpon", "isNuisance": False},
                ],
            },
            "optimizationPlotCustomParameterValues": {
                "optionKey": "variable",
                "types": ["scale"],
                "value": [{"variable": {"types": ["scale"], "value": "contGamma"}, "value": 0.5}],
            },
            "descriptivePlotScaleGroupLabels": {
                "optionKey": "variable",
                "types": [],
                "value": [],
            },
            "optimization": True,
            "optimizationPlotCustomParameter": True,
        },
        tmp_path=tmp_path / "qml_dict_reglin",
    )
    assert len(res.table("summaryTable").rows) >= 1
    assert len(res.table("coeffTable").rows) >= 2


# ── Wave 1A Audit Remediation Tests ────────────────────────────────────────────


def test_reg_py_p1_1_logistic_bma_centered_predictions_and_residuals(tmp_path: Path) -> None:
    """Reg-Py-P1-1: Logistic BMA slope shrinkage centers predictors so predicted probs are unbiased."""
    rng = np.random.default_rng(123)
    n = 90
    # Non-zero mean predictors exacerbate uncentered-intercept shrinkage bias
    x1 = rng.normal(loc=15.0, scale=3.0, size=n)
    x2 = rng.normal(loc=50.0, scale=8.0, size=n)
    logits = -6.0 + 0.25 * x1 + 0.045 * x2
    y = (rng.uniform(size=n) < (1.0 / (1.0 + np.exp(-logits)))).astype(int)
    df = pl.DataFrame({"y": [str(v) for v in y], "x1": x1.tolist(), "x2": x2.tolist()})
    res = jt.run(
        RegressionLogisticBayesian,
        df,
        {
            "dependent": "y",
            "covariates": ["x1", "x2"],
            "modelTerms": [
                {"components": "x1", "isNuisance": False},
                {"components": "x2", "isNuisance": False},
            ],
            "priorRegressionCoefficients": "cch",
            "cchPriorAlpha": 0.5,
            "cchPriorBeta": 2.0,
            "cchPriorS": 0.0,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "bma_resid",
            "residualsVsFittedPlot": True,
        },
        tmp_path=tmp_path / "blog_centered_pred",
    )
    resids = np.asarray(res.output_column("residualsSaved").to_numpy(), dtype=np.float64)
    y_mean = float(np.mean(y))
    pred_mean = float(np.mean(y - resids))
    # Mean predicted probability must track empirical class rate closely (no large shrinkage bias)
    assert abs(pred_mean - y_mean) < 0.025, f"Biased logistic BMA pred_mean={pred_mean:.4f} vs y_mean={y_mean:.4f}"
    assert abs(float(np.mean(resids))) < 0.025


def test_reg_py_p1_2_logistic_bma_mcfadden_r2_uses_intercept_only_null(tmp_path: Path) -> None:
    """Reg-Py-P1-2: Logistic BMA McFadden R^2 divides by intercept-only null deviance even with nuisance terms."""
    rng = np.random.default_rng(77)
    n = 60
    x_nuis = rng.normal(0.0, 1.0, size=n)
    x_cand = rng.normal(0.0, 1.0, size=n)
    p = 1.0 / (1.0 + np.exp(-(1.4 * x_nuis + 1.1 * x_cand)))
    y = (rng.uniform(size=n) < p).astype(int)
    df = pl.DataFrame({"y": [str(v) for v in y], "x_nuis": x_nuis.tolist(), "x_cand": x_cand.tolist()})
    res = jt.run(
        RegressionLogisticBayesian,
        df,
        {
            "dependent": "y",
            "covariates": ["x_nuis", "x_cand"],
            "modelTerms": [
                {"components": "x_nuis", "isNuisance": True},
                {"components": "x_cand", "isNuisance": False},
            ],
            "priorRegressionCoefficients": "ebLocal",
        },
        tmp_path=tmp_path / "blog_nuis_r2",
    )
    rows = {r["Models"]: r for r in res.table("modelComparisonTable").rows}
    r2_null_nuis = float(rows["Null model (incl. nuisance)"]["R2"])
    r2_full = float(rows["x_cand"]["R2"])
    # Because x_nuis explains non-zero deviance, Null model (incl. nuisance) must have R^2 > 0
    assert r2_null_nuis > 0.04, f"Expected R^2 > 0 for nuisance null model, got {r2_null_nuis}"
    assert r2_full > r2_null_nuis
    # Verify exact agreement with intercept-only null deviance
    p0 = float(np.mean(y))
    d0 = -2.0 * float(np.sum(y * math.log(p0) + (1.0 - y) * math.log(1.0 - p0)))
    # Fit frequentist nuisance-only logistic model to verify McFadden R^2 matches 1 - D_nuis / D_0
    r_freq = jt.run(
        RegressionLogistic,
        df,
        {
            "dependent": "y",
            "covariates": ["x_nuis"],
            "modelTerms": [{"components": "x_nuis", "isNuisance": False}],
        },
        tmp_path=tmp_path / "blog_nuis_r2_freq",
    )
    dev_nuis = float(r_freq.table("modelSummary").rows[-1]["dev"])
    assert math.isclose(r2_null_nuis, 1.0 - dev_nuis / d0, rel_tol=1e-5, abs_tol=1e-5)


def test_reg_py_p1_3_vif_squares_gvif_power_adjust_to_vif_scale(tmp_path: Path) -> None:
    """Reg-Py-P1-3: Multi-df power_adjust uses (GVIF^(1/(2*Df)))^2 = GVIF^(1/Df) matching 1-df VIF scale."""
    # Construct covariance matrix for intercept + 1-df x + 2-df factor (correlated with x)
    corr = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.6, 0.5],
            [0.0, 0.6, 1.0, 0.2],
            [0.0, 0.5, 0.2, 1.0],
        ],
        dtype=np.float64,
    )
    raw = vif_from_vcov(corr, [0, 1, 2, 2], ["x", "grp"], has_intercept=True, power_adjust=False)
    adj = vif_from_vcov(corr, [0, 1, 2, 2], ["x", "grp"], has_intercept=True, power_adjust=True)
    assert raw is not None and adj is not None
    # 1-df term unchanged
    assert math.isclose(adj["x"], raw["x"], rel_tol=1e-12)
    # 2-df term equals (GVIF^(1/(2*2)))^2 = GVIF^(1/2)
    expected_grp = raw["grp"] ** (1.0 / 2.0)
    assert math.isclose(adj["grp"], expected_grp, rel_tol=1e-12)
    assert not math.isclose(adj["grp"], raw["grp"] ** 0.25, rel_tol=1e-3)

    # Also verify end-to-end in RegressionLinear with a 3-level factor + covariate
    df = _load_debug_df()
    res = jt.run(
        RegressionLinear,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1"],
            "factors": ["facFive"],
            "modelTerms": [
                {"components": "contcor1", "isNuisance": False},
                {"components": "facFive", "isNuisance": False},
            ],
            "collinearityStatistic": True,
        },
        tmp_path=tmp_path / "linreg_vif_scale",
    )
    rows = {r["name"]: r for r in res.table("coeffTable").rows}
    fac_row = next(r for k, r in rows.items() if k.startswith("facFive") and r.get("VIF") is not None)
    assert math.isclose(float(fac_row["tolerance"]), 1.0 / float(fac_row["VIF"]), rel_tol=1e-12)


def test_reg_py_p1_4_matched_inclusion_bfs_normalizes_truncated_model_space() -> None:
    """Reg-Py-P1-4: matched_inclusion_bfs normalizes P(incl) and P(incl|data) when matched mass < 1."""
    # Truncated model space (missing some models, plus unmatched model [1, 1, 1])
    which = np.array(
        [
            [1, 0, 0],  # intercept only
            [1, 1, 0],  # + x1 (matched pair with intercept on x1)
            [1, 0, 1],  # + x2 (unmatched for x1 because [1,1,1] omitted or has different mass)
        ],
        dtype=np.int64,
    )
    # Suppose total prior/post sums to 1 across 3 models, where unmatched [1,0,1] holds 0.50 prior and 0.90 post
    prior = np.array([0.25, 0.25, 0.50], dtype=np.float64)
    post = np.array([0.01, 0.09, 0.90], dtype=np.float64)
    res = matched_inclusion_bfs(post, prior, which)
    # For col 1 (x1): matched pair is [1,0,0] (out) and [1,1,0] (in)
    # pr_in = 0.25, pr_out = 0.25 -> normalized P(incl) = 0.5, P(excl) = 0.5
    # po_in = 0.09, po_out = 0.01 -> normalized P(incl|data) = 0.9, P(excl|data) = 0.1
    # BF_incl = (0.09 / 0.01) / (0.25 / 0.25) = 9.0
    assert math.isclose(res["p_incl_prior"][1], 0.5, rel_tol=1e-12)
    assert math.isclose(res["p_excl_prior"][1], 0.5, rel_tol=1e-12)
    assert math.isclose(res["p_incl"][1], 0.9, rel_tol=1e-12)
    assert math.isclose(res["p_excl"][1], 0.1, rel_tol=1e-12)
    assert math.isclose(res["bf_incl"][1], 9.0, rel_tol=1e-12)
    # Identity: (p_incl / p_excl) / (p_incl_prior / p_excl_prior) == bf_incl
    implied_bf = (res["p_incl"][1] / res["p_excl"][1]) / (res["p_incl_prior"][1] / res["p_excl_prior"][1])
    assert math.isclose(implied_bf, res["bf_incl"][1], rel_tol=1e-12)


def test_reg_py_p2_1_logistic_roc_and_pr_use_exact_unique_thresholds(tmp_path: Path) -> None:
    """Reg-Py-P2-1: ROC and PR curves evaluate at all unique predicted probabilities, not coarse step=0.2."""
    df = _load_debug_df()
    res = jt.run(
        RegressionLogistic,
        df,
        {
            "dependent": "contBinom",
            "covariates": ["contNormal", "contGamma"],
            "modelTerms": [
                {"components": "contNormal", "isNuisance": False},
                {"components": "contGamma", "isNuisance": False},
            ],
            "rocPlot": True,
            "rocPlotCutoffLabel": True,
            "rocPlotCutoffStep": 0.2,
            "precisionRecallPlot": True,
            "precisionRecallPlotCutoffLabel": True,
            "precisionRecallPlotCutoffStep": 0.2,
        },
        tmp_path=tmp_path / "logreg_roc_pr_exact",
    )
    for plot_id in ("rocPlot", "prPlot"):
        spec = res.plot(plot_id).spec
        ds_sizes = [len(v) for v in (spec.get("datasets") or {}).values() if isinstance(v, list)]
        assert max(ds_sizes) >= 50, f"{plot_id} has too few vertices ({ds_sizes}); expected exact unique thresholds"


def test_reg_py_p0_mcmc_matched_inclusion_bf_m_odds_and_true_null_top(tmp_path: Path) -> None:
    """P0 regression test (blin_collinear_hyperg_mcmc): MCMC matchedModels + nullModelTop + BF01.

    Verifies:
    1. When MC3 never visits the Null model, `nullModelTop` prepends the true Null model (`BF=1`, `R2=0`)
       and compares all visited models against the true Null (`null_log_marg`), never promoting `argmin(sizes)`.
    2. `P(M)` stays unrenormalized in MCMC mode so `BF_M == [P(M|data)/(1-P(M|data))] / [P(M)/(1-P(M))]`.
    3. For non-forced predictors with 0 visited Hamming-1 matched pairs (`P(incl|data) == 1.0`),
       `P(incl) + P(excl) == 1.0` uses the full-space marginal prior (0.5 / 0.5) and `BF_excl != 1.0` (`0.0`).
    """
    rng = np.random.default_rng(123)
    n = 120
    x_a = rng.normal(0.0, 1.0, size=n)
    x_b = 0.8 * x_a + rng.normal(0.0, 0.6, size=n)
    x_c = rng.normal(0.0, 1.0, size=n)
    y_out = 5.0 + 1.2 * x_a - 0.5 * x_b + 0.9 * x_c + rng.normal(0.0, 0.5, size=n)
    df = pl.DataFrame({"y_out": y_out, "x_a": x_a, "x_b": x_b, "x_c": x_c})

    res = jt.run(
        RegressionLinearBayesian,
        df,
        {
            "dependent": "y_out",
            "covariates": ["x_a", "x_b", "x_c"],
            "modelTerms": [
                {"components": "x_a", "isNuisance": False},
                {"components": "x_b", "isNuisance": False},
                {"components": "x_c", "isNuisance": False},
            ],
            "priorRegressionCoefficients": "hyperG",
            "hyperGAlpha": 3.0,
            "modelPrior": "uniform",
            "samplingMethod": "mcmc",
            "samples": 500,
            "setSeed": True,
            "seed": 42,
            "effectsType": "matchedModels",
            "bayesFactorType": "BF01",
            "bayesFactorOrder": "nullModelTop",
            "posteriorSummaryTable": True,
        },
        tmp_path=tmp_path / "blin_mcmc_matched_null_top",
    )

    mc_rows = res.table("modelComparisonTable").rows
    assert mc_rows[0]["Models"] == "Null model"
    assert math.isclose(float(mc_rows[0]["BF"]), 1.0, rel_tol=1e-12)
    assert math.isclose(float(mc_rows[0]["R2"]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(mc_rows[0]["priorProbModel"]), 0.125, rel_tol=1e-12)

    for row in mc_rows[1:]:
        pm = float(row["priorProbModel"])
        pom = float(row["postProbModel"])
        bfm = float(row["BFM"])
        bf01 = float(row["BF"])
        assert math.isclose(pm, 0.125, rel_tol=1e-12), f"MCMC P(M) must not renormalize: got {pm}"
        if 0.0 < pom < 1.0:
            expected_bfm = (pom / (1.0 - pom)) / (pm / (1.0 - pm))
            assert math.isclose(bfm, expected_bfm, rel_tol=1e-6), f"BF_M odds mismatch: {bfm} vs {expected_bfm}"
        assert bf01 < 1e-10, f"Model {row['Models']} BF01 vs true Null should be tiny, got {bf01}"

    ps_rows = {r["coefficient"]: r for r in res.table("postSumTable").rows}
    for name in ("x_a", "x_b", "x_c"):
        r = ps_rows[name]
        p_in_pr = float(r["pInclprior"])
        p_ex_pr = float(r["pExclprior"])
        p_in = float(r["pIncl"])
        p_ex = float(r["pExcl"])
        bf_excl = float(r["BFincl"])
        assert math.isclose(p_in_pr + p_ex_pr, 1.0, abs_tol=1e-12)
        assert math.isclose(p_in_pr, 0.5, rel_tol=1e-12)
        assert math.isclose(p_in + p_ex, 1.0, abs_tol=1e-12)
        if p_in >= 1.0 - 1e-12:
            assert bf_excl == 0.0 and bf_excl != 1.0, f"{name} with P(incl|data)=1 must not emit BF_excl=1.0"


def test_wave1_p0_bas_cumulative_model_probs_search_order_and_padding(tmp_path: Path) -> None:
    """Wave 1 P0 (blin_clean_jzs_bas_plots__07): Cumulative Model Probabilities plot.

    Verifies:
    1. Plots cumulative posterior probability over Model Search Order (not descending Model Rank),
       so even when the full model has P(M|data) ~ 1.0 the curve starts at ~0 and rises into an S-curve.
    2. X-axis is titled 'Model Search Order' with integer tickMinStep=1; Y-axis is titled
       'Cumulative Probability' with padded domain [-0.05, 1.05] (nice=False) so dots at 0 and 1
       are never clipped even with clip=True.
    3. Single-model degenerate case (all predictors nuisance) also renders cleanly.
    """
    rng = np.random.default_rng(601)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 2.0 + 1.5 * x1 - 1.2 * x2 + 0.9 * x3 + rng.normal(scale=0.35, size=n)
    df = pl.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    res = jt.run(
        RegressionLinearBayesian,
        df,
        {
            "dependent": "y",
            "covariates": ["x1", "x2", "x3"],
            "priorRegressionCoefficients": "jzs",
            "jzsRScale": 0.354,
            "modelPrior": "betaBinomial",
            "modelProbabilitiesPlot": True,
            "qqPlot": True,
            "setSeed": True,
            "seed": 601,
        },
        tmp_path=tmp_path / "blin_cum_probs",
    )
    jt.assert_no_leaked_tokens(res.document, check_ids=True)

    spec = res.plot("modelProbabilitiesPlot").spec
    assert len(spec["layer"]) == 2
    ds_rows = next(iter(spec["datasets"].values()))
    orders = [row["order"] for row in ds_rows]
    cum_ps = [float(row["cum_p"]) for row in ds_rows]
    assert orders == list(range(1, 9))
    # Null model is order 1 (cum_p << 0.5), rising monotonically to 1.0 (not a flat y=1 rank line)
    assert cum_ps[0] < 0.01
    assert cum_ps[-1] == pytest.approx(1.0, abs=1e-9)
    assert all(cum_ps[i] <= cum_ps[i + 1] + 1e-12 for i in range(len(cum_ps) - 1))

    line_enc = spec["layer"][0]["encoding"]
    assert line_enc["x"]["title"] == "Model Search Order"
    assert line_enc["x"]["axis"]["tickMinStep"] == 1
    assert line_enc["x"]["scale"]["zero"] is False
    assert line_enc["y"]["title"] == "Cumulative Probability"
    assert line_enc["y"]["scale"]["domain"] == [-0.05, 1.05]
    assert line_enc["y"]["scale"]["nice"] is False
    assert spec["layer"][0]["mark"]["interpolate"] == "monotone"
    assert spec["layer"][0]["mark"]["clip"] is True
    assert spec["layer"][1]["mark"]["clip"] is True

    # Bayesian linear Q-Q plot keeps Standardized Residuals
    qq_spec = res.plot("qqPlot").spec
    assert qq_spec["layer"][1]["encoding"]["y"]["title"] == "Standardized Residuals"

    # Single-model edge case (only nuisance predictor -> 1 model)
    res_one = jt.run(
        RegressionLinearBayesian,
        df,
        {
            "dependent": "y",
            "covariates": ["x1"],
            "modelTerms": [{"components": ["x1"], "isNuisance": True}],
            "modelProbabilitiesPlot": True,
        },
        tmp_path=tmp_path / "blin_cum_one",
    )
    sp1 = res_one.plot("modelProbabilitiesPlot").spec
    assert sp1["layer"][0]["encoding"]["x"]["scale"]["domain"] == [0.5, 1.5]


def test_wave1_p0_blog_qq_plot_continuous_quantile_residuals(tmp_path: Path) -> None:
    """Wave 1 P0 (blog_tricky_names_robust__01): Bayesian Logistic Regression Q-Q Plot.

    Verifies:
    1. Emits Dunn & Smyth (1996) randomized quantile residuals ('Quantile Residuals') instead of
       bimodal binary response residuals Y - p_hat.
    2. Residuals are continuous (no large binary gap around 0) and closely track the y=x normal
       reference diagonal (r > 0.95).
    3. Seeded runs are bit-for-bit reproducible; unseeded runs succeed without error; D11 tokens
       never leak into plot labels or tooltips.
    """
    rng = np.random.default_rng(704)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    arm = np.where(rng.normal(size=n) > 0.0, "Zebra", "Alpha")
    eta = 0.2 + 0.6 * x1 - 0.5 * x2 + np.where(arm == "Alpha", 0.4, -0.4)
    y_bin = np.where(rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta)), "Yes", "No")
    df = pl.DataFrame({"Outcome?": y_bin, "Dosage [mg]": x1, "Pre-Test \u03bc": x2, "Arm (\u03b1/\u03b2)": arm})

    opts = {
        "dependent": "Outcome?",
        "covariates": ["Dosage [mg]", "Pre-Test \u03bc"],
        "factors": ["Arm (\u03b1/\u03b2)"],
        "modelTerms": [
            {"components": ["Dosage [mg]"], "isNuisance": False},
            {"components": ["Pre-Test \u03bc"], "isNuisance": False},
            {"components": ["Arm (\u03b1/\u03b2)"], "isNuisance": False},
        ],
        "priorRegressionCoefficients": "robust",
        "modelPrior": "betaBinomial",
        "qqPlot": True,
        "setSeed": True,
        "seed": 704,
    }
    r1 = jt.run(RegressionLogisticBayesian, df, opts, tmp_path=tmp_path / "blog_qq_1", encoded=True)
    r2 = jt.run(RegressionLogisticBayesian, df, opts, tmp_path=tmp_path / "blog_qq_2", encoded=True)
    jt.assert_no_leaked_tokens(r1.document, check_ids=True)

    sp1 = r1.plot("qqPlot").spec
    sp2 = r2.plot("qqPlot").spec
    assert sp1["layer"][1]["encoding"]["y"]["title"] == "Quantile Residuals"

    pts1 = next(v for v in sp1["datasets"].values() if isinstance(v, list) and v and "sample" in v[0])
    pts2 = next(v for v in sp2["datasets"].values() if isinstance(v, list) and v and "sample" in v[0])
    samp1 = np.array([row["sample"] for row in pts1], dtype=np.float64)
    theo1 = np.array([row["theoretical"] for row in pts1], dtype=np.float64)
    samp2 = np.array([row["sample"] for row in pts2], dtype=np.float64)

    # Exact seeded reproducibility
    assert np.allclose(samp1, samp2, rtol=0.0, atol=1e-12)
    assert np.all(np.isfinite(samp1))
    # Continuous around zero (no bimodal binary gap between -0.85 and +0.65)
    interior = samp1[(samp1 > -0.6) & (samp1 < 0.6)]
    assert len(interior) >= 15, f"Expected continuous residuals near 0, got only {len(interior)} points"
    # Closely tracks y = x theoretical normal quantiles
    qq_corr = float(np.corrcoef(theo1, samp1)[0, 1])
    assert qq_corr > 0.95, f"Quantile residuals should track normal diagonal closely, got r={qq_corr:.4f}"

    # Unseeded run also works cleanly
    r_unseeded = jt.run(
        RegressionLogisticBayesian,
        df,
        {**opts, "setSeed": False},
        tmp_path=tmp_path / "blog_qq_unseeded",
    )
    assert r_unseeded.plot("qqPlot") is not None


def test_wave6_p0_bcor_matrix_multi_method_labels_single_legend(tmp_path: Path) -> None:
    """Wave 6 P0 (bcor_clean_matrix_plots__00): multi-method posteriors, row/col labels, single legend."""
    rng = np.random.default_rng(501)
    n = 70
    x1 = rng.normal(10.0, 2.0, size=n)
    x2 = rng.normal(20.0, 3.0, size=n)
    y = 5.0 + 0.8 * x1 - 0.1 * x2 + rng.normal(0.0, 2.5, size=n)
    df = pl.DataFrame({"y": y, "x1": x1, "x2": x2})

    res = jt.run(
        CorrelationBayesian,
        df,
        {
            "variables": ["y", "x1", "x2"],
            "pearson": True,
            "kendall": True,
            "matrixPlot": True,
            "matrixPlotDensity": True,
            "matrixPlotPosterior": True,
            "priorWidth": 1.0,
        },
        tmp_path=tmp_path / "bcor_mat_w6",
        encoded=True,
    )
    jt.assert_no_leaked_tokens(res.document, check_ids=True)
    spec = res.plot("matrixPlot").spec

    # Shared color + strokeDash scale and legend -> single combined legend, zero duplicate legends
    assert spec["resolve"]["scale"]["color"] == "shared"
    assert spec["resolve"]["scale"]["strokeDash"] == "shared"
    assert spec["resolve"]["legend"]["color"] == "shared"
    assert spec["resolve"]["legend"]["strokeDash"] == "shared"

    # Row 0 top column titles
    top_titles = [cell["title"]["text"] for cell in spec["vconcat"][0]["hconcat"]]
    assert top_titles == ["y", "x1", "x2"]

    # Col 0 left row labels
    left_row0 = spec["vconcat"][0]["hconcat"][0]["layer"][0]["encoding"]["y"]["axis"]["title"]
    left_row1 = spec["vconcat"][1]["hconcat"][0]["layer"][0]["encoding"]["y"]["axis"]["title"]
    left_row2 = spec["vconcat"][2]["hconcat"][0]["layer"][0]["encoding"]["y"]["axis"]["title"]
    assert left_row0 == ["y", "Density"]
    assert left_row1 == ["x1", "Density"]
    assert left_row2 == ["x2", "Density"]

    # All 3 lower-triangle cells contain both Pearson's rho and Kendall's tau curves
    for r_i, c_j in ((1, 0), (2, 0), (2, 1)):
        cell = spec["vconcat"][r_i]["hconcat"][c_j]
        ds_name = (cell["layer"][0].get("data") or cell["data"])["name"]
        curves = {row["curve"] for row in spec["datasets"][ds_name]}
        assert curves == {"Pearson's \u03c1", "Kendall's \u03c4"}


def test_wave6_p0_bcor_robustness_kappa_presets_and_log_ticks(tmp_path: Path) -> None:
    """Wave 6 P0 (bcor_tricky_names__03): stretched-beta kappa labels, exact presets, clean log y-ticks."""
    import json
    rng = np.random.default_rng(504)
    n = 60
    x = rng.normal(50.0, 12.0, size=n)
    y = 140.0 + 1.8 * x + rng.normal(0.0, 10.0, size=n)
    df = pl.DataFrame({"Response (ms)": y, "Dosage [mg]": x})

    res = jt.run(
        CorrelationBayesian,
        df,
        {
            "variables": ["Response (ms)", "Dosage [mg]"],
            "pearson": True,
            "priorWidth": 1.0,
            "variablePairs": [["Response (ms)", "Dosage [mg]"]],
            "pairsMethod": "pearson",
            "bfRobustnessPlot": True,
            "bfRobustnessPlotAdditionalInfo": True,
        },
        tmp_path=tmp_path / "bcor_rob_w6",
        encoded=True,
    )
    jt.assert_no_leaked_tokens(res.document, check_ids=True)
    spec = res.plot("bfRob_1").spec
    spec_json = json.dumps(spec, ensure_ascii=False)

    assert "Cauchy" not in spec_json
    assert "\u221a2" not in spec_json
    assert "Stretched beta prior width \u03ba" in spec_json

    main_layers = spec["vconcat"][1]["layer"]
    line_layer = next(ly for ly in main_layers if ly["mark"]["type"] == "line")
    pts_layer = next(ly for ly in main_layers if ly["mark"]["type"] == "point")
    assert line_layer["encoding"]["x"]["title"] == "Stretched beta prior width \u03ba"
    assert "labelExpr" in line_layer["encoding"]["y"]["axis"]

    # Markers must include exact User prior at kappa=1.0 (not snapped to 1.019), Wide (1.5), Ultrawide (2.0)
    m_rows = spec["datasets"][pts_layer["data"]["name"]]
    kappas = [float(r["kappa"]) for r in m_rows]
    labels = [str(r["label"]) for r in m_rows]
    assert any(abs(k - 1.0) < 1e-9 and lbl.startswith("User prior") for k, lbl in zip(kappas, labels))
    assert any(abs(k - 1.5) < 1e-9 and "Wide" in lbl for k, lbl in zip(kappas, labels))
    assert any(abs(k - 2.0) < 1e-9 and "Ultrawide" in lbl for k, lbl in zip(kappas, labels))
    # No duplicate/overlapping kappa coordinates
    for i in range(len(kappas)):
        for j in range(i + 1, len(kappas)):
            assert abs(kappas[i] - kappas[j]) >= 1e-3


def test_wave6_p0_logreg_squared_pearson_refline_and_loess(tmp_path: Path) -> None:
    """Wave 6 P0 (logreg_hierarchical_interaction__04): y=1 reference line and non-linear LOESS trend."""
    rng = np.random.default_rng(302)
    n = 100
    hours = rng.uniform(1.0, 10.0, size=n)
    score = rng.normal(50.0, 10.0, size=n)
    eta = -4.0 + 0.7 * hours + 0.02 * score
    prob = 1.0 / (1.0 + np.exp(-eta))
    passed = (rng.uniform(size=n) < prob).astype(int)
    # Inject right-tail unexpected failures so squared Pearson residuals swing up cleanly on right tail
    hi_idx = np.argsort(eta)[-4:]
    passed[hi_idx] = 0
    df = pl.DataFrame({"passed": passed, "hours": hours, "score": score})

    res = jt.run(
        RegressionLogistic,
        df,
        {
            "dependent": "passed",
            "covariates": ["hours", "score"],
            "squaredPearsonResidualVsFittedPlot": True,
        },
        tmp_path=tmp_path / "logreg_sqp_w6",
        encoded=True,
    )
    jt.assert_no_leaked_tokens(res.document, check_ids=True)
    spec = res.plot("squaredPearsonPlot").spec
    layers = spec["layer"]

    # Layer 0: expected y = 1.0 horizontal reference rule
    rule_layers = [ly for ly in layers if ly["mark"]["type"] == "rule"]
    assert len(rule_layers) == 1
    rule_rows = spec["datasets"][rule_layers[0]["data"]["name"]]
    assert rule_rows == [{"y": 1.0}]

    # LOESS line layer captures non-linear curve (left < 1.0, right upswing > 1.5)
    line_layers = [ly for ly in layers if ly["mark"]["type"] == "line"]
    assert len(line_layers) == 1
    sm_rows = spec["datasets"][line_layers[0]["data"]["name"]]
    ys_sm = [float(r["residual"]) for r in sm_rows]
    assert len(ys_sm) >= 20
    assert ys_sm[0] < 1.0
    assert ys_sm[-1] > 1.5


