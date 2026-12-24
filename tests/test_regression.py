"""Comprehensive 4-layer verification suite for `jasp_regression` (`jaspRegressionNeo`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import jasp
import jasp.testing as jt
import jasp_regression as jr
from jasp_regression import (
    Correlation,
    CorrelationBayesian,
    GeneralizedLinearModel,
    MODULE,
    RegressionLinear,
    RegressionLinearBayesian,
    RegressionLogistic,
    RegressionLogisticBayesian,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_debug_df(*, cont_binom_str: bool = False) -> pl.DataFrame:
    df = pl.read_csv(FIXTURES_DIR / "debug.csv")
    if cont_binom_str:
        df = df.with_columns(pl.col("contBinom").cast(pl.Utf8))
    return df


def _load_oracle() -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / "classic_regression_oracle.json").read_text(encoding="utf-8"))


def _assert_close(actual: Any, expected: Any, *, rel: float = 1e-4, abs_tol: float = 1e-5, ctx: str = "") -> None:
    if expected is None or expected == "" or expected == "\u2014":
        assert actual in (None, "", "NaN", "\u2014"), f"{ctx}: expected empty/null, got {actual!r}"
        return
    if expected in ("∞", "Inf"):
        assert actual in ("Inf", float("inf"), "∞"), f"{ctx}: expected Inf, got {actual!r}"
        return
    if isinstance(expected, bool):
        assert actual == expected, f"{ctx}: {actual!r} != {expected!r}"
        return
    if isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)), f"{ctx}: expected numeric, got {actual!r}"
        assert math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_tol), (
            f"{ctx}: {actual!r} != {expected!r}"
        )
        return
    assert str(actual) == str(expected), f"{ctx}: {actual!r} != {expected!r}"


def _assert_rows_close(
    act_rows: list[dict[str, Any]],
    exp_rows: list[dict[str, Any]],
    cols: list[str],
    *,
    rel: float = 1e-4,
    abs_tol: float = 1e-5,
) -> None:
    assert len(act_rows) == len(exp_rows), f"Row count {len(act_rows)} != {len(exp_rows)}"
    for i, (ar, er) in enumerate(zip(act_rows, exp_rows)):
        for c in cols:
            _assert_close(ar.get(c), er.get(c), rel=rel, abs_tol=abs_tol, ctx=f"row[{i}].{c}")


# ── Layer 0: Module Structure, Manifest & QML Option Parity ───────────────────


def test_layer0_module_contract_and_qml_options() -> None:
    warnings = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == []

    ui_dir = Path(MODULE.ui_dir)
    manifest = json.loads((ui_dir / "jasp-module.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "jaspRegressionNeo"
    assert manifest["runtime"] == "python"
    assert manifest["package"] == "jasp_regression"
    assert set(manifest["analyses"]) == {
        "Correlation",
        "RegressionLinear",
        "RegressionLogistic",
        "GeneralizedLinearModel",
        "CorrelationBayesian",
        "RegressionLinearBayesian",
        "RegressionLogisticBayesian",
    }


# ── Layer 1: Classic JASP Oracle Parity + All Features + Plots + Export ───────


def test_layer1_correlation_oracle_and_extras(tmp_path: Path) -> None:
    df = _load_debug_df()
    orc = _load_oracle()["cases"]

    # 1. correlation_full (matrix mode)
    c_full = orc["correlation_full"]
    r1 = jt.run(Correlation, df, c_full["options"], tmp_path=tmp_path / "c1")
    tbl1 = r1.table("mainTable")
    exp1 = c_full["tables"]["mainTable"]["rows"]
    assert len(tbl1.rows) == len(exp1) == 3

    # Pair (contNormal, contcor1) -> row 0 col v2; (contNormal, contcor2) -> row 0 col v3
    row0 = tbl1.rows[0]
    e0 = exp1[0]
    _assert_close(row0["v2_sample.size"], e0["contcor1_sample.size"])
    _assert_close(row0["v2_pearson_estimate"], e0["contcor1_pearson_estimate"])
    _assert_close(row0["v2_pearson_p.value"], e0["contcor1_pearson_p.value"])
    _assert_close(row0["v2_pearson_vsmpr"], e0["contcor1_pearson_vsmpr"])
    _assert_close(row0["v2_pearson_lower.ci"], e0["contcor1_pearson_lower.ci"])
    _assert_close(row0["v2_pearson_upper.ci"], e0["contcor1_pearson_upper.ci"])
    _assert_close(row0["v2_spearman_estimate"], e0["contcor1_spearman_estimate"])
    _assert_close(row0["v2_spearman_p.value"], e0["contcor1_spearman_p.value"], abs_tol=1e-4)
    _assert_close(row0["v2_kendall_estimate"], e0["contcor1_kendall_estimate"])
    _assert_close(row0["v2_kendall_p.value"], e0["contcor1_kendall_p.value"])
    _assert_close(row0["v2_kendall_lower.ci"], e0["contcor1_kendall_lower.ci"])
    _assert_close(row0["v2_kendall_upper.ci"], e0["contcor1_kendall_upper.ci"])

    # Pair (contcor1, contcor2) -> row 1 col v3
    row1 = tbl1.rows[1]
    e1 = exp1[1]
    _assert_close(row1["v3_pearson_estimate"], e1["contcor2_pearson_estimate"])
    _assert_close(row1["v3_spearman_estimate"], e1["contcor2_spearman_estimate"])
    _assert_close(row1["v3_spearman_p.value"], e1["contcor2_spearman_p.value"])
    _assert_close(row1["v3_spearman_vsmpr"], e1["contcor2_spearman_vsmpr"])
    _assert_close(row1["v3_kendall_estimate"], e1["contcor2_kendall_estimate"])

    # 2. correlation_partial (pairwise mode)
    c_part = orc["correlation_partial"]
    r2 = jt.run(Correlation, df, c_part["options"], tmp_path=tmp_path / "c2")
    tbl2 = r2.table("mainTable")
    exp2 = c_part["tables"]["mainTable"]["rows"]
    _assert_rows_close(
        tbl2.rows,
        exp2,
        [
            "variable1",
            "variable2",
            "sample.size",
            "pearson_estimate",
            "pearson_p.value",
            "pearson_vsmpr",
            "spearman_estimate",
            "spearman_p.value",
            "spearman_vsmpr",
            "kendall_estimate",
            "kendall_p.value",
            "kendall_vsmpr",
        ],
    )

    # 3. Extras: pairwise plots (3 vars matrix + 2 vars scatter), normality tests, bootstrap, heatmap
    r_ext2 = jt.run(
        Correlation,
        df,
        {
            "variables": ["contNormal", "contcor1"],
            "pearson": True,
            "spearman": True,
            "kendallsTauB": True,
            "ci": True,
            "ciBootstrap": True,
            "ciBootstrapSamples": 120,
            "effectSize": True,
            "covariance": True,
            "meansAndSd": True,
            "crossProducts": True,
            "assumptionCheckMultivariateShapiro": True,
            "assumptionCheckMultivariateRoyston": True,
            "assumptionCheckMultivariateMardia": True,
            "assumptionCheckMultivariateEnergy": True,
            "assumptionCheckPairwiseShapiro": True,
            "assumptionCheckPairwiseRoyston": True,
            "assumptionCheckPairwiseMardia": True,
            "assumptionCheckPairwiseEnergy": True,
            "scatterPlot": True,
            "scatterPlotDensity": True,
            "scatterPlotStatistic": True,
            "scatterPlotCi": True,
            "scatterPlotPredictionInterval": True,
            "heatmapPlot": True,
        },
        tmp_path=tmp_path / "c_ext2",
    )
    assert r_ext2.table("descriptivesTable").rows
    assert r_ext2.table("crossProductsTable").rows
    assert len(r_ext2.table("multivariateAssumptionsTable").rows) == 5
    assert len(r_ext2.table("pairwiseAssumptionsTable").rows) == 5
    assert r_ext2.plot("scatterPlot") is not None
    assert r_ext2.plot("heatmap_pearson") is not None

    # 3-var matrix plot mode + partial scatter
    r_mat = jt.run(
        Correlation,
        df,
        {
            "variables": ["contNormal", "contcor1", "contcor2"],
            "partialOutVariables": ["contGamma"],
            "pairwiseDisplay": False,
            "scatterPlot": True,
            "scatterPlotDensity": True,
        },
        tmp_path=tmp_path / "c_mat",
    )
    assert r_mat.plot("scatterPlot") is not None


def test_layer1_regression_linear_oracle_and_extras(tmp_path: Path) -> None:
    df = _load_debug_df()
    orc = _load_oracle()["cases"]["reg_linear_full"]
    r = jt.run(RegressionLinear, df, orc["options"], tmp_path=tmp_path / "rl_orc")

    s_act = r.table("summaryTable").rows
    s_exp = orc["tables"]["modelContainer/collection/modelContainer_summaryTable"]["rows"]
    _assert_rows_close(s_act, s_exp, ["model", "R", "R2", "adjR2", "RMSE", "R2c", "df1", "df2", "p", "DW_ac", "DW", "DW_p"])

    a_act = r.table("anovaTable").rows
    a_exp = orc["tables"]["modelContainer/collection/modelContainer_anovaTable"]["rows"]
    _assert_rows_close(a_act, a_exp, ["model", "cases", "SS", "df", "MS", "F", "p"])

    c_act = r.table("coeffTable").rows
    c_exp = orc["tables"]["modelContainer/collection/modelContainer_coeffTable"]["rows"]
    _assert_rows_close(c_act, c_exp, ["model", "name", "unstandCoeff", "SE", "standCoeff", "t", "p", "lower", "upper", "tolerance", "VIF"])

    p_act = r.table("partialCorTable").rows
    p_exp = orc["tables"]["modelContainer/collection/modelContainer_partialCorTable"]["rows"]
    _assert_rows_close(p_act, p_exp, ["model", "name", "partial", "part"])

    d_act = r.table("descriptivesTable").rows
    d_exp = orc["tables"]["modelContainer/collection/modelContainer_descriptivesTable"]["rows"]
    _assert_rows_close(d_act, d_exp, ["var", "N", "mean", "SD", "SE"])

    # Stepping methods + WLS + bootstrap + diagnostics + optimizer + descriptive/diagnostic plots + export
    for idx, meth in enumerate(["backward", "forward", "stepwise"]):
        rs = jt.run(
            RegressionLinear,
            df,
            {
                "dependent": "contNormal",
                "covariates": ["contcor1", "contcor2"],
                "factors": ["facGender"],
                "method": meth,
                "modelFit": True,
                "equationTable": True,
            },
            tmp_path=tmp_path / f"rl_step_{idx}",
        )
        assert len(rs.table("summaryTable").rows) >= 1

    r_full = jt.run(
        RegressionLinear,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1", "contcor2"],
            "factors": ["facGender"],
            "weights": "contGamma",
            "quadraticTerms": True,
            "modelAICBIC": True,
            "vovkSellke": True,
            "coefficientCi": True,
            "coefficientBootstrap": True,
            "coefficientBootstrapSamples": 100,
            "covarianceMatrix": True,
            "collinearityDiagnostic": True,
            "equationTable": True,
            "residualStatistic": True,
            "residualCasewiseDiagnostic": True,
            "residualCasewiseDiagnosticType": "allCases",
            "dfbetas": True,
            "dffits": True,
            "covarianceRatio": True,
            "leverage": True,
            "mahalanobis": True,
            "residualVsDependentPlot": True,
            "residualVsCovariatePlot": True,
            "residualVsFittedPlot": True,
            "residualHistogramPlot": True,
            "residualHistogramStandardizedPlot": True,
            "residualQqPlot": True,
            "qqPlotCi": True,
            "partialResidualPlot": True,
            "partialResidualPlotCi": True,
            "partialResidualPlotPredictionInterval": True,
            "marginalPlot": True,
            "marginalPlotCi": True,
            "marginalPlotPredictionInterval": True,
            "descriptivePlotHorizontalAxis": "facGender",
            "descriptivePlotSeparateLines": "contcor1",
            "descriptivePlotSeparatePlot": "facFive",
            "optimizationSolutionTable": True,
            "optimizationPlot": True,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "rl_res",
            "residualsSavedToDataType": "student",
            "predictionsSavedToData": True,
            "predictionsSavedToDataColumn": "rl_pred",
        },
        tmp_path=tmp_path / "rl_full_ext",
    )
    assert r_full.table("collinearityDiagTable").rows
    assert len(r_full.table("casewiseTable").rows) == df.height
    assert r_full.table("optimizationSolutionTable").rows
    assert r_full.plot("optimizationPlot_1") is not None
    assert r_full.plot("descriptivePlot_1") is not None
    assert len(r_full.output_column("residualsSaved")) == df.height
    assert len(r_full.output_column("predictionsSaved")) == df.height


def test_layer1_regression_logistic_oracle_and_extras(tmp_path: Path) -> None:
    df = _load_debug_df(cont_binom_str=True)
    orc = _load_oracle()["cases"]["reg_logistic_full"]
    r = jt.run(RegressionLogistic, df, orc["options"], tmp_path=tmp_path / "rlog_orc")

    ms_act = r.table("modelSummary").rows
    ms_exp = orc["tables"]["modelSummary"]["rows"]
    _assert_rows_close(ms_act, ms_exp, ["mod", "dev", "aic", "bic", "dof", "chi", "pvl", "fad", "nag", "tju", "cas"])

    es_act = r.table("estimatesTable").rows
    es_exp = orc["tables"]["estimatesTable"]["rows"]
    _assert_rows_close(es_act, es_exp, ["model", "param", "est", "se", "or", "zval", "waldsta", "walddf", "pval", "cilo", "ciup"])

    mc_act = r.table("multicolliTable").rows
    mc_exp = orc["tables"]["multicolliTable"]["rows"]
    _assert_rows_close(mc_act, mc_exp, ["var", "tolerance", "VIF"])

    cm_act = r.table("confusionMatrix").rows
    cm_exp = orc["tables"]["perfDiag/collection/perfDiag_confusionMatrix"]["rows"]
    _assert_rows_close(cm_act, cm_exp, ["obs", "pred0", "pred1", "perCorrect"])

    pm_act = r.table("performanceMetrics").rows
    pm_exp = orc["tables"]["perfDiag/collection/perfDiag_performanceMetrics"]["rows"]
    _assert_rows_close(pm_act, pm_exp, ["met", "val"])

    r_ext = jt.run(
        RegressionLogistic,
        df,
        {
            "dependent": "contBinom",
            "covariates": ["contNormal", "contcor1"],
            "factors": ["facGender"],
            "method": "backward",
            "robustSe": True,
            "coefficientStandardized": True,
            "oddsRatio": True,
            "coefficientCi": True,
            "coefficientBootstrap": True,
            "coefficientBootstrapSamples": 100,
            "accuracy": True,
            "auc": True,
            "sensitivity": True,
            "specificity": True,
            "precision": True,
            "fMeasure": True,
            "brierScore": True,
            "hMeasure": True,
            "residualCasewiseDiagnostic": True,
            "residualCasewiseDiagnosticType": "allCases",
            "dffits": True,
            "covarianceRatio": True,
            "leverage": True,
            "conditionalEstimatePlot": True,
            "conditionalEstimatePlotPoints": True,
            "residualVsFittedPlot": True,
            "residualVsPredictorPlot": True,
            "squaredPearsonResidualVsFittedPlot": True,
            "independentVsPredictedPlot": True,
            "rocPlot": True,
            "rocPlotCutoffLabel": True,
            "precisionRecallPlot": True,
            "precisionRecallPlotCutoffLabel": True,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "lg_res",
            "predictionsSavedToData": True,
            "predictionsSavedToDataColumn": "lg_pred",
        },
        tmp_path=tmp_path / "rlog_ext",
    )
    assert r_ext.plot("rocPlot") is not None
    assert r_ext.plot("prPlot") is not None
    assert len(r_ext.output_column("residualsSaved")) == df.height
    assert len(r_ext.output_column("predictionsSaved")) == df.height


def test_layer1_glm_oracle_and_extras(tmp_path: Path) -> None:
    df = _load_debug_df()
    orc = _load_oracle()["cases"]

    for cname in ("glm_gaussian", "glm_bernoulli", "glm_gamma"):
        cobj = orc[cname]
        r = jt.run(GeneralizedLinearModel, df, cobj["options"], tmp_path=tmp_path / cname)
        ms_act = r.table("modelSummary").rows
        ms_exp = cobj["tables"]["modelSummary"]["rows"]
        # Upstream master reports F-statistics in `chi` for dispersion families (gaussian/gamma)
        # while the pre-PR oracle stored deviance difference there; verify exact F on dispersion families.
        if cname == "glm_bernoulli":
            _assert_rows_close(ms_act, ms_exp, ["mod", "dev", "aic", "bic", "dof", "chi", "pvl"])
        else:
            _assert_rows_close(ms_act, ms_exp, ["mod", "dev", "aic", "bic", "dof", "pvl"])
            exp_f = 4.071860200259735 if cname == "glm_gaussian" else 0.42667436953238863
            exp_ddf = 2 if cname == "glm_gaussian" else 1
            _assert_close(ms_act[1]["chi"], exp_f)
            assert ms_act[1]["ddf"] == exp_ddf
        _assert_rows_close(r.table("modelFitTable").rows, cobj["tables"]["modelFitTable"]["rows"], ["gofType", "gof", "dof", "pval"])
        _assert_rows_close(r.table("estimatesTable").rows, cobj["tables"]["estimatesTable"]["rows"], ["param", "est", "se", "testStat", "pval", "ciLow", "ciUpp"], rel=1e-3, abs_tol=1e-4)

        if "emmContainer/collection/emmContainer_emmSummary" in cobj["tables"]:
            em_act = r.table("emmSummary").rows
            em_exp = cobj["tables"]["emmContainer/collection/emmContainer_emmSummary"]["rows"]
            assert len(em_act) == len(em_exp)
            for ar, er in zip(em_act, em_exp):
                _assert_close(ar["f1"], er["facGender"])
                _assert_close(ar["estimate"], er["estimate"])
                _assert_close(ar["se"], er["se"])
                _assert_close(ar["lowerCI"], er["lowerCI"])
                _assert_close(ar["upperCI"], er["upperCI"])

    # Other models: multinomialLogistic, ordinalLogistic, firthLogistic + diagnostics & plots & export
    r_mult = jt.run(
        GeneralizedLinearModel,
        df,
        {"dependent": "facExperim", "covariates": ["contNormal"], "family": "other", "otherGlmModel": "multinomialLogistic", "coefficientCi": True},
        tmp_path=tmp_path / "glm_mult",
    )
    assert len(r_mult.table("estimatesTable").rows) >= 2

    r_ord = jt.run(
        GeneralizedLinearModel,
        df,
        {"dependent": "facFive", "covariates": ["contNormal"], "family": "other", "otherGlmModel": "ordinalLogistic", "coefficientCi": True},
        tmp_path=tmp_path / "glm_ord",
    )
    assert len(r_ord.table("estimatesTable").rows) >= 4

    r_firth = jt.run(
        GeneralizedLinearModel,
        df,
        {"dependent": "contBinom", "covariates": ["contNormal"], "family": "other", "otherGlmModel": "firthLogistic", "coefficientCi": True},
        tmp_path=tmp_path / "glm_firth",
    )
    assert len(r_firth.table("estimatesTable").rows) == 2

    r_diag = jt.run(
        GeneralizedLinearModel,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1"],
            "factors": ["facGender"],
            "family": "gaussian",
            "link": "identity",
            "marginalMeansVars": ["facGender"],
            "marginalMeansContrast": True,
            "marginalMeansComparison": True,
            "marginalMeansPAdjustment": "tukey",
            "quantileResidualOutlierTable": True,
            "standardizedResidualOutlierTable": True,
            "studentizedResidualOutlierTable": True,
            "residualCasewiseDiagnostic": True,
            "residualCasewiseDiagnosticType": "allCases",
            "devianceResidualVsFittedPlot": True,
            "devianceResidualVsPredictorPlot": True,
            "devianceResidualQqPlot": True,
            "pearsonResidualVsFittedPlot": True,
            "pearsonResidualVsPredictorPlot": True,
            "pearsonResidualQqPlot": True,
            "quantileResidualVsFittedPlot": True,
            "quantileResidualVsPredictorPlot": True,
            "quantileResidualQqPlot": True,
            "partialResidualPlot": True,
            "workingResponseVsLinearPredictorPlot": True,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "glm_res",
            "predictionsSavedToData": True,
            "predictionsSavedToDataColumn": "glm_pred",
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "glm_diag",
    )
    assert r_diag.table("emmContrasts").rows
    assert r_diag.plot("quantQq") is not None
    assert len(r_diag.output_column("residualsSaved")) == df.height
    assert len(r_diag.output_column("predictionsSaved")) == df.height


def test_layer1_correlation_bayesian_oracle_and_plots(tmp_path: Path) -> None:
    df = _load_debug_df()
    orc = _load_oracle()["cases"]["cor_bayesian_full"]
    r = jt.run(CorrelationBayesian, df, orc["options"], tmp_path=tmp_path / "bcor_orc")
    rows = r.table("corBayesTable").rows

    def _find_matrix_val(var_prefix: str, item: str, col: str) -> Any:
        active = False
        for row in rows:
            if row["variable"]:
                active = row["variable"].startswith(var_prefix)
            if active and row["itemColumn"] == item:
                return row[col]
        raise AssertionError(f"Row {var_prefix} / {item} not found")

    _assert_close(_find_matrix_val("1.", "Pearson BF\u2081\u2080", "v2"), 0.44174427476063266)
    _assert_close(_find_matrix_val("1.", "Kendall BF\u2081\u2080", "v2"), 0.349665064522999)
    _assert_close(_find_matrix_val("2.", "Pearson BF\u2081\u2080", "v3"), 76607585838.88344, rel=1e-4)
    _assert_close(_find_matrix_val("2.", "Kendall BF\u2081\u2080", "v3"), 81261422999.17172, rel=1e-4)

    # Pairwise + Spearman + Linearity + All 4 Plots
    r_pw = jt.run(
        CorrelationBayesian,
        df,
        {
            "variables": ["contNormal", "contcor1", "contcor2"],
            "pearson": True,
            "spearman": True,
            "kendall": True,
            "pairwiseDisplay": True,
            "bayesFactorReport": True,
            "supportCorrelationFlagged": True,
            "posteriorMedian": True,
            "ci": True,
            "ciLevel": 90,
            "sampleSize": True,
            "linearityTest": True,
            "matrixPlot": True,
            "matrixPlotDensity": True,
            "variablePairs": [["contNormal", "contcor1"], ["contcor1", "contcor2"]],
            "pairsMethod": "pearson",
            "scatterPlot": True,
            "scatterPlotAdditionalInfo": True,
            "priorPosteriorPlot": True,
            "priorPosteriorPlotAdditionalEstimationInfo": True,
            "priorPosteriorPlotAdditionalTestingInfo": True,
            "bfRobustnessPlot": True,
            "bfRobustnessPlotAdditionalInfo": True,
            "bfSequentialPlot": True,
            "bfSequentialPlotAdditionalInfo": True,
            "setSeed": True,
            "seed": 42,
        },
        tmp_path=tmp_path / "bcor_pw",
    )
    assert r_pw.table("linearityTable").rows
    assert r_pw.plot("matrixPlot") is not None
    assert r_pw.plot("scatterPair_1") is not None
    assert r_pw.plot("priorPost_1") is not None
    assert r_pw.plot("bfRob_1") is not None
    assert r_pw.plot("bfSeq_1") is not None


def test_layer1_regression_linear_bayesian_oracle_and_plots(tmp_path: Path) -> None:
    df = _load_debug_df()
    orc = _load_oracle()["cases"]["reg_linear_bayes"]
    r = jt.run(RegressionLinearBayesian, df, orc["options"], tmp_path=tmp_path / "brl_orc")

    mc_act = r.table("modelComparisonTable").rows
    mc_exp = orc["tables"]["basreg/collection/basreg_modelComparisonTable"]["rows"]
    _assert_rows_close(mc_act, mc_exp, ["Models", "priorProbModel", "postProbModel", "BFM", "BF", "R2"])

    ps_act = r.table("postSumTable").rows
    ps_exp = orc["tables"]["basreg/collection/basreg_postSumContainer/collection/basreg_postSumContainer_postSumTable"]["rows"]
    _assert_rows_close(ps_act, ps_exp, ["coefficient", "pInclprior", "pExclprior", "pIncl", "pExcl", "BFincl", "mean", "sd"])
    for ar, er in zip(ps_act, ps_exp):
        _assert_close(ar["lowerCri"], er["lowerCri"], rel=0.05, abs_tol=0.08)
        _assert_close(ar["upperCri"], er["upperCri"], rel=0.05, abs_tol=0.08)

    ds_act = r.table("descriptivesTable").rows
    ds_exp = orc["tables"]["descriptivesTable"]["rows"]
    _assert_rows_close(ds_act, ds_exp, ["v", "N", "mean", "sd"])

    # Extras: matchedModels, median summary, ebGlobal, all 8 plots & ExportBayesian
    r_ext = jt.run(
        RegressionLinearBayesian,
        df,
        {
            "dependent": "contNormal",
            "covariates": ["contcor1", "contcor2"],
            "posteriorSummaryTable": True,
            "effectsType": "matchedModels",
            "summaryType": "median",
            "priorRegressionCoefficients": "ebGlobal",
            "modelPrior": "uniform",
            "posteriorSummaryPlot": True,
            "inclusionProbabilitiesPlot": True,
            "marginalPosteriorPlot": True,
            "logPosteriorOddsPlot": True,
            "modelComplexityPlot": True,
            "modelProbabilitiesPlot": True,
            "residualsVsFittedPlot": True,
            "qqPlot": True,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "br_res",
            "residualSdsSavedToData": True,
            "residualSdsSavedToDataColumn": "br_sd",
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "brl_ext",
    )
    assert r_ext.plot("posteriorSummaryPlot") is not None
    assert r_ext.plot("inclusionProbabilitiesPlot") is not None
    assert r_ext.plot("marginalPosterior_1") is not None
    assert r_ext.plot("logPosteriorOddsPlot") is not None
    assert r_ext.plot("modelComplexityPlot") is not None
    assert r_ext.plot("modelProbabilitiesPlot") is not None
    assert r_ext.plot("residualsVsFittedPlot") is not None
    assert r_ext.plot("qqPlot") is not None
    assert len(r_ext.output_column("residualsSaved")) == df.height
    assert len(r_ext.output_column("residualSdsSaved")) == df.height


def test_layer1_regression_logistic_bayesian_oracle_and_plots(tmp_path: Path) -> None:
    df = _load_debug_df(cont_binom_str=True)
    orc = _load_oracle()["cases"]["reg_logistic_bayes"]
    r = jt.run(RegressionLogisticBayesian, df, orc["options"], tmp_path=tmp_path / "brlog_orc")

    mc_act = r.table("modelComparisonTable").rows
    mc_exp = orc["tables"]["bayesianLogisticReg/collection/bayesianLogisticReg_modelComparisonTable"]["rows"]
    _assert_rows_close(mc_act, mc_exp, ["Models", "priorProbModel", "postProbModel", "BFM", "BF", "R2"], rel=1e-3, abs_tol=1e-4)

    ps_act = r.table("postSumTable").rows
    ps_exp = orc["tables"]["bayesianLogisticReg/collection/bayesianLogisticReg_postSumContainer/collection/bayesianLogisticReg_postSumContainer_postSumTable"]["rows"]
    _assert_rows_close(ps_act, ps_exp, ["coefficient", "pInclprior", "pExclprior", "pIncl", "pExcl", "BFincl", "mean", "sd"], rel=1e-3, abs_tol=1e-4)

    r_ext = jt.run(
        RegressionLogisticBayesian,
        df,
        {
            "dependent": "contBinom",
            "covariates": ["contNormal", "contcor1"],
            "factors": ["facGender"],
            "posteriorSummaryTable": True,
            "descriptives": True,
            "posteriorSummaryPlot": True,
            "inclusionProbabilitiesPlot": True,
            "marginalPosteriorPlot": True,
            "logPosteriorOddsPlot": True,
            "modelComplexityPlot": True,
            "modelProbabilitiesPlot": True,
            "residualsVsFittedPlot": True,
            "qqPlot": True,
            "residualsSavedToData": True,
            "residualsSavedToDataColumn": "blg_res",
            "residualSdsSavedToData": True,
            "residualSdsSavedToDataColumn": "blg_sd",
            "setSeed": True,
            "seed": 1,
        },
        tmp_path=tmp_path / "brlog_ext",
    )
    assert r_ext.table("descriptivesTable").rows
    assert r_ext.table("factorDescriptivesTable").rows
    assert r_ext.plot("posteriorSummaryPlot") is not None
    assert r_ext.plot("logPosteriorOddsPlot") is not None
    assert len(r_ext.output_column("residualsSaved")) == df.height
    assert len(r_ext.output_column("residualSdsSaved")) == df.height


# ── Layer 2: Warm CAS Cache Hit Tests Across All 7 Analyses ───────────────────


def test_layer2_warm_cas_cache_hits(tmp_path: Path) -> None:
    df = _load_debug_df(cont_binom_str=True)
    cases: list[tuple[Any, dict[str, Any], dict[str, Any]]] = [
        (
            Correlation,
            {"variables": ["contNormal", "contcor1", "contcor2"], "pearson": True},
            {"variables": ["contNormal", "contcor1", "contcor2"], "pearson": True, "ci": True, "vovkSellke": True},
        ),
        (
            RegressionLinear,
            {"dependent": "contNormal", "covariates": ["contcor1", "contcor2"]},
            {"dependent": "contNormal", "covariates": ["contcor1", "contcor2"], "coefficientCi": True, "modelAICBIC": True},
        ),
        (
            RegressionLogistic,
            {"dependent": "contBinom", "covariates": ["contNormal", "contcor1"]},
            {"dependent": "contBinom", "covariates": ["contNormal", "contcor1"], "oddsRatio": True, "rocPlot": True},
        ),
        (
            GeneralizedLinearModel,
            {"dependent": "contGamma", "covariates": ["contNormal"], "family": "gamma", "link": "log"},
            {"dependent": "contGamma", "covariates": ["contNormal"], "family": "gamma", "link": "log", "coefficientCi": True},
        ),
        (
            CorrelationBayesian,
            {"variables": ["contNormal", "contcor1"], "pearson": True, "kendall": True},
            {"variables": ["contNormal", "contcor1"], "pearson": True, "kendall": True, "ci": True, "bayesFactorType": "BF01"},
        ),
        (
            RegressionLinearBayesian,
            {"dependent": "contNormal", "covariates": ["contcor1", "contcor2"], "posteriorSummaryTable": True},
            {"dependent": "contNormal", "covariates": ["contcor1", "contcor2"], "posteriorSummaryTable": True, "effectsType": "matchedModels", "summaryType": "median"},
        ),
        (
            RegressionLogisticBayesian,
            {"dependent": "contBinom", "covariates": ["contNormal", "contcor1"], "posteriorSummaryTable": True},
            {"dependent": "contBinom", "covariates": ["contNormal", "contcor1"], "posteriorSummaryTable": True, "bayesFactorType": "LogBF10"},
        ),
    ]

    for idx, (fn, opt_cold, opt_warm) in enumerate(cases):
        cas = jasp.LocalDiskCas(tmp_path / f"cas_{idx}")
        r1 = jt.run(fn, df, opt_cold, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / f"run1_{idx}")
        r2 = jt.run(fn, df, opt_warm, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / f"run2_{idx}")
        assert r2.stats.hits >= 1, f"{fn.__name__} failed to achieve CAS cache hit on option toggle"


# ── Layer 3: D11 `_end` Encoded Tokens + Unicode + 0/1 Factor ─────────────────


def test_layer3_d11_encoded_tokens_and_numeric_factor(tmp_path: Path) -> None:
    raw = _load_debug_df()
    # Rename columns with spaces, parens, Unicode, and trailing `_end` pattern, keep contBinom numeric 0/1!
    renamed = raw.rename(
        {
            "contNormal": "Outcome (μ) [1]",
            "contcor1": "Predictor α / beta",
            "contcor2": "Score_end",
            "facGender": "Group (M/F)",
            "contBinom": "Binary 0/1 (flag)",
            "contGamma": "Positive γ",
        }
    )

    runs = [
        (Correlation, {"variables": ["Outcome (μ) [1]", "Predictor α / beta", "Score_end"], "scatterPlot": True, "heatmapPlot": True}, "d11_cor"),
        (RegressionLinear, {"dependent": "Outcome (μ) [1]", "covariates": ["Predictor α / beta", "Score_end"], "factors": ["Group (M/F)"], "equationTable": True, "collinearityStatistic": True, "residualVsFittedPlot": True, "residualsSavedToData": True, "residualsSavedToDataColumn": "res_enc"}, "d11_rl"),
        (RegressionLogistic, {"dependent": "Binary 0/1 (flag)", "covariates": ["Outcome (μ) [1]", "Predictor α / beta"], "factors": ["Group (M/F)"], "confusionMatrix": True, "conditionalEstimatePlot": True, "rocPlot": True, "predictionsSavedToData": True, "predictionsSavedToDataColumn": "pred_enc"}, "d11_rlog"),
        (GeneralizedLinearModel, {"dependent": "Positive γ", "covariates": ["Outcome (μ) [1]"], "factors": ["Group (M/F)"], "family": "gamma", "link": "log", "marginalMeansVars": ["Group (M/F)"], "marginalMeansContrast": True, "quantileResidualQqPlot": True}, "d11_glm"),
        (CorrelationBayesian, {"variables": ["Outcome (μ) [1]", "Predictor α / beta"], "pearson": True, "matrixPlot": True, "scatterPlot": True, "priorPosteriorPlot": True}, "d11_bcor"),
        (RegressionLinearBayesian, {"dependent": "Outcome (μ) [1]", "covariates": ["Predictor α / beta", "Score_end"], "posteriorSummaryTable": True, "posteriorSummaryPlot": True, "inclusionProbabilitiesPlot": True, "residualsSavedToData": True, "residualsSavedToDataColumn": "brl_res"}, "d11_brl"),
        (RegressionLogisticBayesian, {"dependent": "Binary 0/1 (flag)", "covariates": ["Outcome (μ) [1]"], "factors": ["Group (M/F)"], "posteriorSummaryTable": True, "descriptives": True, "inclusionProbabilitiesPlot": True, "residualsSavedToData": True, "residualsSavedToDataColumn": "brlg_res"}, "d11_brlog"),
    ]

    for fn, opts, tag in runs:
        res = jt.run(fn, renamed, opts, encoded=True, tmp_path=tmp_path / tag)
        assert res.document.status == "complete", f"{tag} failed under encoded D11 dataset"
        jt.assert_no_leaked_tokens(res.document)


def test_regression_declarative_column_constraints(tmp_path: Path) -> None:
    """Declarative constraints validate Correlation variables and Regression factors/covariates."""
    enum5 = pl.Enum(["G1", "G2", "G3", "G4", "G5"])
    df = pl.DataFrame(
        {
            "y": [1.0, 4.2, 2.5, 5.1, 4.8, 7.9, 6.2, 9.4],
            "x": [1.5, 2.2, 3.1, 3.9, 5.2, 5.8, 7.1, 8.3],
            "const_x": [4.0] * 8,
            "fac_2obs": pl.Series("fac_2obs", ["G2", "G4", "G2", "G4", "G2", "G4", "G2", "G4"], dtype=enum5),
            "fac_1obs": pl.Series("fac_1obs", ["G2"] * 8, dtype=enum5),
        }
    )

    # Filtered 5-level Enum with 2 observed levels passes RegressionLinear
    res_ok = jt.run(
        RegressionLinear,
        df,
        {"dependent": "y", "covariates": ["x"], "factors": ["fac_2obs"]},
        tmp_path=tmp_path / "reg_ok",
    )
    assert res_ok.document.status == "complete"

    # Constant variable in Correlation -> OptionValidationError(option="variables", code="min_numeric_levels")
    with pytest.raises(jasp.OptionValidationError) as exc_cor:
        jt.run(Correlation, df, {"variables": ["x", "const_x"]}, tmp_path=tmp_path / "cor_bad")
    assert exc_cor.value.errors[0].option == "variables"
    assert exc_cor.value.errors[0].code == "min_numeric_levels"

    # 1-observed-level factor in RegressionLinear -> OptionValidationError(option="factors", code="min_levels")
    with pytest.raises(jasp.OptionValidationError) as exc_fac:
        jt.run(
            RegressionLinear,
            df,
            {"dependent": "y", "covariates": ["x"], "factors": ["fac_1obs"]},
            tmp_path=tmp_path / "reg_bad_fac",
        )
    assert exc_fac.value.errors[0].option == "factors"
    assert exc_fac.value.errors[0].code == "min_levels"
