"""Regression tests for extreme-scale invariance and numerical stability in jasp-regression."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import jasp.testing as jt
import jasp_regression


def _make_extreme_df() -> pl.DataFrame:
    rng = np.random.default_rng(303)
    n = 60
    x1 = rng.normal(loc=1.0, scale=1.5, size=n)
    x2 = 0.4 * x1 + rng.normal(scale=1.2, size=n)
    y = 0.8 * x1 - 0.5 * x2 + rng.normal(scale=1.0, size=n)
    yb = (y > np.median(y)).astype(int)
    fac = ["A" if i % 2 == 0 else "B" for i in range(n)]
    return pl.DataFrame(
        {
            "y": y.tolist(),
            "x1": x1.tolist(),
            "x2": x2.tolist(),
            "yb": yb.tolist(),
            "fac": fac,
            "y_1e200": (y * 1e200).tolist(),
            "x1_1e200": (x1 * 1e200).tolist(),
            "x2_1e200": (x2 * 1e200).tolist(),
            "y_1e_200": (y * 1e-200).tolist(),
            "x1_1e_200": (x1 * 1e-200).tolist(),
            "x2_1e_200": (x2 * 1e-200).tolist(),
            "y_wide": (y * 1e99).tolist(),
            "x1_narrow": (x1 * 1e-100).tolist(),
            "collin1": x1.tolist(),
            "collin2": (2.0 * x1).tolist(),
        }
    )


def test_linear_logistic_glm_and_correlation_scale_invariance(tmp_path: Path) -> None:
    df = _make_extreme_df()
    ds = jt.make_dataset(df, tmp_path / "reg_ext.manifest.json", column_types={"fac": "nominal", "yb": "nominal"})

    # Correlation + multivariate Shapiro & Mardia on 1e200 and 1e-200
    corr_fn = jasp_regression.MODULE.analyses["Correlation"]
    corr_opts = {"pearson": True, "spearman": True, "ci": True, "assumptionCheckMultivariateShapiro": True, "assumptionCheckMultivariateMardia": True}
    r_base = float(jt.run(corr_fn, ds, {"variables": ["x1", "x2"], **corr_opts}, record_stream=False).table("mainTable").rows[0]["pearson_estimate"])
    for pair in (["x1_1e200", "x2_1e200"], ["x1_1e_200", "x2_1e_200"]):
        res = jt.run(corr_fn, ds, {"variables": pair, **corr_opts}, record_stream=False)
        jt.assert_valid_document(res.document)
        assert math.isclose(float(res.table("mainTable").rows[0]["pearson_estimate"]), r_base, rel_tol=1e-11)

    # Linear Regression (including diagnostics, QQ plot, collinearity, mixed wide/narrow scales)
    rl_fn = jasp_regression.MODULE.analyses["RegressionLinear"]
    rl_opts = {
        "modelAICBIC": True,
        "residualDurbinWatson": True,
        "coefficientCi": True,
        "collinearityStatistic": True,
        "collinearityDiagnostic": True,
        "partAndPartialCorrelation": True,
        "residualVsFittedPlot": True,
        "residualQqPlot": True,
    }
    rl_base = jt.run(rl_fn, ds, {"dependent": "y", "covariates": ["x1", "x2"], "factors": ["fac"], **rl_opts}, record_stream=False)
    r2_base = float(rl_base.table("summaryTable").rows[-1]["R2"])
    t_x1_base = float(rl_base.table("coeffTable").rows[1]["t"])

    for dep, covs in [("y_1e200", ["x1_1e200", "x2_1e200"]), ("y_1e_200", ["x1_1e_200", "x2_1e_200"])]:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always", RuntimeWarning)
            res = jt.run(rl_fn, ds, {"dependent": dep, "covariates": covs, "factors": ["fac"], **rl_opts}, record_stream=False)
        assert not [w for w in wlist if "jasp_regression" in (w.filename or "")]
        jt.assert_valid_document(res.document)
        assert math.isclose(float(res.table("summaryTable").rows[-1]["R2"]), r2_base, rel_tol=1e-10)
        assert math.isclose(float(res.table("coeffTable").rows[1]["t"]), t_x1_base, rel_tol=1e-10)

    # Mixed extreme scales (1e99 dep with 1e-100 covariate) must not drop covariate
    res_mix = jt.run(rl_fn, ds, {"dependent": "y_wide", "covariates": ["x1_narrow"], "coefficientCi": True}, record_stream=False)
    jt.assert_valid_document(res_mix.document)
    assert math.isfinite(float(res_mix.table("coeffTable").rows[1]["t"]))

    # Exact collinearity must not emit slogdet RuntimeWarning
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always", RuntimeWarning)
        res_col = jt.run(rl_fn, ds, {"dependent": "y", "covariates": ["collin1", "collin2"], "collinearityStatistic": True}, record_stream=False)
    assert not [w for w in wlist if "slogdet" in str(w.message)]
    jt.assert_valid_document(res_col.document)

    # Logistic Regression & GLM on 1e200 / 1e-200
    rlog_fn = jasp_regression.MODULE.analyses["RegressionLogistic"]
    z_base = float(
        jt.run(rlog_fn, ds, {"dependent": "yb", "covariates": ["x1"], "coefficientCi": True, "multicollinearity": True}, record_stream=False)
        .table("estimatesTable")
        .rows[1]["zval"]
    )
    for cov in ("x1_1e200", "x1_1e_200"):
        res_log = jt.run(rlog_fn, ds, {"dependent": "yb", "covariates": [cov], "coefficientCi": True, "multicollinearity": True}, record_stream=False)
        jt.assert_valid_document(res_log.document)
        assert math.isclose(float(res_log.table("estimatesTable").rows[1]["zval"]), z_base, rel_tol=1e-8)

    glm_fn = jasp_regression.MODULE.analyses["GeneralizedLinearModel"]
    glm_t_base = float(
        jt.run(
            glm_fn,
            ds,
            {"dependent": "y", "covariates": ["x1"], "family": "gaussian", "link": "identity", "coefficientCi": True, "vif": True},
            record_stream=False,
        )
        .table("estimatesTable")
        .rows[1]["testStat"]
    )
    for dep, cov in [("y_1e200", "x1_1e200"), ("y_1e_200", "x1_1e_200")]:
        res_glm = jt.run(
            glm_fn,
            ds,
            {"dependent": dep, "covariates": [cov], "family": "gaussian", "link": "identity", "coefficientCi": True, "vif": True},
            record_stream=False,
        )
        jt.assert_valid_document(res_glm.document)
        assert math.isclose(float(res_glm.table("estimatesTable").rows[1]["testStat"]), glm_t_base, rel_tol=1e-10)


def test_bayesian_regression_and_correlation_no_panic_on_extreme_scales(tmp_path: Path) -> None:
    df = _make_extreme_df()
    ds = jt.make_dataset(df, tmp_path / "reg_bayes_ext.manifest.json", column_types={"fac": "nominal", "yb": "nominal"})

    # Bayesian Correlation
    bcorr_fn = jasp_regression.MODULE.analyses["CorrelationBayesian"]
    bf_base = float(jt.run(bcorr_fn, ds, {"variables": ["x1", "x2"], "pearson": True}, record_stream=False).table("corBayesTable").rows[0]["pearson_bf"])
    for pair in (["x1_1e200", "x2_1e200"], ["x1_1e_200", "x2_1e_200"]):
        res = jt.run(bcorr_fn, ds, {"variables": pair, "pearson": True}, record_stream=False)
        jt.assert_valid_document(res.document)
        assert math.isclose(float(res.table("corBayesTable").rows[0]["pearson_bf"]), bf_base, rel_tol=1e-9)

    # Bayesian Linear Regression (previously panicked in Rust nalgebra SVD on 1e200 and raised zero-var on 1e-200)
    brl_fn = jasp_regression.MODULE.analyses["RegressionLinearBayesian"]
    brl_base = jt.run(brl_fn, ds, {"dependent": "y", "covariates": ["x1", "x2"], "posteriorSummaryTable": True}, record_stream=False)
    r2_b = float(brl_base.table("modelComparisonTable").rows[0]["R2"])
    for dep, covs in [("y_1e200", ["x1_1e200", "x2_1e200"]), ("y_1e_200", ["x1_1e_200", "x2_1e_200"])]:
        res = jt.run(brl_fn, ds, {"dependent": dep, "covariates": covs, "posteriorSummaryTable": True}, record_stream=False)
        jt.assert_valid_document(res.document)
        assert math.isclose(float(res.table("modelComparisonTable").rows[0]["R2"]), r2_b, rel_tol=1e-6)

    # Bayesian Logistic Regression (previously panicked in Rust nalgebra SVD on 1e200)
    blog_fn = jasp_regression.MODULE.analyses["RegressionLogisticBayesian"]
    for cov in ("x1_1e200", "x1_1e_200"):
        res = jt.run(blog_fn, ds, {"dependent": "yb", "covariates": [cov], "posteriorSummaryTable": True}, record_stream=False)
        jt.assert_valid_document(res.document)
