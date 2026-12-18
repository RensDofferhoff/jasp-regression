"""Bayesian Linear Regression (`jaspbayes_rs.bas_lm`, Model Comparison, BMA/HPM/MPM, Plots, Export)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field, field_validator, model_validator
from scipy import optimize, special

import jasp

from ._common import (
    build_design_matrix,
    coerce_float,
    coerce_single_str,
    coerce_str_list,
    extract_df_with_row_ids,
    normalize_ci_level,
    parse_flat_terms,
)
from .regression_bayesian_common import _bas_cond_step, build_groups_and_parents, emit_bas_report


class RegressionLinearBayesianOptions(BaseModel):
    modelTerms: Any = Field(default_factory=list)
    dependent: str = ""
    covariates: list[str] = Field(default_factory=list)
    weights: str = ""
    posteriorSummaryTable: bool = False
    effectsType: Literal["allModels", "matchedModels"] = "allModels"
    posteriorSummaryPlot: bool = False
    posteriorSummaryPlotWithoutIntercept: bool = False
    summaryType: Literal["best", "complex", "median", "averaged"] = "averaged"
    posteriorSummaryPlotCiLevel: float = 0.95
    bayesFactorOrder: Literal["bestModelTop", "nullModelTop"] = "bestModelTop"
    modelsShown: Literal["unlimited", "limited"] = "limited"
    numModelsShown: int = 10
    descriptives: bool = False
    inclusionProbabilitiesPlot: bool = False
    marginalPosteriorPlot: bool = False
    logPosteriorOddsPlot: bool = False
    modelComplexityPlot: bool = False
    modelProbabilitiesPlot: bool = False
    residualsVsFittedPlot: bool = False
    qqPlot: bool = False
    priorRegressionCoefficients: Literal[
        "aic", "bic", "ebGlobal", "ebLocal", "gPrior", "hyperG", "hyperGLaplace", "hyperGN", "jzs"
    ] = "jzs"
    gPriorType: Literal["n", "userDefined", "custom"] = "n"
    gPriorG: float = 1.0
    hyperGAlpha: float = 3.0
    hyperGLaplaceAlpha: float = 3.0
    hyperGNAlpha: float = 3.0
    gPriorAlpha: float = 3.0
    jzsRScale: float = 0.354
    modelPrior: Literal["uniformSize", "betaBinomial", "uniform", "wilson", "castillo", "bernoulli"] = "uniformSize"
    betaBinomialParamA: float = 1.0
    betaBinomialParamB: float = 1.0
    wilsonParamLambda: float = 1.0
    castilloParamU: float = 1.0
    bernoulliParam: float = 0.5
    samplingMethod: Literal["bas", "mcmc"] = "bas"
    numberOfModels: int = 0
    samples: int = 0
    numericalAccuracy: int = 1000
    residualsSavedToData: bool = False
    residualsSavedToDataColumn: str = ""
    residualSdsSavedToData: bool = False
    residualSdsSavedToDataColumn: str = ""
    bayesFactorType: Literal["BF10", "BF01", "LogBF10"] = "BF10"
    setSeed: bool = False
    seed: int = 1
    plotWidth: int = 480
    plotHeight: int = 320

    @field_validator("dependent", "weights", mode="before")
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("covariates", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "posteriorSummaryPlotCiLevel" in out:
            out["posteriorSummaryPlotCiLevel"] = normalize_ci_level(out["posteriorSummaryPlotCiLevel"])
        has_legacy_g = "gPriorAlpha" in out and out["gPriorAlpha"] is not None
        for k, dft in (
            ("jzsRScale", 0.354),
            ("gPriorG", 1.0),
            ("hyperGAlpha", 3.0),
            ("hyperGLaplaceAlpha", 3.0),
            ("hyperGNAlpha", 3.0),
            ("gPriorAlpha", 3.0),
            ("betaBinomialParamA", 1.0),
            ("betaBinomialParamB", 1.0),
            ("wilsonParamLambda", 1.0),
            ("castilloParamU", 1.0),
            ("bernoulliParam", 0.5),
        ):
            if k in out:
                fv = coerce_float(out[k], dft)
                if fv is not None:
                    out[k] = float(fv)
        if has_legacy_g:
            if "gPriorType" not in out and "gPriorG" not in out and out.get("priorRegressionCoefficients") == "gPrior":
                out["gPriorType"] = "userDefined"
                out["gPriorG"] = float(out["gPriorAlpha"])
            for pf in ("hyperGAlpha", "hyperGLaplaceAlpha", "hyperGNAlpha"):
                if pf not in out:
                    out[pf] = float(out["gPriorAlpha"])
        if out.get("gPriorType") == "custom":
            out["gPriorType"] = "userDefined"
        for k in ("numModelsShown", "numberOfModels", "samples", "numericalAccuracy", "seed", "plotWidth", "plotHeight"):
            if k in out:
                fv = coerce_float(out[k])
                if fv is not None:
                    out[k] = int(round(fv))
        return out


_MODEL_PRIOR_MAP = {
    "uniformSize": "beta-binomial",
    "betaBinomial": "beta-binomial",
    "uniform": "uniform",
    "wilson": "wilson",
    "castillo": "castillo",
    "bernoulli": "bernoulli",
}

_LM_PRIOR_MAP = {
    "aic": "aic",
    "bic": "bic",
    "ebLocal": "eb-local",
    "gPrior": "g-prior",
    "hyperG": "hyper-g",
    "hyperGLaplace": "hyper-g-laplace",
    "hyperGN": "hyper-g-n",
    "jzs": "jzs",
}


@jasp.step(cache="auto")
def _bas_lm_step(
    y: np.ndarray,
    X_full: np.ndarray,
    w_vec: np.ndarray | None,
    pred_names: list[str],
    include_always: list[int],
    groups: list[list[int]],
    parents: list[list[int]],
    prior_coef: str,
    jzs_r: float,
    g_prior_type: str,
    g_prior_g: float,
    hyper_g_alpha: float,
    hyper_gl_alpha: float,
    hyper_gn_alpha: float,
    m_prior: str,
    mp_a: float,
    mp_b: float,
    mp_prob: float,
    mp_u: float,
    mp_lam: float,
    sampling_method: str,
    n_samples: int,
    seed_val: int,
) -> dict[str, Any]:
    import jaspbayes_rs as jb

    n = len(y)
    x_cols = [X_full[:, j].tolist() for j in range(1, X_full.shape[1])]
    y_list = y.tolist()
    w_list = w_vec.tolist() if w_vec is not None else None

    exact_max_p = 0 if sampling_method == "mcmc" else 16
    mcmc_iters = max(n_samples, 5000) if sampling_method == "mcmc" else 10000
    mp_rs = _MODEL_PRIOR_MAP.get(m_prior, "beta-binomial")
    if m_prior == "uniformSize":
        mp_a = 1.0
        mp_b = 1.0

    def _call_bas(prior_str: str, alpha_v: float) -> dict[str, Any]:
        return jb.bas_lm(
            y_list,
            x_cols,
            names=pred_names,
            prior=prior_str,
            rscale=max(jzs_r, 1e-4),
            alpha=alpha_v,
            model_prior=mp_rs,
            mp_alpha=mp_a,
            mp_beta=mp_b,
            mp_prob=mp_prob,
            mp_u=mp_u,
            mp_lambda=mp_lam,
            include_always=include_always,
            exact_max_p=exact_max_p,
            mcmc_iterations=mcmc_iters,
            mcmc_chains=4,
            seed=seed_val,
            ci_level=0.95,
            weights=w_list,
            groups=groups,
            parents=parents,
        )

    if prior_coef == "ebGlobal":
        def _neg_avg_marg(log_g: float) -> float:
            g = math.exp(log_g)
            r = _call_bas("g-prior", g)
            lps = np.array([math.log(max(m["prior_prob"], 1e-300)) + m["log_marg"] for m in r["models"]])
            return -float(special.logsumexp(lps))

        opt = optimize.minimize_scalar(_neg_avg_marg, bounds=(-3.0, 11.0), method="bounded", options={"maxiter": 20})
        g_opt = math.exp(float(opt.x))
        return _call_bas("g-prior", g_opt)

    prior_str = _LM_PRIOR_MAP.get(prior_coef, "jzs")
    if prior_coef == "gPrior":
        alpha_v = float(n) if g_prior_type == "n" else max(float(g_prior_g), 1e-6)
    elif prior_coef == "hyperG":
        alpha_v = max(float(hyper_g_alpha), 2.0 + 1e-6)
    elif prior_coef == "hyperGLaplace":
        alpha_v = max(float(hyper_gl_alpha), 2.0 + 1e-6)
    elif prior_coef == "hyperGN":
        alpha_v = max(float(hyper_gn_alpha), 2.0 + 1e-6)
    else:
        alpha_v = 3.0
    return _call_bas(prior_str, alpha_v)


@jasp.analysis("RegressionLinearBayesian")
def RegressionLinearBayesian(data: jasp.Dataset, opts: RegressionLinearBayesianOptions) -> jasp.Report:
    report = jasp.Report()
    dep = opts.dependent.strip()
    if not dep:
        return report

    covs = list(dict.fromkeys(c for c in opts.covariates if c))
    w_col = opts.weights.strip()
    terms, nuisance = parse_flat_terms(opts.modelTerms, covariates=covs, factors=[])
    if not terms:
        return report

    term_vars = list(dict.fromkeys(v for t in terms for v in t))
    used_vars = list(dict.fromkeys(v for v in (dep, *covs, w_col, *term_vars) if v))

    df_sub, rids, disp_map = extract_df_with_row_ids(data, used_vars, complete=True, na_cols=used_vars)
    if df_sub.height < 3:
        raise ValueError("Not enough complete observations for Bayesian linear regression.")
    if not df_sub.schema[dep].is_numeric():
        raise ValueError("Dependent variable must be numeric.")

    y_vec = np.asarray(df_sub.get_column(dep).cast(pl.Float64).to_numpy(), dtype=np.float64)
    w_vec = (
        np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if w_col
        else None
    )
    if w_vec is not None and np.any(w_vec <= 0.0):
        raise ValueError("WLS weights must be strictly positive.")

    dm = build_design_matrix(df_sub, terms, [], disp_map, intercept=True)
    if dm.X.shape[1] < 2:
        return report

    # Expand nuisance flags from term level to predictor column indices (0-based into dm.X[:, 1:])
    nuis_flags_full = [True]
    include_always: list[int] = []
    for k in range(1, dm.X.shape[1]):
        t_idx = dm.assign[k] - 1
        is_n = bool(nuisance[t_idx]) if 0 <= t_idx < len(nuisance) else False
        nuis_flags_full.append(is_n)
        if is_n:
            include_always.append(k - 1)

    groups, parents = build_groups_and_parents(terms, dm)
    disp_names = ["Intercept", *dm.col_names_raw[1:]]
    seed_val = opts.seed if opts.setSeed else 1

    bas_res = _bas_lm_step(
        y=y_vec,
        X_full=dm.X,
        w_vec=w_vec,
        pred_names=disp_names[1:],
        include_always=include_always,
        groups=groups,
        parents=parents,
        prior_coef=opts.priorRegressionCoefficients,
        jzs_r=opts.jzsRScale,
        g_prior_type=opts.gPriorType,
        g_prior_g=opts.gPriorG,
        hyper_g_alpha=opts.hyperGAlpha,
        hyper_gl_alpha=opts.hyperGLaplaceAlpha,
        hyper_gn_alpha=opts.hyperGNAlpha,
        m_prior=opts.modelPrior,
        mp_a=opts.betaBinomialParamA,
        mp_b=opts.betaBinomialParamB,
        mp_prob=opts.bernoulliParam,
        mp_u=opts.castilloParamU,
        mp_lam=opts.wilsonParamLambda,
        sampling_method=opts.samplingMethod,
        n_samples=opts.samples,
        seed_val=seed_val,
    )

    is_ic = opts.priorRegressionCoefficients in ("aic", "bic")
    cond_data = _bas_cond_step(
        X_full=dm.X,
        y_vec=y_vec,
        w_vec=w_vec,
        models=bas_res["models"],
        coefficients=bas_res["coefficients"],
        is_logistic=False,
        is_ic=is_ic,
    )

    cov_data = {
        c: np.asarray(df_sub.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
        for c in covs
    }
    cov_disps = [disp_map[c] for c in covs]

    return emit_bas_report(
        report,
        bas_res=bas_res,
        cond_data=cond_data,
        disp_names=disp_names,
        dep_disp=disp_map[dep],
        nuis_flags=nuis_flags_full,
        y_obs=y_vec,
        cov_data=cov_data,
        fac_data={},
        fac_levels={},
        dep_levels=None,
        cov_disps=cov_disps,
        fac_disps=[],
        rids=rids,
        opts=opts,
        data=data,
        is_logistic=False,
        base_ci_level=0.95,
        groups=groups,
    )
