"""Bayesian Logistic Regression (`jaspbayes_rs.bas_glm_logistic`, Model Comparison, BMA/HPM/MPM, Plots, Export)."""

from __future__ import annotations

import math
import secrets
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field, field_validator, model_validator

import jasp

from ._common import (
    build_design_matrix,
    coerce_float,
    coerce_single_str,
    coerce_str_list,
    extract_df_with_row_ids,
    factor_levels_and_codes,
    format_level_value,
    normalize_ci_level,
    parse_flat_terms,
)
from .regression_bayesian_common import _bas_cond_step, build_groups_and_parents, emit_bas_report


class RegressionLogisticBayesianOptions(BaseModel):
    modelTerms: Any = Field(default_factory=list)
    dependent: str = jasp.Var()
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)
    factors: list[str] = jasp.Vars(min_levels=2)
    weights: str = jasp.Var()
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
        "aic", "bic", "ebLocal", "gPrior", "cch", "betaPrime", "instrinsic", "intrinsic", "robust"
    ] = "cch"
    gPriorType: Literal["n", "userDefined", "custom"] = "n"
    gPriorAlpha: float = 1.0
    cchPriorAlpha: float = 0.5
    cchPriorBeta: float = 2.0
    cchPriorS: float = 0.0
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

    @field_validator("covariates", "factors", mode="before")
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
        has_g_alpha = "gPriorAlpha" in out and out["gPriorAlpha"] is not None
        for k, dft in (
            ("gPriorAlpha", 1.0),
            ("cchPriorAlpha", 0.5),
            ("cchPriorBeta", 2.0),
            ("cchPriorS", 0.0),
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
        if has_g_alpha and "gPriorType" not in out and out.get("priorRegressionCoefficients") == "gPrior":
            out["gPriorType"] = "userDefined"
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

_GLM_PRIOR_MAP = {
    "aic": "aic",
    "bic": "bic",
    "ebLocal": "eb-local",
    "gPrior": "g-prior",
    "cch": "cch",
    "betaPrime": "beta-prime",
    "instrinsic": "intrinsic",
    "intrinsic": "intrinsic",
    "robust": "robust",
}


def _bas_glm_impl(
    y01: np.ndarray,
    X_full: np.ndarray,
    w_vec: np.ndarray | None,
    pred_names: list[str],
    include_always: list[int],
    groups: list[list[int]],
    parents: list[list[int]],
    prior_coef: str,
    g_prior_type: str | None,
    g_alpha: float | None,
    cch_a: float | None,
    cch_b: float | None,
    cch_s: float | None,
    m_prior: str,
    mp_a: float | None,
    mp_b: float | None,
    mp_prob: float | None,
    mp_u: float | None,
    mp_lam: float | None,
    exact_max_p: int,
    mcmc_iters: int,
    seed_val: int,
) -> dict[str, Any]:
    import jaspbayes_rs as jb

    n = len(y01)
    # Rescale extreme-scale X columns (>1e50 or <1e-50) to O(1) before calling jaspbayes_rs.bas_glm_logistic
    # to avoid nalgebra SVD panic / underflow; no-op on normal-scale inputs.
    x_cols: list[list[float]] = []
    x_scales: list[float] = []
    any_x_changed = False
    for j in range(1, X_full.shape[1]):
        col = X_full[:, j]
        xm = float(np.mean(col)) if n > 0 else 0.0
        xs = float(np.max(np.abs(col - xm))) if n > 0 else 0.0
        if math.isfinite(xs) and (xs > 1e50 or (0.0 < xs < 1e-50)):
            x_cols.append(((col - xm) / xs).tolist())
            x_scales.append(xs)
            any_x_changed = True
        else:
            x_cols.append(col.tolist())
            x_scales.append(1.0)
    y_list = y01.astype(np.float64).tolist()
    w_list = w_vec.tolist() if w_vec is not None else None
    mp_rs = _MODEL_PRIOR_MAP.get(m_prior, "beta-binomial")
    eff_mp_a = 1.0 if mp_a is None else float(mp_a)
    eff_mp_b = 1.0 if mp_b is None else float(mp_b)
    eff_mp_prob = 0.5 if mp_prob is None else float(mp_prob)
    eff_mp_u = 1.0 if mp_u is None else float(mp_u)
    eff_mp_lam = 1.0 if mp_lam is None else float(mp_lam)
    prior_str = _GLM_PRIOR_MAP.get(prior_coef, "cch")
    eff_cch_a = 0.5 if cch_a is None else float(cch_a)
    eff_cch_b = 2.0 if cch_b is None else float(cch_b)
    eff_cch_s = 0.0 if cch_s is None else float(cch_s)
    g_val = float(len(y01)) if (g_prior_type is None or g_prior_type == "n") else max(float(1.0 if g_alpha is None else g_alpha), 1e-6)

    res = jb.bas_glm_logistic(
        y_list,
        x_cols,
        names=pred_names,
        prior=prior_str,
        alpha=eff_cch_a,
        beta=eff_cch_b,
        s=eff_cch_s,
        g=g_val,
        model_prior=mp_rs,
        mp_alpha=eff_mp_a,
        mp_beta=eff_mp_b,
        mp_prob=eff_mp_prob,
        mp_u=eff_mp_u,
        mp_lambda=eff_mp_lam,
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
    if not any_x_changed:
        return res
    out = dict(res)
    mults = [1.0, *(1.0 / xs for xs in x_scales)]
    new_models = []
    for m in res.get("models", []):
        mc = dict(m)
        if "cond_mean" in mc:
            mc["cond_mean"] = [mu_i * float(v) for mu_i, v in zip(mults, mc["cond_mean"])]
        if "cond_sd" in mc:
            mc["cond_sd"] = [abs(mu_i) * float(v) for mu_i, v in zip(mults, mc["cond_sd"])]
        new_models.append(mc)
    out["models"] = new_models
    new_coefs = []
    for idx_c, c in enumerate(res.get("coefficients", [])):
        cc = dict(c)
        mu_i = mults[idx_c] if idx_c < len(mults) else 1.0
        for fk in ("post_mean", "ci_lower", "ci_upper"):
            if fk in cc and cc[fk] is not None:
                cc[fk] = mu_i * float(cc[fk])
        if "post_sd" in cc and cc["post_sd"] is not None:
            cc["post_sd"] = abs(mu_i) * float(cc["post_sd"])
        new_coefs.append(cc)
    out["coefficients"] = new_coefs
    return out


@jasp.step(cache="auto")
def _bas_glm_exact_step(
    y01: np.ndarray,
    X_full: np.ndarray,
    w_vec: np.ndarray | None,
    pred_names: list[str],
    include_always: list[int],
    groups: list[list[int]],
    parents: list[list[int]],
    prior_coef: str,
    g_prior_type: str | None,
    g_alpha: float | None,
    cch_a: float | None,
    cch_b: float | None,
    cch_s: float | None,
    m_prior: str,
    mp_a: float | None,
    mp_b: float | None,
    mp_prob: float | None,
    mp_u: float | None,
    mp_lam: float | None,
) -> dict[str, Any]:
    return _bas_glm_impl(
        y01=y01,
        X_full=X_full,
        w_vec=w_vec,
        pred_names=pred_names,
        include_always=include_always,
        groups=groups,
        parents=parents,
        prior_coef=prior_coef,
        g_prior_type=g_prior_type,
        g_alpha=g_alpha,
        cch_a=cch_a,
        cch_b=cch_b,
        cch_s=cch_s,
        m_prior=m_prior,
        mp_a=mp_a,
        mp_b=mp_b,
        mp_prob=mp_prob,
        mp_u=mp_u,
        mp_lam=mp_lam,
        exact_max_p=13,
        mcmc_iters=5000,
        seed_val=1,
    )


@jasp.step(cache="always")
def _bas_glm_mcmc_step(
    y01: np.ndarray,
    X_full: np.ndarray,
    w_vec: np.ndarray | None,
    pred_names: list[str],
    include_always: list[int],
    groups: list[list[int]],
    parents: list[list[int]],
    prior_coef: str,
    g_prior_type: str | None,
    g_alpha: float | None,
    cch_a: float | None,
    cch_b: float | None,
    cch_s: float | None,
    m_prior: str,
    mp_a: float | None,
    mp_b: float | None,
    mp_prob: float | None,
    mp_u: float | None,
    mp_lam: float | None,
    exact_max_p: int,
    mcmc_iters: int,
    seed_val: int,
) -> dict[str, Any]:
    return _bas_glm_impl(
        y01=y01,
        X_full=X_full,
        w_vec=w_vec,
        pred_names=pred_names,
        include_always=include_always,
        groups=groups,
        parents=parents,
        prior_coef=prior_coef,
        g_prior_type=g_prior_type,
        g_alpha=g_alpha,
        cch_a=cch_a,
        cch_b=cch_b,
        cch_s=cch_s,
        m_prior=m_prior,
        mp_a=mp_a,
        mp_b=mp_b,
        mp_prob=mp_prob,
        mp_u=mp_u,
        mp_lam=mp_lam,
        exact_max_p=exact_max_p,
        mcmc_iters=mcmc_iters,
        seed_val=seed_val,
    )


@jasp.analysis("RegressionLogisticBayesian")
def RegressionLogisticBayesian(data: jasp.Dataset, opts: RegressionLogisticBayesianOptions) -> jasp.Report:
    report = jasp.Report()
    dep = opts.dependent.strip()
    if not dep:
        return report

    covs = list(dict.fromkeys(c for c in opts.covariates if c))
    facs = list(dict.fromkeys(f for f in opts.factors if f))
    w_col = opts.weights.strip()
    terms, nuisance = parse_flat_terms(opts.modelTerms, covariates=covs, factors=facs)
    if not terms:
        return report

    term_vars = list(dict.fromkeys(v for t in terms for v in t))
    used_vars = list(dict.fromkeys(v for v in (dep, *covs, *facs, w_col, *term_vars) if v))

    df_sub, rids, disp_map = extract_df_with_row_ids(data, used_vars, complete=True, na_cols=used_vars)
    if df_sub.height < 3:
        raise ValueError("Not enough complete observations for Bayesian logistic regression.")

    dep_levels, y01 = factor_levels_and_codes(df_sub.get_column(dep))
    if len(dep_levels) != 2:
        raise jasp.OptionValidationError(
            "Dependent variable must have exactly 2 levels.",
            option="dependent",
            variable=disp_map.get(dep, dep),
            code="min_levels" if len(dep_levels) < 2 else "max_levels",
        )

    w_vec = (
        np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if w_col
        else None
    )
    if w_vec is not None and np.any(w_vec <= 0.0):
        raise ValueError("Weights must be strictly positive.")

    fac_levels: dict[str, list[str]] = {}
    fac_data: dict[str, list[str]] = {}
    for fc in facs:
        lvls, _ = factor_levels_and_codes(df_sub.get_column(fc))
        fac_levels[fc] = lvls
        fac_data[fc] = [format_level_value(v) for v in df_sub.get_column(fc).to_list()]

    dm = build_design_matrix(df_sub, terms, facs, disp_map, intercept=True, factor_levels_override=fac_levels)
    if dm.X.shape[1] < 2:
        return report

    nuis_flags_full = [True]
    include_always: list[int] = []
    for k in range(1, dm.X.shape[1]):
        t_idx = dm.assign[k] - 1
        is_n = bool(nuisance[t_idx]) if 0 <= t_idx < len(nuisance) else False
        nuis_flags_full.append(is_n)
        if is_n:
            include_always.append(k - 1)

    groups, parents = build_groups_and_parents(terms, dm)
    disp_names = ["Intercept", *dm.col_names_paren[1:]]

    # Normalize inactive prior & model-prior hyperparameters to None so editing unused fields hits cache
    pr_c = opts.priorRegressionCoefficients
    mp_c = opts.modelPrior
    g_prior_type = opts.gPriorType if pr_c == "gPrior" else None
    g_alpha = opts.gPriorAlpha if (pr_c == "gPrior" and opts.gPriorType != "n") else None
    cch_a = opts.cchPriorAlpha if pr_c == "cch" else None
    cch_b = opts.cchPriorBeta if pr_c == "cch" else None
    cch_s = opts.cchPriorS if pr_c == "cch" else None
    mp_a = opts.betaBinomialParamA if mp_c == "betaBinomial" else None
    mp_b = opts.betaBinomialParamB if mp_c == "betaBinomial" else None
    mp_prob = opts.bernoulliParam if mp_c == "bernoulli" else None
    mp_u = opts.castilloParamU if mp_c == "castillo" else None
    mp_lam = opts.wilsonParamLambda if mp_c == "wilson" else None

    uses_mcmc = (opts.samplingMethod == "mcmc") or ((dm.X.shape[1] - 1) > 13)
    if uses_mcmc:
        exact_max_p = 0 if opts.samplingMethod == "mcmc" else 13
        mcmc_iters = max(opts.samples, 3000) if opts.samplingMethod == "mcmc" else 5000
        if opts.setSeed:
            bas_res = _bas_glm_mcmc_step(
                y01=y01,
                X_full=dm.X,
                w_vec=w_vec,
                pred_names=disp_names[1:],
                include_always=include_always,
                groups=groups,
                parents=parents,
                prior_coef=pr_c,
                g_prior_type=g_prior_type,
                g_alpha=g_alpha,
                cch_a=cch_a,
                cch_b=cch_b,
                cch_s=cch_s,
                m_prior=mp_c,
                mp_a=mp_a,
                mp_b=mp_b,
                mp_prob=mp_prob,
                mp_u=mp_u,
                mp_lam=mp_lam,
                exact_max_p=exact_max_p,
                mcmc_iters=mcmc_iters,
                seed_val=int(opts.seed),
            )
        else:
            bas_res = _bas_glm_impl(
                y01=y01,
                X_full=dm.X,
                w_vec=w_vec,
                pred_names=disp_names[1:],
                include_always=include_always,
                groups=groups,
                parents=parents,
                prior_coef=pr_c,
                g_prior_type=g_prior_type,
                g_alpha=g_alpha,
                cch_a=cch_a,
                cch_b=cch_b,
                cch_s=cch_s,
                m_prior=mp_c,
                mp_a=mp_a,
                mp_b=mp_b,
                mp_prob=mp_prob,
                mp_u=mp_u,
                mp_lam=mp_lam,
                exact_max_p=exact_max_p,
                mcmc_iters=mcmc_iters,
                seed_val=secrets.randbelow(2**31),
            )
    else:
        bas_res = _bas_glm_exact_step(
            y01=y01,
            X_full=dm.X,
            w_vec=w_vec,
            pred_names=disp_names[1:],
            include_always=include_always,
            groups=groups,
            parents=parents,
            prior_coef=pr_c,
            g_prior_type=g_prior_type,
            g_alpha=g_alpha,
            cch_a=cch_a,
            cch_b=cch_b,
            cch_s=cch_s,
            m_prior=mp_c,
            mp_a=mp_a,
            mp_b=mp_b,
            mp_prob=mp_prob,
            mp_u=mp_u,
            mp_lam=mp_lam,
        )

    is_ic = opts.priorRegressionCoefficients in ("aic", "bic")
    cond_data = _bas_cond_step(
        X_full=dm.X,
        y_vec=y01.astype(np.float64),
        w_vec=w_vec,
        models=bas_res["models"],
        coefficients=bas_res["coefficients"],
        is_logistic=True,
        is_ic=is_ic,
        is_exact=bool(bas_res.get("exact", True)),
    )

    cov_data = {
        c: np.asarray(df_sub.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
        for c in covs
    }

    return emit_bas_report(
        report,
        bas_res=bas_res,
        cond_data=cond_data,
        disp_names=disp_names,
        dep_disp=disp_map[dep],
        nuis_flags=nuis_flags_full,
        y_obs=y01.astype(np.float64),
        cov_data=cov_data,
        fac_data=fac_data,
        fac_levels=fac_levels,
        dep_levels=dep_levels,
        cov_disps=[disp_map[c] for c in covs],
        fac_disps=[disp_map[f] for f in facs],
        rids=rids,
        opts=opts,
        data=data,
        is_logistic=True,
        base_ci_level=0.95,
        groups=groups,
    )
