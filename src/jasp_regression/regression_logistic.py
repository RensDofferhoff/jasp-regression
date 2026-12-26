"""Binary Logistic Regression (Hierarchical/Stepwise IRLS, Diagnostics, ROC/PR, Export)."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, Field, field_validator, model_validator
from scipy import special, stats

import jasp
import jasp_graphs as jg

from ._common import (
    DesignMatrix,
    bca_bootstrap_ci,
    build_design_matrix,
    classification_metrics,
    coerce_float,
    coerce_single_str,
    coerce_str_list,
    extract_df_with_row_ids,
    factor_levels_and_codes,
    format_level_value,
    model_subscript_label,
    normalize_ci_level,
    parse_reg_blocks,
    plot_factor_residuals,
    plot_logistic_prob,
    plot_multi_interval,
    plot_roc_or_pr_with_cutoffs,
    remap_term_dict,
    resolve_dm_labels,
    safe_std,
    scatter_with_fit,
    vif_from_vcov,
    vovk_sellke_mpr,
)


class RegressionLogisticOptions(BaseModel):
    dependent: str = jasp.Var()
    method: Literal["enter", "backward", "forward", "stepwise"] = "enter"
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)
    factors: list[str] = jasp.Vars(min_levels=2)
    weights: str = jasp.Var()
    modelTerms: Any = Field(default_factory=list)
    nested: bool = True
    interceptTerm: bool = True
    quadraticTerms: bool = False
    descriptives: bool = False
    confusionMatrix: bool = False
    coefficientEstimate: bool = True
    coefficientBootstrap: bool = False
    coefficientBootstrapSamples: int = 5000
    coefficientStandardized: bool = False
    oddsRatio: bool = False
    coefficientCi: bool = False
    coefficientCiLevel: float = 0.95
    coefficientCiAsOddsRatio: bool = True
    robustSe: bool = False
    vovkSellke: bool = False
    multicollinearity: bool = False
    accuracy: bool = False
    auc: bool = False
    sensitivity: bool = False
    specificity: bool = False
    precision: bool = False
    fMeasure: bool = False
    brierScore: bool = False
    hMeasure: bool = False
    conditionalEstimatePlot: bool = False
    conditionalEstimatePlotCi: float = 0.95
    conditionalEstimatePlotPoints: bool = False
    residualVsFittedPlot: bool = False
    residualVsPredictorPlot: bool = False
    squaredPearsonResidualVsFittedPlot: bool = False
    independentVsPredictedPlot: bool = False
    independentVsPredictedPlotIncludeInteractions: bool = False
    independentVsPredictedPlotUseLogit: bool = False
    residualType: Literal["deviance", "pearson"] = "deviance"
    rocPlot: bool = False
    rocPlotCutoffStep: float = 0.2
    rocPlotCutoffLabel: bool = False
    precisionRecallPlot: bool = False
    precisionRecallPlotCutoffStep: float = 0.2
    precisionRecallPlotCutoffLabel: bool = False
    residualsSavedToData: bool = False
    residualsSavedToDataColumn: str = ""
    residualsSavedToDataType: Literal["raw", "standard", "student"] = "raw"
    predictionsSavedToData: bool = False
    predictionsSavedToDataColumn: str = ""
    residualStatistic: bool = False
    residualCasewiseDiagnostic: bool = False
    residualCasewiseDiagnosticType: Literal["outliersOutside", "cooksDistance", "allCases"] = "outliersOutside"
    residualCasewiseDiagnosticZThreshold: float = 3.0
    residualCasewiseDiagnosticCooksDistanceThreshold: float = 1.0
    dfbetas: bool = False
    dffits: bool = False
    covarianceRatio: bool = False
    leverage: bool = False
    mahalanobis: bool = False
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
        for k in ("coefficientCiLevel", "conditionalEstimatePlotCi"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("coefficientBootstrapSamples", "plotWidth", "plotHeight"):
            if k in out:
                fv = coerce_float(out[k])
                if fv is not None:
                    out[k] = int(round(fv))
        return out


def _binom_deviance(y: np.ndarray, mu: np.ndarray, w: np.ndarray) -> float:
    mu_c = np.clip(mu, 1e-15, 1.0 - 1e-15)
    t1 = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mu_c), 0.0)
    t0 = np.where(y < 1.0, (1.0 - y) * np.log(np.maximum(1.0 - y, 1e-15) / (1.0 - mu_c)), 0.0)
    return float(2.0 * np.sum(w * (t1 + t0)))


def fit_logistic_irls(
    X: np.ndarray,
    y01: np.ndarray,
    w: np.ndarray | None = None,
    *,
    has_intercept: bool = True,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Damped IRLS binary logistic regression matching R `stats::glm(..., binomial())`."""
    n, p = X.shape
    w_vec = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    y = y01.astype(np.float64)

    if has_intercept:
        p_bar = float(np.clip(np.sum(w_vec * y) / np.sum(w_vec), 1e-12, 1.0 - 1e-12))
        d0 = _binom_deviance(y, np.full(n, p_bar), w_vec)
    else:
        d0 = _binom_deviance(y, np.full(n, 0.5), w_vec)

    if p == 0:
        mu = np.full(n, 0.5, dtype=np.float64)
        eta = np.zeros(n, dtype=np.float64)
        d1 = _binom_deviance(y, mu, w_vec)
        return {
            "beta": np.empty(0),
            "se": np.empty(0),
            "se_robust": np.empty(0),
            "z": np.empty(0),
            "p": np.empty(0),
            "vcov": np.empty((0, 0)),
            "keep_idx": [],
            "rank": 0,
            "fitted": mu,
            "linear_pred": eta,
            "deviance": d1,
            "null_deviance": d0,
            "AIC": d1,
            "BIC": d1,
            "df_resid": n,
            "df_null": n - 1 if has_intercept else n,
            "hat": np.zeros(n),
        }

    # Column-scale X before QR rank detection & IRLS so extreme scales (1e-200..1e200) never fail
    col_scales = np.max(np.abs(X), axis=0)
    col_scales = np.where((col_scales > 0.0) & np.isfinite(col_scales), col_scales, 1.0)
    Xs = X / col_scales[None, :]

    _, R_chk = np.linalg.qr(Xs * np.sqrt(w_vec)[:, None], mode="reduced")
    diag_r = np.abs(np.diag(R_chk))
    r_tol = 1e-7 * (diag_r[0] if diag_r[0] > 0.0 else 1.0)
    keep_idx = [j for j in range(p) if diag_r[j] > r_tol]
    if not keep_idx:
        keep_idx = [0]
    rank = len(keep_idx)
    cs_act = col_scales[keep_idx]
    Xa = Xs[:, keep_idx]

    # Initialization matching R binomial()$initialize
    mu = (w_vec * y + 0.5) / (w_vec + 1.0)
    eta = np.log(mu / (1.0 - mu))
    beta_a = np.zeros(rank, dtype=np.float64)
    dev_old = math.inf

    for _it in range(max_iter):
        v_mu = np.maximum(mu * (1.0 - mu), 1e-12)
        wt = w_vec * v_mu
        z_resp = eta + (y - mu) / v_mu
        sq_wt = np.sqrt(wt)
        try:
            beta_new, *_ = np.linalg.lstsq(Xa * sq_wt[:, None], z_resp * sq_wt, rcond=None)
        except np.linalg.LinAlgError:
            break

        step_dir = beta_new - beta_a
        scale = 1.0
        accepted = False
        rel = math.inf
        for _halve in range(15):
            cand = beta_a + scale * step_dir
            eta_c = np.clip(Xa @ cand, -30.0, 30.0)
            mu_c = special.expit(eta_c)
            dev_c = _binom_deviance(y, mu_c, w_vec)
            if math.isfinite(dev_c) and (_it == 0 or dev_c <= dev_old + 1e-7 or np.max(np.abs(scale * step_dir)) < tol):
                beta_a = cand
                eta = eta_c
                mu = mu_c
                rel = abs(dev_c - dev_old) / (0.1 + abs(dev_c)) if math.isfinite(dev_old) else 1.0
                dev_old = dev_c
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        if scale == 1.0 and rel < tol and np.max(np.abs(step_dir)) < 1e-7:
            break

    eta = Xa @ beta_a
    mu = np.clip(special.expit(np.clip(eta, -35.0, 35.0)), 1e-15, 1.0 - 1e-15)
    dev_final = _binom_deviance(y, mu, w_vec)

    v_mu = np.maximum(mu * (1.0 - mu), 1e-12)
    wt = w_vec * v_mu
    sq_wt = np.sqrt(wt)
    Q, R = np.linalg.qr(Xa * sq_wt[:, None], mode="reduced")
    R_inv = np.linalg.inv(R)
    vcov_a_s = R_inv @ R_inv.T
    hat = np.sum(Q ** 2, axis=1)

    # HC0 sandwich robust covariance (computed in O(1) scaled coordinates)
    u = (y - mu) * w_vec
    meat_s = (Xa * u[:, None]).T @ (Xa * u[:, None])
    vcov_rob_a_s = vcov_a_s @ meat_s @ vcov_a_s

    beta = np.full(p, float("nan"), dtype=np.float64)
    se = np.full(p, float("nan"), dtype=np.float64)
    se_rob = np.full(p, float("nan"), dtype=np.float64)
    zvals = np.full(p, float("nan"), dtype=np.float64)
    pvals = np.full(p, float("nan"), dtype=np.float64)
    vcov = np.full((p, p), float("nan"), dtype=np.float64)
    vcov_s = np.full((p, p), float("nan"), dtype=np.float64)

    se_a_s = np.sqrt(np.maximum(np.diag(vcov_a_s), 0.0))
    se_ra_s = np.sqrt(np.maximum(np.diag(vcov_rob_a_s), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z_a = beta_a / np.where(se_a_s > 0.0, se_a_s, float("nan"))
    p_a = 2.0 * stats.norm.sf(np.abs(z_a))

    beta[keep_idx] = beta_a / cs_act
    se[keep_idx] = se_a_s / cs_act
    se_rob[keep_idx] = se_ra_s / cs_act
    zvals[keep_idx] = z_a
    pvals[keep_idx] = p_a
    vcov_s[np.ix_(keep_idx, keep_idx)] = vcov_a_s
    with np.errstate(over="ignore", invalid="ignore"):
        vcov[np.ix_(keep_idx, keep_idx)] = (vcov_a_s / cs_act[:, None]) / cs_act[None, :]

    aic = dev_final + 2.0 * rank
    bic = dev_final + math.log(max(n, 1)) * rank
    return {
        "beta": beta,
        "se": se,
        "se_robust": se_rob,
        "z": zvals,
        "p": pvals,
        "vcov": vcov,
        "vcov_s": vcov_s,
        "keep_idx": keep_idx,
        "rank": int(rank),
        "fitted": mu,
        "linear_pred": eta,
        "deviance": float(dev_final),
        "null_deviance": float(d0),
        "AIC": float(aic),
        "BIC": float(bic),
        "df_resid": int(n - rank),
        "df_null": int(n - 1 if has_intercept else n),
        "hat": hat,
    }


def _fit_logit_terms(
    df: pl.DataFrame,
    y01: np.ndarray,
    w: np.ndarray | None,
    terms: Sequence[Sequence[str]],
    factor_cols: Sequence[str],
    disp_map: dict[str, str] | None,
    factor_levels: dict[str, list[str]],
    intercept: bool,
    *,
    full_diagnostics: bool = True,
) -> dict[str, Any]:
    dm = build_design_matrix(
        df,
        terms,
        factor_cols,
        disp_map,
        intercept=intercept,
        factor_levels_override=factor_levels,
    )
    core = fit_logistic_irls(dm.X, y01, w, has_intercept=intercept)
    core["dm"] = dm
    core["terms"] = [list(t) for t in terms]
    core["y01"] = y01

    if not full_diagnostics:
        return core

    n = len(y01)
    y = y01.astype(np.float64)
    mu = core["fitted"]
    hat = core["hat"]
    rank = max(core["rank"], 1)
    w_vec = np.ones(n, dtype=np.float64) if w is None else w
    one_minus_h = np.maximum(1.0 - hat, 1e-12)

    # Signed deviance, Pearson, and working residuals matching R `residuals.glm` & `influence.measures`
    t1 = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mu), 0.0)
    t0 = np.where(y < 1.0, (1.0 - y) * np.log(np.maximum(1.0 - y, 1e-15) / (1.0 - mu)), 0.0)
    d_i = 2.0 * w_vec * (t1 + t0)
    res_dev = np.sign(y - mu) * np.sqrt(np.maximum(d_i, 0.0))
    var_mu = np.maximum(mu * (1.0 - mu), 1e-12)
    res_pear = np.sqrt(w_vec) * (y - mu) / np.sqrt(var_mu)
    res_resp = y - mu
    res_work = res_resp / var_mu

    rstd_dev = res_dev / np.sqrt(one_minus_h)
    rstd_pear = res_pear / np.sqrt(one_minus_h)
    # Exact R `stats:::rstudent.glm` for fixed dispersion (binomial): rstandard(..., type="pearson")
    rstud = rstd_pear

    cooks = (rstd_pear ** 2) * hat / (rank * one_minus_h)
    # Exact R `stats::influence.measures` for GLM fixed dispersion (si = 1.0)
    dffits = res_pear * np.sqrt(hat) / one_minus_h
    df_r = max(n - rank, 1)
    covratio = 1.0 / (one_minus_h * (((max(df_r - 1, 0) + (rstd_pear ** 2)) / float(df_r)) ** rank))

    dfbetas_mat = np.full((n, dm.X.shape[1]), float("nan"), dtype=np.float64)
    keep_idx = core["keep_idx"]
    if keep_idx:
        Xa = dm.X[:, keep_idx]
        cs_k = np.max(np.abs(Xa), axis=0)
        cs_k = np.where((cs_k > 0.0) & np.isfinite(cs_k), cs_k, 1.0)
        Xa_s = Xa / cs_k[None, :]
        va_s = core["vcov_s"][np.ix_(keep_idx, keep_idx)]
        denom = np.sqrt(np.maximum(np.diag(va_s), 1e-300))
        # GLM 1-step DFBETAS (scale-invariant): (X_s^T W X_s)^{-1} x_si w_i (y_i - mu_i) / (1 - h_i) / SE_s
        db_raw = (Xa_s @ va_s) * (w_vec * (y - mu) / one_minus_h)[:, None]
        dfbetas_mat[:, keep_idx] = db_raw / denom[None, :]

    d0 = core["null_deviance"]
    d1 = core["deviance"]
    r2_mcf = 1.0 - d1 / d0 if d0 > 0.0 else 0.0
    r2_cs = 1.0 - math.exp((d1 - d0) / n) if d0 > 0.0 else 0.0
    denom_nag = 1.0 - math.exp(-d0 / n) if d0 > 0.0 else 0.0
    r2_nag = r2_cs / denom_nag if denom_nag > 0.0 else float("nan")
    r2_tju = (
        float(np.mean(mu[y01 == 1]) - np.mean(mu[y01 == 0]))
        if np.any(y01 == 1) and np.any(y01 == 0)
        else float("nan")
    )

    core.update(
        {
            "residuals_raw": res_resp,
            "residuals_work": res_work,
            "residuals_dev": res_dev,
            "residuals_pear": res_pear,
            "rstandard_dev": rstd_dev,
            "rstandard_pear": rstd_pear,
            "rstudent": rstud,
            "cooks": cooks,
            "dffits": dffits,
            "covratio": covratio,
            "dfbetas": dfbetas_mat,
            "fad": float(r2_mcf),
            "nag": float(r2_nag),
            "tju": float(r2_tju),
            "cas": float(r2_cs),
            "vifs": vif_from_vcov(
                core.get("vcov_s", core["vcov"]),
                dm.assign,
                dm.term_labels,
                dm.has_intercept,
                single_term_one=False,
                power_adjust=False,
            ),
            "metrics": classification_metrics(y01, mu),
        }
    )
    return core


def _step_glm_models(
    df: pl.DataFrame,
    y01: np.ndarray,
    w: np.ndarray | None,
    cand_terms: list[list[str]],
    nuis_terms: list[list[str]],
    factor_cols: Sequence[str],
    factor_levels: dict[str, list[str]],
    intercept: bool,
    method: str,
) -> list[dict[str, Any]]:
    nuis_keys = {tuple(t) for t in nuis_terms}
    pool_terms = [list(t) for t in cand_terms if tuple(t) not in nuis_keys]
    seq: list[dict[str, Any]] = []

    if method == "backward":
        active = [True] * len(pool_terms)
        cur = _fit_logit_terms(df, y01, w, [*nuis_terms, *pool_terms], factor_cols, None, factor_levels, intercept, full_diagnostics=False)
        seq.append(cur)
        while True:
            jasp.check_cancelled()
            act_idx = [i for i, a in enumerate(active) if a]
            if not act_idx:
                break
            best_drop: int | None = None
            best_aic = cur["AIC"]
            for idx in act_idx:
                rem = [*nuis_terms, *[pool_terms[i] for i in act_idx if i != idx]]
                sub_m = _fit_logit_terms(df, y01, w, rem, factor_cols, None, factor_levels, intercept, full_diagnostics=False)
                if sub_m["AIC"] + 1e-8 < best_aic:
                    best_aic = sub_m["AIC"]
                    best_drop = idx
            if best_drop is None:
                break
            active[best_drop] = False
            cur = _fit_logit_terms(df, y01, w, [*nuis_terms, *[pool_terms[i] for i, a in enumerate(active) if a]], factor_cols, None, factor_levels, intercept, full_diagnostics=False)
            seq.append(cur)
    else:
        active = [False] * len(pool_terms)
        cur = _fit_logit_terms(df, y01, w, nuis_terms, factor_cols, None, factor_levels, intercept, full_diagnostics=False)
        seq.append(cur)
        while True:
            jasp.check_cancelled()
            inact_idx = [i for i, a in enumerate(active) if not a]
            if not inact_idx:
                break
            best_add: int | None = None
            best_aic = cur["AIC"]
            for idx in inact_idx:
                cand = _fit_logit_terms(
                    df,
                    y01,
                    w,
                    [*nuis_terms, *[pool_terms[i] for i, a in enumerate(active) if a], pool_terms[idx]],
                    factor_cols,
                    None,
                    factor_levels,
                    intercept,
                    full_diagnostics=False,
                )
                if cand["AIC"] + 1e-8 < best_aic:
                    best_aic = cand["AIC"]
                    best_add = idx
            if best_add is None:
                break
            active[best_add] = True
            cur = _fit_logit_terms(df, y01, w, [*nuis_terms, *[pool_terms[i] for i, a in enumerate(active) if a]], factor_cols, None, factor_levels, intercept, full_diagnostics=False)
            seq.append(cur)

            if method == "stepwise":
                while True:
                    jasp.check_cancelled()
                    act_idx = [i for i, a in enumerate(active) if a]
                    if len(act_idx) <= 1:
                        break
                    best_drop = None
                    best_aic = cur["AIC"]
                    for idx in act_idx:
                        rem = [*nuis_terms, *[pool_terms[i] for i in act_idx if i != idx]]
                        sub_m = _fit_logit_terms(df, y01, w, rem, factor_cols, None, factor_levels, intercept, full_diagnostics=False)
                        if sub_m["AIC"] + 1e-8 < best_aic:
                            best_aic = sub_m["AIC"]
                            best_drop = idx
                    if best_drop is None:
                        break
                    active[best_drop] = False
                    cur = _fit_logit_terms(df, y01, w, [*nuis_terms, *[pool_terms[i] for i, a in enumerate(active) if a]], factor_cols, None, factor_levels, intercept, full_diagnostics=False)
                    seq.append(cur)

    return [
        _fit_logit_terms(df, y01, w, m["terms"], factor_cols, None, factor_levels, intercept, full_diagnostics=True)
        for m in seq
    ]


@jasp.step(cache="auto")
def _logit_fit_step(
    df_sub: pl.DataFrame,
    y01: np.ndarray,
    w_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    blocks: list[list[list[str]]],
    intercept: bool,
    method: str,
) -> list[dict[str, Any]]:
    w = (
        np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if w_col
        else None
    )
    if method == "enter" or not blocks:
        return [
            _fit_logit_terms(df_sub, y01, w, blk, factor_cols, None, factor_levels, intercept, full_diagnostics=True)
            for blk in blocks
        ]
    nuis_terms = blocks[0] if len(blocks) >= 2 else []
    cand_terms = blocks[-1]
    return _step_glm_models(df_sub, y01, w, cand_terms, nuis_terms, factor_cols, factor_levels, intercept, method)


def _standardize_df_covariates(df: pl.DataFrame, covs: Sequence[str]) -> pl.DataFrame:
    """Scale only numeric covariates (z-scores), leaving factors untouched (`commonglm.R:.stdEst`)."""
    exprs: list[pl.Expr] = []
    for c in covs:
        if c in df.columns and df.schema[c].is_numeric():
            arr = np.asarray(df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
            sd = safe_std(arr, ddof=1) if len(arr) > 1 else 0.0
            mn = float(np.mean(arr)) if len(arr) > 0 else 0.0
            if math.isfinite(sd) and sd > 0.0:
                exprs.append(((pl.col(c).cast(pl.Float64) - mn) / sd).alias(c))
    return df.with_columns(exprs) if exprs else df


@jasp.step(cache="always")
def _logit_boot_block_step(
    df_block: pl.DataFrame | None,
    y01: np.ndarray,
    w_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    terms: list[list[str]],
    intercept: bool,
    R_boot: int,
    seed: int = 1,
) -> dict[str, Any]:
    """Seeded raw bootstrap replicates (beta, robust SE, jackknife) for one logistic block."""
    jasp.check_cancelled()
    n = len(y01)
    w_full = (
        np.asarray(df_block.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if (w_col and df_block is not None)
        else np.ones(n, dtype=np.float64)
    )
    if df_block is not None and terms:
        dm = build_design_matrix(df_block, terms, factor_cols, disp_map=None, intercept=intercept, factor_levels_override=factor_levels)
        X = dm.X
    else:
        X = np.ones((n, 1), dtype=np.float64) if intercept else np.empty((n, 0), dtype=np.float64)
    p = X.shape[1]
    if p == 0:
        return {"t0": np.empty(0), "boot_mat": np.empty((0, 0)), "rse_mat": np.empty((0, 0)), "jack_mat": None}

    fit0 = fit_logistic_irls(X, y01, w_full, has_intercept=intercept, max_iter=35)
    t0 = fit0["beta"]
    mu0 = fit0["fitted"]
    hat0 = fit0["hat"]
    keep0 = fit0["keep_idx"]

    # 1-step GLM LOO jackknife for BCa acceleration across all n
    jack_mat: np.ndarray | None = None
    if keep0:
        jack_mat = np.full((n, p), float("nan"), dtype=np.float64)
        Xa0 = X[:, keep0]
        va0 = fit0["vcov"][np.ix_(keep0, keep0)]
        one_m_h = np.maximum(1.0 - hat0, 1e-12)
        db = (Xa0 @ va0) * ((w_full * (y01.astype(np.float64) - mu0)) / one_m_h)[:, None]
        jack_mat[:, keep0] = t0[None, keep0] - db

    rng = np.random.default_rng(int(seed))
    boot_mat = np.full((R_boot, p), float("nan"), dtype=np.float64)
    rse_mat = np.full((R_boot, p), float("nan"), dtype=np.float64)
    for b in range(R_boot):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y01[idx])) < 2:
            continue
        try:
            fb = fit_logistic_irls(X[idx, :], y01[idx], w_full[idx], has_intercept=intercept, max_iter=25)
            boot_mat[b, :] = fb["beta"]
            rse_mat[b, :] = fb["se_robust"]
        except Exception:
            pass

    return {"t0": t0, "boot_mat": boot_mat, "rse_mat": rse_mat, "jack_mat": jack_mat}


@jasp.step(cache="always")
def _logit_boot_std_block_step(
    df_block: pl.DataFrame | None,
    y01: np.ndarray,
    w_col: str,
    cov_cols: list[str],
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    terms: list[list[str]],
    intercept: bool,
    R_boot: int,
    seed: int = 1,
) -> np.ndarray:
    """Seeded standardized-covariate bootstrap replicates for one logistic block (independent of base step)."""
    jasp.check_cancelled()
    n = len(y01)
    w_full = (
        np.asarray(df_block.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if (w_col and df_block is not None)
        else np.ones(n, dtype=np.float64)
    )
    if df_block is not None and terms:
        df_std_base = _standardize_df_covariates(df_block, cov_cols)
        X_std = build_design_matrix(
            df_std_base,
            terms,
            factor_cols,
            disp_map=None,
            intercept=intercept,
            factor_levels_override=factor_levels,
        ).X
    else:
        X_std = np.ones((n, 1), dtype=np.float64) if intercept else np.empty((n, 0), dtype=np.float64)
    p = X_std.shape[1]
    if p == 0:
        return np.empty((0, 0), dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    std_mat = np.full((R_boot, p), float("nan"), dtype=np.float64)
    for b in range(R_boot):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y01[idx])) < 2:
            continue
        try:
            fb_s = fit_logistic_irls(X_std[idx, :], y01[idx], w_full[idx], has_intercept=intercept, max_iter=20)
            std_mat[b, :] = fb_s["beta"]
        except Exception:
            pass
    return std_mat


@jasp.analysis("RegressionLogistic")
def RegressionLogistic(data: jasp.Dataset, opts: RegressionLogisticOptions) -> jasp.Report:
    report = jasp.Report()
    dep = opts.dependent.strip()
    if not dep:
        return report

    covs = list(dict.fromkeys(c for c in opts.covariates if c))
    facs = list(dict.fromkeys(f for f in opts.factors if f))
    w_col = opts.weights.strip()
    blocks = parse_reg_blocks(
        opts.modelTerms,
        covariates=covs,
        factors=facs,
        quadratic_terms=opts.quadraticTerms,
        nested=opts.nested,
    )
    term_vars = list(dict.fromkeys(v for blk in blocks for t in blk for v in t))
    used_vars = list(dict.fromkeys(v for v in (dep, *covs, *facs, w_col, *term_vars) if v))

    df_sub, rids, disp_map = extract_df_with_row_ids(data, used_vars, complete=True, na_cols=used_vars)
    if df_sub.height < 3:
        raise ValueError("Not enough complete observations for logistic regression.")

    dep_levels, dep_codes = factor_levels_and_codes(df_sub.get_column(dep))
    if len(dep_levels) != 2:
        raise jasp.OptionValidationError(
            "Dependent variable must have exactly 2 levels for binary logistic regression.",
            option="dependent",
            variable=disp_map.get(dep, dep),
            code="min_levels" if len(dep_levels) < 2 else "max_levels",
        )

    if w_col:
        w_vals = np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if np.any(w_vals <= 0.0):
            raise ValueError("Weights must be strictly positive.")

    factor_levels: dict[str, list[str]] = {}
    for fc in facs:
        lvls, _ = factor_levels_and_codes(df_sub.get_column(fc))
        factor_levels[fc] = lvls

    fitted_models_raw = _logit_fit_step(
        df_sub=df_sub,
        y01=dep_codes,
        w_col=w_col,
        factor_cols=facs,
        factor_levels=factor_levels,
        blocks=blocks,
        intercept=opts.interceptTerm,
        method=opts.method,
    )

    # Decode display labels at report time without mutating cached step outputs
    fitted_models: list[dict[str, Any]] = []
    for mi_raw in fitted_models_raw:
        raw_dm: DesignMatrix = mi_raw["dm"]
        disp_dm = resolve_dm_labels(raw_dm, disp_map)
        mi_dec = dict(mi_raw)
        mi_dec["dm"] = disp_dm
        if "vifs" in mi_raw:
            mi_dec["vifs"] = remap_term_dict(mi_raw["vifs"], raw_dm.term_labels, disp_dm.term_labels)
        fitted_models.append(mi_dec)

    n_mod = len(fitted_models)
    first_empty = len(fitted_models[0]["terms"]) == 0
    mod_lbls = [model_subscript_label(i + 1, True) for i in range(n_mod)]
    dep_disp = disp_map[dep]

    # 1. Model Summary Table (with `ddf` and Model 0 pseudo-R2 baseline matching `regressionlogistic.R`)
    sum_cols = [
        {"key": "mod", "label": "Model", "type": "string"},
        {"key": "dev", "label": "Deviance", "type": "number"},
        {"key": "aic", "label": "AIC", "type": "number"},
        {"key": "bic", "label": "BIC", "type": "number"},
        {"key": "dof", "label": "df", "type": "int"},
        {"key": "chi", "label": "\u0394\u03a7\u00b2", "type": "number"},
        {"key": "ddf", "label": "df", "type": "int"},
        {"key": "pvl", "label": "p", "type": "pvalue"},
        {"key": "fad", "label": "McFadden R\u00b2", "type": "number"},
        {"key": "nag", "label": "Nagelkerke R\u00b2", "type": "number"},
        {"key": "tju", "label": "Tjur R\u00b2", "type": "number"},
        {"key": "cas", "label": "Cox & Snell R\u00b2", "type": "number"},
    ]
    d_base = fitted_models[0]["deviance"]
    n_obs_total = len(dep_codes)
    sum_rows: list[dict[str, Any]] = []
    for i, mi in enumerate(fitted_models):
        if i == 0:
            chi_v = None
            ddf_v = None
            p_v = None
        else:
            prev = fitted_models[i - 1]
            chi_v = abs(prev["deviance"] - mi["deviance"])
            ddf_v = abs(prev["df_resid"] - mi["df_resid"])
            p_v = (
                float(stats.chi2.sf(chi_v, df=ddf_v))
                if ddf_v > 0 and math.isfinite(chi_v)
                else float("nan")
            )
        d_cur = mi["deviance"]
        r2_mcf_m = 1.0 - d_cur / d_base if d_base > 0.0 else 0.0
        r2_cs_m = 1.0 - math.exp((d_cur - d_base) / n_obs_total) if d_base > 0.0 else 0.0
        denom_nag_m = 1.0 - math.exp(-d_base / n_obs_total) if d_base > 0.0 else 0.0
        r2_nag_m = r2_cs_m / denom_nag_m if denom_nag_m > 0.0 else float("nan")
        sum_rows.append(
            {
                "mod": mod_lbls[i],
                "dev": mi["deviance"],
                "aic": mi["AIC"],
                "bic": mi["BIC"],
                "dof": mi["df_resid"],
                "chi": chi_v,
                "ddf": ddf_v,
                "pvl": p_v,
                "fad": float(r2_mcf_m),
                "nag": None if (i == 0 and first_empty) else float(r2_nag_m),
                "tju": mi["tju"],
                "cas": None if (i == 0 and first_empty) else float(r2_cs_m),
            }
        )
    report.table("modelSummary", f"Model Summary - {dep_disp}", columns=sum_cols, rows=sum_rows)

    # 2. Coefficients Table (+ separate `estimatesTableBootstrapping`)
    if opts.coefficientEstimate:
        # Compute pure X-standardized coefficients (continuous covariates scaled, factors untouched) matching `commonglm.R:.stdEst`
        std_betas_list: list[np.ndarray | None] = [None] * n_mod
        if opts.coefficientStandardized:
            df_std_cov = _standardize_df_covariates(df_sub, covs)
            w_arr_std = (
                np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
                if w_col
                else None
            )
            for i, mi in enumerate(fitted_models):
                if len(mi["terms"]) == 0:
                    continue
                dm_s = build_design_matrix(
                    df_std_cov,
                    mi["terms"],
                    facs,
                    disp_map,
                    intercept=opts.interceptTerm,
                    factor_levels_override=factor_levels,
                )
                std_betas_list[i] = fit_logistic_irls(dm_s.X, dep_codes, w_arr_std, has_intercept=opts.interceptTerm)["beta"]

        ci_pct = f"{opts.coefficientCiLevel * 100:g}"
        ci_over = f"{'Odds Ratio ' if opts.coefficientCiAsOddsRatio else ''}{ci_pct}% CI"
        est_cols: list[dict[str, Any]] = [
            {"key": "model", "label": "Model", "type": "string"},
            {"key": "param", "label": "", "type": "string"},
            {"key": "est", "label": "Estimate", "type": "number"},
            {"key": "se", "label": "Robust SE" if opts.robustSe else "Standard Error", "type": "number"},
        ]
        if opts.coefficientStandardized:
            est_cols.append({"key": "std", "label": "Standardized", "type": "number"})
        if opts.oddsRatio:
            est_cols.append({"key": "or", "label": "Odds Ratio", "type": "number"})
        est_cols.extend(
            [
                {"key": "zval", "label": "z", "type": "number"},
                {"key": "waldsta", "label": "Wald Statistic", "type": "number", "overtitle": "Wald Test"},
                {"key": "walddf", "label": "df", "type": "int", "overtitle": "Wald Test"},
                {"key": "pval", "label": "p", "type": "pvalue", "overtitle": "Wald Test"},
            ]
        )
        if opts.vovkSellke:
            est_cols.append({"key": "vsmpr", "label": "VS-MPR", "type": "number"})
        if opts.coefficientCi:
            est_cols.extend(
                [
                    {"key": "cilo", "label": "Lower bound", "type": "number", "overtitle": ci_over},
                    {"key": "ciup", "label": "Upper bound", "type": "number", "overtitle": ci_over},
                ]
            )

        z_crit = float(stats.norm.ppf(0.5 + 0.5 * opts.coefficientCiLevel))
        est_rows: list[dict[str, Any]] = []
        for i, mi in enumerate(fitted_models):
            dm: DesignMatrix = mi["dm"]
            sb_arr = std_betas_list[i]
            for k, lbl in enumerate(dm.col_names_paren):
                est = float(mi["beta"][k])
                se_v = float(mi["se_robust"][k]) if opts.robustSe else float(mi["se"][k])
                zv = est / se_v if math.isfinite(se_v) and se_v > 0.0 else float(mi["z"][k])
                pv = float(2.0 * stats.norm.sf(abs(zv))) if opts.robustSe else float(mi["p"][k])

                lo = est - z_crit * se_v
                hi = est + z_crit * se_v
                if opts.coefficientCiAsOddsRatio:
                    lo = math.exp(min(max(lo, -700.0), 700.0))
                    hi = math.exp(min(max(hi, -700.0), 700.0))

                if lbl == "(Intercept)" or sb_arr is None:
                    std_b = float("nan")
                else:
                    std_b = float(sb_arr[k])

                row: dict[str, Any] = {
                    "model": mod_lbls[i],
                    "param": lbl,
                    "est": est,
                    "se": se_v,
                    "zval": zv,
                    "waldsta": zv ** 2 if math.isfinite(zv) else float("nan"),
                    "walddf": 1,
                    "pval": pv,
                }
                if opts.coefficientStandardized:
                    row["std"] = std_b
                if opts.oddsRatio:
                    row["or"] = math.exp(min(max(est, -700.0), 700.0)) if math.isfinite(est) else float("nan")
                if opts.vovkSellke:
                    row["vsmpr"] = vovk_sellke_mpr(pv)
                if opts.coefficientCi:
                    row["cilo"] = lo
                    row["ciup"] = hi
                est_rows.append(row)
        report.table(
            "estimatesTable",
            "Coefficients",
            columns=est_cols,
            rows=est_rows,
            footnotes=[{"id": "lvl", "text": f"{dep_disp} level '{dep_levels[1]}' coded as class 1."}],
        )

        if opts.coefficientBootstrap:
            # Loop per block outside @jasp.step; format SE/std/OR/BCa CIs outside so toggling them hits cache
            boot_res: list[dict[str, Any]] = []
            fac_set_all = set(facs)
            for mi in fitted_models:
                b_terms = mi["terms"]
                b_vars = sorted({v for t in b_terms for v in t})
                b_cols_keep = list(dict.fromkeys(c for c in (w_col, *b_vars) if c))
                b_facs = [f for f in facs if f in b_vars]
                b_covs = [c for c in covs if c in b_vars]
                b_lvls = {f: factor_levels[f] for f in b_facs if f in fac_set_all}
                df_blk = df_sub.select(b_cols_keep) if b_cols_keep else None
                raw_b = _logit_boot_block_step(
                    df_block=df_blk,
                    y01=dep_codes,
                    w_col=w_col,
                    factor_cols=b_facs,
                    factor_levels=b_lvls,
                    terms=b_terms,
                    intercept=opts.interceptTerm,
                    R_boot=opts.coefficientBootstrapSamples,
                    seed=1,
                )
                t0 = raw_b["t0"]
                boot_mat = raw_b["boot_mat"]
                rse_mat = raw_b["rse_mat"]
                jack_mat = raw_b["jack_mat"]
                p_b = len(t0)
                if p_b == 0:
                    boot_res.append({"est": np.empty(0), "bias": np.empty(0), "se": np.empty(0), "std": np.empty(0), "or": np.empty(0), "lo": np.empty(0), "hi": np.empty(0)})
                    continue
                if opts.coefficientStandardized:
                    std_mat = _logit_boot_std_block_step(
                        df_block=df_blk,
                        y01=dep_codes,
                        w_col=w_col,
                        cov_cols=b_covs,
                        factor_cols=b_facs,
                        factor_levels=b_lvls,
                        terms=b_terms,
                        intercept=opts.interceptTerm,
                        R_boot=opts.coefficientBootstrapSamples,
                        seed=1,
                    )
                    std_b = np.nanmedian(std_mat, axis=0)
                else:
                    std_b = np.full(p_b, float("nan"), dtype=np.float64)
                est_b = np.nanmedian(boot_mat, axis=0)
                bias_b = np.nanmean(boot_mat, axis=0) - t0
                se_b = np.nanmedian(rse_mat, axis=0) if opts.robustSe else np.nanstd(boot_mat, axis=0, ddof=1)
                or_b = np.nanmedian(np.exp(np.clip(boot_mat, -700.0, 700.0)), axis=0)
                lo_b = np.empty(p_b, dtype=np.float64)
                hi_b = np.empty(p_b, dtype=np.float64)
                for k in range(p_b):
                    jv = jack_mat[:, k] if jack_mat is not None else None
                    lo_b[k], hi_b[k] = bca_bootstrap_ci(boot_mat[:, k], float(t0[k]), jv, opts.coefficientCiLevel)
                boot_res.append({"est": est_b, "bias": bias_b, "se": se_b, "std": std_b, "or": or_b, "lo": lo_b, "hi": hi_b})
            b_cols: list[dict[str, Any]] = [
                {"key": "model", "label": "Model", "type": "string"},
                {"key": "param", "label": "", "type": "string"},
                {"key": "est", "label": "Estimate", "type": "number"},
                {"key": "bias", "label": "Bias", "type": "number"},
                {"key": "se", "label": "Robust SE" if opts.robustSe else "Standard Error", "type": "number"},
            ]
            if opts.coefficientStandardized:
                b_cols.append({"key": "std", "label": "Standardized", "type": "number"})
            if opts.oddsRatio:
                b_cols.append({"key": "or", "label": "Odds Ratio", "type": "number"})
            if opts.coefficientCi:
                b_cols.extend(
                    [
                        {"key": "cilo", "label": "Lower bound", "type": "number", "overtitle": ci_over},
                        {"key": "ciup", "label": "Upper bound", "type": "number", "overtitle": ci_over},
                    ]
                )
            b_rows: list[dict[str, Any]] = []
            for i, mi in enumerate(fitted_models):
                dm = mi["dm"]
                bi = boot_res[i]
                for k, lbl in enumerate(dm.col_names_paren):
                    lo_b = float(bi["lo"][k])
                    hi_b = float(bi["hi"][k])
                    if opts.coefficientCiAsOddsRatio:
                        lo_b = math.exp(min(max(lo_b, -700.0), 700.0))
                        hi_b = math.exp(min(max(hi_b, -700.0), 700.0))
                    brow: dict[str, Any] = {
                        "model": mod_lbls[i],
                        "param": lbl,
                        "est": float(bi["est"][k]),
                        "bias": float(bi["bias"][k]),
                        "se": float(bi["se"][k]),
                    }
                    if opts.coefficientStandardized:
                        brow["std"] = float("nan") if lbl == "(Intercept)" else float(bi["std"][k])
                    if opts.oddsRatio:
                        brow["or"] = float(bi["or"][k])
                    if opts.coefficientCi:
                        brow["cilo"] = lo_b
                        brow["ciup"] = hi_b
                    b_rows.append(brow)
            if b_rows:
                report.table(
                    "estimatesTableBootstrapping",
                    "Bootstrap Coefficients",
                    columns=b_cols,
                    rows=b_rows,
                    footnotes=[
                        {"id": "boot_n", "text": f"Bootstrapping based on {opts.coefficientBootstrapSamples} replicates. Coefficient estimate is based on the median of the bootstrap distribution."}
                    ],
                )

    final = fitted_models[-1]
    final_dm: DesignMatrix = final["dm"]

    # 3. Factor Descriptives
    if opts.descriptives and facs:
        fd_rows: list[dict[str, Any]] = []
        for fc in facs:
            f_disp = disp_map[fc]
            vals = [format_level_value(v) for v in df_sub.get_column(fc).to_list()]
            for lv in factor_levels[fc]:
                fd_rows.append({"Factor": f_disp, "Level": lv, "N": sum(1 for v in vals if v == lv)})
        report.table(
            "factorDescriptives",
            "Factor Descriptives",
            columns=[
                {"key": "Factor", "label": "Factor", "type": "string"},
                {"key": "Level", "label": "Level", "type": "string"},
                {"key": "N", "label": "N", "type": "int"},
            ],
            rows=fd_rows,
        )

    # 4. Multicollinearity Diagnostics
    if opts.multicollinearity and final["vifs"] is not None:
        mc_rows = [
            {
                "var": t_lbl,
                "tolerance": 1.0 / v if math.isfinite(v) and v > 0.0 else float("nan"),
                "VIF": float(v),
            }
            for t_lbl, v in final["vifs"].items()
        ]
        report.table(
            "multicolliTable",
            "Multicollinearity Diagnostics",
            columns=[
                {"key": "var", "label": "", "type": "string"},
                {"key": "tolerance", "label": "Tolerance", "type": "number"},
                {"key": "VIF", "label": "VIF", "type": "number"},
            ],
            rows=mc_rows,
        )

    # 5. Confusion Matrix & Performance Metrics
    met = final["metrics"]
    if opts.confusionMatrix:
        (tn, fp), (fn, tp) = met["confusion"]
        pct0 = 100.0 * tn / max(tn + fp, 1)
        pct1 = 100.0 * tp / max(fn + tp, 1)
        ovr = 100.0 * (tn + tp) / max(tn + fp + fn + tp, 1)
        report.table(
            "confusionMatrix",
            "Confusion Matrix",
            columns=[
                {"key": "obs", "label": "Observed", "type": "string"},
                {"key": "pred0", "label": dep_levels[0], "type": "int", "overtitle": "Predicted"},
                {"key": "pred1", "label": dep_levels[1], "type": "int", "overtitle": "Predicted"},
                {"key": "perCorrect", "label": "% Correct", "type": "number"},
            ],
            rows=[
                {"obs": dep_levels[0], "pred0": tn, "pred1": fp, "perCorrect": pct0},
                {"obs": dep_levels[1], "pred0": fn, "pred1": tp, "perCorrect": pct1},
                {"obs": "Overall % Correct", "pred0": None, "pred1": None, "perCorrect": ovr},
            ],
        )

    pm_rows: list[dict[str, Any]] = []
    if opts.accuracy:
        pm_rows.append({"met": "Accuracy", "val": met["accuracy"]})
    if opts.auc:
        pm_rows.append({"met": "AUC", "val": met["auc"]})
    if opts.sensitivity:
        pm_rows.append({"met": "Sensitivity", "val": met["sensitivity"]})
    if opts.specificity:
        pm_rows.append({"met": "Specificity", "val": met["specificity"]})
    if opts.precision:
        pm_rows.append({"met": "Precision", "val": met["precision"]})
    if opts.fMeasure:
        pm_rows.append({"met": "F-measure", "val": met["f_measure"]})
    if opts.brierScore:
        pm_rows.append({"met": "Brier score", "val": met["brier"]})
    if opts.hMeasure:
        pm_rows.append({"met": "H-measure", "val": met["h_measure"]})
    if pm_rows:
        report.table(
            "performanceMetrics",
            "Performance Metrics",
            columns=[
                {"key": "met", "label": "Metric", "type": "string"},
                {"key": "val", "label": "Value", "type": "number"},
            ],
            rows=pm_rows,
        )

    # 6. Casewise Diagnostics (aligned with R `.glmInfluenceTableFill`)
    if opts.residualCasewiseDiagnostic:
        r_use = final["rstandard_pear"] if opts.residualType == "pearson" else final["rstandard_dev"]
        n_obs = len(dep_codes)
        mahal = np.full(n_obs, float("nan"), dtype=np.float64)
        pred_cols_idx = [k for k in final["keep_idx"] if final_dm.assign[k] > 0]
        if pred_cols_idx:
            Xm = final_dm.X[:, pred_cols_idx]
            try:
                diff_m = Xm - np.mean(Xm, axis=0)
                col_sc = np.max(np.abs(diff_m), axis=0)
                col_sc = np.where((col_sc > 0.0) & np.isfinite(col_sc), col_sc, 1.0)
                diff_s = diff_m / col_sc[None, :]
                inv_cov = np.linalg.pinv(np.atleast_2d(np.cov(diff_s, rowvar=False)))
                mahal = np.sum((diff_s @ inv_cov) * diff_s, axis=1)
            except Exception:
                pass

        if opts.residualCasewiseDiagnosticType == "outliersOutside":
            keep_obs = [i for i in range(n_obs) if abs(r_use[i]) > opts.residualCasewiseDiagnosticZThreshold]
        elif opts.residualCasewiseDiagnosticType == "cooksDistance":
            keep_obs = [i for i in range(n_obs) if final["cooks"][i] > opts.residualCasewiseDiagnosticCooksDistanceThreshold]
        else:
            keep_obs = list(range(n_obs))

        cw_cols: list[dict[str, Any]] = [
            {"key": "caseN", "label": "Case Number", "type": "int"},
            {"key": "stdResidual", "label": "Std. Residual", "type": "number"},
            {"key": "dependent", "label": dep_disp, "type": "string"},
            {"key": "predicted", "label": "Predicted Value", "type": "number"},
            {"key": "residual", "label": "Residual", "type": "number"},
            {"key": "cooksDistance", "label": "Cook's Distance", "type": "number"},
        ]
        if opts.dffits:
            cw_cols.append({"key": "dffits", "label": "DFFITS", "type": "number"})
        if opts.covarianceRatio:
            cw_cols.append({"key": "covratio", "label": "Covariance Ratio", "type": "number"})
        if opts.leverage:
            cw_cols.append({"key": "leverage", "label": "Leverage", "type": "number"})
        if opts.mahalanobis:
            cw_cols.append({"key": "mahalanobis", "label": "Mahalanobis", "type": "number"})
        if opts.dfbetas:
            for k in final["keep_idx"]:
                cw_cols.append({"key": f"dfb_{k}", "label": f"DFBETA ({final_dm.col_names_paren[k]})", "type": "number"})

        cw_rows: list[dict[str, Any]] = []
        for idx in keep_obs:
            row: dict[str, Any] = {
                "caseN": int(rids[idx]) + 1,
                "stdResidual": float(r_use[idx]),
                "dependent": dep_levels[int(dep_codes[idx])],
                "predicted": float(final["fitted"][idx]),
                "residual": float(final["residuals_work"][idx]),
                "cooksDistance": float(final["cooks"][idx]),
            }
            if opts.dffits:
                row["dffits"] = float(final["dffits"][idx])
            if opts.covarianceRatio:
                row["covratio"] = float(final["covratio"][idx])
            if opts.leverage:
                row["leverage"] = float(final["hat"][idx])
            if opts.mahalanobis:
                row["mahalanobis"] = float(mahal[idx])
            if opts.dfbetas:
                for k in final["keep_idx"]:
                    row[f"dfb_{k}"] = float(final["dfbetas"][idx, k])
            cw_rows.append(row)
        report.table("casewiseTable", "Casewise Diagnostics", columns=cw_cols, rows=cw_rows)

    # 7. Plots
    pw_w = max(opts.plotWidth, 320)
    pw_h = max(opts.plotHeight, 240)
    res_vec = final["rstandard_pear"] if opts.residualType == "pearson" else final["rstandard_dev"]
    res_lbl = "Std. Pearson Residuals" if opts.residualType == "pearson" else "Std. Deviance Residuals"
    main_preds = list(dict.fromkeys(t[0] for t in final["terms"] if len(t) == 1))

    if opts.conditionalEstimatePlot:
        z_ci = float(stats.norm.ppf(0.5 + 0.5 * opts.conditionalEstimatePlotCi))
        cov_means = {
            c: float(np.mean(np.asarray(df_sub.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)))
            for c in covs
        }
        keep_idx = final["keep_idx"]
        b_a = np.where(np.isfinite(final["beta"][keep_idx]), final["beta"][keep_idx], 0.0) if keep_idx else np.empty(0)
        vc_a = final["vcov"][np.ix_(keep_idx, keep_idx)] if keep_idx else np.empty((0, 0))

        for j, pv in enumerate(main_preds, start=1):
            if pv in facs:
                lvls_p = factor_levels.get(pv, [])
                if not lvls_p:
                    continue
                nd_d: dict[str, Any] = {pv: lvls_p}
                for c in covs:
                    nd_d[c] = [cov_means[c]] * len(lvls_p)
                for f in facs:
                    if f != pv:
                        nd_d[f] = [factor_levels[f][0]] * len(lvls_p)
                dm_g = build_design_matrix(
                    pl.DataFrame(nd_d),
                    final["terms"],
                    facs,
                    disp_map,
                    intercept=opts.interceptTerm,
                    factor_levels_override=factor_levels,
                )
                Xg = dm_g.X[:, keep_idx] if keep_idx else np.empty((len(lvls_p), 0))
                eta_g = Xg @ b_a if keep_idx else np.zeros(len(lvls_p))
                se_g = np.sqrt(np.maximum(np.sum((Xg @ vc_a) * Xg, axis=1), 0.0)) if keep_idx else np.zeros(len(lvls_p))
                fit_p = special.expit(eta_g)
                lo_p = special.expit(eta_g - z_ci * se_g)
                hi_p = special.expit(eta_g + z_ci * se_g)
                plt = plot_multi_interval(
                    lvls_p,
                    fit_p.tolist(),
                    lo_p.tolist(),
                    hi_p.tolist(),
                    x_label=disp_map[pv],
                    y_label=f"P({dep_disp} = {dep_levels[1]})",
                    interval_label=f"{opts.conditionalEstimatePlotCi * 100:g}% CI",
                    connect=True,
                    width=460,
                    height=320,
                )
            else:
                xv = np.asarray(df_sub.get_column(pv).cast(pl.Float64).to_numpy(), dtype=np.float64)
                gx = np.linspace(float(np.min(xv)), float(np.max(xv)), 60)
                nd_d = {}
                for c in covs:
                    nd_d[c] = gx.tolist() if c == pv else [cov_means[c]] * 60
                for f in facs:
                    nd_d[f] = [factor_levels[f][0]] * 60
                dm_g = build_design_matrix(
                    pl.DataFrame(nd_d),
                    final["terms"],
                    facs,
                    disp_map,
                    intercept=opts.interceptTerm,
                    factor_levels_override=factor_levels,
                )
                Xg = dm_g.X[:, keep_idx] if keep_idx else np.empty((60, 0))
                eta_g = Xg @ b_a if keep_idx else np.zeros(60)
                se_g = np.sqrt(np.maximum(np.sum((Xg @ vc_a) * Xg, axis=1), 0.0)) if keep_idx else np.zeros(60)
                fit_p = special.expit(eta_g)
                lo_p = special.expit(eta_g - z_ci * se_g)
                hi_p = special.expit(eta_g + z_ci * se_g)
                plt = plot_logistic_prob(
                    xv,
                    dep_codes.astype(np.float64),
                    gx,
                    fit_p,
                    lo_p,
                    hi_p,
                    row_ids=rids,
                    x_label=disp_map[pv],
                    y_label=f"P({dep_disp} = {dep_levels[1]})",
                    show_points=opts.conditionalEstimatePlotPoints,
                    width=460,
                    height=320,
                )
            report.plot(f"conditionalEstimatePlot_{j}", f"Conditional Estimate: {disp_map[pv]}", plt, width=460, height=320)

    if opts.residualVsFittedPlot:
        plt = jg.residuals_plot(
            final["fitted"],
            res_vec,
            row_ids=rids,
            x_label="Predicted Probability",
            y_label=res_lbl,
            width=460,
            height=320,
        )
        report.plot("residualVsFittedPlot", "Residuals vs. Predicted", plt, width=460, height=320)

    if opts.residualVsPredictorPlot:
        for j, pv in enumerate(main_preds, start=1):
            if pv in facs:
                plt = plot_factor_residuals(
                    df_sub.get_column(pv).to_list(),
                    res_vec,
                    row_ids=rids,
                    group_order=factor_levels.get(pv),
                    x_label=disp_map[pv],
                    y_label=res_lbl,
                    width=460,
                    height=320,
                )
            else:
                xv = np.asarray(df_sub.get_column(pv).cast(pl.Float64).to_numpy(), dtype=np.float64)
                plt = jg.residuals_plot(
                    xv,
                    res_vec,
                    row_ids=rids,
                    x_label=disp_map[pv],
                    y_label=res_lbl,
                    width=460,
                    height=320,
                )
            if plt is not None:
                report.plot(f"residualVsPredictorPlot_{j}", f"Residuals vs. {disp_map[pv]}", plt, width=460, height=320)

    if opts.squaredPearsonResidualVsFittedPlot:
        plt = jg.residuals_plot(
            final["fitted"],
            final["residuals_pear"] ** 2,
            row_ids=rids,
            x_label="Predicted Probability",
            y_label="Squared Pearson Residuals",
            zero_line=False,
            width=460,
            height=320,
        )
        report.plot("squaredPearsonPlot", "Squared Pearson Residuals vs. Predicted", plt, width=460, height=320)

    if opts.independentVsPredictedPlot:
        y_val = final["linear_pred"] if opts.independentVsPredictedPlotUseLogit else final["fitted"]
        y_lbl = "Logit Predicted Probability" if opts.independentVsPredictedPlotUseLogit else "Predicted Probability"
        reg_t = "linear" if opts.independentVsPredictedPlotUseLogit else "smooth"
        terms_ivp = [
            t for t in final["terms"]
            if (len(t) == 1 or (opts.independentVsPredictedPlotIncludeInteractions and len(t) == 2 and t[0] != t[1]))
        ]
        ivp_idx = 0
        for term in terms_ivp:
            if len(term) == 1:
                pv = term[0]
                ivp_idx += 1
                if pv in facs:
                    plt = plot_factor_residuals(
                        df_sub.get_column(pv).to_list(),
                        y_val,
                        row_ids=rids,
                        group_order=factor_levels.get(pv),
                        x_label=disp_map[pv],
                        y_label=y_lbl,
                        width=460,
                        height=320,
                    )
                    if plt is not None:
                        report.plot(f"indepVsPredPlot_{ivp_idx}", f"{disp_map[pv]} vs. Predicted", plt, width=460, height=320)
                else:
                    xv = np.asarray(df_sub.get_column(pv).cast(pl.Float64).to_numpy(), dtype=np.float64)
                    plt = jg.scatter(
                        xv,
                        y_val,
                        row_ids=rids.tolist(),
                        x_label=disp_map[pv],
                        y_label=y_lbl,
                        add_regression=True,
                        regression_type=reg_t,
                        show_ci=True,
                        width=460,
                        height=340,
                    )
                    report.plot(f"indepVsPredPlot_{ivp_idx}", f"{disp_map[pv]} vs. Predicted", plt, width=460, height=340)
            else:
                v_a, v_b = term[0], term[1]
                fac_in = [v for v in term if v in facs]
                pairs_ab = [(v_b, v_a)] if len(fac_in) == 1 and fac_in[0] == v_a else ([(v_a, v_b)] if len(fac_in) == 1 else [(v_a, v_b), (v_b, v_a)])
                for x_v, g_v in pairs_ab:
                    ivp_idx += 1
                    if g_v in facs:
                        g_ser = [format_level_value(val) for val in df_sub.get_column(g_v).to_list()]
                        g_ord = [lv for lv in factor_levels.get(g_v, []) if lv in set(g_ser)]
                        g_title = disp_map[g_v]
                    else:
                        g_raw = np.asarray(df_sub.get_column(g_v).cast(pl.Float64).to_numpy(), dtype=np.float64)
                        if len(np.unique(g_raw)) > 5:
                            qs = np.unique(np.quantile(g_raw, [0.0, 0.25, 0.5, 0.75, 1.0]))
                            if len(qs) >= 2:
                                bi_idx = np.clip(np.searchsorted(qs[1:-1], g_raw, side="right"), 0, len(qs) - 2)
                                g_ser = [f"[{qs[k]:.2f}, {qs[k + 1]:.2f}]" for k in bi_idx]
                                g_ord = [f"[{qs[k]:.2f}, {qs[k + 1]:.2f}]" for k in range(len(qs) - 1)]
                            else:
                                g_ser = [f"{val:.3g}" for val in g_raw]
                                g_ord = list(dict.fromkeys(g_ser))
                            g_title = f"{disp_map[g_v]}_binned"
                        else:
                            g_ser = [f"{val:.3g}" for val in g_raw]
                            g_ord = [f"{val:.3g}" for val in sorted(set(g_raw.tolist()))]
                            g_title = disp_map[g_v]
                    if x_v in facs:
                        x_ser = [format_level_value(val) for val in df_sub.get_column(x_v).to_list()]
                        x_ord = [lv for lv in factor_levels.get(x_v, []) if lv in set(x_ser)]
                        g_x_i: list[str] = []
                        g_l_i: list[str] = []
                        ests_i: list[float] = []
                        los_i: list[float] = []
                        his_i: list[float] = []
                        for xv_l in x_ord:
                            for gv_l in g_ord:
                                vals_c = np.asarray([float(y_val[k]) for k in range(len(y_val)) if x_ser[k] == xv_l and g_ser[k] == gv_l], dtype=np.float64)
                                vals_c = vals_c[np.isfinite(vals_c)]
                                if len(vals_c) == 0:
                                    continue
                                mn = float(np.mean(vals_c))
                                se = safe_std(vals_c, ddof=1) / math.sqrt(len(vals_c)) if len(vals_c) > 1 else 0.0
                                ci_w = float(stats.t.ppf(0.975, df=len(vals_c) - 1)) * se if len(vals_c) > 1 else 0.0
                                g_x_i.append(xv_l)
                                g_l_i.append(gv_l)
                                ests_i.append(mn)
                                los_i.append(mn - ci_w)
                                his_i.append(mn + ci_w)
                        if ests_i:
                            plt = plot_multi_interval(
                                g_x_i,
                                ests_i,
                                los_i,
                                his_i,
                                lines=g_l_i,
                                x_label=disp_map[x_v],
                                y_label=y_lbl,
                                line_label=g_title,
                                width=460,
                                height=320,
                            )
                            report.plot(f"indepVsPredPlot_{ivp_idx}", f"{disp_map[x_v]} * {disp_map[g_v]} vs. Predicted", plt, width=460, height=320)
                    else:
                        xv = np.asarray(df_sub.get_column(x_v).cast(pl.Float64).to_numpy(), dtype=np.float64)
                        plt = jg.scatter(
                            xv,
                            y_val,
                            row_ids=rids.tolist(),
                            groups=g_ser,
                            group_order=g_ord,
                            x_label=disp_map[x_v],
                            y_label=y_lbl,
                            group_label=g_title,
                            add_regression=True,
                            regression_type=reg_t,
                            show_ci=False,
                            width=460,
                            height=340,
                        )
                        report.plot(f"indepVsPredPlot_{ivp_idx}", f"{disp_map[x_v]} * {disp_map[g_v]} vs. Predicted", plt, width=460, height=340)

    if opts.rocPlot or opts.precisionRecallPlot:
        p_hat = np.asarray(final["fitted"], dtype=np.float64)
        pos_sorted = np.sort(p_hat[dep_codes == 1])
        neg_sorted = np.sort(p_hat[dep_codes == 0])
        n_pos = len(pos_sorted)
        n_neg = len(neg_sorted)
        n_tot = n_pos + n_neg
        uniq_desc = np.unique(p_hat)[::-1]
        tp_emp = (n_pos - np.searchsorted(pos_sorted, uniq_desc, side="left")).astype(np.float64)
        fp_emp = (n_neg - np.searchsorted(neg_sorted, uniq_desc, side="left")).astype(np.float64)
        tpr_emp = (tp_emp / n_pos) if n_pos > 0 else np.zeros_like(tp_emp)
        fpr_emp = (fp_emp / n_neg) if n_neg > 0 else np.zeros_like(fp_emp)

        if opts.rocPlot:
            cuts_r = np.concatenate([[1.0], uniq_desc, [0.0]])
            tpr_r = np.concatenate([[0.0], tpr_emp, [1.0 if n_pos > 0 else 0.0]])
            fpr_r = np.concatenate([[0.0], fpr_emp, [1.0 if n_neg > 0 else 0.0]])
            plt_roc = plot_roc_or_pr_with_cutoffs(
                fpr_r,
                tpr_r,
                cuts_r,
                x_label="False Positive Rate (1 - Specificity)",
                y_label="True Positive Rate (Sensitivity)",
                diagonal=True,
                show_labels=opts.rocPlotCutoffLabel,
                cutoff_step=opts.rocPlotCutoffStep,
                width=420,
                height=340,
            )
            report.plot("rocPlot", "ROC Curve", plt_roc, width=420, height=340)
        if opts.precisionRecallPlot:
            prec_emp = np.where((tp_emp + fp_emp) > 0.0, tp_emp / np.maximum(tp_emp + fp_emp, 1.0), 1.0)
            prev = (float(n_pos) / float(n_tot)) if n_tot > 0 else 1.0
            cuts_p = np.concatenate([[1.0], uniq_desc, [0.0]])
            tpr_p = np.concatenate([[0.0], tpr_emp, [1.0 if n_pos > 0 else 0.0]])
            prec_p = np.concatenate([[1.0], prec_emp, [prev]])
            plt_pr = plot_roc_or_pr_with_cutoffs(
                tpr_p,
                prec_p,
                cuts_p,
                x_label="Recall (Sensitivity)",
                y_label="Precision (PPV)",
                diagonal=False,
                show_labels=opts.precisionRecallPlotCutoffLabel,
                cutoff_step=opts.precisionRecallPlotCutoffStep,
                width=420,
                height=340,
            )
            report.plot("prPlot", "Precision-Recall Curve", plt_pr, width=420, height=340)

    # 8. Export Residuals & Predictions (`raw` saves GLM working residuals matching R `model$residuals`)
    if opts.residualsSavedToData and opts.residualsSavedToDataColumn.strip():
        res_save = {
            "raw": final["residuals_work"],
            "standard": final["rstandard_dev"],
            "student": final["rstudent"],
        }[opts.residualsSavedToDataType]
        report.output_column(
            "residualsSaved",
            name=opts.residualsSavedToDataColumn.strip(),
            values=res_save.tolist(),
            target=data,
            column_type="scale",
            row_ids=rids,
            description=f"Logistic regression residuals ({opts.residualsSavedToDataType})",
        )

    if opts.predictionsSavedToData and opts.predictionsSavedToDataColumn.strip():
        report.output_column(
            "predictionsSaved",
            name=opts.predictionsSavedToDataColumn.strip(),
            values=final["fitted"].tolist(),
            target=data,
            column_type="scale",
            row_ids=rids,
            description="Logistic regression predicted probability",
        )

    return report
