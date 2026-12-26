"""Linear Regression (Hierarchical/Stepwise OLS/WLS, Diagnostics, Optimizer, Plots, Export)."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, Field, field_validator, model_validator
from scipy import optimize, stats

import jasp
import jasp_graphs as jg

from ._common import (
    DesignMatrix,
    bca_bootstrap_ci,
    bca_bootstrap_pval,
    build_design_matrix,
    coerce_float,
    coerce_single_str,
    coerce_str_list,
    collinearity_diagnostics,
    durbin_watson_stats,
    extract_df_with_row_ids,
    factor_levels_and_codes,
    format_equation,
    format_level_value,
    format_term_display,
    model_subscript_label,
    normalize_ci_level,
    parse_reg_blocks,
    plot_multi_interval,
    plot_optimizer_curve,
    remap_term_dict,
    resolve_dm_labels,
    safe_scale_vec,
    safe_std,
    scatter_with_fit,
    vif_from_vcov,
    vovk_sellke_mpr,
)


class RegressionLinearOptions(BaseModel):
    dependent: str = jasp.Var()
    method: Literal["enter", "backward", "forward", "stepwise"] = "enter"
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)
    factors: list[str] = jasp.Vars(min_levels=2)
    weights: str = jasp.Var()
    modelTerms: Any = Field(default_factory=list)
    nested: bool = True
    interceptTerm: bool = True
    quadraticTerms: bool = False
    rSquaredChange: bool = False
    fChange: bool = False
    modelAICBIC: bool = False
    residualDurbinWatson: bool = False
    coefficientEstimate: bool = True
    coefficientBootstrap: bool = False
    coefficientBootstrapSamples: int = 5000
    coefficientCi: bool = False
    coefficientCiLevel: float = 0.95
    collinearityStatistic: bool = False
    vovkSellke: bool = False
    modelFit: bool = False
    descriptives: bool = False
    partAndPartialCorrelation: bool = False
    covarianceMatrix: bool = False
    collinearityDiagnostic: bool = False
    equationTable: bool = False
    steppingMethodCriteriaType: Literal["pValue", "fValue"] = "pValue"
    steppingMethodCriteriaPEntry: float = 0.05
    steppingMethodCriteriaPRemoval: float = 0.10
    steppingMethodCriteriaFEntry: float = 3.84
    steppingMethodCriteriaFRemoval: float = 2.71
    naAction: Literal["listwise", "pairwise"] = "listwise"
    residualVsDependentPlot: bool = False
    residualVsCovariatePlot: bool = False
    residualVsFittedPlot: bool = False
    residualHistogramPlot: bool = False
    residualHistogramStandardizedPlot: bool = False
    residualQqPlot: bool = False
    qqPlotCi: bool = False
    qqPlotCiLevel: float = 0.95
    partialResidualPlot: bool = False
    partialResidualPlotCi: bool = False
    partialResidualPlotCiLevel: float = 0.95
    partialResidualPlotPredictionInterval: bool = False
    partialResidualPlotPredictionIntervalLevel: float = 0.95
    marginalPlot: bool = False
    marginalPlotCi: bool = False
    marginalPlotCiLevel: float = 0.95
    marginalPlotPredictionInterval: bool = False
    marginalPlotPredictionIntervalLevel: float = 0.95
    descriptivePlotHorizontalAxis: str = ""
    descriptivePlotSeparateLines: str = ""
    descriptivePlotSeparatePlot: str = ""
    descriptivePlotScaleGroupingMethod: Literal["sd", "percentile"] = "sd"
    descriptivePlotScaleGroups: int = 3
    descriptivePlotScaleGroupLabels: list[Any] = Field(default_factory=list)
    label: Any = None  # QML rowComponent sub-control inside descriptivePlotScaleGroupLabels
    descriptivePlotDataPoints: bool = True
    descriptivePlotErrorBar: bool = True
    descriptivePlotCiLevel: float = 0.95
    optimizationSolutionTable: bool = False
    optimizationPlot: bool = False
    optimizationPlotCustomParameters: bool = False
    optimizationPlotCustomParameterValues: list[Any] = Field(default_factory=list)
    value: Any = None  # QML rowComponent sub-control inside optimizationPlotCustomParameterValues
    responseOptimizerManualBounds: bool = False
    responseOptimizerLowerBound: float = 0.0
    responseOptimizerUpperBound: float = 1.0
    responseOptimizerManualTarget: bool = False
    responseOptimizerTarget: float = 0.5
    responseOptimizerGoal: Literal["maximize", "minimize", "target"] = "maximize"
    responseOptimizerWeight: float = 1.0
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

    @field_validator(
        "dependent",
        "weights",
        "descriptivePlotHorizontalAxis",
        "descriptivePlotSeparateLines",
        "descriptivePlotSeparatePlot",
        mode="before",
    )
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
        for k in (
            "coefficientCiLevel",
            "qqPlotCiLevel",
            "partialResidualPlotCiLevel",
            "partialResidualPlotPredictionIntervalLevel",
            "marginalPlotCiLevel",
            "marginalPlotPredictionIntervalLevel",
            "descriptivePlotCiLevel",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("coefficientBootstrapSamples", "descriptivePlotScaleGroups", "plotWidth", "plotHeight"):
            if k in out:
                fv = coerce_float(out[k])
                if fv is not None:
                    out[k] = int(round(fv))
        for qml_list_key in (
            "optimizationPlotCustomParameterValues",
            "descriptivePlotScaleGroupLabels",
            "modelTerms",
        ):
            if qml_list_key in out and isinstance(out[qml_list_key], dict):
                val = out[qml_list_key].get("value", [])
                out[qml_list_key] = val if isinstance(val, list) else ([val] if val else [])
        return out


def _fit_ols_core(
    y: np.ndarray,
    dm: DesignMatrix,
    w: np.ndarray | None,
    *,
    compute_full_diagnostics: bool = True,
) -> dict[str, Any]:
    """Fit weighted/unweighted OLS via SVD rank determination matching R `lm.fit`."""
    n = len(y)
    X = dm.X
    p = X.shape[1]
    w_vec = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    sq_w = np.sqrt(w_vec)

    y_scale = float(np.max(np.abs(y * sq_w))) if n > 0 else 1.0
    if not (math.isfinite(y_scale) and y_scale > 0.0):
        y_scale = 1.0
    with np.errstate(over="ignore"):
        y_scale_sq = np.float64(y_scale) ** 2

    if p == 0:
        beta = np.empty(0, dtype=np.float64)
        se = np.empty(0, dtype=np.float64)
        tvals = np.empty(0, dtype=np.float64)
        pvals = np.empty(0, dtype=np.float64)
        fitted = np.zeros(n, dtype=np.float64)
        resid = y.copy()
        resid_s = y / y_scale
        rank = 0
        vcov = np.empty((0, 0), dtype=np.float64)
        vcov_s = np.empty((0, 0), dtype=np.float64)
        col_scales = np.empty(0, dtype=np.float64)
        hat = np.zeros(n, dtype=np.float64)
        keep_idx: list[int] = []
    else:
        Xw = X * sq_w[:, None]
        yw_s = (y * sq_w) / y_scale
        col_scales = np.max(np.abs(Xw), axis=0)
        col_scales = np.where((col_scales > 0.0) & np.isfinite(col_scales), col_scales, 1.0)
        Xw_s = Xw / col_scales[None, :]

        _, s_vals, _ = np.linalg.svd(Xw_s, full_matrices=False)
        # Check collinearity column-by-column via QR on column-normalized Xw_s
        _, R_full = np.linalg.qr(Xw_s, mode="reduced")
        diag_r = np.abs(np.diag(R_full))
        r_tol = 1e-7 * (diag_r[0] if len(diag_r) > 0 and diag_r[0] > 0 else 1.0)
        keep_idx = [j for j in range(p) if diag_r[j] > r_tol]
        if not keep_idx and p > 0 and s_vals[0] > 0:
            keep_idx = [0]
        rank = len(keep_idx)

        cs_act = col_scales[keep_idx]
        X_act_s = X[:, keep_idx] / cs_act[None, :]
        Xw_act_s = Xw_s[:, keep_idx]
        Q_act, R_act = np.linalg.qr(Xw_act_s, mode="reduced")
        beta_act_s = np.linalg.solve(R_act, Q_act.T @ yw_s)
        beta_act = (beta_act_s * y_scale) / cs_act

        beta = np.full(p, float("nan"), dtype=np.float64)
        beta[keep_idx] = beta_act
        fitted_s = X_act_s @ beta_act_s
        fitted = fitted_s * y_scale
        resid_s = (y / y_scale) - fitted_s
        resid = y - fitted
        hat = np.sum(Q_act ** 2, axis=1)

        df_r = n - rank
        ss_res_s = float(np.sum(w_vec * (resid_s ** 2)))
        s2_s = ss_res_s / df_r if df_r > 0 else float("nan")
        R_inv = np.linalg.inv(R_act)
        xtx_inv_act_s = R_inv @ R_inv.T
        vcov_act_s = s2_s * xtx_inv_act_s if math.isfinite(s2_s) else np.full((rank, rank), float("nan"))

        se_act_s = np.sqrt(np.maximum(np.diag(vcov_act_s), 0.0))
        se = np.full(p, float("nan"), dtype=np.float64)
        se_act = (se_act_s * y_scale) / cs_act
        se[keep_idx] = se_act

        tvals = np.full(p, float("nan"), dtype=np.float64)
        pvals = np.full(p, float("nan"), dtype=np.float64)
        if df_r > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                t_act = beta_act_s / np.where(se_act_s > 0.0, se_act_s, float("nan"))
            tvals[keep_idx] = t_act
            pvals[keep_idx] = 2.0 * stats.t.sf(np.abs(t_act), df=df_r)

        vcov_s = np.full((p, p), float("nan"), dtype=np.float64)
        vcov_s[np.ix_(keep_idx, keep_idx)] = vcov_act_s
        vcov = np.full((p, p), float("nan"), dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            sv = np.float64(y_scale) / cs_act
            vcov[np.ix_(keep_idx, keep_idx)] = (vcov_act_s * sv[:, None]) * sv[None, :]

    df_resid = n - rank
    ss_resid_s = float(np.sum(w_vec * (resid_s ** 2)))
    sigma_s = math.sqrt(ss_resid_s / df_resid) if df_resid > 0 else float("nan")
    sigma = sigma_s * y_scale if math.isfinite(sigma_s) else float("nan")
    y_s = y / y_scale
    if dm.has_intercept:
        y_bar_s = float(np.sum(w_vec * y_s) / np.sum(w_vec))
        ss_tot_s = float(np.sum(w_vec * ((y_s - y_bar_s) ** 2)))
        df_tot = n - 1
    else:
        ss_tot_s = float(np.sum(w_vec * (y_s ** 2)))
        df_tot = n
    ss_reg_s = ss_tot_s - ss_resid_s
    df_reg = df_tot - df_resid

    with np.errstate(over="ignore"):
        ss_resid = float(np.float64(ss_resid_s) * y_scale_sq)
        ss_tot = float(np.float64(ss_tot_s) * y_scale_sq)
        ss_reg = float(np.float64(ss_reg_s) * y_scale_sq)

    r2_raw = ss_reg_s / ss_tot_s if ss_tot_s > 0.0 else 0.0
    r2_val = 0.0 if df_reg == 0 else max(0.0, r2_raw)
    adj_r2 = 0.0 if df_reg == 0 else (1.0 - (1.0 - r2_val) * (df_tot / df_resid) if df_resid > 0 else float("nan"))
    f_stat = (
        (ss_reg_s / df_reg) / (ss_resid_s / df_resid)
        if df_reg > 0 and df_resid > 0 and ss_resid_s > 0.0
        else float("nan")
    )
    p_mod = float(stats.f.sf(f_stat, df_reg, df_resid)) if math.isfinite(f_stat) else float("nan")

    # AIC & BIC matching R `stats::AIC(lm)` / `stats::BIC(lm)` (log-space avoids overflow/underflow)
    if ss_resid_s > 0.0 and n > 0:
        sum_log_w = float(np.sum(np.log(w_vec)))
        log_ss_resid = math.log(ss_resid_s) + 2.0 * math.log(y_scale)
        ll = 0.5 * (sum_log_w - n * (math.log(2.0 * math.pi) + 1.0 - math.log(n) + log_ss_resid))
        n_par = rank + 1
        aic_val = -2.0 * ll + 2.0 * n_par
        bic_val = -2.0 * ll + math.log(n) * n_par
    else:
        aic_val = float("nan")
        bic_val = float("nan")

    res: dict[str, Any] = {
        "dm": dm,
        "y": y,
        "w": w_vec,
        "beta": beta,
        "se": se,
        "t": tvals,
        "p": pvals,
        "vcov": vcov,
        "fitted": fitted,
        "residuals": resid,
        "hat": hat,
        "rank": int(rank),
        "keep_idx": keep_idx,
        "df_reg": int(df_reg),
        "df_resid": int(df_resid),
        "df_tot": int(df_tot),
        "ss_reg": float(ss_reg),
        "ss_resid": float(ss_resid),
        "ss_tot": float(ss_tot),
        "R": math.sqrt(r2_val),
        "R2": float(r2_val),
        "adjR2": float(adj_r2),
        "RMSE": float(sigma),
        "AIC": float(aic_val),
        "BIC": float(bic_val),
        "F": float(f_stat),
        "p_mod": float(p_mod),
    }

    if not compute_full_diagnostics:
        return res

    # Influence & residual diagnostics matching R `stats` (all in O(1) scaled units)
    one_minus_h = np.maximum(1.0 - hat, 1e-15)
    if math.isfinite(sigma_s) and sigma_s > 0.0:
        rstd = (sq_w * resid_s) / (sigma_s * np.sqrt(one_minus_h))
    else:
        rstd = np.full(n, float("nan"), dtype=np.float64)

    if df_resid > 1:
        denom_rs = np.maximum(df_resid - rstd ** 2, 1e-15)
        fac_rs = np.sqrt((df_resid - 1.0) / denom_rs)
        rstud = rstd * fac_rs
        covratio = ((1.0 / fac_rs) ** (2.0 * max(rank, 1))) / one_minus_h
    else:
        rstud = np.full(n, float("nan"), dtype=np.float64)
        covratio = np.full(n, float("nan"), dtype=np.float64)

    cooks = ((rstd ** 2) / max(rank, 1)) * (hat / one_minus_h) if rank > 0 else np.full(n, float("nan"))
    dffits = rstud * np.sqrt(hat / one_minus_h)

    dfbetas_mat = np.full((n, p), float("nan"), dtype=np.float64)
    if len(keep_idx) > 0 and df_resid > 1 and math.isfinite(sigma_s) and sigma_s > 0.0:
        Xw_act_s = (X[:, keep_idx] / col_scales[keep_idx][None, :]) * sq_w[:, None]
        _, R_act = np.linalg.qr(Xw_act_s, mode="reduced")
        R_inv = np.linalg.inv(R_act)
        xtx_inv_act_s = R_inv @ R_inv.T
        denom_df = np.sqrt(np.maximum(np.diag(xtx_inv_act_s), 1e-15))
        s_loo_s = sigma_s * np.sqrt(np.maximum((df_resid - rstd ** 2) / (df_resid - 1.0), 1e-15))
        db_raw = (Xw_act_s @ xtx_inv_act_s) * ((sq_w * resid_s) / one_minus_h)[:, None]
        dfbetas_mat[:, keep_idx] = db_raw / (s_loo_s[:, None] * denom_df[None, :])

    dw_ac, dw_stat, dw_p = durbin_watson_stats(resid_s, X[:, keep_idx] if keep_idx else np.ones((n, 1)))
    vifs = vif_from_vcov(
        vcov_s,
        dm.assign,
        dm.term_labels,
        dm.has_intercept,
        single_term_one=True,
        power_adjust=True,
    )
    cdiag = collinearity_diagnostics(X[:, keep_idx]) if len(keep_idx) >= 1 else None

    # Drop-1 sum of squares per term for multi-df terms (part & partial) in O(1) scaled units
    drop1_ss: dict[str, float] = {}
    drop1_ss_s: dict[str, float] = {}
    for t_idx, t_lbl in enumerate(dm.term_labels, start=1):
        cols_keep = [c for c, a in enumerate(dm.assign) if a != t_idx]
        if not cols_keep:
            d1_s = max(0.0, ss_tot_s - ss_resid_s)
        else:
            X_sub_s = (X[:, cols_keep] * sq_w[:, None]) / col_scales[cols_keep][None, :]
            beta_sub_s, *_ = np.linalg.lstsq(X_sub_s, (y * sq_w) / y_scale, rcond=None)
            ss_sub_s = float(np.sum(((y * sq_w) / y_scale - X_sub_s @ beta_sub_s) ** 2))
            d1_s = max(0.0, ss_sub_s - ss_resid_s)
        drop1_ss_s[t_lbl] = d1_s
        with np.errstate(over="ignore"):
            drop1_ss[t_lbl] = float(np.float64(d1_s) * y_scale_sq)

    res.update(
        {
            "rstandard": rstd,
            "rstudent": rstud,
            "cooks": cooks,
            "dffits": dffits,
            "covratio": covratio,
            "dfbetas": dfbetas_mat,
            "dw": {"ac": dw_ac, "dw": dw_stat, "p": dw_p},
            "vifs": vifs,
            "colldiag": cdiag,
            "drop1_ss": drop1_ss,
            "drop1_ss_s": drop1_ss_s,
            "ss_tot_s": ss_tot_s,
            "ss_resid_s": ss_resid_s,
            "ss_reg_s": ss_reg_s,
        }
    )
    return res


def _fit_terms(
    df: pl.DataFrame,
    y: np.ndarray,
    w: np.ndarray | None,
    terms: Sequence[Sequence[str]],
    factor_cols: Sequence[str],
    factor_levels: dict[str, list[str]],
    intercept: bool,
    *,
    compute_full_diagnostics: bool = True,
) -> dict[str, Any]:
    dm = build_design_matrix(
        df,
        terms,
        factor_cols,
        disp_map=None,
        intercept=intercept,
        factor_levels_override=factor_levels,
    )
    out = _fit_ols_core(y, dm, w, compute_full_diagnostics=compute_full_diagnostics)
    out["terms"] = [list(t) for t in terms]
    return out


def _step_lm_models(
    df: pl.DataFrame,
    y: np.ndarray,
    w: np.ndarray | None,
    cand_terms: list[list[str]],
    nuis_terms: list[list[str]],
    factor_cols: Sequence[str],
    factor_levels: dict[str, list[str]],
    intercept: bool,
    method: str,
    crit_type: str,
    p_entry: float,
    p_rem: float,
    f_entry: float,
    f_rem: float,
) -> list[dict[str, Any]]:
    nuis_keys = {tuple(t) for t in nuis_terms}
    pool_terms = [list(t) for t in cand_terms if tuple(t) not in nuis_keys]

    def _f_test_change(small_m: dict[str, Any], big_m: dict[str, Any]) -> tuple[float, float]:
        df1 = small_m["df_resid"] - big_m["df_resid"]
        df2 = big_m["df_resid"]
        if df1 <= 0 or df2 <= 0 or big_m["ss_resid"] <= 0.0:
            return float("nan"), float("nan")
        ss_diff = max(0.0, small_m["ss_resid"] - big_m["ss_resid"])
        fval = (ss_diff / df1) / (big_m["ss_resid"] / df2)
        pval = float(stats.f.sf(fval, df1, df2))
        return float(fval), pval

    def _is_strict_subterm(small_t: Sequence[str], big_t: Sequence[str]) -> bool:
        c_s = Counter(small_t)
        c_b = Counter(big_t)
        return c_s != c_b and c_s <= c_b

    def _removable_indices(act_indices: list[int]) -> list[int]:
        out: list[int] = []
        for idx in act_indices:
            t_i = pool_terms[idx]
            if not any(_is_strict_subterm(t_i, pool_terms[other]) for other in act_indices if other != idx):
                out.append(idx)
        return out or act_indices

    def _addable_indices(inact_indices: list[int]) -> list[int]:
        out: list[int] = []
        for idx in inact_indices:
            t_i = pool_terms[idx]
            if not any(_is_strict_subterm(pool_terms[other], t_i) for other in inact_indices if other != idx):
                out.append(idx)
        return out or inact_indices

    seq: list[dict[str, Any]] = []
    if method == "backward":
        active = [True] * len(pool_terms)
        cur = _fit_terms(df, y, w, [*nuis_terms, *pool_terms], factor_cols, factor_levels, intercept, compute_full_diagnostics=False)
        seq.append(cur)
        while True:
            jasp.check_cancelled()
            act_idx = [i for i, a in enumerate(active) if a]
            if not act_idx:
                break
            cand_drop_idx = _removable_indices(act_idx)
            best_drop: int | None = None
            worst_val = -math.inf if crit_type == "pValue" else math.inf
            for idx in cand_drop_idx:
                rem_terms = [*nuis_terms, *[pool_terms[i] for i in act_idx if i != idx]]
                sub_m = _fit_terms(df, y, w, rem_terms, factor_cols, factor_levels, intercept, compute_full_diagnostics=False)
                fval, pval = _f_test_change(sub_m, cur)
                if not math.isfinite(pval):
                    if cur["df_resid"] - sub_m["df_resid"] == 0:
                        best_drop = idx
                        break
                    continue
                if crit_type == "pValue" and pval > p_rem and pval > worst_val:
                    worst_val = pval
                    best_drop = idx
                elif crit_type == "fValue" and fval < f_rem and fval < worst_val:
                    worst_val = fval
                    best_drop = idx
            if best_drop is None:
                break
            active[best_drop] = False
            next_terms = [*nuis_terms, *[pool_terms[i] for i, a in enumerate(active) if a]]
            cur = _fit_terms(df, y, w, next_terms, factor_cols, factor_levels, intercept, compute_full_diagnostics=False)
            seq.append(cur)
    else:
        active = [False] * len(pool_terms)
        cur = _fit_terms(df, y, w, nuis_terms, factor_cols, factor_levels, intercept, compute_full_diagnostics=False)
        seq.append(cur)
        while True:
            jasp.check_cancelled()
            inact_idx = [i for i, a in enumerate(active) if not a]
            if not inact_idx:
                break
            cand_add_idx = _addable_indices(inact_idx)
            best_add: int | None = None
            best_val = math.inf if crit_type == "pValue" else -math.inf
            for idx in cand_add_idx:
                cand_m = _fit_terms(
                    df,
                    y,
                    w,
                    [*nuis_terms, *[pool_terms[i] for i, a in enumerate(active) if a], pool_terms[idx]],
                    factor_cols,
                    factor_levels,
                    intercept,
                    compute_full_diagnostics=False,
                )
                fval, pval = _f_test_change(cur, cand_m)
                if not math.isfinite(pval):
                    continue
                if crit_type == "pValue" and pval < p_entry and pval < best_val:
                    best_val = pval
                    best_add = idx
                elif crit_type == "fValue" and fval > f_entry and fval > best_val:
                    best_val = fval
                    best_add = idx
            if best_add is None:
                break
            active[best_add] = True
            next_terms = [*nuis_terms, *[pool_terms[i] for i, a in enumerate(active) if a]]
            cur = _fit_terms(df, y, w, next_terms, factor_cols, factor_levels, intercept, compute_full_diagnostics=False)
            seq.append(cur)

            if method == "stepwise":
                while True:
                    jasp.check_cancelled()
                    act_idx = [i for i, a in enumerate(active) if a]
                    if len(act_idx) <= 1:
                        break
                    cand_drop_idx = _removable_indices(act_idx)
                    best_drop = None
                    worst_val = -math.inf if crit_type == "pValue" else math.inf
                    for idx in cand_drop_idx:
                        sub_terms = [*nuis_terms, *[pool_terms[i] for i in act_idx if i != idx]]
                        sub_m = _fit_terms(df, y, w, sub_terms, factor_cols, factor_levels, intercept, compute_full_diagnostics=False)
                        fval, pval = _f_test_change(sub_m, cur)
                        if not math.isfinite(pval):
                            if cur["df_resid"] - sub_m["df_resid"] == 0:
                                best_drop = idx
                                break
                            continue
                        if crit_type == "pValue" and pval > p_rem and pval > worst_val:
                            worst_val = pval
                            best_drop = idx
                        elif crit_type == "fValue" and fval < f_rem and fval < worst_val:
                            worst_val = fval
                            best_drop = idx
                    if best_drop is None:
                        break
                    active[best_drop] = False
                    next_terms = [*nuis_terms, *[pool_terms[i] for i, a in enumerate(active) if a]]
                    cur = _fit_terms(df, y, w, next_terms, factor_cols, factor_levels, intercept, compute_full_diagnostics=False)
                    seq.append(cur)

    # Recompute full diagnostics for all selected models in sequence
    return [
        _fit_terms(df, y, w, m["terms"], factor_cols, factor_levels, intercept, compute_full_diagnostics=True)
        for m in seq
    ]


@jasp.step(cache="auto")
def _lm_fit_step(
    df_sub: pl.DataFrame,
    dep: str,
    w_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    blocks: list[list[list[str]]],
    intercept: bool,
    method: str,
    crit_type: str,
    p_entry: float,
    p_rem: float,
    f_entry: float,
    f_rem: float,
) -> list[dict[str, Any]]:
    y = np.asarray(df_sub.get_column(dep).cast(pl.Float64).to_numpy(), dtype=np.float64)
    w = (
        np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if w_col
        else None
    )

    if method == "enter" or not blocks:
        out: list[dict[str, Any]] = []
        for blk in blocks:
            jasp.check_cancelled()
            out.append(
                _fit_terms(df_sub, y, w, blk, factor_cols, factor_levels, intercept, compute_full_diagnostics=True)
            )
        return out

    nuis_terms = blocks[0] if len(blocks) >= 2 else []
    cand_terms = blocks[-1]
    return _step_lm_models(
        df_sub,
        y,
        w,
        cand_terms,
        nuis_terms,
        factor_cols,
        factor_levels,
        intercept,
        method,
        crit_type,
        p_entry,
        p_rem,
        f_entry,
        f_rem,
    )


@jasp.step(cache="always")
def _lm_boot_block_step(
    df_block: pl.DataFrame,
    dep: str,
    w_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    terms: list[list[str]],
    intercept: bool,
    R_boot: int,
    seed: int = 1,
) -> dict[str, Any]:
    """Seeded raw bootstrap replicates + jackknife for a single regression block (decoupled from CI level)."""
    jasp.check_cancelled()
    n = df_block.height
    y_full = np.asarray(df_block.get_column(dep).cast(pl.Float64).to_numpy(), dtype=np.float64)
    w_full = (
        np.asarray(df_block.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if w_col
        else np.ones(n, dtype=np.float64)
    )
    dm = build_design_matrix(
        df_block,
        terms,
        factor_cols,
        disp_map=None,
        intercept=intercept,
        factor_levels_override=factor_levels,
    )
    X = dm.X
    p = X.shape[1]
    if p == 0:
        return {"t0": np.empty(0), "boot_mat": np.empty((0, 0)), "jack_mat": None}

    sq_w0 = np.sqrt(w_full)
    t0, *_ = np.linalg.lstsq(X * sq_w0[:, None], y_full * sq_w0, rcond=None)

    rng = np.random.default_rng(int(seed))
    boot_mat = np.full((R_boot, p), float("nan"), dtype=np.float64)
    for b in range(R_boot):
        if b % 100 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        sq_wb = np.sqrt(w_full[idx])
        try:
            beta_b, *_ = np.linalg.lstsq(X[idx, :] * sq_wb[:, None], y_full[idx] * sq_wb, rcond=None)
            boot_mat[b, :] = beta_b
        except np.linalg.LinAlgError:
            pass

    # Leave-one-out jackknife via exact weighted Sherman-Morrison update (works for any n)
    Xw0 = X * sq_w0[:, None]
    try:
        A_inv = np.linalg.pinv(Xw0.T @ Xw0)
        X_Ainv = X @ A_inv
        h_vec = w_full * np.sum(X_Ainv * X, axis=1)
        r_vec = y_full - X @ t0
        denom = np.where(np.abs(1.0 - h_vec) > 1e-12, 1.0 - h_vec, float("nan"))
        jack_mat: np.ndarray | None = t0[None, :] - ((w_full * r_vec) / denom)[:, None] * X_Ainv
    except Exception:
        jack_mat = None

    return {"t0": t0, "boot_mat": boot_mat, "jack_mat": jack_mat}


def _default_group_labels(method: str, n_bins: int) -> list[str]:
    if method == "sd":
        presets = {
            2: ["Low", "High"],
            3: ["Low", "Medium", "High"],
            4: ["Low", "Med-Low", "Med-High", "High"],
            5: ["Very Low", "Low", "Medium", "High", "Very High"],
        }
        return presets.get(n_bins, [f"G{i}" for i in range(1, n_bins + 1)])
    return [f"Q{i}" for i in range(1, n_bins + 1)]


def _extract_custom_group_labels(rows: Sequence[Any]) -> list[str]:
    out: list[str] = []
    for row in rows:
        if isinstance(row, dict):
            lbl = row.get("label")
            out.append("" if lbl is None else str(lbl))
        elif isinstance(row, str):
            out.append(row)
        else:
            out.append("")
    return out


def _resolve_group_labels(custom: Sequence[str], defaults: Sequence[str]) -> list[str]:
    if len(custom) != len(defaults):
        return list(defaults)
    return [c.strip() if c.strip() else d for c, d in zip(custom, defaults)]


def _bin_grouping_series(
    series: pl.Series,
    is_fac: bool,
    method: str,
    k_groups: int,
    custom_labels: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Bin a scale variable (or preserve factor levels) matching PR #542 `.linregBinScaleVariable`."""
    if is_fac:
        lvls, _ = factor_levels_and_codes(series)
        return [format_level_value(v) for v in series.to_list()], lvls

    vals = np.asarray(series.cast(pl.Float64).to_numpy(), dtype=np.float64)
    n_groups = max(int(k_groups), 2)
    if method == "sd":
        mn = float(np.nanmean(vals))
        sd = float(np.nanstd(vals, ddof=1))
        if not math.isfinite(sd) or sd <= 0.0:
            lbl = f"{mn:.3g}" if math.isfinite(mn) else "All"
            return [lbl] * len(vals), [lbl]
        offsets = np.arange(1, n_groups, dtype=np.float64) - (n_groups / 2.0)
        breaks = np.unique(mn + offsets * sd)
        n_bins = len(breaks) + 1
        labels = _resolve_group_labels(custom_labels, _default_group_labels("sd", n_bins))
        idx = np.clip(np.searchsorted(breaks, vals, side="right"), 0, n_bins - 1)
    else:
        probs = np.linspace(0.0, 1.0, n_groups + 1)
        breaks = np.unique(np.nanquantile(vals, probs))
        n_bins = len(breaks) - 1
        if n_bins < 1:
            return ["All"] * len(vals), ["All"]
        labels = _resolve_group_labels(custom_labels, _default_group_labels("percentile", n_bins))
        # Match R cut(include.lowest=TRUE) right-closed (b_{i}, b_{i+1}]
        idx = np.clip(np.searchsorted(breaks[1:-1], vals, side="left"), 0, n_bins - 1)

    return [labels[int(b)] for b in idx], list(labels)


@jasp.analysis("RegressionLinear")
def RegressionLinear(data: jasp.Dataset, opts: RegressionLinearOptions) -> jasp.Report:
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
    used_vars = list(
        dict.fromkeys(
            v
            for v in (
                dep,
                *covs,
                *facs,
                w_col,
                *term_vars,
                opts.descriptivePlotHorizontalAxis,
                opts.descriptivePlotSeparateLines,
                opts.descriptivePlotSeparatePlot,
            )
            if v
        )
    )

    if not covs and not facs and not term_vars:
        return report

    df_sub, rids, disp_map = extract_df_with_row_ids(data, used_vars, complete=True, na_cols=used_vars)
    if df_sub.height < 2:
        raise ValueError("Not enough complete observations to fit the regression model.")

    if not df_sub.schema[dep].is_numeric():
        raise ValueError("Dependent variable must be continuous / numeric.")

    if w_col:
        w_vals = np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if np.any(w_vals <= 0.0):
            raise ValueError("WLS weights must be strictly positive.")

    factor_levels: dict[str, list[str]] = {}
    for fc in facs:
        lvls, _ = factor_levels_and_codes(df_sub.get_column(fc))
        factor_levels[fc] = lvls

    fitted_models_raw = _lm_fit_step(
        df_sub=df_sub,
        dep=dep,
        w_col=w_col,
        factor_cols=facs,
        factor_levels=factor_levels,
        blocks=blocks,
        intercept=opts.interceptTerm,
        method=opts.method,
        crit_type=opts.steppingMethodCriteriaType,
        p_entry=opts.steppingMethodCriteriaPEntry,
        p_rem=opts.steppingMethodCriteriaPRemoval,
        f_entry=opts.steppingMethodCriteriaFEntry,
        f_rem=opts.steppingMethodCriteriaFRemoval,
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
        if "drop1_ss" in mi_raw:
            mi_dec["drop1_ss"] = remap_term_dict(mi_raw["drop1_ss"], raw_dm.term_labels, disp_dm.term_labels)
        fitted_models.append(mi_dec)

    n_mod = len(fitted_models)
    mod_lbls = [model_subscript_label(i + 1, True) for i in range(n_mod)]
    dep_disp = disp_map[dep]

    # 1. Model Summary Table
    sum_cols: list[dict[str, Any]] = [
        {"key": "model", "label": "Model", "type": "string"},
        {"key": "R", "label": "R", "type": "number"},
        {"key": "R2", "label": "R\u00b2", "type": "number"},
        {"key": "adjR2", "label": "Adjusted R\u00b2", "type": "number"},
        {"key": "RMSE", "label": "RMSE", "type": "number"},
    ]
    if opts.rSquaredChange:
        sum_cols.append({"key": "R2c", "label": "R\u00b2 Change", "type": "number"})
    if opts.fChange:
        sum_cols.append({"key": "Fc", "label": "F Change", "type": "number"})
    if opts.rSquaredChange or opts.fChange:
        sum_cols.extend(
            [
                {"key": "df1", "label": "df1", "type": "int"},
                {"key": "df2", "label": "df2", "type": "int"},
                {"key": "p", "label": "p", "type": "pvalue"},
            ]
        )
    if opts.modelAICBIC:
        sum_cols.extend(
            [
                {"key": "AIC", "label": "AIC", "type": "number"},
                {"key": "BIC", "label": "BIC", "type": "number"},
            ]
        )
    if opts.residualDurbinWatson:
        sum_cols.extend(
            [
                {"key": "DW_ac", "label": "Autocorrelation", "type": "number", "overtitle": "Durbin-Watson"},
                {"key": "DW", "label": "Statistic", "type": "number", "overtitle": "Durbin-Watson"},
                {"key": "DW_p", "label": "p", "type": "pvalue", "overtitle": "Durbin-Watson"},
            ]
        )

    sum_rows: list[dict[str, Any]] = []
    for i, mi in enumerate(fitted_models):
        row: dict[str, Any] = {
            "model": mod_lbls[i],
            "R": mi["R"],
            "R2": mi["R2"],
            "adjR2": mi["adjR2"],
            "RMSE": mi["RMSE"],
        }
        if i == 0:
            r2c = mi["R2"]
            fc = mi["F"] if mi["df_reg"] > 0 else float("nan")
            df1 = mi["df_reg"]
            df2 = mi["df_resid"]
            pc = mi["p_mod"]
        else:
            prev = fitted_models[i - 1]
            r2c = mi["R2"] - prev["R2"]
            df1 = abs(prev["df_resid"] - mi["df_resid"])
            df2 = mi["df_resid"]
            if prev["df_resid"] > mi["df_resid"] and df2 > 0 and mi["ss_resid"] > 0.0:
                fc = ((prev["ss_resid"] - mi["ss_resid"]) / df1) / (mi["ss_resid"] / df2)
                pc = float(stats.f.sf(fc, df1, df2))
            elif mi["df_resid"] > prev["df_resid"] and prev["df_resid"] > 0 and prev["ss_resid"] > 0.0:
                fc = ((mi["ss_resid"] - prev["ss_resid"]) / df1) / (prev["ss_resid"] / prev["df_resid"])
                pc = float(stats.f.sf(fc, df1, prev["df_resid"]))
            else:
                fc = float("nan")
                pc = float("nan")

        if opts.rSquaredChange:
            row["R2c"] = r2c
        if opts.fChange:
            row["Fc"] = fc
        if opts.rSquaredChange or opts.fChange:
            row["df1"] = int(df1)
            row["df2"] = int(df2)
            row["p"] = pc
        if opts.modelAICBIC:
            row["AIC"] = mi["AIC"]
            row["BIC"] = mi["BIC"]
        if opts.residualDurbinWatson:
            dw = mi["dw"]
            row["DW_ac"] = dw["ac"]
            row["DW"] = dw["dw"]
            row["DW_p"] = float("nan") if w_col else dw["p"]
        sum_rows.append(row)
    report.table("summaryTable", f"Model Summary - {dep_disp}", columns=sum_cols, rows=sum_rows)

    # 2. ANOVA Table
    if opts.modelFit:
        anova_rows: list[dict[str, Any]] = []
        for i, mi in enumerate(fitted_models):
            if mi["df_reg"] == 0:
                continue
            ms_reg = mi["ss_reg"] / mi["df_reg"]
            ms_res = mi["ss_resid"] / mi["df_resid"] if mi["df_resid"] > 0 else float("nan")
            anova_rows.extend(
                [
                    {
                        "model": mod_lbls[i],
                        "cases": "Regression",
                        "SS": mi["ss_reg"],
                        "df": mi["df_reg"],
                        "MS": ms_reg,
                        "F": mi["F"],
                        "p": mi["p_mod"],
                    },
                    {
                        "model": mod_lbls[i],
                        "cases": "Residual",
                        "SS": mi["ss_resid"],
                        "df": mi["df_resid"],
                        "MS": ms_res,
                        "F": None,
                        "p": None,
                    },
                    {
                        "model": mod_lbls[i],
                        "cases": "Total",
                        "SS": mi["ss_tot"],
                        "df": mi["df_tot"],
                        "MS": None,
                        "F": None,
                        "p": None,
                    },
                ]
            )
        if anova_rows:
            report.table(
                "anovaTable",
                "ANOVA",
                columns=[
                    {"key": "model", "label": "Model", "type": "string"},
                    {"key": "cases", "label": "", "type": "string"},
                    {"key": "SS", "label": "Sum of Squares", "type": "number"},
                    {"key": "df", "label": "df", "type": "int"},
                    {"key": "MS", "label": "Mean Square", "type": "number"},
                    {"key": "F", "label": "F", "type": "number"},
                    {"key": "p", "label": "p", "type": "pvalue"},
                ],
                rows=anova_rows,
            )

    # 3. Coefficients Table (+ separate Bootstrap Coefficients table)
    if opts.coefficientEstimate:
        ci_pct = f"{opts.coefficientCiLevel * 100:g}"
        coef_cols: list[dict[str, Any]] = [
            {"key": "model", "label": "Model", "type": "string"},
            {"key": "name", "label": "", "type": "string"},
            {"key": "unstandCoeff", "label": "Unstandardized", "type": "number"},
            {"key": "SE", "label": "Standard Error", "type": "number"},
            {"key": "standCoeff", "label": "Standardized", "type": "number"},
            {"key": "t", "label": "t", "type": "number"},
            {"key": "p", "label": "p", "type": "pvalue"},
        ]
        if opts.vovkSellke:
            coef_cols.append({"key": "vsmpr", "label": "VS-MPR", "type": "number"})
        if opts.coefficientCi:
            ci_over = f"{ci_pct}% CI"
            coef_cols.extend(
                [
                    {"key": "lower", "label": "Lower", "type": "number", "overtitle": ci_over},
                    {"key": "upper", "label": "Upper", "type": "number", "overtitle": ci_over},
                ]
            )
        if opts.collinearityStatistic:
            coef_cols.extend(
                [
                    {"key": "tolerance", "label": "Tolerance", "type": "number", "overtitle": "Collinearity Statistics"},
                    {"key": "VIF", "label": "VIF", "type": "number", "overtitle": "Collinearity Statistics"},
                ]
            )

        y_vals = fitted_models[0]["y"]
        w_vals_model = fitted_models[0]["w"]
        fac_set = set(facs)
        cov_set = set(covs)

        def _sd_for_std(arr: np.ndarray) -> float:
            if w_col:
                w_sum = float(np.sum(w_vals_model))
                if w_sum <= 0.0:
                    return float("nan")
                u, _, sc = safe_scale_vec(arr)
                if sc == 0.0:
                    return 0.0
                mu_w = float(np.sum(w_vals_model * u) / w_sum)
                var_w = float(np.sum(w_vals_model * ((u - mu_w) ** 2)) / w_sum)
                return sc * math.sqrt(max(var_w, 0.0))
            return safe_std(arr, ddof=1) if len(arr) > 1 else float("nan")

        y_sd = _sd_for_std(y_vals)
        coef_rows: list[dict[str, Any]] = []
        for i, mi in enumerate(fitted_models):
            dm: DesignMatrix = mi["dm"]
            t_crit = float(stats.t.ppf(0.5 + 0.5 * opts.coefficientCiLevel, max(mi["df_resid"], 1)))
            vifs = mi["vifs"]
            seen_vif_terms: set[int] = set()
            for k, lbl in enumerate(dm.col_names_paren):
                est = float(mi["beta"][k])
                se_val = float(mi["se"][k])
                tval = float(mi["t"][k])
                pval = float(mi["p"][k])

                std_b = float("nan")
                a_idx = dm.assign[k]
                if 1 <= a_idx <= len(dm.term_vars) and math.isfinite(y_sd) and y_sd > 0.0 and math.isfinite(est):
                    t_v = dm.term_vars[a_idx - 1]
                    is_quad = len(t_v) == 2 and t_v[0] == t_v[1]
                    if not is_quad and t_v and all((v in cov_set and v not in fac_set) for v in t_v):
                        x_sd = _sd_for_std(dm.X[:, k])
                        if math.isfinite(x_sd):
                            std_b = est * (x_sd / y_sd)

                vif_k = float("nan")
                tol_k = float("nan")
                if vifs is not None and 1 <= a_idx <= len(dm.term_labels) and a_idx not in seen_vif_terms:
                    seen_vif_terms.add(a_idx)
                    t_lbl = dm.term_labels[a_idx - 1]
                    if t_lbl in vifs:
                        vif_k = float(vifs[t_lbl])
                        tol_k = 1.0 / vif_k if math.isfinite(vif_k) and vif_k > 0.0 else float("nan")

                row: dict[str, Any] = {
                    "model": mod_lbls[i],
                    "name": lbl,
                    "unstandCoeff": est,
                    "SE": se_val,
                    "standCoeff": std_b,
                    "t": tval,
                    "p": pval,
                }
                if opts.vovkSellke:
                    row["vsmpr"] = vovk_sellke_mpr(pval)
                if opts.coefficientCi:
                    row["lower"] = est - t_crit * se_val
                    row["upper"] = est + t_crit * se_val
                if opts.collinearityStatistic:
                    row["tolerance"] = tol_k
                    row["VIF"] = vif_k
                coef_rows.append(row)
        report.table("coeffTable", "Coefficients", columns=coef_cols, rows=coef_rows)

        if opts.coefficientBootstrap:
            # Loop per block outside @jasp.step; compute BCa CIs/p-values outside so ciLevel changes hit cache
            boot_res: list[dict[str, Any]] = []
            fac_set_all = set(facs)
            for mi in fitted_models:
                b_terms = mi["terms"]
                b_vars = sorted({v for t in b_terms for v in t})
                b_cols_keep = list(dict.fromkeys(c for c in (dep, w_col, *b_vars) if c))
                b_facs = [f for f in facs if f in b_vars]
                b_lvls = {f: factor_levels[f] for f in b_facs if f in fac_set_all}
                raw_b = _lm_boot_block_step(
                    df_block=df_sub.select(b_cols_keep),
                    dep=dep,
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
                jack_mat = raw_b["jack_mat"]
                p_b = len(t0)
                if p_b == 0:
                    boot_res.append({"est": np.empty(0), "bias": np.empty(0), "se": np.empty(0), "p": np.empty(0), "lo": np.empty(0), "hi": np.empty(0)})
                else:
                    est_med = np.nanmedian(boot_mat, axis=0)
                    bias_b = np.nanmean(boot_mat, axis=0) - t0
                    se_b = np.nanstd(boot_mat, axis=0, ddof=1)
                    lo_b = np.empty(p_b, dtype=np.float64)
                    hi_b = np.empty(p_b, dtype=np.float64)
                    pval_b = np.empty(p_b, dtype=np.float64)
                    for k in range(p_b):
                        jv = jack_mat[:, k] if jack_mat is not None else None
                        lo_b[k], hi_b[k] = bca_bootstrap_ci(boot_mat[:, k], float(t0[k]), jv, opts.coefficientCiLevel)
                        pval_b[k] = bca_bootstrap_pval(boot_mat[:, k], float(t0[k]), jv, 0.0)
                    boot_res.append({"est": est_med, "bias": bias_b, "se": se_b, "p": pval_b, "lo": lo_b, "hi": hi_b})
            b_cols: list[dict[str, Any]] = [
                {"key": "model", "label": "Model", "type": "string"},
                {"key": "name", "label": "", "type": "string"},
                {"key": "unstandCoeff", "label": "Unstandardized", "type": "number"},
                {"key": "bias", "label": "Bias", "type": "number"},
                {"key": "SE", "label": "Standard Error", "type": "number"},
                {"key": "p", "label": "p", "type": "pvalue"},
            ]
            if opts.coefficientCi:
                b_over = f"{ci_pct}% BCa CI"
                b_cols.extend(
                    [
                        {"key": "lower", "label": "Lower", "type": "number", "overtitle": b_over},
                        {"key": "upper", "label": "Upper", "type": "number", "overtitle": b_over},
                    ]
                )
            b_rows: list[dict[str, Any]] = []
            for i, mi in enumerate(fitted_models):
                dm = mi["dm"]
                bi = boot_res[i]
                for k, lbl in enumerate(dm.col_names_paren):
                    brow: dict[str, Any] = {
                        "model": mod_lbls[i],
                        "name": lbl,
                        "unstandCoeff": float(bi["est"][k]),
                        "bias": float(bi["bias"][k]),
                        "SE": float(bi["se"][k]),
                        "p": float(bi["p"][k]),
                    }
                    if opts.coefficientCi:
                        brow["lower"] = float(bi["lo"][k])
                        brow["upper"] = float(bi["hi"][k])
                    b_rows.append(brow)
            if b_rows:
                report.table(
                    "bootstrapCoeffTable",
                    "Bootstrap Coefficients",
                    columns=b_cols,
                    rows=b_rows,
                    footnotes=[
                        {"id": "boot_n", "text": f"Bootstrapping based on {opts.coefficientBootstrapSamples} replicates. Coefficient estimate is based on the median of the bootstrap distribution."}
                    ],
                )

    # 4. Part & Partial Correlations
    if opts.partAndPartialCorrelation:
        pp_rows: list[dict[str, Any]] = []
        for i, mi in enumerate(fitted_models):
            dm = mi["dm"]
            if not dm.term_labels:
                continue
            for t_idx, t_lbl in enumerate(dm.term_labels, start=1):
                sub_idx = [k for k, a in enumerate(dm.assign) if a == t_idx]
                part_v = float("nan")
                partial_v = float("nan")
                if len(sub_idx) == 1 and mi["df_resid"] > 0:
                    tval = float(mi["t"][sub_idx[0]])
                    if math.isfinite(tval):
                        partial_v = math.copysign(1.0, tval) * math.sqrt((tval ** 2) / (tval ** 2 + mi["df_resid"]))
                        part_v = tval * math.sqrt(max(0.0, 1.0 - mi["R2"]) / mi["df_resid"])
                elif t_lbl in mi["drop1_ss"]:
                    ss_t = float(mi["drop1_ss"][t_lbl])
                    if (ss_t + mi["ss_resid"]) > 0.0:
                        partial_v = math.sqrt(ss_t / (ss_t + mi["ss_resid"]))
                    if mi["ss_tot"] > 0.0:
                        part_v = math.sqrt(ss_t / mi["ss_tot"])
                pp_rows.append(
                    {
                        "model": mod_lbls[i],
                        "name": t_lbl,
                        "partial": partial_v,
                        "part": part_v,
                    }
                )
        if pp_rows:
            report.table(
                "partialCorTable",
                "Part And Partial Correlations",
                columns=[
                    {"key": "model", "label": "Model", "type": "string"},
                    {"key": "name", "label": "", "type": "string"},
                    {"key": "partial", "label": "Partial", "type": "number"},
                    {"key": "part", "label": "Part", "type": "number"},
                ],
                rows=pp_rows,
            )

    # 5. Descriptives
    if opts.descriptives:
        desc_rows: list[dict[str, Any]] = []
        for col in [dep, *covs]:
            arr = np.asarray(df_sub.get_column(col).cast(pl.Float64).to_numpy(), dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            n_c = len(arr)
            mn = float(np.mean(arr)) if n_c > 0 else float("nan")
            sd = safe_std(arr, ddof=1) if n_c > 1 else float("nan")
            se = sd / math.sqrt(n_c) if n_c > 1 and math.isfinite(sd) else float("nan")
            desc_rows.append({"var": disp_map[col], "N": n_c, "mean": mn, "SD": sd, "SE": se})
        report.table(
            "descriptivesTable",
            "Descriptives",
            columns=[
                {"key": "var", "label": "Variable", "type": "string"},
                {"key": "N", "label": "N", "type": "int"},
                {"key": "mean", "label": "Mean", "type": "number"},
                {"key": "SD", "label": "SD", "type": "number"},
                {"key": "SE", "label": "SE", "type": "number"},
            ],
            rows=desc_rows,
        )

    # 6. Regression Equation
    if opts.equationTable:
        eq_rows = [
            {
                "model": mod_lbls[i],
                "equation": format_equation(dep_disp, mi["dm"].col_names_paren, mi["beta"]),
            }
            for i, mi in enumerate(fitted_models)
        ]
        report.table(
            "equationTable",
            "Regression Equation",
            columns=[
                {"key": "model", "label": "Model", "type": "string"},
                {"key": "equation", "label": "Equation", "type": "string"},
            ],
            rows=eq_rows,
        )

    final = fitted_models[-1]
    final_lbl = mod_lbls[-1]
    final_dm: DesignMatrix = final["dm"]
    models_with_preds = [(i, mi) for i, mi in enumerate(fitted_models) if len(mi["dm"].term_labels) > 0]

    # 7. Coefficient Covariance Matrix (all models with predictors, upper triangle excluding Intercept)
    if opts.covarianceMatrix and models_with_preds:
        all_cov_lbls: list[str] = []
        for _, mi in models_with_preds:
            for lbl in mi["dm"].col_names_paren:
                if lbl != "(Intercept)" and lbl not in all_cov_lbls:
                    all_cov_lbls.append(lbl)
        if all_cov_lbls:
            cov_cols: list[dict[str, Any]] = [
                {"key": "model", "label": "Model", "type": "string"},
                {"key": "param", "label": "", "type": "string"},
            ] + [
                {"key": f"c{j + 1}", "label": lbl, "type": "number"} for j, lbl in enumerate(all_cov_lbls)
            ]
            cov_rows: list[dict[str, Any]] = []
            for i, mi in models_with_preds:
                mi_lbls = mi["dm"].col_names_paren
                local_idx = {lbl: k for k, lbl in enumerate(mi_lbls) if lbl != "(Intercept)"}
                in_model = [lbl for lbl in all_cov_lbls if lbl in local_idx]
                for lbl_r in in_model:
                    r_loc = local_idx[lbl_r]
                    r_glob = all_cov_lbls.index(lbl_r)
                    row: dict[str, Any] = {"model": mod_lbls[i], "param": lbl_r}
                    for c_glob, lbl_c in enumerate(all_cov_lbls):
                        if c_glob >= r_glob and lbl_c in local_idx:
                            row[f"c{c_glob + 1}"] = float(mi["vcov"][r_loc, local_idx[lbl_c]])
                        else:
                            row[f"c{c_glob + 1}"] = None
                    cov_rows.append(row)
            if cov_rows:
                report.table(
                    "covarianceMatrixTable",
                    "Coefficients Covariance Matrix",
                    columns=cov_cols,
                    rows=cov_rows,
                )

    # 8. Collinearity Diagnostics (all models with predictors)
    if opts.collinearityDiagnostic and models_with_preds:
        all_cd_lbls: list[str] = []
        for _, mi in models_with_preds:
            for k in mi["keep_idx"]:
                lbl = mi["dm"].col_names_paren[k]
                if lbl not in all_cd_lbls:
                    all_cd_lbls.append(lbl)
        cd_cols: list[dict[str, Any]] = [
            {"key": "model", "label": "Model", "type": "string"},
            {"key": "dim", "label": "Dimension", "type": "int"},
            {"key": "eig", "label": "Eigenvalue", "type": "number"},
            {"key": "ci", "label": "Condition Index", "type": "number"},
        ] + [
            {"key": f"vp{j + 1}", "label": lbl, "type": "number", "overtitle": "Variance Proportions"}
            for j, lbl in enumerate(all_cd_lbls)
        ]
        cd_rows: list[dict[str, Any]] = []
        for i, mi in models_with_preds:
            cd = mi["colldiag"]
            if cd is None:
                continue
            loc_map = {mi["dm"].col_names_paren[k]: j for j, k in enumerate(mi["keep_idx"])}
            for k in range(len(cd["eigenvalue"])):
                row = {
                    "model": mod_lbls[i],
                    "dim": k + 1,
                    "eig": float(cd["eigenvalue"][k]),
                    "ci": float(cd["cond_index"][k]),
                }
                for j, lbl in enumerate(all_cd_lbls):
                    row[f"vp{j + 1}"] = float(cd["var_proportions"][k, loc_map[lbl]]) if lbl in loc_map else None
                cd_rows.append(row)
        if cd_rows:
            report.table(
                "collinearityDiagTable",
                "Collinearity Diagnostics",
                columns=cd_cols,
                rows=cd_rows,
            )

    # 9. Residuals Statistics & Casewise Diagnostics
    if opts.residualStatistic:
        def _stat_row(nm: str, vec: np.ndarray) -> dict[str, Any]:
            v = vec[np.isfinite(vec)]
            if len(v) == 0:
                return {"stat": nm, "min": float("nan"), "max": float("nan"), "mean": float("nan"), "sd": float("nan"), "n": 0}
            return {
                "stat": nm,
                "min": float(np.min(v)),
                "max": float(np.max(v)),
                "mean": float(np.mean(v)),
                "sd": safe_std(v, ddof=1) if len(v) > 1 else 0.0,
                "n": int(len(v)),
            }

        f_sd = safe_std(final["fitted"], ddof=1) if len(final["fitted"]) > 1 else float("nan")
        z_pred = (
            (final["fitted"] - np.mean(final["fitted"])) / f_sd
            if math.isfinite(f_sd) and f_sd > 0.0
            else np.full_like(final["fitted"], float("nan"))
        )
        report.table(
            "residualStatisticsTable",
            "Residuals Statistics",
            columns=[
                {"key": "stat", "label": "", "type": "string"},
                {"key": "min", "label": "Minimum", "type": "number"},
                {"key": "max", "label": "Maximum", "type": "number"},
                {"key": "mean", "label": "Mean", "type": "number"},
                {"key": "sd", "label": "SD", "type": "number"},
                {"key": "n", "label": "N", "type": "int"},
            ],
            rows=[
                _stat_row("Predicted Value", final["fitted"]),
                _stat_row("Residual", final["residuals"]),
                _stat_row("Std. Predicted Value", z_pred),
                _stat_row("Std. Residual", final["rstandard"]),
            ],
        )

    if opts.residualCasewiseDiagnostic:
        n_obs = len(final["y"])
        mahal = np.full(n_obs, float("nan"), dtype=np.float64)
        pred_cols_idx = [k for k in final["keep_idx"] if final_dm.assign[k] > 0]
        if pred_cols_idx:
            Xm = final_dm.X[:, pred_cols_idx]
            try:
                diff_m = Xm - np.mean(Xm, axis=0)
                col_sc = np.max(np.abs(diff_m), axis=0)
                col_sc = np.where((col_sc > 0.0) & np.isfinite(col_sc), col_sc, 1.0)
                diff_s = diff_m / col_sc[None, :]
                cov_m = np.cov(diff_s, rowvar=False)
                inv_cov = np.linalg.pinv(np.atleast_2d(cov_m))
                mahal = np.sum((diff_s @ inv_cov) * diff_s, axis=1)
            except Exception:
                pass

        if opts.residualCasewiseDiagnosticType == "outliersOutside":
            keep_obs = [i for i in range(n_obs) if abs(final["rstandard"][i]) > opts.residualCasewiseDiagnosticZThreshold]
        elif opts.residualCasewiseDiagnosticType == "cooksDistance":
            keep_obs = [i for i in range(n_obs) if final["cooks"][i] > opts.residualCasewiseDiagnosticCooksDistanceThreshold]
        else:
            keep_obs = list(range(n_obs))

        cw_cols: list[dict[str, Any]] = [
            {"key": "case", "label": "Case Number", "type": "int"},
            {"key": "std_res", "label": "Std. Residual", "type": "number"},
            {"key": "observed", "label": dep_disp, "type": "number"},
            {"key": "predicted", "label": "Predicted Value", "type": "number"},
            {"key": "residual", "label": "Residual", "type": "number"},
            {"key": "cooks", "label": "Cook's Distance", "type": "number"},
        ]
        if opts.dffits:
            cw_cols.append({"key": "dffits", "label": "DFFITS", "type": "number"})
        if opts.covarianceRatio:
            cw_cols.append({"key": "covratio", "label": "Covariance Ratio", "type": "number"})
        if opts.leverage:
            cw_cols.append({"key": "leverage", "label": "Leverage", "type": "number"})
        if opts.mahalanobis:
            cw_cols.append({"key": "mahal", "label": "Mahalanobis", "type": "number"})
        if opts.dfbetas:
            for k in final["keep_idx"]:
                cw_cols.append({"key": f"dfb_{k}", "label": f"DFBETA ({final_dm.col_names_paren[k]})", "type": "number"})

        cw_rows: list[dict[str, Any]] = []
        for idx in keep_obs:
            row = {
                "case": int(rids[idx]) + 1,
                "std_res": float(final["rstandard"][idx]),
                "observed": float(final["y"][idx]),
                "predicted": float(final["fitted"][idx]),
                "residual": float(final["residuals"][idx]),
                "cooks": float(final["cooks"][idx]),
            }
            if opts.dffits:
                row["dffits"] = float(final["dffits"][idx])
            if opts.covarianceRatio:
                row["covratio"] = float(final["covratio"][idx])
            if opts.leverage:
                row["leverage"] = float(final["hat"][idx])
            if opts.mahalanobis:
                row["mahal"] = float(mahal[idx])
            if opts.dfbetas:
                for k in final["keep_idx"]:
                    row[f"dfb_{k}"] = float(final["dfbetas"][idx, k])
            cw_rows.append(row)
        report.table("casewiseTable", "Casewise Diagnostics", columns=cw_cols, rows=cw_rows)

    # 10. Response Optimizer (joint optimization over covariates and all factor combinations)
    if opts.optimizationSolutionTable or opts.optimizationPlot:
        final_tvars = {v for t in final["terms"] for v in t}
        pred_covs = [c for c in covs if c in final_tvars]
        pred_facs = [f for f in facs if f in final_tvars]
        if pred_covs or pred_facs:
            y_arr = final["y"]
            data_min, data_max = float(np.min(y_arr)), float(np.max(y_arr))
            lo_y = opts.responseOptimizerLowerBound if opts.responseOptimizerManualBounds else data_min
            hi_y = opts.responseOptimizerUpperBound if opts.responseOptimizerManualBounds else data_max
            goal = opts.responseOptimizerGoal
            if goal == "target" or opts.responseOptimizerManualTarget:
                tgt_y = opts.responseOptimizerTarget
            else:
                tgt_y = data_max if goal == "maximize" else data_min
            wt = max(float(opts.responseOptimizerWeight), 0.1)

            def _desir(yv: float) -> float:
                if goal == "maximize":
                    if yv < lo_y:
                        return 0.0
                    if yv > tgt_y:
                        return 1.0
                    den = tgt_y - lo_y
                    return 1.0 if abs(den) <= 1e-12 else ((yv - lo_y) / den) ** wt
                if goal == "minimize":
                    if yv < tgt_y:
                        return 1.0
                    if yv > hi_y:
                        return 0.0
                    den = hi_y - tgt_y
                    return 1.0 if abs(den) <= 1e-12 else ((hi_y - yv) / den) ** wt
                if yv < lo_y or yv > hi_y:
                    return 0.0
                if yv <= tgt_y:
                    den = tgt_y - lo_y
                    return 1.0 if abs(den) <= 1e-12 else ((yv - lo_y) / den) ** wt
                den = hi_y - tgt_y
                return 1.0 if abs(den) <= 1e-12 else ((hi_y - yv) / den) ** wt

            cov_arrs = {c: np.asarray(df_sub.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64) for c in covs}
            lb = np.array([float(np.min(cov_arrs[c])) for c in pred_covs], dtype=np.float64) if pred_covs else np.empty(0)
            ub = np.array([float(np.max(cov_arrs[c])) for c in pred_covs], dtype=np.float64) if pred_covs else np.empty(0)
            x0 = np.array([float(np.mean(cov_arrs[c])) for c in pred_covs], dtype=np.float64) if pred_covs else np.empty(0)
            b_safe = np.where(np.isfinite(final["beta"]), final["beta"], 0.0)

            def _predict_point(cov_vals: Sequence[float], fac_map: dict[str, str]) -> float:
                row_d: dict[str, Any] = {}
                for c in covs:
                    if c in pred_covs:
                        row_d[c] = [float(cov_vals[pred_covs.index(c)])]
                    else:
                        row_d[c] = [float(np.mean(cov_arrs[c]))]
                for f in facs:
                    lv = fac_map.get(f, factor_levels[f][0] if factor_levels.get(f) else "")
                    row_d[f] = [lv]
                nd_df = pl.DataFrame(row_d)
                dm_pt = build_design_matrix(
                    nd_df,
                    final["terms"],
                    facs,
                    disp_map,
                    intercept=opts.interceptTerm,
                    factor_levels_override=factor_levels,
                )
                return float((dm_pt.X @ b_safe)[0])

            fac_combos = (
                list(itertools.product(*(factor_levels[f] for f in pred_facs)))
                if pred_facs
                else [()]
            )
            # Guard huge factorial grids cleanly while preserving full search for standard factor sets
            if len(fac_combos) > 512:
                fac_combos = fac_combos[:512]

            best_desir = -1.0
            best_x = x0.copy()
            best_facs: dict[str, str] = {}
            bounds = [(float(l), float(u)) for l, u in zip(lb, ub)]
            for combo in fac_combos:
                jasp.check_cancelled()
                fmap = {f: lv for f, lv in zip(pred_facs, combo)}
                if pred_covs:
                    opt_res = optimize.minimize(
                        lambda par, fm=fmap: -_desir(_predict_point(par, fm)),
                        x0=x0,
                        method="L-BFGS-B",
                        bounds=bounds,
                    )
                    x_c = np.asarray(opt_res.x, dtype=np.float64)
                else:
                    x_c = np.empty(0, dtype=np.float64)
                y_c = _predict_point(x_c, fmap)
                d_c = _desir(y_c)
                if d_c > best_desir:
                    best_desir = d_c
                    best_x = x_c
                    best_facs = fmap

            x_opt = best_x
            opt_facs = best_facs
            y_opt = _predict_point(x_opt, opt_facs)
            d_opt = max(0.0, min(1.0, best_desir))

            if opts.optimizationSolutionTable:
                opt_cols = (
                    [{"key": f"p{j + 1}", "label": disp_map[c], "type": "number"} for j, c in enumerate(pred_covs)]
                    + [{"key": f"f{j + 1}", "label": disp_map[f], "type": "string"} for j, f in enumerate(pred_facs)]
                    + [
                        {"key": "fit", "label": f"{dep_disp} Fit", "type": "number"},
                        {"key": "desir", "label": "Desirability", "type": "number"},
                    ]
                )
                opt_row: dict[str, Any] = {"fit": y_opt, "desir": d_opt}
                for j in range(len(pred_covs)):
                    opt_row[f"p{j + 1}"] = float(x_opt[j])
                for j, f in enumerate(pred_facs):
                    opt_row[f"f{j + 1}"] = opt_facs[f]
                report.table("optimizationSolutionTable", "Response Optimization Solution", columns=opt_cols, rows=[opt_row])

            if opts.optimizationPlot:
                # Apply custom fixed predictor values when requested for plots
                plot_x = x_opt.copy()
                plot_facs = dict(opt_facs)
                if opts.optimizationPlotCustomParameters:
                    for entry in opts.optimizationPlotCustomParameterValues:
                        if isinstance(entry, dict):
                            var_raw = entry.get("variable")
                            if isinstance(var_raw, dict) and "value" in var_raw:
                                var_raw = var_raw["value"]
                            vn = var_raw[0] if isinstance(var_raw, list) and var_raw else (var_raw if isinstance(var_raw, str) else "")
                            vv = str(entry.get("value", "") or "").strip()
                            if vn in pred_covs and vv:
                                fv = coerce_float(vv)
                                if fv is not None:
                                    idx_c = pred_covs.index(vn)
                                    plot_x[idx_c] = min(max(fv, lb[idx_c]), ub[idx_c])
                            elif vn in pred_facs and vv in factor_levels.get(vn, []):
                                plot_facs[vn] = vv
                plot_y_ref = _predict_point(plot_x, plot_facs)
                p_idx_o = 0
                for j, c in enumerate(pred_covs):
                    p_idx_o += 1
                    gx = np.linspace(lb[j], ub[j], 50)
                    gy = np.empty(50, dtype=np.float64)
                    for g_i, g_v in enumerate(gx):
                        pt = plot_x.copy()
                        pt[j] = g_v
                        gy[g_i] = _predict_point(pt, plot_facs)
                    plt_o = plot_optimizer_curve(
                        gx,
                        gy,
                        float(plot_x[j]),
                        plot_y_ref,
                        x_label=disp_map[c],
                        y_label=f"Predicted {dep_disp}",
                        width=min(opts.plotWidth, 420),
                        height=min(opts.plotHeight, 290),
                    )
                    report.plot(f"optimizationPlot_{p_idx_o}", f"Optimization Plot: {disp_map[c]}", plt_o, width=min(opts.plotWidth, 420), height=min(opts.plotHeight, 290))
                for f in pred_facs:
                    p_idx_o += 1
                    lvls_f = factor_levels.get(f, [])
                    if not lvls_f:
                        continue
                    ys_f = []
                    for lv in lvls_f:
                        fm_l = dict(plot_facs)
                        fm_l[f] = lv
                        ys_f.append(_predict_point(plot_x, fm_l))
                    plt_f = plot_multi_interval(
                        lvls_f,
                        ys_f,
                        ys_f,
                        ys_f,
                        x_label=disp_map[f],
                        y_label=f"Predicted {dep_disp}",
                        interval_label="",
                        connect=True,
                        width=min(opts.plotWidth, 420),
                        height=min(opts.plotHeight, 290),
                    )
                    report.plot(f"optimizationPlot_{p_idx_o}", f"Optimization Plot: {disp_map[f]}", plt_f, width=min(opts.plotWidth, 420), height=min(opts.plotHeight, 290))

    # 11. Diagnostic & Marginal Plots
    if opts.residualVsFittedPlot:
        plt = jg.residuals_plot(
            final["fitted"],
            final["residuals"],
            row_ids=rids,
            x_label="Predicted Value",
            y_label="Residuals",
            width=460,
            height=320,
        )
        report.plot("residualVsFittedPlot", "Residuals vs. Predicted", plt, width=460, height=320)

    if opts.residualVsDependentPlot:
        plt = jg.residuals_plot(
            final["y"],
            final["residuals"],
            row_ids=rids,
            x_label=dep_disp,
            y_label="Residuals",
            width=460,
            height=320,
        )
        report.plot("residualVsDependentPlot", "Residuals vs. Dependent", plt, width=460, height=320)

    if opts.residualVsCovariatePlot:
        for j, cv in enumerate(covs, start=1):
            xv = np.asarray(df_sub.get_column(cv).cast(pl.Float64).to_numpy(), dtype=np.float64)
            plt = jg.residuals_plot(
                xv,
                final["residuals"],
                row_ids=rids,
                x_label=disp_map[cv],
                y_label="Residuals",
                width=460,
                height=320,
            )
            report.plot(f"residualVsCovariatePlot_{j}", f"Residuals vs. {disp_map[cv]}", plt, width=460, height=320)

    if opts.residualHistogramPlot:
        if opts.residualHistogramStandardizedPlot:
            vals = final["rstandard"]
            lbl = "Standardized Residuals"
        else:
            vals = final["residuals"]
            lbl = "Residuals"
        vals_fin = np.asarray(vals, dtype=np.float64)
        vals_fin = vals_fin[np.isfinite(vals_fin)]
        hist_edges = (
            jg.histogram_bin_edges(vals_fin, bin_width_type="sturges")[0]
            if len(vals_fin) >= 2 and float(np.std(vals_fin, ddof=1)) > 0.0
            else None
        )
        plt = jg.histogram(vals, bin_edges=hist_edges, show_density_curve=True, x_label=lbl, width=440, height=300)
        report.plot("residualHistogramPlot", f"Histogram of {lbl}", plt, width=440, height=300)

    if opts.residualQqPlot:
        plt = jg.qq_plot(
            final["rstandard"],
            row_ids=rids,
            x_label="Theoretical Quantiles",
            y_label="Standardized Residuals",
            standardize=False,
            ci_level=opts.qqPlotCiLevel if opts.qqPlotCi else None,
            width=440,
            height=320,
        )
        report.plot("residualQqPlot", "Q-Q Plot Standardized Residuals", plt, width=440, height=320)

    # Added-variable Partial Regression Plots matching `regressionlinear.R:822-896,1707-1725`
    if opts.partialResidualPlot:
        if any(len(set(t)) > 1 for t in final["terms"]):
            report.callout(
                "partialPlotsNotSupported",
                "Partial plots are not supported for models containing interaction terms.",
                level="info",
            )
        else:
            sq_w_p = np.sqrt(final["w"])
            p_idx_c = 0
            for t_idx, t_vars in enumerate(final["terms"], start=1):
                if len(t_vars) != 1:
                    continue
                cv = t_vars[0]
                if cv in facs:
                    report.callout(
                        f"partialPlotFactor_{cv}",
                        f"Partial plots are not supported for factors ({disp_map[cv]}).",
                        level="info",
                    )
                    continue
                p_idx_c += 1
                other_cols = [c_i for c_i, a in enumerate(final_dm.assign) if a != t_idx]
                xv = np.asarray(df_sub.get_column(cv).cast(pl.Float64).to_numpy(), dtype=np.float64)
                yv = final["y"]
                if other_cols:
                    X_oth = final_dm.X[:, other_cols]
                    Xw = X_oth * sq_w_p[:, None]
                    b_y, *_ = np.linalg.lstsq(Xw, yv * sq_w_p, rcond=None)
                    b_x, *_ = np.linalg.lstsq(Xw, xv * sq_w_p, rcond=None)
                    res_dep = yv - X_oth @ b_y
                    res_pred = xv - X_oth @ b_x
                else:
                    res_dep = yv - float(np.average(yv, weights=final["w"]))
                    res_pred = xv - float(np.average(xv, weights=final["w"]))
                plt = scatter_with_fit(
                    res_pred,
                    res_dep,
                    row_ids=rids,
                    x_label=f"Residuals {disp_map[cv]}",
                    y_label=f"Residuals {dep_disp}",
                    regression_type="linear",
                    show_ci=opts.partialResidualPlotCi,
                    ci_level=opts.partialResidualPlotCiLevel,
                    show_pi=opts.partialResidualPlotPredictionInterval,
                    pi_level=opts.partialResidualPlotPredictionIntervalLevel,
                    width=460,
                    height=340,
                )
                report.plot(f"partialResidualPlot_{p_idx_c}", f"Partial Plot: {disp_map[cv]}", plt, width=460, height=340)

    # Multivariable Marginal Plots across covariates AND factors (`regressionlinear.R:2222-2291`)
    if opts.marginalPlot:
        final_tvars_mp = {v for t in final["terms"] for v in t}
        mp_vars = [v for v in dict.fromkeys([*covs, *facs]) if v in final_tvars_mp]
        cov_means = {
            c: float(np.mean(np.asarray(df_sub.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)))
            for c in covs
        }
        b_safe_m = np.where(np.isfinite(final["beta"]), final["beta"], 0.0)
        sigma2_m = float(final["RMSE"]) ** 2 if math.isfinite(final["RMSE"]) else float("nan")
        vcov_m = final["vcov"]
        t_ci_m = float(stats.t.ppf(0.5 + 0.5 * opts.marginalPlotCiLevel, max(final["df_resid"], 1)))
        t_pi_m = float(stats.t.ppf(0.5 + 0.5 * opts.marginalPlotPredictionIntervalLevel, max(final["df_resid"], 1)))

        for j_m, pv in enumerate(mp_vars, start=1):
            is_fac_mp = pv in facs
            if is_fac_mp:
                lvls_mp = factor_levels.get(pv, [])
                if not lvls_mp:
                    continue
                grid_d: dict[str, Any] = {pv: lvls_mp}
                for c in covs:
                    if c != pv:
                        grid_d[c] = [cov_means[c]] * len(lvls_mp)
                for f in facs:
                    if f != pv:
                        grid_d[f] = [factor_levels[f][0]] * len(lvls_mp)
                dm_m = build_design_matrix(
                    pl.DataFrame(grid_d),
                    final["terms"],
                    facs,
                    disp_map,
                    intercept=opts.interceptTerm,
                    factor_levels_override=factor_levels,
                )
                Xg = dm_m.X
                y_hat = Xg @ b_safe_m
                se_fit = np.sqrt(np.maximum(np.sum((Xg @ vcov_m) * Xg, axis=1), 0.0)) if vcov_m.size else np.zeros_like(y_hat)
                lo_m = y_hat - t_ci_m * se_fit if opts.marginalPlotCi else y_hat
                hi_m = y_hat + t_ci_m * se_fit if opts.marginalPlotCi else y_hat
                plt = jg.descriptives_interval(
                    lvls_mp,
                    y_hat.tolist(),
                    lo_m.tolist(),
                    hi_m.tolist(),
                    group_label=disp_map[pv],
                    value_label=dep_disp,
                    interval_label=f"{opts.marginalPlotCiLevel * 100:g}% CI" if opts.marginalPlotCi else "",
                    connect_groups=True,
                    width=460,
                    height=320,
                )
                report.plot(f"marginalPlot_{j_m}", f"Marginal Plot: {disp_map[pv]}", plt, width=460, height=320)
            else:
                x_obs = np.asarray(df_sub.get_column(pv).cast(pl.Float64).to_numpy(), dtype=np.float64)
                y_obs = final["y"]
                gx = np.linspace(float(np.min(x_obs)), float(np.max(x_obs)), 60)
                grid_d = {pv: gx.tolist()}
                for c in covs:
                    if c != pv:
                        grid_d[c] = [cov_means[c]] * len(gx)
                for f in facs:
                    grid_d[f] = [factor_levels[f][0]] * len(gx)
                dm_m = build_design_matrix(
                    pl.DataFrame(grid_d),
                    final["terms"],
                    facs,
                    disp_map,
                    intercept=opts.interceptTerm,
                    factor_levels_override=factor_levels,
                )
                Xg = dm_m.X
                y_hat = Xg @ b_safe_m
                se_fit = np.sqrt(np.maximum(np.sum((Xg @ vcov_m) * Xg, axis=1), 0.0)) if vcov_m.size else np.zeros_like(y_hat)
                x_lbl_m = jg.decode_label(disp_map[pv])
                y_lbl_m = jg.decode_label(dep_disp)
                x_enc_m = alt.X("x:Q", title=x_lbl_m, scale=alt.Scale(zero=False))
                y_enc_m = alt.Y("y:Q", title=y_lbl_m, scale=alt.Scale(zero=False))
                # Canonical z-order: [area (CI), circle (selectable points), line (fit), *(optional PI lines)]
                m_layers: list[alt.Chart] = []
                if opts.marginalPlotCi and np.any(np.isfinite(se_fit)):
                    ci_df = pl.DataFrame({"x": gx.tolist(), "lo": (y_hat - t_ci_m * se_fit).tolist(), "hi": (y_hat + t_ci_m * se_fit).tolist()})
                    m_layers.append(
                        alt.Chart(ci_df).mark_area(opacity=0.22, clip=True).encode(
                            x=x_enc_m,
                            y=alt.Y("lo:Q", title=y_lbl_m, scale=alt.Scale(zero=False)),
                            y2="hi:Q",
                        )
                    )
                sel_m = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                pt_df_m = pl.DataFrame({"_row_id": rids.tolist(), "x": x_obs.tolist(), "y": y_obs.tolist()})
                m_layers.append(
                    alt.Chart(pt_df_m).mark_circle(stroke="#0f172a", strokeWidth=0.6, clip=True).encode(
                        x=x_enc_m,
                        y=y_enc_m,
                        opacity=alt.when(sel_m).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                        size=alt.when(sel_m).then(alt.value(65)).otherwise(alt.value(36)),
                        tooltip=[
                            alt.Tooltip("_row_id:Q", title="Row"),
                            alt.Tooltip("x:Q", format=".3f", title=x_lbl_m),
                            alt.Tooltip("y:Q", format=".3f", title=y_lbl_m),
                        ],
                    ).add_params(sel_m)
                )
                m_layers.append(
                    alt.Chart(pl.DataFrame({"x": gx.tolist(), "fit": y_hat.tolist()}))
                    .mark_line(strokeWidth=2.0, clip=True)
                    .encode(
                        x=x_enc_m,
                        y=alt.Y("fit:Q", title=y_lbl_m, scale=alt.Scale(zero=False)),
                        tooltip=[
                            alt.Tooltip("x:Q", format=".3f", title=x_lbl_m),
                            alt.Tooltip("fit:Q", format=".3f", title=y_lbl_m),
                        ],
                    )
                )
                if opts.marginalPlotPredictionInterval and math.isfinite(sigma2_m):
                    se_pred = np.sqrt(np.maximum(sigma2_m + se_fit ** 2, 0.0))
                    for sign_p in (-1.0, 1.0):
                        pi_df = pl.DataFrame({"x": gx.tolist(), "y": (y_hat + sign_p * t_pi_m * se_pred).tolist()})
                        m_layers.append(alt.Chart(pi_df).mark_line(strokeDash=[4, 4], strokeWidth=1.4, opacity=0.75, clip=True).encode(x=x_enc_m, y=y_enc_m))
                plt = alt.layer(*m_layers).properties(width=460, height=320)
                report.plot(f"marginalPlot_{j_m}", f"Marginal Plot: {disp_map[pv]}", plt, width=460, height=320)

    # Descriptive plots (PR #542: Path 1 continuous x-axis scatter + lines; Path 2 categorical group means)
    h_axis = opts.descriptivePlotHorizontalAxis.strip()
    if h_axis and h_axis in df_sub.columns:
        sep_l = opts.descriptivePlotSeparateLines.strip()
        sep_p = opts.descriptivePlotSeparatePlot.strip()
        custom_grp_lbls = _extract_custom_group_labels(opts.descriptivePlotScaleGroupLabels)
        horiz_is_scale = h_axis not in facs and h_axis in covs
        lines_is_scale = bool(sep_l and sep_l in df_sub.columns and sep_l != h_axis and sep_l not in facs)
        plots_is_scale = bool(sep_p and sep_p in df_sub.columns and sep_p not in (h_axis, sep_l) and sep_p not in facs)

        l_bins: list[str] | None = None
        l_levels: list[str] = []
        dup_err = False
        if sep_l and sep_l in df_sub.columns and sep_l != h_axis:
            l_bins, l_levels = _bin_grouping_series(
                df_sub.get_column(sep_l),
                sep_l in facs,
                opts.descriptivePlotScaleGroupingMethod,
                opts.descriptivePlotScaleGroups,
                custom_grp_lbls,
            )
            if lines_is_scale and len(set(l_levels)) != len(l_levels):
                dup_err = True

        if sep_p and sep_p in df_sub.columns and sep_p not in (h_axis, sep_l):
            p_bins, p_levels = _bin_grouping_series(
                df_sub.get_column(sep_p),
                sep_p in facs,
                opts.descriptivePlotScaleGroupingMethod,
                opts.descriptivePlotScaleGroups,
                custom_grp_lbls,
            )
            if plots_is_scale and len(set(p_levels)) != len(p_levels):
                dup_err = True
        else:
            p_bins = ["__all__"] * df_sub.height
            p_levels = ["__all__"]

        if dup_err:
            report.callout(
                "descPlotDupLabels",
                "The group labels for covariates must be unique.",
                level="error",
            )
        elif horiz_is_scale:
            # Path 1: Continuous horizontal axis -> canonical jg.scatter (with points) or ribbon curves
            x_num = np.asarray(df_sub.get_column(h_axis).cast(pl.Float64).to_numpy(), dtype=np.float64)
            y_arr = final["y"]
            x_lbl_d = jg.decode_label(disp_map[h_axis])
            y_lbl_d = jg.decode_label(dep_disp)
            l_lbl_d = jg.decode_label(disp_map[sep_l]) if sep_l in disp_map else "Group"
            for p_idx, p_lvl in enumerate(p_levels):
                idx_p = [i for i, v in enumerate(p_bins) if v == p_lvl]
                if len(idx_p) < 2:
                    continue
                if opts.descriptivePlotDataPoints:
                    grp_arg = [l_bins[i] for i in idx_p] if l_bins is not None else None
                    grp_ord = [lv for lv in l_levels if grp_arg is not None and lv in grp_arg] if l_bins is not None else None
                    plt_d = jg.scatter(
                        x_num[idx_p],
                        y_arr[idx_p],
                        row_ids=rids[idx_p].tolist(),
                        groups=grp_arg,
                        group_order=grp_ord,
                        x_label=x_lbl_d,
                        y_label=y_lbl_d,
                        group_label=l_lbl_d,
                        add_regression=True,
                        regression_type="linear",
                        show_ci=opts.descriptivePlotErrorBar,
                        ci_level=opts.descriptivePlotCiLevel,
                        width=460,
                        height=340,
                    )
                else:
                    # Lines + optional CI ribbon without scatter points
                    xs_r: list[float] = []
                    ys_r: list[float] = []
                    los_r: list[float] = []
                    his_r: list[float] = []
                    sers_r: list[str] = []
                    g_iter = l_levels if l_bins is not None else ["All"]
                    for g_lvl in g_iter:
                        g_idx = [i for i in idx_p if (l_bins is None or l_bins[i] == g_lvl)]
                        if len(g_idx) < 2:
                            continue
                        xg = x_num[g_idx]
                        yg = y_arr[g_idx]
                        if float(np.ptp(xg)) <= 0.0:
                            continue
                        slope, inter = np.polyfit(xg, yg, 1)
                        gx_g = np.linspace(float(xg.min()), float(xg.max()), 50)
                        gy_g = inter + slope * gx_g
                        if opts.descriptivePlotErrorBar and len(xg) > 2:
                            resid_g = yg - (inter + slope * xg)
                            s2_g = float(np.sum(resid_g ** 2)) / (len(xg) - 2)
                            xm_g = float(np.mean(xg))
                            sxx_g = float(np.sum((xg - xm_g) ** 2))
                            se_g = np.sqrt(s2_g * (1.0 / len(xg) + ((gx_g - xm_g) ** 2) / max(sxx_g, 1e-12))) if sxx_g > 0.0 else np.zeros_like(gx_g)
                            tc_g = float(stats.t.ppf(0.5 + 0.5 * opts.descriptivePlotCiLevel, df=len(xg) - 2))
                        else:
                            se_g = np.zeros_like(gx_g)
                            tc_g = 0.0
                        xs_r.extend(gx_g.tolist())
                        ys_r.extend(gy_g.tolist())
                        los_r.extend((gy_g - tc_g * se_g).tolist())
                        his_r.extend((gy_g + tc_g * se_g).tolist())
                        sers_r.extend([g_lvl] * len(gx_g))
                    if not xs_r:
                        continue
                    plt_d = jg.multi_series_interval(
                        xs_r,
                        ys_r,
                        sers_r,
                        ci_lower=los_r if opts.descriptivePlotErrorBar else None,
                        ci_upper=his_r if opts.descriptivePlotErrorBar else None,
                        series_order=g_iter,
                        x_label=x_lbl_d,
                        value_label=y_lbl_d,
                        series_label=l_lbl_d,
                        interval_label=f"{opts.descriptivePlotCiLevel * 100:g}% CI" if opts.descriptivePlotErrorBar else "",
                        connect=True,
                        ribbon=True,
                        width=460,
                        height=340,
                    )

                pid = "descriptivePlot" if len(p_levels) == 1 else f"descriptivePlot_{p_idx + 1}"
                ptitle = f"{disp_map[h_axis]} - {dep_disp}" if len(p_levels) == 1 else f"{disp_map[h_axis]} - {dep_disp}: {disp_map[sep_p]} = {p_lvl}"
                report.plot(pid, ptitle, plt_d, width=460, height=340)
        else:
            # Path 2: Categorical horizontal axis -> group means + CI error bars
            x_bins, x_levels = _bin_grouping_series(
                df_sub.get_column(h_axis),
                True,
                opts.descriptivePlotScaleGroupingMethod,
                opts.descriptivePlotScaleGroups,
            )
            y_arr = final["y"]
            for p_idx, p_lvl in enumerate(p_levels):
                idx_p = [i for i, v in enumerate(p_bins) if v == p_lvl]
                combos: dict[tuple[str, str | None], list[float]] = {}
                for i in idx_p:
                    key = (x_bins[i], l_bins[i] if l_bins is not None else None)
                    combos.setdefault(key, []).append(float(y_arr[i]))
                if not combos:
                    continue
                g_x: list[str] = []
                g_l: list[str] | None = [] if l_bins is not None else None
                ests: list[float] = []
                los: list[float] = []
                his: list[float] = []
                iter_l = l_levels if l_bins is not None else [None]
                for xv in x_levels:
                    for lv in iter_l:
                        vals_g = combos.get((xv, lv))
                        if not vals_g:
                            continue
                        arr = np.asarray(vals_g, dtype=np.float64)
                        n_g = len(arr)
                        mn = float(np.mean(arr))
                        sd = float(np.std(arr, ddof=1)) if n_g > 1 else 0.0
                        se = sd / math.sqrt(n_g) if n_g > 1 else 0.0
                        err = float(stats.t.ppf(0.5 + 0.5 * opts.descriptivePlotCiLevel, df=n_g - 1)) * se if (opts.descriptivePlotErrorBar and n_g > 1) else 0.0
                        g_x.append(xv)
                        if g_l is not None and lv is not None:
                            g_l.append(lv)
                        ests.append(mn)
                        los.append(mn - err)
                        his.append(mn + err)
                if not ests:
                    continue
                ci_pct = f"{opts.descriptivePlotCiLevel * 100:g}"
                plt_d = plot_multi_interval(
                    g_x,
                    ests,
                    los,
                    his,
                    lines=g_l,
                    x_label=disp_map[h_axis],
                    y_label=dep_disp,
                    line_label=disp_map[sep_l] if sep_l in disp_map else "Line",
                    interval_label=f"{ci_pct}% CI" if opts.descriptivePlotErrorBar else "",
                    width=460,
                    height=320,
                )
                pid = "descriptivePlot" if len(p_levels) == 1 else f"descriptivePlot_{p_idx + 1}"
                ptitle = "Descriptive Plot" if len(p_levels) == 1 else f"Descriptive Plot ({disp_map[sep_p]} = {p_lvl})"
                report.plot(pid, ptitle, plt_d, width=460, height=320)

    # 12. Save Residuals & Predictions back to dataset
    if opts.residualsSavedToData and opts.residualsSavedToDataColumn.strip():
        res_vec = {
            "raw": final["residuals"],
            "standard": final["rstandard"],
            "student": final["rstudent"],
        }[opts.residualsSavedToDataType]
        report.output_column(
            "residualsSaved",
            name=opts.residualsSavedToDataColumn.strip(),
            values=res_vec.tolist(),
            target=data,
            column_type="scale",
            row_ids=rids,
            description=f"Linear regression residuals ({opts.residualsSavedToDataType})",
        )

    if opts.predictionsSavedToData and opts.predictionsSavedToDataColumn.strip():
        report.output_column(
            "predictionsSaved",
            name=opts.predictionsSavedToDataColumn.strip(),
            values=final["fitted"].tolist(),
            target=data,
            column_type="scale",
            row_ids=rids,
            description="Linear regression predicted values",
        )

    return report
