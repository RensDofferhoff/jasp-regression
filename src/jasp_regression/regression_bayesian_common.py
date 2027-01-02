"""Shared Bayesian Regression utilities (BAS summaries, conditional moments, plots, ExportBayesian)."""

from __future__ import annotations

from collections import Counter
import math
import secrets
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import optimize, special, stats

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg

from ._common import DesignMatrix, matched_inclusion_bfs, safe_std


def build_groups_and_parents(
    terms: Sequence[Sequence[str]],
    dm: DesignMatrix,
) -> tuple[list[list[int]], list[list[int]]]:
    """Group multi-column factor dummies per term and build strong marginal heredity parent lists."""
    p = max(dm.X.shape[1] - 1, 0)
    term_cols: list[list[int]] = [[] for _ in range(len(terms))]
    for k in range(1, dm.X.shape[1]):
        t_idx = dm.assign[k] - 1
        if 0 <= t_idx < len(terms):
            term_cols[t_idx].append(k - 1)

    groups: list[list[int]] = [cols for cols in term_cols if cols]
    term_counters = [Counter(t) for t in terms]
    parents: list[list[int]] = [[] for _ in range(p)]

    for t_idx, cols in enumerate(term_cols):
        if not cols:
            continue
        ct = term_counters[t_idx]
        t_len = len(terms[t_idx])
        pa_cols: list[int] = []
        for s_idx, s_cols in enumerate(term_cols):
            if s_idx == t_idx or not s_cols:
                continue
            cs = term_counters[s_idx]
            if len(terms[s_idx]) < t_len and all(cs[k] <= ct[k] for k in cs):
                pa_cols.extend(s_cols)
        if pa_cols:
            for c in cols:
                parents[c] = list(pa_cols)

    return groups, parents


def _fit_single_model_pred(
    X_full: np.ndarray,
    y_vec: np.ndarray,
    w_safe: np.ndarray,
    sum_w: float,
    y_bar: float,
    cols: list[int],
    shrink: float,
    is_logistic: bool,
    is_ic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute conditional moments (centered-X intercept for linear) and predictions for one model."""
    n = len(y_vec)
    Xm = X_full[:, cols]
    k_m = len(cols)
    df_m = max(n - k_m, 1)
    sd_scale = 1.0 if is_ic else math.sqrt(max(shrink, 0.0))

    col_scales = np.max(np.abs(Xm), axis=0) if Xm.size else np.ones(k_m, dtype=np.float64)
    col_scales = np.where((col_scales > 0.0) & np.isfinite(col_scales), col_scales, 1.0)
    Xm_s = Xm / col_scales[None, :]

    if not is_logistic:
        y_scale = float(np.max(np.abs(y_vec))) if n > 0 else 1.0
        if not (math.isfinite(y_scale) and y_scale > 0.0):
            y_scale = 1.0
        y_s = y_vec / y_scale
        y_bar_s = y_bar / y_scale
        sq_w = np.sqrt(w_safe)
        Xmw_s = Xm_s * sq_w[:, None]
        yw_s = y_s * sq_w
        try:
            Q, R = np.linalg.qr(Xmw_s, mode="reduced")
            beta_ols_s = np.linalg.solve(R, Q.T @ yw_s)
            res_m_s = yw_s - Xmw_s @ beta_ols_s
            ss_res_s = float(np.sum(res_m_s ** 2))
            s2_m_s = ss_res_s / df_m
            R_inv = np.linalg.inv(R)
            vc_ols_s = s2_m_s * (R_inv @ R_inv.T)
        except np.linalg.LinAlgError:
            beta_ols_s = np.zeros(k_m, dtype=np.float64)
            beta_ols_s[0] = y_bar_s * col_scales[0]
            s2_m_s = float(np.average((y_s - y_bar_s) ** 2, weights=w_safe)) if n > 1 else 1.0
            vc_ols_s = np.zeros((k_m, k_m), dtype=np.float64)

        b_shrunk_s = beta_ols_s.copy()
        se_shrunk_s = np.sqrt(np.maximum(np.diag(vc_ols_s), 0.0))
        if k_m > 1:
            b_shrunk_s[1:] = shrink * beta_ols_s[1:]
            x_means_s = np.sum(w_safe[:, None] * Xm_s[:, 1:], axis=0) / sum_w
            b_shrunk_s[0] = (y_bar_s - float(x_means_s @ b_shrunk_s[1:])) * col_scales[0]
            se_shrunk_s[1:] = sd_scale * se_shrunk_s[1:]
            dx_s = Xm_s[:, 1:] - x_means_s[None, :]
            vc_sub_s = vc_ols_s[1:, 1:]
            var_m_s = (max(s2_m_s, 0.0) / sum_w) + (sd_scale ** 2) * np.maximum(np.sum((dx_s @ vc_sub_s) * dx_s, axis=1), 0.0)
        else:
            var_m_s = np.full(n, max(s2_m_s, 0.0) / sum_w, dtype=np.float64)

        cm = (b_shrunk_s * y_scale) / col_scales
        cs = (se_shrunk_s * y_scale) / col_scales
        cm[0] = y_bar
        cs[0] = math.sqrt(max(s2_m_s, 0.0) / sum_w) * y_scale
        pred_m = (Xm_s @ b_shrunk_s) * y_scale
        with np.errstate(over="ignore"):
            y_sc_sq = np.float64(y_scale) ** 2
            var_m = var_m_s * y_sc_sq
            s2_m = float(np.float64(s2_m_s) * y_sc_sq)
        return cm, cs, pred_m, var_m, s2_m

    eta = np.zeros(n, dtype=np.float64)
    mu = np.clip((w_safe * y_vec + 0.5) / (w_safe + 1.0), 1e-6, 1.0 - 1e-6)
    beta_l_s = np.zeros(k_m, dtype=np.float64)
    for _ in range(30):
        vm = np.maximum(mu * (1.0 - mu), 1e-12)
        wt = w_safe * vm
        z_r = eta + (y_vec - mu) / vm
        try:
            b_new_s, *_ = np.linalg.lstsq(Xm_s * np.sqrt(wt)[:, None], z_r * np.sqrt(wt), rcond=None)
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(b_new_s - beta_l_s)) < 1e-8:
            beta_l_s = b_new_s
            break
        beta_l_s = b_new_s
        eta = np.clip(Xm_s @ beta_l_s, -25.0, 25.0)
        mu = special.expit(eta)
    eta = np.clip(Xm_s @ beta_l_s, -25.0, 25.0)
    mu = special.expit(eta)
    vm = np.maximum(mu * (1.0 - mu), 1e-12)
    wt_f = w_safe * vm
    sum_wf = max(float(np.sum(wt_f)), 1e-12)
    try:
        _, R = np.linalg.qr(Xm_s * np.sqrt(wt_f)[:, None], mode="reduced")
        Ri = np.linalg.inv(R)
        vc_l_s = Ri @ Ri.T
    except np.linalg.LinAlgError:
        vc_l_s = np.zeros((k_m, k_m), dtype=np.float64)

    b_sh_s = beta_l_s.copy()
    b_pred_s = beta_l_s.copy()
    se_sh_s = np.sqrt(np.maximum(np.diag(vc_l_s), 0.0))
    if k_m > 1:
        b_sh_s[1:] = shrink * beta_l_s[1:]
        b_pred_s[1:] = b_sh_s[1:]
        x_w_s = np.sum(wt_f[:, None] * Xm_s[:, 1:], axis=0) / sum_wf
        b_pred_s[0] = beta_l_s[0] + (1.0 - shrink) * float(x_w_s @ beta_l_s[1:]) * col_scales[0]
        se_sh_s[1:] = sd_scale * se_sh_s[1:]
        dx_s = Xm_s[:, 1:] - x_w_s[None, :]
        vc_sub_s = vc_l_s[1:, 1:]
        var_lin = (1.0 / sum_wf) + (sd_scale ** 2) * np.maximum(np.sum((dx_s @ vc_sub_s) * dx_s, axis=1), 0.0)
    else:
        var_lin = np.full(n, 1.0 / sum_wf, dtype=np.float64)

    pred_p = special.expit(np.clip(Xm_s @ b_pred_s, -25.0, 25.0))
    var_p = ((pred_p * (1.0 - pred_p)) ** 2) * var_lin
    b_sh = b_sh_s / col_scales
    se_sh = se_sh_s / col_scales
    return b_sh, se_sh, pred_p, var_p, float(np.mean(pred_p * (1.0 - pred_p)))


def _format_bf(bf10: float, bf_type: str, *, log_bf: float | None = None) -> float:
    return jbayes.recode_bf(bf10, bf_type, log_bf10=log_bf)


def _bf_header(bf_type: str) -> str:
    return jbayes.bf_header(bf_type)


def _bf_incl_header(bf_type: str) -> str:
    return jbayes.bf_incl_header(bf_type)


@jasp.step(cache="auto")
def _bas_cond_step(
    X_full: np.ndarray,
    y_vec: np.ndarray,
    w_vec: np.ndarray | None,
    models: list[dict[str, Any]],
    coefficients: list[dict[str, Any]],
    is_logistic: bool,
    is_ic: bool = False,
    is_exact: bool = True,
) -> dict[str, Any]:
    """Compute per-model conditional parameter moments, predictions, and BMA/selected residuals."""
    n = len(y_vec)
    p_tot = X_full.shape[1]  # includes intercept at col 0
    n_models = len(models)

    which_mat = np.zeros((n_models, p_tot), dtype=np.int64)
    which_mat[:, 0] = 1  # Intercept always present
    for m_idx, m in enumerate(models):
        for j in m["predictors"]:
            if 0 <= j < p_tot - 1:
                which_mat[m_idx, j + 1] = 1

    post_probs = np.array([float(m["post_prob"]) for m in models], dtype=np.float64)
    s_po = float(np.sum(post_probs))
    if s_po > 0.0:
        post_probs = post_probs / s_po
    else:
        post_probs = np.full(n_models, 1.0 / max(n_models, 1), dtype=np.float64)

    prior_probs = np.array([float(m["prior_prob"]) for m in models], dtype=np.float64)
    s_pr = float(np.sum(prior_probs))
    if s_pr > 0.0:
        if is_exact:
            prior_probs = prior_probs / s_pr
    else:
        prior_probs = np.full(n_models, 1.0 / max(n_models, 1), dtype=np.float64)

    best_idx = int(np.argmax(post_probs))
    complex_idx = int(np.argmax(np.sum(which_mat, axis=1)))
    p_incl_post = post_probs @ which_mat
    mpm_mask = (p_incl_post > 0.5).astype(np.int64)
    mpm_mask[0] = 1
    mpm_matches = np.where(np.all(which_mat == mpm_mask[None, :], axis=1))[0]
    mpm_idx = int(mpm_matches[0]) if len(mpm_matches) > 0 else None

    # Select models for per-model prediction variance & logistic averaging by cumulative mass
    # (>= 99.99%, up to 4,096 models — no arbitrary 256-model cutoff!) plus best/complex/mpm.
    ord_desc = np.argsort(post_probs)[::-1]
    pred_keep: list[int] = []
    cum_p = 0.0
    max_pred_models = min(n_models, 4096)
    for raw_i in ord_desc:
        idx_i = int(raw_i)
        if len(pred_keep) >= max_pred_models:
            break
        pred_keep.append(idx_i)
        cum_p += float(post_probs[idx_i])
        if cum_p >= 1.0 - 1e-4 and float(post_probs[idx_i]) < 1e-6:
            break
    keep_list = list(
        dict.fromkeys(pred_keep + [best_idx, complex_idx] + ([mpm_idx] if mpm_idx is not None else []))
    )

    cond_means = np.zeros((n_models, p_tot), dtype=np.float64)
    cond_sds = np.zeros((n_models, p_tot), dtype=np.float64)
    model_dfs_resid = np.full(n_models, max(n - 1, 1), dtype=np.float64)
    model_dfs_bas = np.full(n_models, max(n - 1, 1), dtype=np.float64)
    fitted_bma = np.zeros(n, dtype=np.float64)
    var_fit_bma = np.zeros(n, dtype=np.float64)
    var_resid_bma = 0.0

    # Populate ALL n_models conditional moments directly from Rust core when available
    # so non-default CI levels (e.g. 90%, 94.99%, 99%) always integrate the EXACT full model set!
    has_rust_cond = (
        n_models > 0
        and isinstance(models[0].get("cond_mean"), (list, tuple, np.ndarray))
        and len(models[0]["cond_mean"]) == p_tot
        and isinstance(models[0].get("cond_sd"), (list, tuple, np.ndarray))
        and len(models[0]["cond_sd"]) == p_tot
    )
    if has_rust_cond:
        for m_idx, m in enumerate(models):
            cond_means[m_idx, :] = m["cond_mean"]
            cond_sds[m_idx, :] = m["cond_sd"]
            df_r = float(m.get("df_resid", max(n - 1 - len(m["predictors"]), 1)))
            if not math.isfinite(df_r) or df_r <= 0.0:
                df_r = float(max(n - 1 - len(m["predictors"]), 1))
            model_dfs_resid[m_idx] = df_r
            model_dfs_bas[m_idx] = df_r if is_ic else float(max(n - 1, 1))

    w_safe = np.ones(n, dtype=np.float64) if w_vec is None else np.asarray(w_vec, dtype=np.float64)
    sum_w = max(float(np.sum(w_safe)), 1e-12)
    y_bar = float(np.sum(w_safe * y_vec) / sum_w)
    weight_used = 0.0

    per_model_pred: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for m_idx in keep_list:
        jasp.check_cancelled()
        m = models[m_idx]
        cols = [0] + [j + 1 for j in m["predictors"] if 0 <= j < p_tot - 1]
        shrink = float(m.get("shrinkage", 1.0))
        if not math.isfinite(shrink):
            shrink = 1.0
        shrink = max(min(shrink, 1.0), 0.0)
        k_m = len(cols)
        df_resid = max(n - k_m, 1)
        if not has_rust_cond:
            model_dfs_resid[m_idx] = float(df_resid)
            model_dfs_bas[m_idx] = float(df_resid if is_ic else max(n - 1, 1))

        cm_m, cs_m, pred_m, var_m, s2_m = _fit_single_model_pred(
            X_full, y_vec, w_safe, sum_w, y_bar, cols, shrink, is_logistic, is_ic
        )
        if not has_rust_cond:
            for loc_i, glob_i in enumerate(cols):
                cond_means[m_idx, glob_i] = float(cm_m[loc_i])
                cond_sds[m_idx, glob_i] = float(cs_m[loc_i])
        per_model_pred[m_idx] = (pred_m, var_m, s2_m)

        pm = float(post_probs[m_idx])
        weight_used += pm
        fitted_bma += pm * pred_m

    if weight_used > 0.0 and abs(weight_used - 1.0) > 1e-9:
        fitted_bma /= weight_used

    bma_means = np.array([float(c["post_mean"]) for c in coefficients], dtype=np.float64)
    bma_sds = np.array([float(c["post_sd"]) for c in coefficients], dtype=np.float64)
    bma_ci_lo = np.array([float(c["ci_lower"]) for c in coefficients], dtype=np.float64)
    bma_ci_hi = np.array([float(c["ci_upper"]) for c in coefficients], dtype=np.float64)

    # For linear regression, BMA expectation is strictly linear: y_hat_BMA = y_bar + (X - X_bar) @ beta_BMA
    # across 100% of models (zero truncation error regardless of how spread out posterior mass is!).
    if not is_logistic and len(bma_means) == p_tot:
        if p_tot > 1:
            x_means_all = np.sum(w_safe[:, None] * X_full[:, 1:], axis=0) / sum_w
            fitted_bma = y_bar + (X_full[:, 1:] - x_means_all[None, :]) @ bma_means[1:]
        else:
            fitted_bma = np.full(n, y_bar, dtype=np.float64)

    y_sc_bma = 1.0
    if not is_logistic and n > 0:
        ymx = float(np.max(np.abs(y_vec)))
        if math.isfinite(ymx) and (ymx > 1e50 or (0.0 < ymx < 1e-50)):
            y_sc_bma = ymx
    var_fit_bma_s = np.zeros(n, dtype=np.float64)
    var_resid_bma_s = 0.0
    for m_idx, (pred_m, var_m, s2_m) in per_model_pred.items():
        pm = float(post_probs[m_idx]) / max(weight_used, 1e-12)
        if y_sc_bma != 1.0:
            diff_s = (pred_m - fitted_bma) / y_sc_bma
            with np.errstate(over="ignore", invalid="ignore"):
                vm_s = var_m / (np.float64(y_sc_bma) ** 2)
                s2_s = s2_m / (np.float64(y_sc_bma) ** 2)
            vm_s = np.where(np.isfinite(vm_s), vm_s, 0.0)
            s2_s = float(s2_s) if math.isfinite(float(s2_s)) else 0.0
            var_fit_bma_s += pm * (vm_s + diff_s ** 2)
            var_resid_bma_s += pm * s2_s
        else:
            var_fit_bma_s += pm * (var_m + (pred_m - fitted_bma) ** 2)
            var_resid_bma_s += pm * s2_m

    resid_bma = y_vec - fitted_bma
    res_sds_bma = np.sqrt(np.maximum(var_fit_bma_s + (0.0 if is_logistic else var_resid_bma_s), 0.0)) * y_sc_bma

    def _sel_triplet(pred_m: np.ndarray, var_m: np.ndarray, s2_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sd_pred = np.sqrt(np.maximum(var_m + (0.0 if is_logistic else s2_m), 0.0))
        return pred_m, y_vec - pred_m, sd_pred

    # Exact MPM (median probability model): use visited model if present, else refit MPM subset directly
    mpm_cols = [k for k in range(p_tot) if mpm_mask[k] > 0]
    if mpm_idx is not None:
        mpm_means_row = cond_means[mpm_idx].copy()
        mpm_sds_row = cond_sds[mpm_idx].copy()
        mpm_df_bas = float(model_dfs_bas[mpm_idx])
        mpm_triplet = _sel_triplet(*per_model_pred[mpm_idx])
    else:
        avg_shrink = float(np.average([float(m.get("shrinkage", 1.0)) for m in models], weights=post_probs))
        avg_shrink = max(min(avg_shrink if math.isfinite(avg_shrink) else 1.0, 1.0), 0.0)
        cm_mpm, cs_mpm, pred_mpm, var_mpm, s2_mpm = _fit_single_model_pred(
            X_full, y_vec, w_safe, sum_w, y_bar, mpm_cols, avg_shrink, is_logistic, is_ic
        )
        mpm_means_row = np.zeros(p_tot, dtype=np.float64)
        mpm_sds_row = np.zeros(p_tot, dtype=np.float64)
        for loc_i, glob_i in enumerate(mpm_cols):
            mpm_means_row[glob_i] = float(cm_mpm[loc_i])
            mpm_sds_row[glob_i] = float(cs_mpm[loc_i])
        df_mpm = max(n - len(mpm_cols), 1)
        mpm_df_bas = float(df_mpm if is_ic else max(n - 1, 1))
        mpm_triplet = _sel_triplet(pred_mpm, var_mpm, s2_mpm)

    pred_by_summary = {
        "averaged": (fitted_bma, resid_bma, res_sds_bma),
        "best": _sel_triplet(*per_model_pred[best_idx]),
        "complex": _sel_triplet(*per_model_pred[complex_idx]),
        "median": mpm_triplet,
    }

    if is_logistic:
        p0_int = min(max(y_bar, 1e-15), 1.0 - 1e-15)
        d0_intercept = max(
            float(-2.0 * np.sum(w_safe * (y_vec * math.log(p0_int) + (1.0 - y_vec) * math.log(1.0 - p0_int)))),
            1e-12,
        )
    else:
        d0_intercept = 1.0

    return {
        "which_mat": which_mat,
        "prior_probs": prior_probs,
        "post_probs": post_probs,
        "cond_means": cond_means,
        "cond_sds": cond_sds,
        "model_dfs_resid": model_dfs_resid,
        "model_dfs_bas": model_dfs_bas,
        "best_idx": best_idx,
        "complex_idx": complex_idx,
        "mpm_means": mpm_means_row,
        "mpm_sds": mpm_sds_row,
        "mpm_df_bas": mpm_df_bas,
        "bma_means": bma_means,
        "bma_sds": bma_sds,
        "bma_ci_lo": bma_ci_lo,
        "bma_ci_hi": bma_ci_hi,
        "fitted_bma": fitted_bma,
        "resid_bma": resid_bma,
        "res_sds_bma": res_sds_bma,
        "pred_by_summary": pred_by_summary,
        "is_logistic": is_logistic,
        "d0_intercept": d0_intercept,
    }


def _mixture_ci(
    means: np.ndarray,
    sds: np.ndarray,
    weights: np.ndarray,
    ci_level: float,
    df: np.ndarray | float | None = None,
) -> tuple[float, float]:
    """Exact analytical CDF quantile of finite Gaussian/t mixture with spike at 0."""
    alpha = 1.0 - ci_level
    q_lo = 0.5 * alpha
    q_hi = 1.0 - 0.5 * alpha

    nz = weights > 1e-12
    if not np.any(nz):
        return 0.0, 0.0
    m_z = means[nz]
    s_z = np.maximum(sds[nz], 1e-12)
    w_z = weights[nz]
    w_z = w_z / np.sum(w_z)

    w_slab = np.where(sds[nz] > 1e-12, w_z, 0.0)
    w_spike = float(np.sum(w_z[sds[nz] <= 1e-12]))
    slab_mask = w_slab > 0.0

    df_slab: np.ndarray | float | None
    if isinstance(df, np.ndarray):
        df_nz = df[nz]
        df_slab = df_nz[slab_mask]
    else:
        df_slab = df

    def _cdf_cont(x: float) -> float:
        if not np.any(slab_mask):
            return 0.0
        z = (x - m_z[slab_mask]) / s_z[slab_mask]
        if isinstance(df_slab, np.ndarray):
            p = np.where(df_slab > 0.0, stats.t.cdf(z, df=np.maximum(df_slab, 1.0)), stats.norm.cdf(z))
            return float(np.sum(w_slab[slab_mask] * p))
        if df_slab is not None and df_slab > 0.0:
            return float(np.sum(w_slab[slab_mask] * stats.t.cdf(z, df=df_slab)))
        return float(np.sum(w_slab[slab_mask] * stats.norm.cdf(z)))

    def _cdf(x: float) -> float:
        return _cdf_cont(x) + (w_spike if x >= 0.0 else 0.0)

    c0 = _cdf_cont(0.0)

    def _find_q(target: float) -> float:
        if w_spike > 0.0 and c0 <= target <= c0 + w_spike:
            return 0.0
        # Solve smooth continuous equation `_cdf_cont(x) == cont_target` with zero jump at x = 0
        if w_spike > 0.0:
            if target < c0:
                cont_target = target
                lo = float(np.min(m_z - 6.0 * s_z)) - 1e-3
                hi = 0.0
            else:
                cont_target = target - w_spike
                lo = 0.0
                hi = float(np.max(m_z + 6.0 * s_z)) + 1e-3
        else:
            cont_target = target
            lo = float(np.min(m_z - 6.0 * s_z)) - 1e-3
            hi = float(np.max(m_z + 6.0 * s_z)) + 1e-3

        span = max(hi - lo, 1.0)
        for _ in range(25):
            if _cdf_cont(lo) <= cont_target:
                break
            lo -= span
            span *= 1.5
        span = max(hi - lo, 1.0)
        for _ in range(25):
            if _cdf_cont(hi) >= cont_target:
                break
            hi += span
            span *= 1.5
        if lo >= hi:
            return 0.0
        try:
            return float(optimize.brentq(lambda v: _cdf_cont(v) - cont_target, lo, hi, xtol=1e-10))
        except Exception:
            return 0.0

    return _find_q(q_lo), _find_q(q_hi)


@jasp.step(cache="auto")
def _bas_summary_step(
    cond_data: dict[str, Any],
    base_ci_level: float,
    summary_type: str,
    ci_level: float,
) -> dict[str, Any]:
    """Compute parameter means, SDs, and CIs without re-running BAS when estimator/CI changes."""
    which_mat: np.ndarray = cond_data["which_mat"]
    post_probs: np.ndarray = cond_data["post_probs"]
    cond_means: np.ndarray = cond_data["cond_means"]
    cond_sds: np.ndarray = cond_data["cond_sds"]
    model_dfs_resid: np.ndarray = cond_data["model_dfs_resid"]
    model_dfs_bas: np.ndarray = cond_data["model_dfs_bas"]
    is_logistic: bool = bool(cond_data.get("is_logistic", False))
    p_tot = which_mat.shape[1]

    if summary_type == "averaged":
        means = cond_data["bma_means"].copy()
        sds = cond_data["bma_sds"].copy()
        if abs(ci_level - base_ci_level) < 1e-6:
            lo = cond_data["bma_ci_lo"].copy()
            hi = cond_data["bma_ci_hi"].copy()
        else:
            lo = np.zeros(p_tot, dtype=np.float64)
            hi = np.zeros(p_tot, dtype=np.float64)
            df_arg = model_dfs_resid if not is_logistic else None
            for k in range(p_tot):
                active = which_mat[:, k] > 0
                cm_k = np.where(active, cond_means[:, k], 0.0)
                cs_k = np.where(active, cond_sds[:, k], 0.0)
                lo[k], hi[k] = _mixture_ci(cm_k, cs_k, post_probs, ci_level, df=df_arg)
        return {"means": means, "sds": sds, "ci_lo": lo, "ci_hi": hi}

    if summary_type == "median":
        means = cond_data["mpm_means"].copy()
        sds = cond_data["mpm_sds"].copy()
        df_m = float(cond_data["mpm_df_bas"])
    else:
        m_idx = int(cond_data["best_idx"]) if summary_type == "best" else int(cond_data["complex_idx"])
        means = np.where(which_mat[m_idx] > 0, cond_means[m_idx], 0.0)
        sds = np.where(which_mat[m_idx] > 0, cond_sds[m_idx], 0.0)
        df_m = float(model_dfs_bas[m_idx])

    crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=df_m)) if df_m > 0 else float(stats.norm.ppf(0.5 + 0.5 * ci_level))
    lo = means - crit * sds
    hi = means + crit * sds
    return {"means": means, "sds": sds, "ci_lo": lo, "ci_hi": hi}


def _plot_marginal_posterior(
    mean_val: float,
    sd_val: float,
    p_incl: float,
    term_label: str,
    *,
    cond_means: np.ndarray | None = None,
    cond_sds: np.ndarray | None = None,
    model_probs: np.ndarray | None = None,
    ci_lower: float | None = None,
    ci_upper: float | None = None,
    ci_level: float = 0.95,
    width: int = 460,
    height: int = 300,
) -> alt.LayerChart:
    """Model-averaged marginal posterior density plot delegating to canonical `jg.marginal_posterior`."""
    term_label = jg.decode_label(term_label)
    if cond_means is not None and cond_sds is not None and model_probs is not None:
        cm = np.asarray(cond_means, dtype=np.float64)
        cs = np.asarray(cond_sds, dtype=np.float64)
        mp = np.asarray(model_probs, dtype=np.float64)
        nonzero = np.isfinite(cm) & np.isfinite(cs) & (cs > 1e-10) & (mp > 0.0)
        if np.any(nonzero):
            mu_k = cm[nonzero]
            sd_k = cs[nonzero]
            w_k = mp[nonzero]
            lo_x = float(np.min(mu_k - 3.5 * sd_k))
            hi_x = float(np.max(mu_k + 3.5 * sd_k))
            gx = np.linspace(lo_x, hi_x, 200)
            dens = np.sum(w_k[None, :] * stats.norm.pdf(gx[:, None], loc=mu_k[None, :], scale=sd_k[None, :]), axis=1)
        else:
            sd_use = max(float(sd_val), 1e-4)
            gx = np.linspace(mean_val - 3.5 * sd_use, mean_val + 3.5 * sd_use, 200)
            dens = np.zeros_like(gx)
    else:
        sd_use = max(float(sd_val), 1e-4)
        gx = np.linspace(mean_val - 3.5 * sd_use, mean_val + 3.5 * sd_use, 200)
        dens = float(p_incl) * stats.norm.pdf(gx, loc=mean_val, scale=sd_use)

    return jg.marginal_posterior(
        gx,
        dens,
        point_estimate=float(mean_val),
        point_label="Mean",
        ci_lower=float(ci_lower) if ci_lower is not None else None,
        ci_upper=float(ci_upper) if ci_upper is not None else None,
        ci_level=float(ci_level),
        zero_line=True,
        reference_value=0.0,
        parameter_label=term_label,
        y_label="Posterior Density",
        width=width,
        height=height,
    )


def _model_search_order(
    which_mat: np.ndarray,
    nuis_flags: Sequence[bool],
    groups: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Canonical deterministic Model Search Order (reflected binary Gray-code traversal over free terms).

    `jaspbayes_rs` returns models sorted by descending posterior probability (Model Rank).
    Gray-code order restores a true model-space search order starting at the Null model (order 1)
    and stepping one free term at a time through the hypercube, matching BAS's search-order
    cumulative probability diagnostic.
    """
    n_models, p_tot = which_mat.shape
    if n_models <= 1:
        return np.arange(n_models, dtype=np.int64)

    if groups:
        free_cols = [
            g[0] + 1
            for g in groups
            if g and (g[0] + 1) < p_tot and not nuis_flags[g[0] + 1]
        ]
    else:
        free_cols = [k for k in range(1, p_tot) if not nuis_flags[k]]

    if not free_cols:
        return np.arange(n_models, dtype=np.int64)

    ranks: list[tuple[int, int]] = []
    for m_idx in range(n_models):
        g_code = 0
        for bit_i, col_k in enumerate(free_cols):
            if which_mat[m_idx, col_k] > 0:
                g_code |= 1 << bit_i
        # Inverse Gray code maps reflected binary code back to canonical traversal index
        b_idx = 0
        tmp = g_code
        while tmp:
            b_idx ^= tmp
            tmp >>= 1
        ranks.append((b_idx, m_idx))
    ranks.sort(key=lambda t: t[0])
    return np.array([m_idx for _, m_idx in ranks], dtype=np.int64)


def _bernoulli_quantile_residuals(
    y_obs: np.ndarray,
    p_hat: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Dunn & Smyth (1996) randomized quantile residuals for binary Bernoulli outcomes.

    Uses a portable Park-Miller-Stockmeyer MINSTD LCG (`a = 48271, m = 2^31 - 1`, exact in
    IEEE-754 53-bit double arithmetic) so seeded runs produce identical N(0, 1) quantile
    residuals across Python NG and R NG.
    """
    y = np.asarray(y_obs, dtype=np.float64)
    p = np.clip(np.asarray(p_hat, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    n = len(y)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    m = 2147483647
    a = 48271
    s = (abs(int(seed)) % (m - 1)) + 1
    for _ in range(5):
        s = (a * s) % m
    v = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = (a * s) % m
        v[i] = s / float(m)

    lo = np.where(y > 0.5, 1.0 - p, 0.0)
    hi = np.where(y > 0.5, 1.0, 1.0 - p)
    u = np.clip(lo + (hi - lo) * v, 1e-15, 1.0 - 1e-15)
    out = np.asarray(stats.norm.ppf(u), dtype=np.float64)
    return np.where(np.isfinite(y) & np.isfinite(p), out, float("nan"))


def emit_bas_report(
    report: jasp.Report,
    *,
    bas_res: dict[str, Any],
    cond_data: dict[str, Any],
    disp_names: list[str],
    dep_disp: str,
    nuis_flags: list[bool],
    y_obs: np.ndarray,
    cov_data: dict[str, np.ndarray],
    fac_data: dict[str, list[str]],
    fac_levels: dict[str, list[str]],
    dep_levels: list[str] | None,
    cov_disps: list[str],
    fac_disps: list[str],
    rids: np.ndarray,
    opts: Any,
    data: jasp.Dataset,
    is_logistic: bool,
    base_ci_level: float = 0.95,
    groups: list[list[int]] | None = None,
) -> jasp.Report:
    models: list[dict[str, Any]] = bas_res["models"]
    which_mat: np.ndarray = cond_data["which_mat"]
    prior_probs: np.ndarray = cond_data["prior_probs"]
    post_probs: np.ndarray = cond_data["post_probs"]
    p_tot = len(disp_names)
    n_models = len(models)

    # Intercept-only null deviance for McFadden R2 in logistic BMA
    if is_logistic:
        d0_raw = cond_data.get("d0_intercept")
        if d0_raw is not None and math.isfinite(float(d0_raw)):
            d0 = max(float(d0_raw), 1e-12)
        else:
            p0_int = min(max(float(np.mean(y_obs)), 1e-15), 1.0 - 1e-15)
            d0 = max(
                float(-2.0 * np.sum(y_obs * math.log(p0_int) + (1.0 - y_obs) * math.log(1.0 - p0_int))),
                1e-12,
            )
    else:
        d0 = 1.0

    model_labels: list[str] = []
    has_any_nuis = any(nuis_flags[1:])
    for m_idx in range(n_models):
        inc = [k for k in range(1, p_tot) if which_mat[m_idx, k] > 0 and not nuis_flags[k]]
        if not inc:
            model_labels.append("Null model (incl. nuisance)" if has_any_nuis else "Null model")
        else:
            model_labels.append(" + ".join(disp_names[k] for k in inc))

    ord_idx = np.argsort(post_probs)[::-1].tolist()
    log_marg = np.array([float(m.get("log_marg", float("nan"))) for m in models], dtype=np.float64)
    bf_m = np.array([float(m["bf_m"]) for m in models], dtype=np.float64)
    unvisited_null_row: dict[str, Any] | None = None

    if opts.bayesFactorOrder == "nullModelTop":
        free_cols = [k for k in range(1, p_tot) if not nuis_flags[k]]
        null_matches = [
            i for i in range(n_models) if all(which_mat[i, k] == 0 for k in free_cols)
        ]
        if null_matches:
            null_idx = null_matches[0]
            ord_idx = [null_idx] + [i for i in ord_idx if i != null_idx]
            ref_idx = null_idx
            if np.all(np.isfinite(log_marg)):
                log_bf_ref = log_marg - log_marg[ref_idx]
            else:
                log_odds = np.log(np.maximum(post_probs, 1e-300)) - np.log(np.maximum(prior_probs, 1e-300))
                log_bf_ref = log_odds - log_odds[ref_idx]
        else:
            # MC3 never visited the true Null model (intercept + nuisance): compare against the
            # true Null model evaluated in Rust (`null_log_marg`, `null_prior_prob`, `null_fit_stat`)
            # and prepend it as the BF=1 reference row rather than promoting argmin(sizes).
            null_lm = float(bas_res.get("null_log_marg", float("nan")))
            if not math.isfinite(null_lm):
                for m in models:
                    lm_v = float(m.get("log_marg", float("nan")))
                    bf10_v = float(m.get("bf10", float("nan")))
                    if math.isfinite(lm_v) and math.isfinite(bf10_v) and bf10_v > 0.0:
                        null_lm = lm_v - math.log(bf10_v)
                        break
            if math.isfinite(null_lm) and np.all(np.isfinite(log_marg)):
                log_bf_ref = log_marg - null_lm
            else:
                log_bf_ref = np.array(
                    [
                        math.log(float(m["bf10"]))
                        if math.isfinite(float(m.get("bf10", float("nan")))) and float(m["bf10"]) > 0.0
                        else float("nan")
                        for m in models
                    ],
                    dtype=np.float64,
                )
            null_pr = float(bas_res.get("null_prior_prob", float("nan")))
            null_fs = float(bas_res.get("null_fit_stat", 0.0))
            null_r2 = max(0.0, 1.0 - null_fs / d0) if is_logistic else null_fs
            unvisited_null_row = {
                "Models": "Null model (incl. nuisance)" if has_any_nuis else "Null model",
                "priorProbModel": null_pr,
                "postProbModel": 0.0,
                "BFM": 0.0,
                "BF": _format_bf(1.0, opts.bayesFactorType, log_bf=0.0),
                "R2": float(null_r2),
            }
    else:
        ref_idx = ord_idx[0]
        # Log Bayes Factor vs reference model = (log P(M|data) - log P(M)) - (log P(M_ref|data) - log P(M_ref))
        if np.all(np.isfinite(log_marg)):
            log_bf_ref = log_marg - log_marg[ref_idx]
        else:
            log_odds = np.log(np.maximum(post_probs, 1e-300)) - np.log(np.maximum(prior_probs, 1e-300))
            log_bf_ref = log_odds - log_odds[ref_idx]

    if opts.modelsShown == "limited":
        max_rows = max(int(opts.numModelsShown), 1)
        shown_idx = ord_idx[: max(max_rows - (1 if unvisited_null_row is not None else 0), 0)]
    else:
        shown_idx = ord_idx

    # 1. Model Comparison Table
    bf_lbl = _bf_header(opts.bayesFactorType)
    mc_rows: list[dict[str, Any]] = []
    if unvisited_null_row is not None:
        mc_rows.append(unvisited_null_row)
    for m_idx in shown_idx:
        m = models[m_idx]
        r2_v = max(0.0, 1.0 - float(m["fit_stat"]) / d0) if is_logistic else float(m["fit_stat"])
        lbf = float(log_bf_ref[m_idx])
        mc_rows.append(
            {
                "Models": model_labels[m_idx],
                "priorProbModel": float(prior_probs[m_idx]),
                "postProbModel": float(post_probs[m_idx]),
                "BFM": float(bf_m[m_idx]),
                "BF": _format_bf(math.exp(min(max(lbf, -700.0), 700.0)), opts.bayesFactorType, log_bf=lbf),
                "R2": r2_v,
            }
        )
    report.table(
        "modelComparisonTable",
        f"Model Comparison - {dep_disp}",
        columns=[
            {"key": "Models", "label": "Models", "type": "string"},
            {"key": "priorProbModel", "label": "P(M)", "type": "number"},
            {"key": "postProbModel", "label": "P(M|data)", "type": "number"},
            {"key": "BFM", "label": "BF\u2098", "type": "number"},
            {"key": "BF", "label": bf_lbl, "type": "number"},
            {"key": "R2", "label": "R\u00b2", "type": "number"},
        ],
        rows=mc_rows,
    )

    # 2. Posterior Summaries of Coefficients Table
    sum_res = _bas_summary_step(
        cond_data=cond_data,
        base_ci_level=float(base_ci_level),
        summary_type=opts.summaryType,
        ci_level=float(opts.posteriorSummaryPlotCiLevel),
    )

    # Build exact log-space prior & posterior probabilities for cancellation-free inclusion BFs
    raw_prior_arr = np.array([float(m["prior_prob"]) for m in models], dtype=np.float64)
    log_prior_m = np.where(raw_prior_arr > 0.0, np.log(np.maximum(raw_prior_arr, 1e-300)), -np.inf)
    if bool(bas_res.get("exact", True)) and np.all(np.isfinite(log_marg)):
        lp_unnorm = log_marg + log_prior_m
        fin_lp = lp_unnorm[np.isfinite(lp_unnorm)]
        if fin_lp.size > 0:
            log_post_m = lp_unnorm - float(special.logsumexp(fin_lp))
        else:
            log_post_m = np.where(post_probs > 0.0, np.log(np.maximum(post_probs, 1e-300)), -np.inf)
    else:
        log_post_m = np.where(post_probs > 0.0, np.log(np.maximum(post_probs, 1e-300)), -np.inf)

    if opts.effectsType == "matchedModels":
        is_exact = bool(bas_res.get("exact", True))
        rust_coeffs = bas_res.get("coefficients") or []
        exact_prior_incl_full: np.ndarray | None = None
        if not is_exact and len(rust_coeffs) == p_tot and all("p_incl" in c for c in rust_coeffs):
            exact_prior_incl_full = np.array(
                [1.0 if (k == 0 or nuis_flags[k]) else float(rust_coeffs[k]["p_incl"]) for k in range(p_tot)],
                dtype=np.float64,
            )
        if groups is not None and any(len(g) > 1 for g in groups):
            rep_cols = [0] + [g[0] + 1 for g in groups]
            sub_inc = matched_inclusion_bfs(
                post_probs,
                prior_probs,
                which_mat[:, rep_cols],
                log_post_probs=log_post_m,
                log_prior_probs=log_prior_m,
                exact_prior_incl=(
                    exact_prior_incl_full[rep_cols] if exact_prior_incl_full is not None else None
                ),
            )
            inc_res = {key: np.ones(p_tot, dtype=np.float64) for key in sub_inc}
            inc_res["p_excl_prior"] = np.zeros(p_tot, dtype=np.float64)
            inc_res["p_excl"] = np.zeros(p_tot, dtype=np.float64)
            inc_res["log_bf_incl"] = np.zeros(p_tot, dtype=np.float64)
            for g_i, g in enumerate(groups, start=1):
                for c in g:
                    col_k = c + 1
                    for key in inc_res:
                        inc_res[key][col_k] = sub_inc[key][g_i]
        else:
            inc_res = matched_inclusion_bfs(
                post_probs,
                prior_probs,
                which_mat,
                log_post_probs=log_post_m,
                log_prior_probs=log_prior_m,
                exact_prior_incl=exact_prior_incl_full,
            )
        for k in range(p_tot):
            if k == 0 or nuis_flags[k]:
                inc_res["p_incl_prior"][k] = 1.0
                inc_res["p_excl_prior"][k] = 0.0
                inc_res["p_incl"][k] = 1.0
                inc_res["p_excl"][k] = 0.0
                inc_res["bf_incl"][k] = 1.0
                inc_res["log_bf_incl"][k] = 0.0
    else:
        # Compute inclusion probabilities and BF_incl strictly in log-space (no `1 - p` cancellation!).
        # Prefer exact Rust core coefficients (which use full-space priors in MCMC mode + exact log-space sums).
        rust_coeffs = bas_res.get("coefficients") or []
        use_rust_coeffs = len(rust_coeffs) == p_tot and all(
            "p_incl" in c and "p_incl_given_data" in c and "bf_incl" in c for c in rust_coeffs
        )
        forced_mask = [k == 0 or bool(nuis_flags[k]) for k in range(p_tot)]
        if use_rust_coeffs:
            p_incl_prior = np.zeros(p_tot, dtype=np.float64)
            p_excl_prior = np.zeros(p_tot, dtype=np.float64)
            p_incl = np.zeros(p_tot, dtype=np.float64)
            p_excl = np.zeros(p_tot, dtype=np.float64)
            bf_incl = np.ones(p_tot, dtype=np.float64)
            log_bf_incl = np.zeros(p_tot, dtype=np.float64)
            for k in range(p_tot):
                if forced_mask[k]:
                    p_incl_prior[k] = 1.0
                    p_incl[k] = 1.0
                    continue
                c = rust_coeffs[k]
                p_incl_prior[k] = float(c["p_incl"])
                p_excl_prior[k] = max(0.0, 1.0 - p_incl_prior[k])
                p_incl[k] = float(c["p_incl_given_data"])
                p_excl[k] = max(0.0, 1.0 - p_incl[k])
                bf_v = float(c["bf_incl"])
                lbf_v = (
                    float(c["log_bf_incl"])
                    if "log_bf_incl" in c
                    else (
                        math.log(bf_v)
                        if math.isfinite(bf_v) and bf_v > 0.0
                        else (float("inf") if bf_v > 0 else float("-inf"))
                    )
                )
                bf_incl[k] = bf_v
                log_bf_incl[k] = lbf_v
            inc_res = {
                "p_incl_prior": p_incl_prior,
                "p_excl_prior": p_excl_prior,
                "p_incl": p_incl,
                "p_excl": p_excl,
                "bf_incl": bf_incl,
                "log_bf_incl": log_bf_incl,
            }
        else:
            inc_res = jbayes.inclusion_bfs(
                which_mat,
                log_post_probs=log_post_m,
                log_prior_probs=log_prior_m,
                forced_mask=forced_mask,
            )

    ci_pct = f"{opts.posteriorSummaryPlotCiLevel * 100:g}"
    ci_over = f"{ci_pct}% Credible Interval"
    if opts.posteriorSummaryTable:
        ps_rows = [
            {
                "coefficient": disp_names[k],
                "pInclprior": float(inc_res["p_incl_prior"][k]),
                "pExclprior": float(inc_res["p_excl_prior"][k]),
                "pIncl": float(inc_res["p_incl"][k]),
                "pExcl": float(inc_res["p_excl"][k]),
                "BFincl": _format_bf(
                    float(inc_res["bf_incl"][k]),
                    opts.bayesFactorType,
                    log_bf=float(inc_res["log_bf_incl"][k]),
                ),
                "mean": float(sum_res["means"][k]),
                "sd": float(sum_res["sds"][k]),
                "lowerCri": float(sum_res["ci_lo"][k]),
                "upperCri": float(sum_res["ci_hi"][k]),
            }
            for k in range(p_tot)
        ]
        report.table(
            "postSumTable",
            "Posterior Summaries of Coefficients",
            columns=[
                {"key": "coefficient", "label": "Coefficient", "type": "string"},
                {"key": "pInclprior", "label": "P(incl)", "type": "number"},
                {"key": "pExclprior", "label": "P(excl)", "type": "number"},
                {"key": "pIncl", "label": "P(incl|data)", "type": "number"},
                {"key": "pExcl", "label": "P(excl|data)", "type": "number"},
                {"key": "BFincl", "label": _bf_incl_header(opts.bayesFactorType), "type": "number"},
                {"key": "mean", "label": "Mean", "type": "number"},
                {"key": "sd", "label": "SD", "type": "number"},
                {"key": "lowerCri", "label": "Lower", "type": "number", "overtitle": ci_over},
                {"key": "upperCri", "label": "Upper", "type": "number", "overtitle": ci_over},
            ],
            rows=ps_rows,
        )

    # 3. Descriptives
    if opts.descriptives:
        desc_rows: list[dict[str, Any]] = []
        if not is_logistic:
            desc_rows.append(
                {
                    "v": dep_disp,
                    "N": int(len(y_obs)),
                    "mean": float(np.mean(y_obs)),
                    "sd": safe_std(y_obs, ddof=1) if len(y_obs) > 1 else 0.0,
                }
            )
        for lbl, arr in zip(cov_disps, cov_data.values()):
            desc_rows.append(
                {
                    "v": lbl,
                    "N": int(len(arr)),
                    "mean": float(np.mean(arr)),
                    "sd": safe_std(arr, ddof=1) if len(arr) > 1 else 0.0,
                }
            )
        if desc_rows:
            report.table(
                "descriptivesTable",
                "Covariate Descriptives" if is_logistic else "Descriptives",
                columns=[
                    {"key": "v", "label": "Variable", "type": "string"},
                    {"key": "N", "label": "N", "type": "int"},
                    {"key": "mean", "label": "Mean", "type": "number"},
                    {"key": "sd", "label": "SD", "type": "number"},
                ],
                rows=desc_rows,
            )

        if is_logistic and (dep_levels is not None or fac_data):
            fd_rows: list[dict[str, Any]] = []
            if dep_levels is not None:
                for k_i, lv in enumerate(dep_levels):
                    fd_rows.append(
                        {"Factor": dep_disp if k_i == 0 else "", "Level": lv, "N": int(np.sum(y_obs == k_i))}
                    )
            for f_lbl, (f_vals, lvls) in zip(fac_disps, zip(fac_data.values(), fac_levels.values())):
                for k_i, lv in enumerate(lvls):
                    fd_rows.append(
                        {"Factor": f_lbl if k_i == 0 else "", "Level": lv, "N": sum(1 for v in f_vals if v == lv)}
                    )
            report.table(
                "factorDescriptivesTable",
                "DV/Factor Descriptives",
                columns=[
                    {"key": "Factor", "label": "DV/Factor", "type": "string"},
                    {"key": "Level", "label": "Level", "type": "string"},
                    {"key": "N", "label": "N", "type": "int"},
                ],
                rows=fd_rows,
            )

    # 4. Plots
    if opts.posteriorSummaryPlot:
        idx = list(range(p_tot))
        if opts.posteriorSummaryPlotWithoutIntercept and len(idx) > 1:
            idx = idx[1:]
        plt = jg.forest_plot(
            [disp_names[k] for k in idx],
            [float(sum_res["means"][k]) for k in idx],
            [float(sum_res["ci_lo"][k]) for k in idx],
            [float(sum_res["ci_hi"][k]) for k in idx],
            zero_line=True,
            reference_value=0.0,
            value_label="Posterior Coefficient",
            label_title="Predictor",
            interval_label=f"{ci_pct}% CrI",
            width=460,
            height=None,
        )
        report.plot("posteriorSummaryPlot", "Posterior Coefficients with Credible Intervals", plt)

    if opts.inclusionProbabilitiesPlot and p_tot > 1:
        plt = jg.bar_plot(
            disp_names[1:],
            [float(inc_res["p_incl"][k]) for k in range(1, p_tot)],
            group_label="Predictor",
            value_label="Marginal Inclusion Probability",
            fix_zero=True,
            width=420,
            height=300,
        )
        report.plot("inclusionProbabilitiesPlot", "Marginal Inclusion Probabilities", plt, width=420, height=300)

    if opts.marginalPosteriorPlot and p_tot > 1:
        cond_means_mat: np.ndarray = cond_data["cond_means"]
        cond_sds_mat: np.ndarray = cond_data["cond_sds"]
        for k in range(1, p_tot):
            active_k = which_mat[:, k] > 0
            cm_k = np.where(active_k, cond_means_mat[:, k], 0.0)
            cs_k = np.where(active_k, cond_sds_mat[:, k], 0.0)
            plt = _plot_marginal_posterior(
                float(sum_res["means"][k]),
                float(sum_res["sds"][k]),
                float(inc_res["p_incl"][k]),
                disp_names[k],
                cond_means=cm_k,
                cond_sds=cs_k,
                model_probs=post_probs,
                ci_lower=float(sum_res["ci_lo"][k]),
                ci_upper=float(sum_res["ci_hi"][k]),
                ci_level=float(opts.posteriorSummaryPlotCiLevel),
                width=460,
                height=300,
            )
            report.plot(f"marginalPosterior_{k}", f"Marginal Posterior: {disp_names[k]}", plt, width=460, height=300)

    if opts.logPosteriorOddsPlot and p_tot > 1:
        top_idx = np.argsort(post_probs)[::-1][: min(n_models, 20)]
        row_lbls = disp_names[1:]
        col_lbls = [f"M{r + 1}" for r in range(len(top_idx))]
        p_best = max(float(post_probs[top_idx[0]]), 1e-300)
        vals_mat = np.full((len(row_lbls), len(col_lbls)), float("nan"), dtype=np.float64)
        for c_i, m_i in enumerate(top_idx):
            lpo = max(math.log(max(float(post_probs[m_i]), 1e-300) / p_best), -20.0)
            for r_i in range(len(row_lbls)):
                if which_mat[m_i, r_i + 1] > 0:
                    vals_mat[r_i, c_i] = lpo
        plt = jg.heatmap(
            row_lbls,
            col_lbls,
            vals_mat,
            value_label="Log(P(M)/P(best))",
            x_label="Top Models (Ranked)",
            y_label="Predictor",
            annotate=False,
            color_scheme="blues",
            domain_mid=None,
            width=480,
            height=340,
        )
        report.plot("logPosteriorOddsPlot", "Log Posterior Odds", plt, width=480, height=340)

    if opts.modelComplexityPlot:
        sizes_arr = (np.sum(which_mat, axis=1) - 1).astype(np.float64)
        lm_arr = np.array([float(m.get("log_marg", float("nan"))) for m in models], dtype=np.float64)
        fin = np.isfinite(lm_arr)
        if np.any(fin):
            sz_f = sizes_arr[fin]
            lm_f = lm_arr[fin]
            mc_df = pl.DataFrame({"size": sz_f.tolist(), "log_marg": lm_f.tolist()})
            uniq_sz = sorted(set(sz_f.tolist()))
            agg_df = pl.DataFrame(
                {
                    "size": uniq_sz,
                    "log_marg": [float(np.mean(lm_f[sz_f == s])) for s in uniq_sz],
                }
            )
            x_e = alt.X("size:Q", title="Model Dimension (Predictors)", axis=alt.Axis(tickMinStep=1))
            y_e = alt.Y("log_marg:Q", title="Log(P(data|M))", scale=alt.Scale(zero=False))
            plt = alt.layer(
                alt.Chart(mc_df).mark_circle(size=50, opacity=0.7, clip=True).encode(x=x_e, y=y_e),
                alt.Chart(agg_df).mark_line(strokeWidth=2.0, clip=True).encode(x=x_e, y=y_e),
            ).properties(width=460, height=300)
            report.plot("modelComplexityPlot", "Model Complexity: Log(P(data|M)) vs. Size", plt, width=460, height=300)

    if opts.modelProbabilitiesPlot:
        search_ord = _model_search_order(which_mat, nuis_flags, groups)
        cum = np.cumsum(post_probs[search_ord])
        n_m = len(cum)
        mp_df = pl.DataFrame({"order": list(range(1, n_m + 1)), "cum_p": cum.tolist()})
        x_scale = (
            alt.Scale(domain=[0.5, 1.5], zero=False, nice=False)
            if n_m <= 1
            else alt.Scale(zero=False, nice=False, padding=12)
        )
        x_e = alt.X("order:Q", title="Model Search Order", axis=alt.Axis(tickMinStep=1), scale=x_scale)
        y_e = alt.Y(
            "cum_p:Q",
            title="Cumulative Probability",
            axis=alt.Axis(values=[0.0, 0.25, 0.5, 0.75, 1.0], format=".2f"),
            scale=alt.Scale(domain=[-0.05, 1.05], nice=False),
        )
        plt = alt.layer(
            alt.Chart(mp_df)
            .mark_line(strokeWidth=2.0, interpolate="monotone", clip=True)
            .encode(x=x_e, y=y_e, order=alt.Order("order:Q")),
            alt.Chart(mp_df).mark_point(filled=True, size=55, clip=True).encode(
                x=x_e,
                y=y_e,
                tooltip=[
                    alt.Tooltip("order:Q", format="d", title="Model Search Order"),
                    alt.Tooltip("cum_p:Q", format=".4f", title="Cumulative Probability"),
                ],
            ),
        ).properties(width=460, height=300)
        report.plot("modelProbabilitiesPlot", "Cumulative Model Probabilities", plt, width=460, height=300)

    if opts.residualsVsFittedPlot:
        plt = jg.residuals_plot(
            cond_data["fitted_bma"],
            cond_data["resid_bma"],
            row_ids=rids,
            x_label="Predicted Value",
            y_label="Residuals",
            width=460,
            height=320,
        )
        report.plot("residualsVsFittedPlot", "Residuals vs. Fitted (Model Averaged)", plt, width=460, height=320)

    if opts.qqPlot:
        if is_logistic:
            qq_seed = int(opts.seed) if opts.setSeed else (secrets.randbelow(2147483646) + 1)
            qq_vals = _bernoulli_quantile_residuals(y_obs, cond_data["fitted_bma"], qq_seed)
            qq_y_label = "Quantile Residuals"
            qq_std = False
        else:
            qq_vals = cond_data["resid_bma"]
            qq_y_label = "Standardized Residuals"
            qq_std = True
        plt = jg.qq_plot(
            qq_vals,
            row_ids=rids,
            x_label="Theoretical Quantiles",
            y_label=qq_y_label,
            standardize=qq_std,
            width=440,
            height=320,
        )
        report.plot("qqPlot", "Q-Q Plot of Model Averaged Residuals", plt, width=440, height=320)

    # 5. ExportBayesian Outputs (honor summaryType matching upstream R)
    _, resid_export, res_sds_export = cond_data["pred_by_summary"].get(
        opts.summaryType, (cond_data["fitted_bma"], cond_data["resid_bma"], cond_data["res_sds_bma"])
    )
    if opts.residualsSavedToData and opts.residualsSavedToDataColumn.strip():
        report.output_column(
            "residualsSaved",
            name=opts.residualsSavedToDataColumn.strip(),
            values=resid_export.tolist(),
            target=data,
            column_type="scale",
            row_ids=rids,
            description=f"Bayesian residuals ({opts.summaryType})",
        )

    if opts.residualSdsSavedToData and opts.residualSdsSavedToDataColumn.strip():
        report.output_column(
            "residualSdsSaved",
            name=opts.residualSdsSavedToDataColumn.strip(),
            values=res_sds_export.tolist(),
            target=data,
            column_type="scale",
            row_ids=rids,
            description=f"Bayesian predictive residual SDs ({opts.summaryType})",
        )

    return report
