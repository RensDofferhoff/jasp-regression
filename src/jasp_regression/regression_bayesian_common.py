"""Shared Bayesian Regression utilities (BAS summaries, conditional moments, plots, ExportBayesian)."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import optimize, special, stats

import jasp
import jasp_graphs as jg

from ._common import DesignMatrix, matched_inclusion_bfs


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

    if not is_logistic:
        sq_w = np.sqrt(w_safe)
        Xmw = Xm * sq_w[:, None]
        yw = y_vec * sq_w
        try:
            Q, R = np.linalg.qr(Xmw, mode="reduced")
            beta_ols = np.linalg.solve(R, Q.T @ yw)
            res_m = yw - Xmw @ beta_ols
            ss_res = float(np.sum(res_m ** 2))
            s2_m = ss_res / df_m
            R_inv = np.linalg.inv(R)
            vc_ols = s2_m * (R_inv @ R_inv.T)
        except np.linalg.LinAlgError:
            beta_ols = np.zeros(k_m, dtype=np.float64)
            beta_ols[0] = y_bar
            s2_m = float(np.average((y_vec - y_bar) ** 2, weights=w_safe)) if n > 1 else 1.0
            vc_ols = np.zeros((k_m, k_m), dtype=np.float64)

        b_shrunk = beta_ols.copy()
        se_shrunk = np.sqrt(np.maximum(np.diag(vc_ols), 0.0))
        if k_m > 1:
            b_shrunk[1:] = shrink * beta_ols[1:]
            x_means = np.sum(w_safe[:, None] * Xm[:, 1:], axis=0) / sum_w
            b_shrunk[0] = y_bar - float(x_means @ b_shrunk[1:])
            se_shrunk[1:] = sd_scale * se_shrunk[1:]
            dx = Xm[:, 1:] - x_means[None, :]
            vc_sub = vc_ols[1:, 1:]
            var_m = (max(s2_m, 0.0) / sum_w) + (sd_scale ** 2) * np.maximum(np.sum((dx @ vc_sub) * dx, axis=1), 0.0)
        else:
            var_m = np.full(n, max(s2_m, 0.0) / sum_w, dtype=np.float64)

        # Conditional parameter moments follow BAS centered-X parameterization for Intercept
        cm = b_shrunk.copy()
        cs = se_shrunk.copy()
        cm[0] = y_bar
        cs[0] = math.sqrt(max(s2_m, 0.0) / sum_w)
        pred_m = Xm @ b_shrunk
        return cm, cs, pred_m, var_m, float(s2_m)

    eta = np.zeros(n, dtype=np.float64)
    mu = np.clip((w_safe * y_vec + 0.5) / (w_safe + 1.0), 1e-6, 1.0 - 1e-6)
    beta_l = np.zeros(k_m, dtype=np.float64)
    for _ in range(30):
        vm = np.maximum(mu * (1.0 - mu), 1e-12)
        wt = w_safe * vm
        z_r = eta + (y_vec - mu) / vm
        try:
            b_new, *_ = np.linalg.lstsq(Xm * np.sqrt(wt)[:, None], z_r * np.sqrt(wt), rcond=None)
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(b_new - beta_l)) < 1e-8:
            beta_l = b_new
            break
        beta_l = b_new
        eta = np.clip(Xm @ beta_l, -25.0, 25.0)
        mu = special.expit(eta)
    eta = np.clip(Xm @ beta_l, -25.0, 25.0)
    mu = special.expit(eta)
    vm = np.maximum(mu * (1.0 - mu), 1e-12)
    wt_f = w_safe * vm
    sum_wf = max(float(np.sum(wt_f)), 1e-12)
    try:
        _, R = np.linalg.qr(Xm * np.sqrt(wt_f)[:, None], mode="reduced")
        Ri = np.linalg.inv(R)
        vc_l = Ri @ Ri.T
    except np.linalg.LinAlgError:
        vc_l = np.zeros((k_m, k_m), dtype=np.float64)

    b_sh = beta_l.copy()
    b_pred = beta_l.copy()
    se_sh = np.sqrt(np.maximum(np.diag(vc_l), 0.0))
    if k_m > 1:
        b_sh[1:] = shrink * beta_l[1:]
        b_pred[1:] = b_sh[1:]
        # Fisher-orthogonal predictor centering (Li & Clyde, 2018 / BAS::predict.basglm)
        # preserves the orthogonalized intercept under slope shrinkage.
        x_w = np.sum(wt_f[:, None] * Xm[:, 1:], axis=0) / sum_wf
        b_pred[0] = beta_l[0] + (1.0 - shrink) * float(x_w @ beta_l[1:])
        se_sh[1:] = sd_scale * se_sh[1:]
        dx = Xm[:, 1:] - x_w[None, :]
        vc_sub = vc_l[1:, 1:]
        var_lin = (1.0 / sum_wf) + (sd_scale ** 2) * np.maximum(np.sum((dx @ vc_sub) * dx, axis=1), 0.0)
    else:
        var_lin = np.full(n, 1.0 / sum_wf, dtype=np.float64)

    pred_p = special.expit(np.clip(Xm @ b_pred, -25.0, 25.0))
    var_p = ((pred_p * (1.0 - pred_p)) ** 2) * var_lin
    return b_sh, se_sh, pred_p, var_p, float(np.mean(pred_p * (1.0 - pred_p)))


def _format_bf(bf10: float, bf_type: str, *, log_bf: float | None = None) -> float:
    if bf_type == "LogBF10":
        if log_bf is not None and math.isfinite(log_bf):
            return float(log_bf)
        return math.log(bf10) if math.isfinite(bf10) and bf10 > 0.0 else float("nan")
    if bf_type == "BF01":
        if log_bf is not None and math.isfinite(log_bf):
            try:
                return math.exp(-log_bf)
            except OverflowError:
                return float("inf") if log_bf < 0 else 0.0
        return (1.0 / bf10) if math.isfinite(bf10) and bf10 > 0.0 else float("nan")
    if log_bf is not None and math.isfinite(log_bf):
        try:
            return math.exp(log_bf)
        except OverflowError:
            return float("inf") if log_bf > 0 else 0.0
    return float(bf10)


def _bf_header(bf_type: str) -> str:
    if bf_type == "BF01":
        return "BF\u2080\u2081"
    if bf_type == "LogBF10":
        return "log(BF\u2081\u2080)"
    return "BF\u2081\u2080"


def _bf_incl_header(bf_type: str) -> str:
    if bf_type == "BF01":
        return "BF\u2091\u2093\u1d9c\u2097"
    if bf_type == "LogBF10":
        return "log(BF\u1d62\u2099\u1d9c\u2097)"
    return "BF\u1d62\u2099\u1d9c\u2097"


@jasp.step(cache="auto")
def _bas_cond_step(
    X_full: np.ndarray,
    y_vec: np.ndarray,
    w_vec: np.ndarray | None,
    models: list[dict[str, Any]],
    coefficients: list[dict[str, Any]],
    is_logistic: bool,
    is_ic: bool = False,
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

    # Sort top models for per-model conditional fit and always include best/complex/mpm
    ord_desc = np.argsort(post_probs)[::-1]
    keep_list = list(dict.fromkeys([int(i) for i in ord_desc[: min(n_models, 256)]] + [best_idx, complex_idx] + ([mpm_idx] if mpm_idx is not None else [])))

    cond_means = np.zeros((n_models, p_tot), dtype=np.float64)
    cond_sds = np.zeros((n_models, p_tot), dtype=np.float64)
    model_dfs_resid = np.full(n_models, max(n - 1, 1), dtype=np.float64)
    model_dfs_bas = np.full(n_models, max(n - 1, 1), dtype=np.float64)
    fitted_bma = np.zeros(n, dtype=np.float64)
    var_fit_bma = np.zeros(n, dtype=np.float64)
    var_resid_bma = 0.0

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
        model_dfs_resid[m_idx] = float(df_resid)
        model_dfs_bas[m_idx] = float(df_resid if is_ic else max(n - 1, 1))

        cm_m, cs_m, pred_m, var_m, s2_m = _fit_single_model_pred(
            X_full, y_vec, w_safe, sum_w, y_bar, cols, shrink, is_logistic, is_ic
        )
        for loc_i, glob_i in enumerate(cols):
            cond_means[m_idx, glob_i] = float(cm_m[loc_i])
            cond_sds[m_idx, glob_i] = float(cs_m[loc_i])
        per_model_pred[m_idx] = (pred_m, var_m, s2_m)

        pm = float(post_probs[m_idx])
        weight_used += pm
        fitted_bma += pm * pred_m

    if weight_used > 0.0 and abs(weight_used - 1.0) > 1e-9:
        fitted_bma /= weight_used

    for m_idx, (pred_m, var_m, s2_m) in per_model_pred.items():
        pm = float(post_probs[m_idx]) / max(weight_used, 1e-12)
        var_fit_bma += pm * (var_m + (pred_m - fitted_bma) ** 2)
        var_resid_bma += pm * s2_m

    resid_bma = y_vec - fitted_bma
    res_sds_bma = np.sqrt(np.maximum(var_fit_bma + (0.0 if is_logistic else var_resid_bma), 0.0))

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

    bma_means = np.array([float(c["post_mean"]) for c in coefficients], dtype=np.float64)
    bma_sds = np.array([float(c["post_sd"]) for c in coefficients], dtype=np.float64)
    bma_ci_lo = np.array([float(c["ci_lower"]) for c in coefficients], dtype=np.float64)
    bma_ci_hi = np.array([float(c["ci_upper"]) for c in coefficients], dtype=np.float64)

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
        lo = float(np.min(m_z - 6.0 * s_z)) - 1e-3
        hi = float(np.max(m_z + 6.0 * s_z)) + 1e-3
        span = max(hi - lo, 1.0)
        for _ in range(25):
            if _cdf(lo) <= target:
                break
            lo -= span
            span *= 1.5
        span = max(hi - lo, 1.0)
        for _ in range(25):
            if _cdf(hi) >= target:
                break
            hi += span
            span *= 1.5
        if lo >= hi:
            return 0.0
        try:
            return float(optimize.brentq(lambda v: _cdf(v) - target, lo, hi, xtol=1e-8))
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
    width: int = 440,
    height: int = 300,
) -> alt.LayerChart:
    """Spike-and-slab marginal posterior density plot matching BAS."""
    term_label = jg.decode_label(term_label)
    cond_mean = mean_val / p_incl if p_incl > 1e-6 else mean_val
    cond_sd = max(sd_val, abs(cond_mean) * 0.25, 1e-3)
    lo_x = min(cond_mean - 4.0 * cond_sd, -0.5 * cond_sd)
    hi_x = max(cond_mean + 4.0 * cond_sd, 0.5 * cond_sd)
    gx = np.linspace(lo_x, hi_x, 180)
    dens = float(p_incl) * stats.norm.pdf(gx, loc=cond_mean, scale=cond_sd)
    df_curve = pl.DataFrame({"x": gx.tolist(), "y": dens.tolist(), "y0": [0.0] * len(gx)})
    max_y = max(float(np.max(dens)), 1.0 - p_incl, 0.1)

    x_enc = alt.X("x:Q", title=term_label, scale=alt.Scale(zero=False))
    area = (
        alt.Chart(df_curve)
        .mark_area(opacity=0.35)
        .encode(x=x_enc, y=alt.Y("y:Q", title="Density"), y2="y0:Q")
    )
    line = (
        alt.Chart(df_curve)
        .mark_line(strokeWidth=2.0)
        .encode(x=x_enc, y=alt.Y("y:Q", title="Density"))
    )
    spike_h = max(0.0, (1.0 - p_incl) * max_y * 0.85)
    df_spike = pl.DataFrame({"x": [0.0], "y": [0.0], "y2": [spike_h]})
    spike = (
        alt.Chart(df_spike)
        .mark_rule(strokeWidth=2.5, strokeDash=[3, 3])
        .encode(x=x_enc, y="y:Q", y2="y2:Q")
    )
    return alt.layer(area, line, spike).properties(width=width, height=height)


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
    if opts.bayesFactorOrder == "nullModelTop":
        sizes = np.sum(which_mat, axis=1)
        null_idx = int(np.argmin(sizes))
        ord_idx = [null_idx] + [i for i in ord_idx if i != null_idx]
        ref_idx = null_idx
    else:
        ref_idx = ord_idx[0]

    # Log Bayes Factor vs reference model = (log P(M|data) - log P(M)) - (log P(M_ref|data) - log P(M_ref))
    log_marg = np.array([float(m.get("log_marg", float("nan"))) for m in models], dtype=np.float64)
    if np.all(np.isfinite(log_marg)):
        log_bf_ref = log_marg - log_marg[ref_idx]
    else:
        log_odds = np.log(np.maximum(post_probs, 1e-300)) - np.log(np.maximum(prior_probs, 1e-300))
        log_bf_ref = log_odds - log_odds[ref_idx]

    bf_m = np.array([float(m["bf_m"]) for m in models], dtype=np.float64)

    if opts.modelsShown == "limited":
        shown_idx = ord_idx[: max(int(opts.numModelsShown), 1)]
    else:
        shown_idx = ord_idx

    # 1. Model Comparison Table
    bf_lbl = _bf_header(opts.bayesFactorType)
    mc_rows: list[dict[str, Any]] = []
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

    if opts.effectsType == "matchedModels":
        if groups is not None and any(len(g) > 1 for g in groups):
            rep_cols = [0] + [g[0] + 1 for g in groups]
            sub_inc = matched_inclusion_bfs(post_probs, prior_probs, which_mat[:, rep_cols])
            inc_res = {key: np.ones(p_tot, dtype=np.float64) for key in sub_inc}
            inc_res["p_excl_prior"] = np.zeros(p_tot, dtype=np.float64)
            inc_res["p_excl"] = np.zeros(p_tot, dtype=np.float64)
            for g_i, g in enumerate(groups, start=1):
                for c in g:
                    col_k = c + 1
                    for key in inc_res:
                        inc_res[key][col_k] = sub_inc[key][g_i]
        else:
            inc_res = matched_inclusion_bfs(post_probs, prior_probs, which_mat)
        for k in range(p_tot):
            if k == 0 or nuis_flags[k]:
                inc_res["p_incl_prior"][k] = 1.0
                inc_res["p_excl_prior"][k] = 0.0
                inc_res["p_incl"][k] = 1.0
                inc_res["p_excl"][k] = 0.0
                inc_res["bf_incl"][k] = 1.0
    else:
        p_incl_prior = prior_probs @ which_mat
        p_incl = post_probs @ which_mat
        p_excl_prior = 1.0 - p_incl_prior
        p_excl = 1.0 - p_incl
        bf_incl = np.where(
            (p_incl_prior >= 1.0 - 1e-12) | (p_excl <= 1e-300),
            1.0,
            (p_incl / np.maximum(p_excl, 1e-300)) / (p_incl_prior / np.maximum(p_excl_prior, 1e-300)),
        )
        for k in range(p_tot):
            if k == 0 or nuis_flags[k]:
                p_incl_prior[k] = 1.0
                p_excl_prior[k] = 0.0
                p_incl[k] = 1.0
                p_excl[k] = 0.0
                bf_incl[k] = 1.0
        inc_res = {
            "p_incl_prior": p_incl_prior,
            "p_excl_prior": p_excl_prior,
            "p_incl": p_incl,
            "p_excl": p_excl,
            "bf_incl": bf_incl,
        }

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
                "BFincl": _format_bf(float(inc_res["bf_incl"][k]), opts.bayesFactorType),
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
                    "sd": float(np.std(y_obs, ddof=1)) if len(y_obs) > 1 else 0.0,
                }
            )
        for lbl, arr in zip(cov_disps, cov_data.values()):
            desc_rows.append(
                {
                    "v": lbl,
                    "N": int(len(arr)),
                    "mean": float(np.mean(arr)),
                    "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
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
    pw_w = max(int(opts.plotWidth), 320)
    pw_h = max(int(opts.plotHeight), 240)

    if opts.posteriorSummaryPlot:
        idx = list(range(p_tot))
        if opts.posteriorSummaryPlotWithoutIntercept and len(idx) > 1:
            idx = idx[1:]
        plt = jg.forest_plot(
            [disp_names[k] for k in idx],
            [float(sum_res["means"][k]) for k in idx],
            [float(sum_res["ci_lo"][k]) for k in idx],
            [float(sum_res["ci_hi"][k]) for k in idx],
            value_label="Posterior Coefficient",
            label_title="Coefficient",
            interval_label=f"{ci_pct}% Credible Interval",
            width=pw_w,
            height=max(pw_h, 40 * len(idx) + 90),
        )
        report.plot("posteriorSummaryPlot", "Posterior Coefficients with Credible Intervals", plt, width=pw_w, height=pw_h)

    if opts.inclusionProbabilitiesPlot and p_tot > 1:
        plt = jg.bar_plot(
            disp_names[1:],
            [float(inc_res["p_incl"][k]) for k in range(1, p_tot)],
            group_label="Predictor",
            value_label="Marginal Inclusion Probability",
            fix_zero=True,
            width=pw_w,
            height=pw_h,
        )
        report.plot("inclusionProbabilitiesPlot", "Marginal Inclusion Probabilities", plt, width=pw_w, height=pw_h)

    if opts.marginalPosteriorPlot and p_tot > 1:
        for k in range(1, p_tot):
            plt = _plot_marginal_posterior(
                float(sum_res["means"][k]),
                float(sum_res["sds"][k]),
                float(inc_res["p_incl"][k]),
                disp_names[k],
                width=pw_w,
                height=pw_h,
            )
            report.plot(f"marginalPosterior_{k}", f"Marginal Posterior: {disp_names[k]}", plt, width=pw_w, height=pw_h)

    if opts.logPosteriorOddsPlot and p_tot > 1:
        top_idx = np.argsort(post_probs)[::-1][: min(n_models, 20)]
        row_lbls = [f"Model {r + 1}" for r in range(len(top_idx))]
        col_lbls = disp_names[1:]
        p_best = max(float(post_probs[top_idx[0]]), 1e-300)
        vals_mat = np.zeros((len(top_idx), len(col_lbls)), dtype=np.float64)
        for r_i, m_i in enumerate(top_idx):
            lpo = math.log(max(float(post_probs[m_i]), 1e-300) / p_best)
            for c_i in range(len(col_lbls)):
                vals_mat[r_i, c_i] = lpo if which_mat[m_i, c_i + 1] > 0 else float("nan")
        # Annotate clean inclusion matrix with 0/1 where excluded -> 0.0 for safe Vega rendering
        vals_plot = np.where(np.isfinite(vals_mat), vals_mat, -20.0)
        plt = jg.heatmap(
            row_lbls,
            col_lbls,
            vals_plot,
            value_label="Log(P(M)/P(best))",
            x_label="Predictor",
            y_label="Model",
            annotate=False,
            color_scheme="blues",
            domain_mid=-10.0,
            width=pw_w,
            height=max(pw_h, 24 * len(top_idx) + 100),
        )
        report.plot("logPosteriorOddsPlot", "Log Posterior Odds", plt, width=pw_w, height=pw_h)

    if opts.modelComplexityPlot:
        sizes_pred = (np.sum(which_mat, axis=1) - 1).tolist()
        lm_vals = [float(m.get("log_marg", 0.0)) for m in models]
        mc_df = pl.DataFrame({"dim": sizes_pred, "lm": lm_vals, "label": model_labels})
        plt = (
            alt.Chart(mc_df)
            .mark_circle(size=55, opacity=0.75)
            .encode(
                x=alt.X("dim:Q", title="Model Dimension (Predictors)", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("lm:Q", title="Log(P(data|M))", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("label:N", title="Model"),
                    alt.Tooltip("dim:Q", title="Predictors"),
                    alt.Tooltip("lm:Q", format=".3f", title="Log Marginal Lik."),
                ],
            )
            .properties(width=pw_w, height=pw_h)
        )
        report.plot("modelComplexityPlot", "Model Complexity: Log(P(data|M)) vs. Size", plt, width=pw_w, height=pw_h)

    if opts.modelProbabilitiesPlot:
        sp = np.sort(post_probs)[::-1]
        cum = np.cumsum(sp)
        mp_df = pl.DataFrame({"rank": list(range(1, len(cum) + 1)), "cum_p": cum.tolist()})
        x_e = alt.X("rank:Q", title="Model Rank (ordered by posterior probability)", axis=alt.Axis(tickMinStep=1))
        y_e = alt.Y("cum_p:Q", title="Cumulative Posterior Probability", scale=alt.Scale(domain=[0.0, 1.0]))
        plt = alt.layer(
            alt.Chart(mp_df).mark_line(strokeWidth=2.0).encode(x=x_e, y=y_e),
            alt.Chart(mp_df).mark_point(filled=True, size=45).encode(
                x=x_e,
                y=y_e,
                tooltip=[
                    alt.Tooltip("rank:Q", title="Rank"),
                    alt.Tooltip("cum_p:Q", format=".4f", title="Cumulative P"),
                ],
            ),
        ).properties(width=pw_w, height=pw_h)
        report.plot("modelProbabilitiesPlot", "Cumulative Model Probabilities", plt, width=pw_w, height=pw_h)

    if opts.residualsVsFittedPlot:
        plt = jg.residuals_plot(
            cond_data["fitted_bma"],
            cond_data["resid_bma"],
            row_ids=rids,
            x_label="Predicted Value",
            y_label="Residuals",
            width=pw_w,
            height=pw_h,
        )
        report.plot("residualsVsFittedPlot", "Residuals vs. Fitted (Model Averaged)", plt, width=pw_w, height=pw_h)

    if opts.qqPlot:
        plt = jg.qq_plot(
            cond_data["resid_bma"],
            row_ids=rids,
            x_label="Theoretical Quantiles",
            y_label="Standardized Residuals",
            standardize=True,
            width=pw_w,
            height=pw_h,
        )
        report.plot("qqPlot", "Q-Q Plot of Model Averaged Residuals", plt, width=pw_w, height=pw_h)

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
