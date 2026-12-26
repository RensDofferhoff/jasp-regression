"""Correlation analysis (Pearson, Spearman, Kendall, Partial, Assumptions, Plots)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field, field_validator, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    coerce_float,
    coerce_str_list,
    correlation_ci,
    correlation_matrix_grid,
    energy_normality_test,
    extract_df_with_row_ids,
    mardia_test,
    multivariate_shapiro,
    normalize_ci_level,
    royston_test,
    safe_corrcoef_matrix,
    safe_corrcoef_pair,
    safe_cov_pair,
    safe_multivariate_shapiro,
    safe_scale_vec,
    safe_std,
    scatter_with_fit,
    spearman_p_value,
    vovk_sellke_mpr,
)


class CorrelationOptions(BaseModel):
    variables: list[str] = jasp.Vars(min_numeric_levels=2)
    partialOutVariables: list[str] = jasp.Vars(min_numeric_levels=2)
    pearson: bool = True
    spearman: bool = False
    kendallsTauB: bool = False
    pairwiseDisplay: bool = True
    significanceReport: bool = True
    significanceFlagged: bool = False
    ci: bool = False
    ciLevel: float = 0.95
    ciBootstrap: bool = False
    ciBootstrapSamples: int = 1000
    vovkSellke: bool = False
    effectSize: bool = False
    sampleSize: bool = False
    covariance: bool = False
    alternative: Literal["twoSided", "greater", "less"] = "twoSided"
    scatterPlot: bool = False
    scatterPlotDensity: bool = False
    scatterPlotStatistic: bool = False
    scatterPlotCi: bool = False
    scatterPlotCiLevel: float = 0.95
    scatterPlotPredictionInterval: bool = False
    scatterPlotPredictionIntervalLevel: float = 0.95
    heatmapPlot: bool = False
    assumptionCheckMultivariateShapiro: bool = False
    assumptionCheckMultivariateRoyston: bool = False
    assumptionCheckMultivariateMardia: bool = False
    assumptionCheckMultivariateEnergy: bool = False
    assumptionCheckPairwiseShapiro: bool = False
    assumptionCheckPairwiseRoyston: bool = False
    assumptionCheckPairwiseMardia: bool = False
    assumptionCheckPairwiseEnergy: bool = False
    meansAndSd: bool = False
    crossProducts: bool = False
    naAction: Literal["pairwise", "listwise"] = "pairwise"
    plotWidth: int = 480
    plotHeight: int = 320

    @field_validator("variables", "partialOutVariables", mode="before")
    @classmethod
    def _coerce_vars(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("ciLevel", "scatterPlotCiLevel", "scatterPlotPredictionIntervalLevel"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        if "ciBootstrapSamples" in out:
            fv = coerce_float(out["ciBootstrapSamples"])
            if fv is not None:
                out["ciBootstrapSamples"] = max(100, int(round(fv)))
        for k in ("plotWidth", "plotHeight"):
            if k in out:
                fv = coerce_float(out[k])
                if fv is not None:
                    out[k] = int(round(fv))
        return out


def _residualize_pair(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residualize x and y against [1, Z] via least squares."""
    X_z = np.column_stack([np.ones(len(x), dtype=np.float64), Z])
    bx, *_ = np.linalg.lstsq(X_z, x, rcond=None)
    by, *_ = np.linalg.lstsq(X_z, y, rcond=None)
    return x - X_z @ bx, y - X_z @ by


def _partial_corr_one(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    method: Literal["pearson", "spearman", "kendall"],
    alternative: Literal["twoSided", "greater", "less"],
) -> tuple[float, float, float, float]:
    """Partial correlation matching `ppcor::pcor.test` (`r, p, cov, fish_z`)."""
    n = len(x)
    gp = Z.shape[1]
    if n <= gp + 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    M = np.column_stack([x, y, Z])
    if method == "pearson":
        R = safe_corrcoef_matrix(M)
    elif method == "spearman":
        Mr = np.column_stack([stats.rankdata(M[:, j]) for j in range(M.shape[1])])
        R = safe_corrcoef_matrix(Mr)
    else:
        k = M.shape[1]
        R = np.eye(k, dtype=np.float64)
        for a in range(k):
            for b in range(a + 1, k):
                tau, _ = stats.kendalltau(M[:, a], M[:, b], variant="b")
                if not math.isfinite(tau):
                    return float("nan"), float("nan"), float("nan"), float("nan")
                R[a, b] = tau
                R[b, a] = tau

    if not np.all(np.isfinite(R)):
        return float("nan"), float("nan"), float("nan"), float("nan")
    try:
        P = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        P = np.linalg.pinv(R)
    denom = math.sqrt(max(float(P[0, 0] * P[1, 1]), 0.0))
    if denom <= 0.0 or not math.isfinite(denom):
        return float("nan"), float("nan"), float("nan"), float("nan")
    r_val = float(-P[0, 1] / denom)
    r_val = max(min(r_val, 1.0), -1.0)

    p_val = float("nan")
    if method in ("pearson", "spearman"):
        df_p = n - 2 - gp
        if df_p > 0:
            if abs(r_val) >= 1.0:
                if alternative == "twoSided":
                    p_val = 0.0
                elif (alternative == "greater" and r_val > 0) or (alternative == "less" and r_val < 0):
                    p_val = 0.0
                else:
                    p_val = 1.0
            else:
                t_stat = r_val * math.sqrt(df_p / (1.0 - r_val * r_val))
                if alternative == "greater":
                    p_val = float(stats.t.sf(t_stat, df=df_p))
                elif alternative == "less":
                    p_val = float(stats.t.cdf(t_stat, df=df_p))
                else:
                    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_p))
    else:
        n_eff = n - gp
        if n_eff >= 2:
            sd = math.sqrt(2.0 * (2.0 * n_eff + 5.0) / (9.0 * n_eff * (n_eff - 1.0)))
            z_stat = r_val / sd if sd > 0.0 else float("nan")
            if math.isfinite(z_stat):
                if alternative == "greater":
                    p_val = float(stats.norm.sf(z_stat))
                elif alternative == "less":
                    p_val = float(stats.norm.cdf(z_stat))
                else:
                    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    cov_val = float("nan")
    fish_z = float("nan")
    if method == "pearson":
        rx, ry = _residualize_pair(x, y, Z)
        if len(rx) >= 2:
            cov_val = safe_cov_pair(rx, ry, ddof=1)
        if abs(r_val) < 1.0:
            fish_z = float(math.atanh(r_val))
    return r_val, p_val, cov_val, fish_z


def _corr_effect_size_and_se(
    r_val: float,
    n: int,
    method: str,
    n_partial: int,
) -> tuple[float, float]:
    """Fisher's z and SE(z) matching `correlation.R` (.corr.test lines 520-577)."""
    if not math.isfinite(r_val):
        return float("nan"), float("nan")
    fish_z = float(math.atanh(r_val)) if abs(r_val) < 1.0 else float("nan")
    if n_partial > 0:
        if method == "pearson":
            df_z = n - 3 - n_partial
            se_z = 1.0 / math.sqrt(df_z) if df_z > 0 else float("nan")
            return fish_z, se_z
        return fish_z, float("nan")

    if method == "pearson":
        se_z = 1.0 / math.sqrt(n - 3) if n > 3 else float("nan")
        return fish_z, se_z
    if method == "spearman":
        if n > 2 and math.isfinite(fish_z):
            se_z = math.sqrt((1.0 / (n - 2.0)) + abs(fish_z) / (6.0 * n + math.sqrt(4.0 * n)))
            return fish_z, se_z
        return fish_z, float("nan")
    if n >= 2:
        s1 = math.asin(math.sin((math.pi / 2.0) * r_val))
        s2 = math.asin(math.sin((math.pi / 2.0) * r_val) / 2.0)
        var = (2.0 / (n * (n - 1.0))) * (
            1.0 - 4.0 * (s1 * s1 / (math.pi * math.pi)) + 2.0 * (n - 2.0) * ((1.0 / 9.0) - 4.0 * (s2 * s2 / (math.pi * math.pi)))
        )
        return fish_z, (math.sqrt(max(var, 0.0)) if math.isfinite(var) else float("nan"))
    return fish_z, float("nan")


def _cor_pair_p_values(
    xv: np.ndarray,
    yv: np.ndarray,
    Zv: np.ndarray | None,
    r_val: float,
    n: int,
    method: str,
) -> dict[str, float]:
    """Compute exact/asymptotic p-values for all 3 alternatives so toggling alternative hits cache."""
    if not (n >= 3 and safe_std(xv, ddof=1) > 0.0 and safe_std(yv, ddof=1) > 0.0):
        return {"twoSided": float("nan"), "greater": float("nan"), "less": float("nan")}
    if Zv is not None:
        out_p: dict[str, float] = {}
        for alt in ("twoSided", "greater", "less"):
            _, p_v, _, _ = _partial_corr_one(xv, yv, Zv, method, alt)  # type: ignore[arg-type]
            out_p[alt] = p_v
        return out_p
    if method == "pearson":
        ux, _, _ = safe_scale_vec(xv)
        uy, _, _ = safe_scale_vec(yv)
        return {
            "twoSided": float(stats.pearsonr(ux, uy, alternative="two-sided").pvalue),
            "greater": float(stats.pearsonr(ux, uy, alternative="greater").pvalue),
            "less": float(stats.pearsonr(ux, uy, alternative="less").pvalue),
        }
    if method == "spearman":
        has_ties = len(np.unique(xv)) < n or len(np.unique(yv)) < n
        return {
            alt: spearman_p_value(r_val, n, alternative=alt, has_ties=has_ties)  # type: ignore[arg-type]
            for alt in ("twoSided", "greater", "less")
        }
    return {
        "twoSided": float(stats.kendalltau(xv, yv, variant="b", alternative="two-sided").pvalue),
        "greater": float(stats.kendalltau(xv, yv, variant="b", alternative="greater").pvalue),
        "less": float(stats.kendalltau(xv, yv, variant="b", alternative="less").pvalue),
    }


@jasp.step(cache="auto")
def _cor_pair_core_step(
    df_pair: pl.DataFrame,
    row_ids: np.ndarray,
    var_a: str,
    var_b: str,
    p_vars_sorted: tuple[str, ...],
    method: str,
) -> dict[str, Any]:
    """Per canonical pair `(var_a <= var_b)` and single method core correlation step."""
    jasp.check_cancelled()
    x = np.asarray(df_pair.get_column(var_a).cast(pl.Float64).to_numpy(), dtype=np.float64)
    y = np.asarray(df_pair.get_column(var_b).cast(pl.Float64).to_numpy(), dtype=np.float64)
    Z = np.column_stack([
        np.asarray(df_pair.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
        for c in p_vars_sorted
    ]) if p_vars_sorted else None
    rids = np.asarray(row_ids, dtype=np.int64)

    if Z is None:
        ok = np.isfinite(x) & np.isfinite(y)
        xv, yv = x[ok], y[ok]
        Zv = None
    else:
        ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
        xv, yv = x[ok], y[ok]
        Zv = Z[ok, :]
    rv = rids[ok]
    n = len(xv)
    n_partial = Zv.shape[1] if Zv is not None else 0

    raw_cov = float("nan")
    r_val = float("nan")
    if n >= 3 and safe_std(xv, ddof=1) > 0.0 and safe_std(yv, ddof=1) > 0.0:
        raw_cov = safe_cov_pair(xv, yv, ddof=1)
        if Zv is None:
            if method == "pearson":
                r_val = safe_corrcoef_pair(xv, yv)
            elif method == "spearman":
                r_val = float(stats.spearmanr(xv, yv).statistic)
            else:
                r_val = float(stats.kendalltau(xv, yv, variant="b", alternative="two-sided").statistic)
        else:
            r_val, _, _, _ = _partial_corr_one(xv, yv, Zv, method, "twoSided")  # type: ignore[arg-type]

    p_by_alt = _cor_pair_p_values(xv, yv, Zv, r_val, n, method)
    fish_z, se_z = _corr_effect_size_and_se(r_val, n, method, n_partial)

    if Zv is not None and n >= 3:
        px, py = _residualize_pair(xv, yv, Zv)
    else:
        px, py = xv, yv

    return {
        "n": int(n),
        "raw_cov": raw_cov,
        "x": xv,
        "y": yv,
        "Z": Zv,
        "plot_x": px,
        "plot_y": py,
        "row_ids": rv,
        "r": r_val,
        "p_by_alt": p_by_alt,
        "effect_size": fish_z,
        "se_effect_size": se_z,
    }


def _stat_cor_vec(x: np.ndarray, y: np.ndarray, Z: np.ndarray | None, method: str) -> float:
    if len(x) < 3 or safe_std(x, ddof=1) <= 0.0 or safe_std(y, ddof=1) <= 0.0:
        return float("nan")
    if Z is not None:
        r_v, _, _, _ = _partial_corr_one(x, y, Z, method, "twoSided")  # type: ignore[arg-type]
        return r_v
    if method == "pearson":
        return safe_corrcoef_pair(x, y)
    if method == "spearman":
        return float(stats.spearmanr(x, y).statistic)
    return float(stats.kendalltau(x, y, variant="b").statistic)


@jasp.step(cache="always")
def _cor_pair_boot_draws_step(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray | None,
    method: str,
    boot_samples: int,
    seed: int = 1,
) -> np.ndarray:
    """Seeded raw bootstrap draws for one canonical `(pair, method)`, decoupled from CI level/alternative."""
    n = len(x)
    if n < 4:
        return np.empty(0, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    boot_vals = np.empty(boot_samples, dtype=np.float64)
    for b in range(boot_samples):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        Zb = Z[idx, :] if Z is not None else None
        boot_vals[b] = _stat_cor_vec(x[idx], y[idx], Zb, method)
    return boot_vals


def _compute_boot_ci_from_draws(boot_vals: np.ndarray, ci_level: float) -> tuple[float, float]:
    valid_b = boot_vals[np.isfinite(boot_vals)]
    if len(valid_b) < 10:
        return float("nan"), float("nan")
    alpha = 1.0 - ci_level
    return (
        float(np.quantile(valid_b, 0.5 * alpha)),
        float(np.quantile(valid_b, 1.0 - 0.5 * alpha)),
    )


def _compute_mv_complete(
    arr_map: dict[str, np.ndarray],
    rids: np.ndarray,
    vars_list: list[str],
    p_vars: list[str],
) -> dict[str, Any]:
    cols_keep = list(dict.fromkeys([*vars_list, *p_vars]))
    cc_ok = np.ones(len(rids), dtype=bool)
    for c in cols_keep:
        cc_ok &= np.isfinite(arr_map[c])
    Y_cc = np.column_stack([arr_map[c][cc_ok] for c in vars_list])
    Z_cc = np.column_stack([arr_map[c][cc_ok] for c in p_vars])
    All_cc = np.column_stack([Y_cc, Z_cc])
    Res_cc = np.empty_like(Y_cc)
    if Z_cc.shape[0] > Z_cc.shape[1] + 1:
        X_z = np.column_stack([np.ones(Z_cc.shape[0], dtype=np.float64), Z_cc])
        B_z, *_ = np.linalg.lstsq(X_z, Y_cc, rcond=None)
        Res_cc = Y_cc - X_z @ B_z
    else:
        Res_cc[:] = np.nan
    return {
        "All": All_cc,
        "Conditioned": Y_cc,
        "Conditioning": Z_cc,
        "Residuals": Res_cc,
    }


@jasp.analysis("Correlation")
def Correlation(data: jasp.Dataset, opts: CorrelationOptions) -> jasp.Report:
    report = jasp.Report()
    vars_list = list(dict.fromkeys(v for v in opts.variables if v))
    p_vars = [v for v in dict.fromkeys(opts.partialOutVariables) if v and v not in vars_list]
    all_cols = [*vars_list, *p_vars]

    if len(vars_list) < 2:
        return report

    methods: list[str] = []
    if opts.pearson:
        methods.append("pearson")
    if opts.spearman:
        methods.append("spearman")
    if opts.kendallsTauB:
        methods.append("kendall")
    if not methods:
        report.callout(
            "noMethod",
            "Please select at least one correlation coefficient (Pearson, Spearman, or Kendall).",
            level="info",
        )
        return report

    df_sub, rids, disp_map = extract_df_with_row_ids(data, all_cols, complete=False)
    disp_vars = [disp_map[v] for v in vars_list]
    disp_pvars = [disp_map[v] for v in p_vars]
    has_partial = len(p_vars) > 0
    p_vars_sorted = tuple(sorted(p_vars))

    # Align data according to na_action before per-pair column projection
    if opts.naAction == "listwise":
        all_ok = np.ones(len(rids), dtype=bool)
        for c in all_cols:
            arr_c = np.asarray(df_sub.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
            all_ok &= np.isfinite(arr_c)
        df_use = df_sub.filter(pl.Series(all_ok))
        rids_use = rids[all_ok]
    else:
        df_use = df_sub
        rids_use = rids

    # Loop per canonical (var_a <= var_b, method) outside @jasp.step
    p_len = len(vars_list)
    pairs: dict[str, Any] = {}
    ci_res: dict[str, dict[str, tuple[float, float]]] | None = {} if opts.ci else None
    for i in range(p_len - 1):
        for j in range(i + 1, p_len):
            vi, vj = vars_list[i], vars_list[j]
            swapped = vi > vj
            va, vb = (vj, vi) if swapped else (vi, vj)
            df_pair = df_use.select([va, vb, *p_vars_sorted])
            key = f"{i}:{j}"
            m_dict: dict[str, dict[str, float]] = {}
            base_pair: dict[str, Any] | None = None
            if ci_res is not None:
                ci_res[key] = {}

            for m in methods:
                res_m = _cor_pair_core_step(
                    df_pair=df_pair,
                    row_ids=rids_use,
                    var_a=va,
                    var_b=vb,
                    p_vars_sorted=p_vars_sorted,
                    method=m,
                )
                if base_pair is None:
                    base_pair = res_m
                p_val = float(res_m["p_by_alt"][opts.alternative])
                m_dict[m] = {
                    "r": float(res_m["r"]),
                    "p": p_val,
                    "vsmpr": vovk_sellke_mpr(p_val),
                    "cov": float(res_m["raw_cov"]),
                    "effect_size": float(res_m["effect_size"]),
                    "se_effect_size": float(res_m["se_effect_size"]),
                }
                if ci_res is not None:
                    n_m = int(res_m["n"])
                    if opts.ciBootstrap and n_m >= 4:
                        draws = _cor_pair_boot_draws_step(
                            x=res_m["x"],
                            y=res_m["y"],
                            Z=res_m["Z"],
                            method=m,
                            boot_samples=opts.ciBootstrapSamples,
                            seed=1,
                        )
                        ci_res[key][m] = _compute_boot_ci_from_draws(draws, opts.ciLevel)
                    elif not has_partial:
                        ci_res[key][m] = correlation_ci(
                            float(res_m["r"]),
                            n_m,
                            x=res_m["x"],
                            y=res_m["y"],
                            method=m,  # type: ignore[arg-type]
                            ci_level=opts.ciLevel,
                            alternative=opts.alternative,
                        )
                    else:
                        ci_res[key][m] = (float("nan"), float("nan"))

            assert base_pair is not None
            x_out = base_pair["y"] if swapped else base_pair["x"]
            y_out = base_pair["x"] if swapped else base_pair["y"]
            px_out = base_pair["plot_y"] if swapped else base_pair["plot_x"]
            py_out = base_pair["plot_x"] if swapped else base_pair["plot_y"]
            pairs[key] = {
                "n": int(base_pair["n"]),
                "raw_cov": float(base_pair["raw_cov"]),
                "x": x_out,
                "y": y_out,
                "plot_x": px_out,
                "plot_y": py_out,
                "row_ids": base_pair["row_ids"],
                "methods": m_dict,
            }

    need_cols_clean = any(
        (
            opts.assumptionCheckMultivariateShapiro,
            opts.assumptionCheckMultivariateRoyston,
            opts.assumptionCheckMultivariateMardia,
            opts.assumptionCheckMultivariateEnergy,
            opts.scatterPlot and not (p_len == 2 or opts.pairwiseDisplay),
        )
    )
    arr_map_use: dict[str, np.ndarray] = {}
    mv_complete: dict[str, Any] = {}
    cols_clean: dict[str, np.ndarray] = {}
    cols_plot: dict[str, np.ndarray] = {}
    if need_cols_clean:
        cols_iter = all_cols if has_partial else vars_list
        arr_map_use = {
            c: np.asarray(df_use.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
            for c in cols_iter
        }
        cols_clean = {c: arr_map_use[c] for c in vars_list}
        if has_partial:
            mv_complete = _compute_mv_complete(arr_map_use, rids_use, vars_list, p_vars)
            Res_cc = mv_complete["Residuals"]
            cols_plot = {vars_list[k]: Res_cc[:, k] for k in range(len(vars_list))}
        else:
            cols_plot = cols_clean
    core = {"pairs": pairs, "cols": cols_clean, "cols_plot": cols_plot, "mv_complete": mv_complete}

    method_lbls = {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall"}
    r_sym = {"pearson": "r", "spearman": "rho", "kendall": "tau B"}
    r_title = {"pearson": "Pearson's r", "spearman": "Spearman's rho", "kendall": "Kendall's tau B"}
    ci_pct = f"{opts.ciLevel * 100:g}"
    tbl_title = (
        f"Partial Correlations (conditioning on {', '.join(disp_pvars)})"
        if has_partial
        else (f"{method_lbls[methods[0]]}'s Correlations" if len(methods) == 1 else "Correlation Table")
    )

    fns: list[dict[str, Any]] = []
    if opts.significanceFlagged:
        fns.append({"id": "sig", "text": "Significance levels (* p < .05, ** p < .01, *** p < .001) apply where p < alpha."})

    # Main table (pairwise vs matrix)
    if opts.pairwiseDisplay:
        cols: list[dict[str, Any]] = [
            {"key": "variable1", "label": "Variable", "type": "string"},
            {"key": "separator", "label": "", "type": "string"},
            {"key": "variable2", "label": "Variable", "type": "string"},
        ]
        if opts.sampleSize:
            cols.append({"key": "sample.size", "label": "n", "type": "int"})
        for m in methods:
            over_m = method_lbls[m] if len(methods) > 1 else None
            c_est: dict[str, Any] = {"key": f"{m}_estimate", "label": r_title[m], "type": "number"}
            if over_m:
                c_est["overtitle"] = over_m
            cols.append(c_est)
            if opts.significanceReport:
                c_p: dict[str, Any] = {"key": f"{m}_p.value", "label": "p", "type": "pvalue"}
                if over_m:
                    c_p["overtitle"] = over_m
                cols.append(c_p)
            if opts.vovkSellke:
                c_vs: dict[str, Any] = {"key": f"{m}_vsmpr", "label": "VS-MPR", "type": "number"}
                if over_m:
                    c_vs["overtitle"] = over_m
                cols.append(c_vs)
            if opts.ci:
                c_lo: dict[str, Any] = {"key": f"{m}_lower.ci", "label": f"Lower {ci_pct}% CI", "type": "number"}
                c_hi: dict[str, Any] = {"key": f"{m}_upper.ci", "label": f"Upper {ci_pct}% CI", "type": "number"}
                if over_m:
                    c_lo["overtitle"] = over_m
                    c_hi["overtitle"] = over_m
                cols.extend([c_lo, c_hi])
            if opts.effectSize:
                c_es: dict[str, Any] = {"key": f"{m}_effect.size", "label": "Effect size (Fisher's z)", "type": "number"}
                c_se_es: dict[str, Any] = {"key": f"{m}_se.effect.size", "label": "SE Effect size", "type": "number"}
                if over_m:
                    c_es["overtitle"] = over_m
                    c_se_es["overtitle"] = over_m
                cols.extend([c_es, c_se_es])
        if opts.covariance:
            cols.append({"key": "covariance", "label": "Covariance", "type": "number"})

        rows: list[dict[str, Any]] = []
        for i in range(p_len - 1):
            for j in range(i + 1, p_len):
                key = f"{i}:{j}"
                rec = pairs[key]
                row: dict[str, Any] = {
                    "variable1": disp_vars[i],
                    "separator": "-",
                    "variable2": disp_vars[j],
                }
                if opts.sampleSize:
                    row["sample.size"] = rec["n"]
                for m in methods:
                    mr = rec["methods"][m]
                    row[f"{m}_estimate"] = mr["r"]
                    if opts.significanceReport:
                        row[f"{m}_p.value"] = mr["p"]
                    if opts.vovkSellke:
                        row[f"{m}_vsmpr"] = mr["vsmpr"]
                    if opts.ci and ci_res is not None:
                        lo, hi = ci_res[key][m]
                        row[f"{m}_lower.ci"] = None if has_partial and not opts.ciBootstrap else lo
                        row[f"{m}_upper.ci"] = None if has_partial and not opts.ciBootstrap else hi
                    if opts.effectSize:
                        row[f"{m}_effect.size"] = mr["effect_size"]
                        row[f"{m}_se.effect.size"] = mr["se_effect_size"]
                if opts.covariance:
                    row["covariance"] = rec["raw_cov"]
                rows.append(row)
        report.table("mainTable", tbl_title, columns=cols, rows=rows, footnotes=fns)
    else:
        cols = [{"key": "var1", "label": "Variable", "type": "string"}]
        for j in range(p_len):
            vj_key = f"v{j + 1}"
            over_j = disp_vars[j]
            if opts.sampleSize:
                cols.append({"key": f"{vj_key}_sample.size", "label": "n", "type": "int", "overtitle": over_j})
            for m in methods:
                cols.append({"key": f"{vj_key}_{m}_estimate", "label": r_title[m], "type": "number", "overtitle": over_j})
                if opts.significanceReport:
                    cols.append({"key": f"{vj_key}_{m}_p.value", "label": "p", "type": "pvalue", "overtitle": over_j})
                if opts.vovkSellke:
                    cols.append({"key": f"{vj_key}_{m}_vsmpr", "label": "VS-MPR", "type": "number", "overtitle": over_j})
                if opts.ci:
                    cols.append({"key": f"{vj_key}_{m}_lower.ci", "label": f"Lower {ci_pct}% CI", "type": "number", "overtitle": over_j})
                    cols.append({"key": f"{vj_key}_{m}_upper.ci", "label": f"Upper {ci_pct}% CI", "type": "number", "overtitle": over_j})
                if opts.effectSize:
                    cols.append({"key": f"{vj_key}_{m}_effect.size", "label": "Effect size (Fisher's z)", "type": "number", "overtitle": over_j})
                    cols.append({"key": f"{vj_key}_{m}_se.effect.size", "label": "SE Effect size", "type": "number", "overtitle": over_j})
            if opts.covariance:
                cols.append({"key": f"{vj_key}_covariance", "label": "Covariance", "type": "number", "overtitle": over_j})

        rows = []
        for i in range(p_len):
            row = {"var1": disp_vars[i]}
            for j in range(p_len):
                vj_key = f"v{j + 1}"
                if j <= i:
                    dash = "\u2014" if j == i else None
                    if opts.sampleSize:
                        row[f"{vj_key}_sample.size"] = dash
                    for m in methods:
                        row[f"{vj_key}_{m}_estimate"] = dash
                        if opts.significanceReport:
                            row[f"{vj_key}_{m}_p.value"] = dash
                        if opts.vovkSellke:
                            row[f"{vj_key}_{m}_vsmpr"] = dash
                        if opts.ci:
                            row[f"{vj_key}_{m}_lower.ci"] = dash
                            row[f"{vj_key}_{m}_upper.ci"] = dash
                        if opts.effectSize:
                            row[f"{vj_key}_{m}_effect.size"] = dash
                            row[f"{vj_key}_{m}_se.effect.size"] = dash
                    if opts.covariance:
                        row[f"{vj_key}_covariance"] = dash
                else:
                    key = f"{i}:{j}"
                    rec = pairs[key]
                    if opts.sampleSize:
                        row[f"{vj_key}_sample.size"] = rec["n"]
                    for m in methods:
                        mr = rec["methods"][m]
                        row[f"{vj_key}_{m}_estimate"] = mr["r"]
                        if opts.significanceReport:
                            row[f"{vj_key}_{m}_p.value"] = mr["p"]
                        if opts.vovkSellke:
                            row[f"{vj_key}_{m}_vsmpr"] = mr["vsmpr"]
                        if opts.ci and ci_res is not None:
                            lo, hi = ci_res[key][m]
                            row[f"{vj_key}_{m}_lower.ci"] = None if has_partial and not opts.ciBootstrap else lo
                            row[f"{vj_key}_{m}_upper.ci"] = None if has_partial and not opts.ciBootstrap else hi
                        if opts.effectSize:
                            row[f"{vj_key}_{m}_effect.size"] = mr["effect_size"]
                            row[f"{vj_key}_{m}_se.effect.size"] = mr["se_effect_size"]
                    if opts.covariance:
                        row[f"{vj_key}_covariance"] = rec["raw_cov"]
            rows.append(row)
        report.table("mainTable", tbl_title, columns=cols, rows=rows, footnotes=fns)

    # Optional Descriptives
    if opts.meansAndSd:
        d_rows: list[dict[str, Any]] = []
        for col in all_cols:
            vals = np.asarray(df_sub.get_column(col).cast(pl.Float64).to_numpy(), dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            n_c = len(vals)
            mn = float(np.mean(vals)) if n_c > 0 else float("nan")
            sd = safe_std(vals, ddof=1) if n_c > 1 else float("nan")
            se = sd / math.sqrt(n_c) if n_c > 1 and math.isfinite(sd) else float("nan")
            d_rows.append({"var": disp_map[col], "N": n_c, "mean": mn, "SD": sd, "SE": se})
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
            rows=d_rows,
        )

    # Optional Cross-Products
    if opts.crossProducts:
        cp_rows: list[dict[str, Any]] = []
        raw_cols = {
            v: np.asarray(df_sub.get_column(v).cast(pl.Float64).to_numpy(), dtype=np.float64)
            for v in vars_list
        }
        for i in range(p_len):
            for j in range(i, p_len):
                xv = raw_cols[vars_list[i]]
                yv = raw_cols[vars_list[j]]
                ok = np.isfinite(xv) & np.isfinite(yv)
                xc, yc = xv[ok], yv[ok]
                n_ij = len(xc)
                cv_val = safe_cov_pair(xc, yc, ddof=1) if n_ij > 1 else float("nan")
                with np.errstate(over="ignore"):
                    cp_val = float(np.float64(cv_val) * (n_ij - 1)) if (n_ij > 1 and not math.isnan(cv_val)) else (0.0 if n_ij == 1 else float("nan"))
                cp_rows.append(
                    {
                        "variable1": disp_vars[i],
                        "variable2": disp_vars[j],
                        "n": n_ij,
                        "ss_cp": cp_val,
                        "cov": cv_val,
                    }
                )
        report.table(
            "crossProductsTable",
            "Cross-Product Deviations and Covariances",
            columns=[
                {"key": "variable1", "label": "Variable 1", "type": "string"},
                {"key": "variable2", "label": "Variable 2", "type": "string"},
                {"key": "n", "label": "n", "type": "int"},
                {"key": "ss_cp", "label": "Cross-products", "type": "number"},
                {"key": "cov", "label": "Covariance", "type": "number"},
            ],
            rows=cp_rows,
        )

    # Multivariate Normality Checks
    if any(
        (
            opts.assumptionCheckMultivariateShapiro,
            opts.assumptionCheckMultivariateRoyston,
            opts.assumptionCheckMultivariateMardia,
            opts.assumptionCheckMultivariateEnergy,
        )
    ):
        mv_raw = np.column_stack([core["cols"][v] for v in vars_list])
        mv_rows: list[dict[str, Any]] = []
        if has_partial and opts.assumptionCheckMultivariateShapiro:
            mv_comp = core.get("mv_complete", {})
            for grp_lbl in ("All", "Conditioned", "Conditioning", "Residuals"):
                mat_g = mv_comp.get(grp_lbl)
                w_g, p_g = safe_multivariate_shapiro(mat_g) if mat_g is not None else (float("nan"), float("nan"))
                mv_rows.append({"vars": grp_lbl, "test": "Shapiro-Wilk", "statistic": w_g, "p": p_g})
        elif opts.assumptionCheckMultivariateShapiro:
            w, pv = safe_multivariate_shapiro(mv_raw)
            mv_rows.append({"test": "Shapiro-Wilk", "statistic": w, "p": pv})
        if opts.assumptionCheckMultivariateRoyston:
            h, pv = royston_test(mv_raw)
            mv_rows.append({**({"vars": "Conditioned"} if has_partial and opts.assumptionCheckMultivariateShapiro else {}), "test": "Royston", "statistic": h, "p": pv})
        if opts.assumptionCheckMultivariateMardia:
            mt = mardia_test(mv_raw)
            extra = {"vars": "Conditioned"} if has_partial and opts.assumptionCheckMultivariateShapiro else {}
            mv_rows.append({**extra, "test": "Mardia Skewness", "statistic": mt["skew_stat"], "p": mt["skew_p"]})
            mv_rows.append({**extra, "test": "Mardia Kurtosis", "statistic": mt["kurt_stat"], "p": mt["kurt_p"]})
        if opts.assumptionCheckMultivariateEnergy:
            es, pv = energy_normality_test(mv_raw)
            extra = {"vars": "Conditioned"} if has_partial and opts.assumptionCheckMultivariateShapiro else {}
            mv_rows.append({**extra, "test": "Energy", "statistic": es, "p": pv})
        mv_cols: list[dict[str, Any]] = (
            [{"key": "vars", "label": "", "type": "string"}]
            if has_partial and opts.assumptionCheckMultivariateShapiro
            else []
        ) + [
            {"key": "test", "label": "Test", "type": "string"},
            {"key": "statistic", "label": "Statistic", "type": "number"},
            {"key": "p", "label": "p", "type": "pvalue"},
        ]
        report.table(
            "multivariateAssumptionsTable",
            "Multivariate Normality Tests",
            columns=mv_cols,
            rows=mv_rows,
        )

    # Pairwise Normality Checks
    if any(
        (
            opts.assumptionCheckPairwiseShapiro,
            opts.assumptionCheckPairwiseRoyston,
            opts.assumptionCheckPairwiseMardia,
            opts.assumptionCheckPairwiseEnergy,
        )
    ):
        pw_rows: list[dict[str, Any]] = []
        for i in range(p_len - 1):
            for j in range(i + 1, p_len):
                rec = pairs[f"{i}:{j}"]
                pm = np.column_stack([rec["x"], rec["y"]])
                pair_lbl = f"{disp_vars[i]} - {disp_vars[j]}"
                if opts.assumptionCheckPairwiseShapiro:
                    w, pv = safe_multivariate_shapiro(pm)
                    pw_rows.append({"pair": pair_lbl, "test": "Shapiro-Wilk", "statistic": w, "p": pv})
                if opts.assumptionCheckPairwiseRoyston:
                    h, pv = royston_test(pm)
                    pw_rows.append({"pair": pair_lbl, "test": "Royston", "statistic": h, "p": pv})
                if opts.assumptionCheckPairwiseMardia:
                    mt = mardia_test(pm)
                    pw_rows.append({"pair": pair_lbl, "test": "Mardia Skewness", "statistic": mt["skew_stat"], "p": mt["skew_p"]})
                    pw_rows.append({"pair": pair_lbl, "test": "Mardia Kurtosis", "statistic": mt["kurt_stat"], "p": mt["kurt_p"]})
                if opts.assumptionCheckPairwiseEnergy:
                    es, pv = energy_normality_test(pm)
                    pw_rows.append({"pair": pair_lbl, "test": "Energy", "statistic": es, "p": pv})
        report.table(
            "pairwiseAssumptionsTable",
            "Pairwise Normality Tests",
            columns=[
                {"key": "pair", "label": "Variable Pair", "type": "string"},
                {"key": "test", "label": "Test", "type": "string"},
                {"key": "statistic", "label": "Statistic", "type": "number"},
                {"key": "p", "label": "p", "type": "pvalue"},
            ],
            rows=pw_rows,
        )

    # Scatter Plots
    if opts.scatterPlot:
        if p_len == 2 or opts.pairwiseDisplay:
            for i in range(p_len - 1):
                for j in range(i + 1, p_len):
                    key = f"{i}:{j}"
                    rec = pairs[key]
                    px = rec["plot_x"]
                    py = rec["plot_y"]
                    rids_p = rec["row_ids"]
                    if len(px) < 1:
                        continue
                    stat_txt: str | None = None
                    if opts.scatterPlotStatistic:
                        parts: list[str] = []
                        for m in methods:
                            rv = rec["methods"][m]["r"]
                            if math.isfinite(rv):
                                s_str = f"{r_sym[m]} = {rv:.3f}"
                                if opts.ci and ci_res is not None:
                                    lo, hi = ci_res[key][m]
                                    if math.isfinite(lo) and math.isfinite(hi):
                                        s_str += f" ({ci_pct}% CI [{lo:.3f}, {hi:.3f}])"
                                parts.append(s_str)
                        stat_txt = ", ".join(parts) if parts else None

                    xlbl = f"{disp_vars[i]} (Residuals)" if has_partial else disp_vars[i]
                    ylbl = f"{disp_vars[j]} (Residuals)" if has_partial else disp_vars[j]
                    sp = scatter_with_fit(
                        px,
                        py,
                        row_ids=rids_p,
                        x_label=xlbl,
                        y_label=ylbl,
                        regression_type="linear",
                        show_ci=opts.scatterPlotCi,
                        ci_level=opts.scatterPlotCiLevel,
                        show_pi=opts.scatterPlotPredictionInterval,
                        pi_level=opts.scatterPlotPredictionIntervalLevel,
                        show_density=opts.scatterPlotDensity,
                        stat_text=stat_txt,
                        selectable=True,
                        width=460,
                        height=340,
                    )
                    pid = "scatterPlot" if p_len == 2 else f"scatterPlot_{i}_{j}"
                    report.plot(pid, f"{disp_vars[i]} vs {disp_vars[j]}", sp, width=460, height=340)
        else:
            m_first = methods[0]
            smat = np.eye(p_len, dtype=np.float64)
            for i in range(p_len - 1):
                for j in range(i + 1, p_len):
                    r_ij = pairs[f"{i}:{j}"]["methods"][m_first]["r"]
                    smat[i, j] = r_ij
                    smat[j, i] = r_ij
            grid_lbls = [f"{d} (Residuals)" for d in disp_vars] if has_partial else disp_vars
            grid_cols = core.get("cols_plot", core["cols"])
            grid_sp = correlation_matrix_grid(
                [grid_cols[v] for v in vars_list],
                grid_lbls,
                show_density=opts.scatterPlotDensity,
                stat_mat=smat,
                stat_prefix=r_sym[m_first],
            )
            if grid_sp is not None:
                report.plot("scatterPlot", "Correlation Matrix Plot", grid_sp, width=480, height=440)

    # Heatmap Plots
    if opts.heatmapPlot:
        for m in methods:
            cmat = np.eye(p_len, dtype=np.float64)
            for i in range(p_len - 1):
                for j in range(i + 1, p_len):
                    r_ij = pairs[f"{i}:{j}"]["methods"][m]["r"]
                    cmat[i, j] = r_ij
                    cmat[j, i] = r_ij
            cmat = np.where(np.isfinite(cmat), cmat, 0.0)
            hm = jg.heatmap(
                disp_vars,
                disp_vars,
                cmat,
                value_label=r_title[m],
                annotate=True,
                value_format=".2f",
                color_scheme="redblue",
                domain=(-1.0, 1.0),
                domain_mid=0.0,
                width=440,
                height=360,
            )
            report.plot(f"heatmap_{m}", f"Heatmap: {r_title[m]}", hm, width=440, height=360)

    return report
