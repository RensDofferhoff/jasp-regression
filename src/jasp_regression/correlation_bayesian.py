"""Bayesian Correlation (Pearson, Kendall, Spearman Bayes factors, Credible Intervals, Plots)."""

from __future__ import annotations

import math
import secrets
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field, field_validator, model_validator
from scipy import special, stats

import jasp
import jasp_graphs as jg
import jaspbayes_rs as jb

from ._common import (
    coerce_float,
    coerce_pairs,
    coerce_str_list,
    correlation_matrix_grid,
    extract_df_with_row_ids,
    scatter_with_fit,
)


class CorrelationBayesianOptions(BaseModel):
    variables: list[str] = Field(default_factory=list)
    pearson: bool = True
    spearman: bool = False
    kendall: bool = False
    pairwiseDisplay: bool = True
    bayesFactorReport: bool = True
    supportCorrelationFlagged: bool = False
    sampleSize: bool = False
    posteriorMedian: bool = False
    ci: bool = False
    ciLevel: float = 0.95
    linearityTest: bool = False
    alternative: Literal["twoSided", "greater", "less"] = "twoSided"
    matrixPlot: bool = False
    matrixPlotDensity: bool = False
    matrixPlotPosterior: bool = False
    priorWidth: float = 1.0
    variablePairs: list[tuple[str, str]] = Field(default_factory=list)
    pairsMethod: Literal["pearson", "spearman", "kendall"] = "pearson"
    scatterPlot: bool = False
    scatterPlotAdditionalInfo: bool = False
    priorPosteriorPlot: bool = False
    priorPosteriorPlotAdditionalEstimationInfo: bool = False
    priorPosteriorPlotAdditionalTestingInfo: bool = False
    bfRobustnessPlot: bool = False
    bfRobustnessPlotAdditionalInfo: bool = False
    bfSequentialPlot: bool = False
    bfSequentialPlotAdditionalInfo: bool = False
    naAction: Literal["pairwise", "listwise"] = "pairwise"
    bayesFactorType: Literal["BF10", "BF01", "LogBF10"] = "BF10"
    setSeed: bool = False
    seed: int = 1
    plotWidth: int = 480
    plotHeight: int = 320

    @field_validator("variables", mode="before")
    @classmethod
    def _coerce_vars(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator("variablePairs", mode="before")
    @classmethod
    def _coerce_v_pairs(cls, v: Any) -> list[tuple[str, str]]:
        return coerce_pairs(v)

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "ciLevel" in out:
            fv = coerce_float(out["ciLevel"])
            if fv is not None:
                out["ciLevel"] = fv / 100.0 if 1.0 < fv <= 100.0 else fv
        if "priorWidth" in out:
            fv = coerce_float(out["priorWidth"], 1.0)
            out["priorWidth"] = max(0.003, float(fv)) if fv is not None else 1.0
        for k in ("seed", "plotWidth", "plotHeight"):
            if k in out:
                fv = coerce_float(out[k])
                if fv is not None:
                    out[k] = int(round(fv))
        return out


def _alt_to_rs(alt: Literal["twoSided", "greater", "less"]) -> str:
    return {"twoSided": "two-sided", "greater": "greater", "less": "less"}[alt]


def _bf_header_label(bf_type: str) -> str:
    if bf_type == "BF01":
        return "BF\u2080\u2081"
    if bf_type == "LogBF10":
        return "Log(BF\u2081\u2080)"
    return "BF\u2081\u2080"


def _format_bf(bf10: float, log_bf10: float, bf_type: str) -> float:
    if bf_type == "LogBF10":
        return float(log_bf10) if math.isfinite(log_bf10) else float("nan")
    if bf_type == "BF01":
        if not math.isfinite(log_bf10):
            return float("nan")
        try:
            return float(math.exp(-log_bf10))
        except OverflowError:
            return float("inf") if log_bf10 < 0 else 0.0
    if not math.isfinite(log_bf10):
        return float(bf10)
    try:
        return float(math.exp(log_bf10))
    except OverflowError:
        return float("inf") if log_bf10 > 0 else 0.0


def _support_flag(bf10: float) -> str:
    if not math.isfinite(bf10):
        return ""
    if bf10 >= 100.0:
        return "***"
    if bf10 >= 30.0:
        return "**"
    if bf10 >= 10.0:
        return "*"
    return ""


def _extract_pair_xy(df_pair: pl.DataFrame, var_a: str, var_b: str) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(df_pair.get_column(var_a).cast(pl.Float64).to_numpy(), dtype=np.float64)
    y = np.asarray(df_pair.get_column(var_b).cast(pl.Float64).to_numpy(), dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


@jasp.step(cache="auto")
def _bcor_pair_base_step(
    df_pair: pl.DataFrame,
    var_a: str,
    var_b: str,
    method: str,
    prior_width: float,
) -> dict[str, Any]:
    """Deterministic per canonical pair `(var_a <= var_b)` base step for Pearson/Kendall (no seed)."""
    jasp.check_cancelled()
    xv, yv = _extract_pair_xy(df_pair, var_a, var_b)
    n = len(xv)
    base: dict[str, Any] | None = None
    if n >= 3 and float(np.std(xv, ddof=1)) > 0.0 and float(np.std(yv, ddof=1)) > 0.0:
        try:
            if method == "pearson":
                base = jb.pearson_bf(xv.tolist(), yv.tolist(), kappa=prior_width, alternative="two-sided", ci_level=0.95)
            elif method == "kendall":
                base = jb.kendall_bf(xv.tolist(), yv.tolist(), kappa=prior_width, alternative="two-sided", ci_level=0.95)
        except Exception:
            base = None
    return {"n": int(n), "x": xv, "y": yv, "base": base}


@jasp.step(cache="auto")
def _bcor_pair_eval_step(
    base: dict[str, Any] | None,
    n: int,
    method: str,
    prior_width: float,
    alternative: Literal["twoSided", "greater", "less"],
    ci_level: float,
) -> dict[str, Any] | None:
    """Cheap recomputation of Pearson/Kendall BF & CI when `alternative` or `ciLevel` toggles."""
    if base is None:
        return None
    alt_rs = _alt_to_rs(alternative)
    if alt_rs == "two-sided" and abs(ci_level - 0.95) < 1e-8:
        return base
    jasp.check_cancelled()
    try:
        if method == "pearson":
            return jb.pearson_bf_from_stat(float(base["stat"]), n, kappa=prior_width, alternative=alt_rs, ci_level=ci_level)
        if method == "kendall":
            return jb.kendall_bf_from_stat(float(base["stat"]), n, kappa=prior_width, alternative=alt_rs, ci_level=ci_level)
    except Exception:
        return base
    return base


def _bcor_spearman_impl(
    df_pair: pl.DataFrame,
    var_a: str,
    var_b: str,
    prior_width: float,
    alt_rs: str,
    ci_level: float,
    seed_val: int,
) -> dict[str, Any]:
    """Single 4-chain Spearman BF MCMC run for one canonical pair."""
    jasp.check_cancelled()
    xv, yv = _extract_pair_xy(df_pair, var_a, var_b)
    n = len(xv)
    res: dict[str, Any] | None = None
    if n >= 3 and float(np.std(xv, ddof=1)) > 0.0 and float(np.std(yv, ddof=1)) > 0.0:
        try:
            res = jb.spearman_bf(
                xv.tolist(),
                yv.tolist(),
                kappa=prior_width,
                alternative=alt_rs,
                n_samples=1000,
                n_chains=4,
                ci_level=ci_level,
                seed=int(seed_val),
            )
        except Exception:
            res = None
    return {"n": int(n), "x": xv, "y": yv, "res": res}


@jasp.step(cache="always")
def _bcor_spearman_step(
    df_pair: pl.DataFrame,
    var_a: str,
    var_b: str,
    prior_width: float,
    alt_rs: str,
    ci_level: float,
    seed_val: int,
) -> dict[str, Any]:
    return _bcor_spearman_impl(df_pair, var_a, var_b, prior_width, alt_rs, ci_level, seed_val)


def _pearson_posterior_curve(
    r: float,
    n: int,
    kappa: float,
    alternative: str,
    bf_obj: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    if alternative == "greater":
        grid = np.linspace(0.0, 0.992, 240)
        mult = 2.0
    elif alternative == "less":
        grid = np.linspace(-0.992, 0.0, 240)
        mult = 2.0
    else:
        grid = np.linspace(-0.992, 0.992, 320)
        mult = 1.0

    a = 1.0 / kappa
    log_c_prior = -2.0 * a * math.log(2.0) - float(special.betaln(a, a)) + math.log(2.0)
    # Wait: stretched Beta on [-1,1] is 0.5 * Beta((x+1)/2; a,a) = 2^(1-2a) * (1-x^2)^(a-1) / B(a,a)
    log_prior = math.log(mult) + (1.0 - 2.0 * a) * math.log(2.0) - float(special.betaln(a, a)) + (a - 1.0) * np.log(1.0 - grid ** 2)
    prior_dens = np.exp(log_prior)

    log_f0 = math.log(float(special.hyp2f1(0.5, 0.5, n - 0.5, 0.5)))
    z = np.clip(0.5 * (1.0 + grid * r), 0.0, 1.0 - 1e-12)
    fz = np.maximum(special.hyp2f1(0.5, 0.5, n - 0.5, z), 1e-300)
    log_lik_ratio = 0.5 * (n - 1.0) * np.log(1.0 - grid ** 2) + (1.5 - n) * np.log(np.maximum(1.0 - grid * r, 1e-15)) + np.log(fz) - log_f0

    log_bf10 = float(bf_obj["log_bf10"])
    post_dens = np.exp(np.clip(log_prior + log_lik_ratio - log_bf10, -700.0, 50.0))

    prior_0 = float(mult * math.exp((1.0 - 2.0 * a) * math.log(2.0) - float(special.betaln(a, a))))
    post_0 = float(prior_0 / max(float(bf_obj["bf10"]), 1e-300))
    return grid, prior_dens, post_dens, prior_0, post_0


def _kendall_posterior_curve(
    tau: float,
    n: int,
    kappa: float,
    alternative: str,
    bf_obj: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    if alternative == "greater":
        grid = np.linspace(0.0, 0.99, 240)
        mult = 2.0
    elif alternative == "less":
        grid = np.linspace(-0.99, 0.0, 240)
        mult = 2.0
    else:
        grid = np.linspace(-0.99, 0.99, 320)
        mult = 1.0

    a = 1.0 / kappa
    log_c_prior = math.log(mult * math.pi) - 2.0 * a * math.log(2.0) - float(special.betaln(a, a))
    cos_vals = np.maximum(np.cos(0.5 * math.pi * grid), 1e-15)
    log_prior = log_c_prior + (2.0 * a - 1.0) * np.log(cos_vals)
    prior_dens = np.exp(log_prior)

    t_star = tau * math.sqrt(9.0 * n * (n - 1.0) / (4.0 * n + 10.0))
    mu = 1.5 * grid * math.sqrt(n)
    log_lik_ratio = -0.5 * (((t_star - mu) ** 2) - (t_star ** 2))
    log_bf10 = float(bf_obj["log_bf10"])
    post_dens = np.exp(np.clip(log_prior + log_lik_ratio - log_bf10, -700.0, 50.0))

    prior_0 = float(math.exp(log_c_prior))
    post_0 = float(prior_0 / max(float(bf_obj["bf10"]), 1e-300))
    return grid, prior_dens, post_dens, prior_0, post_0


@jasp.step(cache="auto")
def _bcor_post_curve_step(
    stat_v: float,
    n: int,
    method: str,
    log_bf10: float,
    bf10: float,
    prior_width: float,
    alternative: Literal["twoSided", "greater", "less"],
) -> dict[str, Any]:
    """Independent posterior/prior density curve step (decoupled from robustness/sequential/CI level)."""
    bf_min = {"log_bf10": log_bf10, "bf10": bf10}
    if method == "pearson":
        gx, pr, po, pr0, po0 = _pearson_posterior_curve(stat_v, n, prior_width, alternative, bf_min)
    elif method == "kendall":
        gx, pr, po, pr0, po0 = _kendall_posterior_curve(stat_v, n, prior_width, alternative, bf_min)
    else:
        # Latent normal Pearson surrogate for Spearman curve scaled by BF10
        r_eq = 2.0 * math.sin(math.pi / 6.0 * stat_v)
        r_eq = max(min(r_eq, 0.999), -0.999)
        gx, pr, po, pr0, po0 = _pearson_posterior_curve(r_eq, n, prior_width, alternative, bf_min)
    return {"x": gx, "prior": pr, "posterior": po, "prior0": pr0, "post0": po0}


def _make_rob_kappas(n_k: int) -> np.ndarray:
    # Match Classic JASP bstats:::makeKappas(n_k): quadratic spacing near 0 -> 2.0,
    # with exact point-null limit BF10 = 1.0 at the first two boundary points near kappa = 0.
    kappas = np.sin(np.linspace(1.5 * math.pi, 2.0 * math.pi, n_k)) + 1.0
    kappas[0] = kappas[1] / 10.0
    kappas[-1] = 1.0
    return 2.0 * kappas


@jasp.step(cache="auto")
def _bcor_rob_det_step(
    stat_v: float,
    n: int,
    method: str,
    alternative: Literal["twoSided", "greater", "less"],
) -> dict[str, Any]:
    """Deterministic BF robustness curve for Pearson/Kendall (no seed, decoupled from post/seq)."""
    alt_rs = _alt_to_rs(alternative)
    kappas = _make_rob_kappas(50)
    bfs_r: list[float] = [1.0, 1.0]
    lbfs_r: list[float] = [0.0, 0.0]
    for kp in kappas[2:]:
        jasp.check_cancelled()
        if method == "pearson":
            res = jb.pearson_bf_from_stat(stat_v, n, kappa=float(kp), alternative=alt_rs, ci_level=0.95)
        else:
            res = jb.kendall_bf_from_stat(stat_v, n, kappa=float(kp), alternative=alt_rs, ci_level=0.95)
        bf_v = float(res["bf10"])
        lbf_v = float(res["log_bf10"])
        bfs_r.append(bf_v if math.isfinite(bf_v) else 1.0)
        lbfs_r.append(lbf_v if math.isfinite(lbf_v) else 0.0)
    return {"rscale": kappas.tolist(), "bf10": bfs_r, "log_bf10": lbfs_r}


def _bcor_rob_spearman_impl(
    x: np.ndarray,
    y: np.ndarray,
    alternative: Literal["twoSided", "greater", "less"],
    seed_val: int,
) -> dict[str, Any]:
    alt_rs = _alt_to_rs(alternative)
    kappas = _make_rob_kappas(15)
    bfs_r: list[float] = [1.0, 1.0]
    lbfs_r: list[float] = [0.0, 0.0]
    x_list = x.tolist()
    y_list = y.tolist()
    for kp in kappas[2:]:
        jasp.check_cancelled()
        res = jb.spearman_bf(
            x_list,
            y_list,
            kappa=float(kp),
            alternative=alt_rs,
            n_samples=400,
            n_chains=2,
            ci_level=0.95,
            seed=int(seed_val),
        )
        bf_v = float(res["bf10"])
        lbf_v = float(res["log_bf10"])
        bfs_r.append(bf_v if math.isfinite(bf_v) else 1.0)
        lbfs_r.append(lbf_v if math.isfinite(lbf_v) else 0.0)
    return {"rscale": kappas.tolist(), "bf10": bfs_r, "log_bf10": lbfs_r}


@jasp.step(cache="always")
def _bcor_rob_spearman_step(
    x: np.ndarray,
    y: np.ndarray,
    alternative: Literal["twoSided", "greater", "less"],
    seed_val: int,
) -> dict[str, Any]:
    return _bcor_rob_spearman_impl(x, y, alternative, seed_val)


@jasp.step(cache="auto")
def _bcor_seq_det_step(
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    prior_width: float,
    alternative: Literal["twoSided", "greater", "less"],
) -> dict[str, Any] | None:
    """Deterministic BF sequential curve for Pearson/Kendall (no seed, decoupled from post/rob)."""
    n = len(x)
    if n < 3:
        return None
    alt_rs = _alt_to_rs(alternative)
    seq_ns: list[int] = [1, 2]
    seq_bfs: list[float] = [1.0, 1.0]
    ns = list(range(3, n + 1)) if n <= 250 else sorted(set(list(range(3, 31)) + [int(round(v)) for v in np.linspace(31, n, 120)]))
    for m_n in ns:
        jasp.check_cancelled()
        xs = x[:m_n]
        ys = y[:m_n]
        if float(np.std(xs, ddof=1)) <= 0.0 or float(np.std(ys, ddof=1)) <= 0.0:
            seq_ns.append(m_n)
            seq_bfs.append(1.0)
            continue
        try:
            if method == "pearson":
                res = jb.pearson_bf(xs.tolist(), ys.tolist(), kappa=prior_width, alternative=alt_rs, ci_level=0.95)
            else:
                res = jb.kendall_bf(xs.tolist(), ys.tolist(), kappa=prior_width, alternative=alt_rs, ci_level=0.95)
            bf_v = float(res["bf10"])
            seq_ns.append(m_n)
            seq_bfs.append(bf_v if math.isfinite(bf_v) and bf_v > 0.0 else 1.0)
        except Exception:
            seq_ns.append(m_n)
            seq_bfs.append(1.0)
    return {"n": seq_ns, "bf10": seq_bfs} if len(seq_ns) >= 3 else None


def _bcor_seq_spearman_impl(
    x: np.ndarray,
    y: np.ndarray,
    prior_width: float,
    alternative: Literal["twoSided", "greater", "less"],
    seed_val: int,
) -> dict[str, Any] | None:
    n = len(x)
    if n < 3:
        return None
    alt_rs = _alt_to_rs(alternative)
    seq_ns: list[int] = [1, 2]
    seq_bfs: list[float] = [1.0, 1.0]
    if n >= 4:
        ns = sorted(set(int(round(v)) for v in np.linspace(4, n, min(n - 3, 35))))
        seq_ns.append(3)
        seq_bfs.append(1.0)
    else:
        ns = []
    for m_n in ns:
        jasp.check_cancelled()
        xs = x[:m_n]
        ys = y[:m_n]
        if float(np.std(xs, ddof=1)) <= 0.0 or float(np.std(ys, ddof=1)) <= 0.0:
            seq_ns.append(m_n)
            seq_bfs.append(1.0)
            continue
        try:
            res = jb.spearman_bf(
                xs.tolist(),
                ys.tolist(),
                kappa=prior_width,
                alternative=alt_rs,
                n_samples=500,
                n_chains=2,
                ci_level=0.95,
                seed=int(seed_val),
            )
            bf_v = float(res["bf10"])
            seq_ns.append(m_n)
            seq_bfs.append(bf_v if math.isfinite(bf_v) and bf_v > 0.0 else 1.0)
        except Exception:
            seq_ns.append(m_n)
            seq_bfs.append(1.0)
    return {"n": seq_ns, "bf10": seq_bfs} if len(seq_ns) >= 3 else None


@jasp.step(cache="always")
def _bcor_seq_spearman_step(
    x: np.ndarray,
    y: np.ndarray,
    prior_width: float,
    alternative: Literal["twoSided", "greater", "less"],
    seed_val: int,
) -> dict[str, Any] | None:
    return _bcor_seq_spearman_impl(x, y, prior_width, alternative, seed_val)


def _compute_bcor_rob(
    x: np.ndarray,
    y: np.ndarray,
    stat_v: float,
    n: int,
    method: str,
    alternative: Literal["twoSided", "greater", "less"],
    set_seed: bool,
    seed: int,
) -> dict[str, Any]:
    if method == "spearman":
        if set_seed:
            return _bcor_rob_spearman_step(x=x, y=y, alternative=alternative, seed_val=int(seed))
        return _bcor_rob_spearman_impl(x=x, y=y, alternative=alternative, seed_val=secrets.randbelow(2**31))
    return _bcor_rob_det_step(stat_v=stat_v, n=n, method=method, alternative=alternative)


def _compute_bcor_seq(
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    prior_width: float,
    alternative: Literal["twoSided", "greater", "less"],
    set_seed: bool,
    seed: int,
) -> dict[str, Any] | None:
    if method == "spearman":
        if set_seed:
            return _bcor_seq_spearman_step(
                x=x, y=y, prior_width=prior_width, alternative=alternative, seed_val=int(seed)
            )
        return _bcor_seq_spearman_impl(
            x=x, y=y, prior_width=prior_width, alternative=alternative, seed_val=secrets.randbelow(2**31)
        )
    return _bcor_seq_det_step(x=x, y=y, method=method, prior_width=prior_width, alternative=alternative)


@jasp.analysis("CorrelationBayesian")
def CorrelationBayesian(data: jasp.Dataset, opts: CorrelationBayesianOptions) -> jasp.Report:
    report = jasp.Report()
    vars_list = list(dict.fromkeys(v for v in opts.variables if v))
    if len(vars_list) < 2:
        return report

    methods: list[str] = []
    if opts.pearson:
        methods.append("pearson")
    if opts.spearman:
        methods.append("spearman")
    if opts.kendall:
        methods.append("kendall")
    if not methods:
        report.callout("noMethod", "Please select at least one correlation method.", level="info")
        return report

    df_sub, rids, disp_map = extract_df_with_row_ids(data, vars_list, complete=False)
    disp_vars = [disp_map[v] for v in vars_list]
    p_len = len(vars_list)
    prior_w = max(0.003, float(opts.priorWidth))
    alt_rs = _alt_to_rs(opts.alternative)

    arr_raw: dict[str, np.ndarray] | None = None
    cols_cc: dict[str, np.ndarray] | None = None
    if opts.naAction == "listwise" or opts.linearityTest:
        arr_raw = {
            v: np.asarray(df_sub.get_column(v).cast(pl.Float64).to_numpy(), dtype=np.float64)
            for v in vars_list
        }
        all_ok = np.ones(df_sub.height, dtype=bool)
        for v in vars_list:
            all_ok &= np.isfinite(arr_raw[v])
        cols_cc = {v: a[all_ok] for v, a in arr_raw.items()}
        df_use = df_sub.filter(pl.Series(all_ok)) if opts.naAction == "listwise" else df_sub
    else:
        df_use = df_sub

    def _eval_pair_method(va: str, vb: str, m: str) -> tuple[int, np.ndarray, np.ndarray, dict[str, Any] | None]:
        df_pair = df_use.select([va, vb])
        if m == "spearman":
            if opts.setSeed:
                sp_res = _bcor_spearman_step(
                    df_pair=df_pair,
                    var_a=va,
                    var_b=vb,
                    prior_width=prior_w,
                    alt_rs=alt_rs,
                    ci_level=opts.ciLevel,
                    seed_val=int(opts.seed),
                )
            else:
                sp_res = _bcor_spearman_impl(
                    df_pair=df_pair,
                    var_a=va,
                    var_b=vb,
                    prior_width=prior_w,
                    alt_rs=alt_rs,
                    ci_level=opts.ciLevel,
                    seed_val=secrets.randbelow(2**31),
                )
            return int(sp_res["n"]), sp_res["x"], sp_res["y"], sp_res["res"]

        base_rec = _bcor_pair_base_step(
            df_pair=df_pair,
            var_a=va,
            var_b=vb,
            method=m,
            prior_width=prior_w,
        )
        ev_res = _bcor_pair_eval_step(
            base=base_rec["base"],
            n=int(base_rec["n"]),
            method=m,
            prior_width=prior_w,
            alternative=opts.alternative,
            ci_level=opts.ciLevel,
        )
        return int(base_rec["n"]), base_rec["x"], base_rec["y"], ev_res

    # Loop per canonical (var_a <= var_b, method) outside @jasp.step
    pairs_map: dict[str, dict[str, Any]] = {}
    eval_res: dict[str, dict[str, Any]] = {}
    for i in range(p_len - 1):
        for j in range(i + 1, p_len):
            vi, vj = vars_list[i], vars_list[j]
            swapped = vi > vj
            va, vb = (vj, vi) if swapped else (vi, vj)
            key = f"{i}:{j}"
            eval_res[key] = {}
            n_pair = 0
            x_canon: np.ndarray = np.empty(0, dtype=np.float64)
            y_canon: np.ndarray = np.empty(0, dtype=np.float64)
            for m in methods:
                n_m, xc, yc, res_m = _eval_pair_method(va, vb, m)
                n_pair = n_m
                x_canon = xc
                y_canon = yc
                eval_res[key][m] = res_m
            pairs_map[key] = {
                "n": n_pair,
                "x_canon": x_canon,
                "y_canon": y_canon,
                "x": y_canon if swapped else x_canon,
                "y": x_canon if swapped else y_canon,
            }

    cols_map: dict[str, np.ndarray] = {}
    if opts.matrixPlot:
        if cols_cc is not None and opts.naAction == "listwise":
            cols_map = cols_cc
        elif arr_raw is not None:
            cols_map = arr_raw
        else:
            cols_map = {
                v: np.asarray(df_use.get_column(v).cast(pl.Float64).to_numpy(), dtype=np.float64)
                for v in vars_list
            }
    core = {"pairs": pairs_map, "cols": cols_map, "cols_cc": cols_cc if cols_cc is not None else cols_map}

    bf_lbl = _bf_header_label(opts.bayesFactorType)
    ci_pct = f"{opts.ciLevel * 100:g}"
    method_lbls = {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall"}
    stat_lbls = {"pearson": "Pearson's r", "spearman": "Spearman's rho", "kendall": "Kendall's tau"}

    fns: list[dict[str, Any]] = []
    if opts.supportCorrelationFlagged:
        fns.append(
            {
                "id": "bf_flag",
                "text": "* BF\u2081\u2080 > 10 (strong), ** BF\u2081\u2080 > 30 (very strong), *** BF\u2081\u2080 > 100 (extreme evidence for H\u2081).",
            }
        )

    # 1. Main Table
    if opts.pairwiseDisplay:
        cols: list[dict[str, Any]] = [
            {"key": "variable1", "label": "Variable", "type": "string"},
            {"key": "separator", "label": "", "type": "string"},
            {"key": "variable2", "label": "Variable", "type": "string"},
        ]
        if opts.sampleSize:
            cols.append({"key": "n", "label": "n", "type": "int"})
        for m in methods:
            over_m = method_lbls[m] if len(methods) > 1 else None
            c_st: dict[str, Any] = {"key": f"{m}_stat", "label": stat_lbls[m], "type": "number"}
            if over_m:
                c_st["overtitle"] = over_m
            cols.append(c_st)
            if opts.bayesFactorReport:
                c_bf: dict[str, Any] = {"key": f"{m}_bf", "label": bf_lbl, "type": "number"}
                if over_m:
                    c_bf["overtitle"] = over_m
                cols.append(c_bf)
            if opts.supportCorrelationFlagged:
                c_fl: dict[str, Any] = {"key": f"{m}_flag", "label": "", "type": "string"}
                if over_m:
                    c_fl["overtitle"] = over_m
                cols.append(c_fl)
            if opts.posteriorMedian:
                c_md: dict[str, Any] = {"key": f"{m}_med", "label": "Posterior Median", "type": "number"}
                if over_m:
                    c_md["overtitle"] = over_m
                cols.append(c_md)
            if opts.ci:
                c_lo: dict[str, Any] = {"key": f"{m}_lower", "label": f"Lower {ci_pct}% CI", "type": "number"}
                c_hi: dict[str, Any] = {"key": f"{m}_upper", "label": f"Upper {ci_pct}% CI", "type": "number"}
                if over_m:
                    c_lo["overtitle"] = over_m
                    c_hi["overtitle"] = over_m
                cols.extend([c_lo, c_hi])

        rows: list[dict[str, Any]] = []
        for i in range(p_len - 1):
            for j in range(i + 1, p_len):
                key = f"{i}:{j}"
                rec_eval = eval_res[key]
                row: dict[str, Any] = {
                    "variable1": disp_vars[i],
                    "separator": "-",
                    "variable2": disp_vars[j],
                }
                if opts.sampleSize:
                    row["n"] = int(core["pairs"][key]["n"])
                for m in methods:
                    res_m = rec_eval.get(m)
                    row[f"{m}_stat"] = float(res_m["stat"]) if res_m is not None else float("nan")
                    if opts.bayesFactorReport:
                        row[f"{m}_bf"] = _format_bf(res_m["bf10"], res_m["log_bf10"], opts.bayesFactorType) if res_m is not None else float("nan")
                    if opts.supportCorrelationFlagged:
                        row[f"{m}_flag"] = _support_flag(res_m["bf10"]) if res_m is not None else ""
                    if opts.posteriorMedian:
                        row[f"{m}_med"] = float(res_m["post_median"]) if res_m is not None else float("nan")
                    if opts.ci:
                        row[f"{m}_lower"] = float(res_m["ci_lower"]) if res_m is not None else float("nan")
                        row[f"{m}_upper"] = float(res_m["ci_upper"]) if res_m is not None else float("nan")
                rows.append(row)
        report.table("corBayesTable", "Bayesian Correlation Pairs", columns=cols, rows=rows, footnotes=fns)
    else:
        cols = [
            {"key": "variable", "label": "Variable", "type": "string"},
            {"key": "itemColumn", "label": "", "type": "string"},
        ] + [
            {"key": f"v{j + 1}", "label": disp_vars[j], "type": "number"}
            for j in range(p_len)
        ]
        rows = []
        for i in range(p_len):
            sub_items: list[str] = []
            if opts.sampleSize:
                sub_items.append("n")
            for m in methods:
                sub_items.append(stat_lbls[m])
                if opts.bayesFactorReport:
                    sub_items.append(f"{method_lbls[m]} {bf_lbl}")
                if opts.posteriorMedian:
                    sub_items.append(f"{method_lbls[m]} Posterior median")
                if opts.ci:
                    sub_items.append(f"{method_lbls[m]} Upper {ci_pct}% CI")
                    sub_items.append(f"{method_lbls[m]} Lower {ci_pct}% CI")

            for s_idx, item_lbl in enumerate(sub_items):
                row = {
                    "variable": f"{i + 1}. {disp_vars[i]}" if s_idx == 0 else "",
                    "itemColumn": item_lbl,
                }
                for j in range(p_len):
                    ck = f"v{j + 1}"
                    if j <= i:
                        row[ck] = "\u2014" if j == i else None
                        continue
                    key = f"{i}:{j}"
                    if item_lbl == "n":
                        row[ck] = int(core["pairs"][key]["n"])
                        continue
                    val_out = float("nan")
                    for m in methods:
                        res_m = eval_res[key].get(m)
                        if res_m is None:
                            continue
                        if item_lbl == stat_lbls[m]:
                            val_out = float(res_m["stat"])
                            break
                        if item_lbl == f"{method_lbls[m]} {bf_lbl}":
                            val_out = _format_bf(res_m["bf10"], res_m["log_bf10"], opts.bayesFactorType)
                            break
                        if item_lbl == f"{method_lbls[m]} Posterior median":
                            val_out = float(res_m["post_median"])
                            break
                        if item_lbl == f"{method_lbls[m]} Upper {ci_pct}% CI":
                            val_out = float(res_m["ci_upper"])
                            break
                        if item_lbl == f"{method_lbls[m]} Lower {ci_pct}% CI":
                            val_out = float(res_m["ci_lower"])
                            break
                    row[ck] = val_out
                rows.append(row)
        report.table("corBayesTable", "Bayesian Correlation Table", columns=cols, rows=rows, footnotes=fns)

    # Optional Bayesian Linearity Test (Quadratic vs Linear BAS comparison matching R poly(x, 2))
    if opts.linearityTest:
        cols_cc = core.get("cols_cc", core["cols"])
        lin_rows: list[dict[str, Any]] = []
        for j in range(1, p_len):
            for i in range(j):
                xv = np.asarray(cols_cc[vars_list[i]], dtype=np.float64)
                yv = np.asarray(cols_cc[vars_list[j]], dtype=np.float64)
                ok_lin = np.isfinite(xv) & np.isfinite(yv)
                xv, yv = xv[ok_lin], yv[ok_lin]
                if len(xv) < 5 or float(np.std(xv, ddof=1)) <= 0.0:
                    continue
                xc = xv - float(np.mean(xv))
                X_mat = np.column_stack([np.ones_like(xc), xc, xc * xc])
                Q_poly, _ = np.linalg.qr(X_mat)
                p1 = Q_poly[:, 1]
                p2 = Q_poly[:, 2]
                try:
                    bres = jb.bas_lm(
                        yv.tolist(),
                        [p1.tolist(), p2.tolist()],
                        names=["p1", "p2"],
                        prior="jzs",
                        rscale=0.354,
                        model_prior="beta-binomial",
                        include_always=[0],
                    )
                    lm_q = next((m["log_marg"] for m in bres["models"] if sorted(m["predictors"]) == [0, 1]), None)
                    lm_l = next((m["log_marg"] for m in bres["models"] if m["predictors"] == [0]), None)
                    if lm_q is not None and lm_l is not None:
                        lbf = lm_q - lm_l
                        bf_q = math.exp(min(max(lbf, -700.0), 700.0))
                        val = _format_bf(bf_q, lbf, opts.bayesFactorType)
                    else:
                        val = float("nan")
                except Exception:
                    val = float("nan")
                lin_rows.append(
                    {"pair": f"{disp_vars[j]} - {disp_vars[i]}", "bf_quad": val}
                )
        if lin_rows:
            report.table(
                "linearityTable",
                "Linearity Test",
                columns=[
                    {"key": "pair", "label": "Pair", "type": "string"},
                    {"key": "bf_quad", "label": f"Quadratic vs. Linear ({bf_lbl})", "type": "number"},
                ],
                rows=lin_rows,
            )

    # Matrix Plot
    pw_w = max(opts.plotWidth, 320)
    pw_h = max(opts.plotHeight, 240)
    if opts.matrixPlot:
        m_first = methods[0]
        use_ranks = not opts.pearson
        lower_panels: dict[tuple[int, int], Any] = {}
        if opts.matrixPlotPosterior:
            for i in range(1, min(p_len, 6)):
                for j in range(i):
                    key = f"{j}:{i}"
                    bf_m = eval_res[key].get(m_first)
                    rec_m = core["pairs"][key]
                    if bf_m is not None and rec_m["n"] >= 3:
                        pld_m = _bcor_post_curve_step(
                            stat_v=float(bf_m["stat"]),
                            n=int(rec_m["n"]),
                            method=m_first,
                            log_bf10=float(bf_m["log_bf10"]),
                            bf10=float(bf_m["bf10"]),
                            prior_width=prior_w,
                            alternative=opts.alternative,
                        )
                        if pld_m is not None:
                            lower_panels[(i, j)] = jg.prior_and_posterior(
                                pld_m["x"],
                                pld_m["prior"],
                                pld_m["posterior"],
                                bf10=float(bf_m["bf10"]),
                                log_bf10=float(bf_m["log_bf10"]),
                                median=float(bf_m["post_median"]),
                                ci_lower=float(bf_m["ci_lower"]),
                                ci_upper=float(bf_m["ci_upper"]),
                                ci_level=opts.ciLevel,
                                prior_at_zero=float(pld_m["prior0"]),
                                posterior_at_zero=float(pld_m["post0"]),
                                parameter_label=stat_lbls[m_first],
                                hypothesis=_alt_to_rs(opts.alternative),
                                bf_type=opts.bayesFactorType,
                                show_pizza=False,
                                show_savage_dickey=False,
                                show_cri=False,
                                width=145,
                                height=145,
                            )
        grid_mp = correlation_matrix_grid(
            [core["cols"][v] for v in vars_list],
            disp_vars,
            show_density=opts.matrixPlotDensity,
            use_ranks=use_ranks,
            lower_panels=lower_panels,
            scatter_upper=True,
        )
        if grid_mp is not None:
            report.plot("matrixPlot", "Correlation Matrix Plot", grid_mp, width=480, height=440)

    # Pair-level Plots
    if opts.scatterPlot or opts.priorPosteriorPlot or opts.bfRobustnessPlot or opts.bfSequentialPlot:
        pair_items = list(opts.variablePairs)
        if not pair_items and p_len == 2:
            pair_items = [(vars_list[0], vars_list[1])]

        alt_hyp = _alt_to_rs(opts.alternative)
        pm = opts.pairsMethod
        use_ranks_pair = not opts.pearson
        for pk, (v1, v2) in enumerate(pair_items, start=1):
            if v1 not in vars_list or v2 not in vars_list or v1 == v2:
                continue
            i_idx = vars_list.index(v1)
            j_idx = vars_list.index(v2)
            a, b = (i_idx, j_idx) if i_idx < j_idx else (j_idx, i_idx)
            key = f"{a}:{b}"
            rec_pair = core["pairs"][key]
            va_p, vb_p = (vars_list[b], vars_list[a]) if vars_list[a] > vars_list[b] else (vars_list[a], vars_list[b])
            xc_p, yc_p = rec_pair["x_canon"], rec_pair["y_canon"]
            xv, yv = rec_pair["x"], rec_pair["y"]

            bf_obj = eval_res[key].get(pm)
            if bf_obj is None:
                _, _, _, bf_obj = _eval_pair_method(va_p, vb_p, pm)

            pair_lbl = f"{disp_map[v1]} - {disp_map[v2]}"
            if opts.scatterPlot and len(xv) >= 1:
                x_raw = np.asarray(df_sub.get_column(vars_list[a]).cast(pl.Float64).to_numpy(), dtype=np.float64)
                y_raw = np.asarray(df_sub.get_column(vars_list[b]).cast(pl.Float64).to_numpy(), dtype=np.float64)
                ok = np.isfinite(x_raw) & np.isfinite(y_raw)
                xp, yp = x_raw[ok], y_raw[ok]
                xlbl, ylbl = disp_vars[a], disp_vars[b]
                if use_ranks_pair and len(xp) > 0:
                    xp = stats.rankdata(xp, method="average")
                    yp = stats.rankdata(yp, method="average")
                    xlbl = f"Ranks of {xlbl}"
                    ylbl = f"Ranks of {ylbl}"
                st_txt: str | None = None
                if opts.scatterPlotAdditionalInfo and bf_obj is not None:
                    bf_show = _format_bf(bf_obj["bf10"], bf_obj["log_bf10"], opts.bayesFactorType)
                    st_txt = f"{stat_lbls[pm]} = {bf_obj['stat']:.3f}, {bf_lbl} = {bf_show:.3f}"
                sp = scatter_with_fit(
                    xp,
                    yp,
                    row_ids=rids[ok],
                    x_label=xlbl,
                    y_label=ylbl,
                    regression_type="linear",
                    show_ci=not use_ranks_pair,
                    stat_text=st_txt,
                    width=460,
                    height=340,
                )
                report.plot(f"scatterPair_{pk}", f"Scatterplot: {pair_lbl}", sp, width=460, height=340)

            if bf_obj is not None and (opts.priorPosteriorPlot or opts.bfRobustnessPlot or opts.bfSequentialPlot):
                if opts.priorPosteriorPlot:
                    pld = _bcor_post_curve_step(
                        stat_v=float(bf_obj["stat"]),
                        n=len(xc_p),
                        method=pm,
                        log_bf10=float(bf_obj["log_bf10"]),
                        bf10=float(bf_obj["bf10"]),
                        prior_width=prior_w,
                        alternative=opts.alternative,
                    )
                    pp_plt = jg.prior_and_posterior(
                        pld["x"],
                        pld["prior"],
                        pld["posterior"],
                        bf10=float(bf_obj["bf10"]),
                        log_bf10=float(bf_obj["log_bf10"]),
                        median=float(bf_obj["post_median"]),
                        ci_lower=float(bf_obj["ci_lower"]),
                        ci_upper=float(bf_obj["ci_upper"]),
                        ci_level=opts.ciLevel,
                        prior_at_zero=float(pld["prior0"]),
                        posterior_at_zero=float(pld["post0"]),
                        parameter_label=stat_lbls[pm],
                        hypothesis=alt_hyp,
                        bf_type=opts.bayesFactorType,
                        show_pizza=opts.priorPosteriorPlotAdditionalTestingInfo,
                        show_savage_dickey=opts.priorPosteriorPlotAdditionalTestingInfo,
                        show_cri=opts.priorPosteriorPlotAdditionalEstimationInfo,
                        width=480,
                        height=300,
                    )
                    report.plot(f"priorPost_{pk}", f"Prior and Posterior: {pair_lbl}", pp_plt, width=480, height=300)

                if opts.bfRobustnessPlot:
                    rld = _compute_bcor_rob(
                        x=xc_p,
                        y=yc_p,
                        stat_v=float(bf_obj["stat"]),
                        n=len(xc_p),
                        method=pm,
                        alternative=opts.alternative,
                        set_seed=opts.setSeed,
                        seed=opts.seed,
                    )
                    rob_plt = jg.bf_robustness(
                        rld["rscale"],
                        rld["bf10"],
                        user_rscale=prior_w,
                        user_bf10=float(bf_obj["bf10"]),
                        user_log_bf10=float(bf_obj["log_bf10"]),
                        hypothesis=alt_hyp,
                        bf_type=opts.bayesFactorType,
                        show_max_bf=opts.bfRobustnessPlotAdditionalInfo,
                        show_pizza=opts.bfRobustnessPlotAdditionalInfo,
                        width=480,
                        height=320,
                    )
                    report.plot(f"bfRob_{pk}", f"BF Robustness: {pair_lbl}", rob_plt, width=480, height=320)

                if opts.bfSequentialPlot:
                    sld = _compute_bcor_seq(
                        x=xc_p,
                        y=yc_p,
                        method=pm,
                        prior_width=prior_w,
                        alternative=opts.alternative,
                        set_seed=opts.setSeed,
                        seed=opts.seed,
                    )
                    if sld is not None:
                        seq_plt = jg.bf_sequential(
                            sld["n"],
                            sld["bf10"],
                            hypothesis=alt_hyp,
                            bf_type=opts.bayesFactorType,
                            show_pizza=opts.bfSequentialPlotAdditionalInfo,
                            width=480,
                            height=320,
                        )
                        report.plot(f"bfSeq_{pk}", f"BF Sequential: {pair_lbl}", seq_plt, width=480, height=320)

    return report
