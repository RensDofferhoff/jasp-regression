"""Bayesian Correlation (Pearson, Kendall, Spearman Bayes factors, Credible Intervals, Plots)."""

from __future__ import annotations

import math
import secrets
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator
from scipy import special, stats

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg

from ._common import (
    extract_df_with_row_ids,
    safe_scale_vec,
    safe_std,
    scatter_with_fit,
)


def _jb() -> Any:
    return jbayes.import_jaspbayes("Bayesian Correlation")


class CorrelationBayesianOptions(jasp.OptionsModel):
    variables: jasp.QmlVars = jasp.Vars(min_numeric_levels=2)
    pearson: jasp.QmlBool = True
    spearman: jasp.QmlBool = False
    kendall: jasp.QmlBool = False
    pairwiseDisplay: jasp.QmlBool = True
    bayesFactorReport: jasp.QmlBool = True
    supportCorrelationFlagged: jasp.QmlBool = False
    sampleSize: jasp.QmlBool = False
    posteriorMedian: jasp.QmlBool = False
    ci: jasp.QmlBool = False
    ciLevel: jasp.QmlCI = 0.95
    linearityTest: jasp.QmlBool = False
    alternative: Literal["twoSided", "greater", "less"] = "twoSided"
    matrixPlot: jasp.QmlBool = False
    matrixPlotDensity: jasp.QmlBool = False
    matrixPlotPosterior: jasp.QmlBool = False
    priorWidth: jasp.QmlFormula = 1.0
    variablePairs: jasp.QmlPairs = Field(default_factory=list)
    pairsMethod: Literal["pearson", "spearman", "kendall"] = "pearson"
    scatterPlot: jasp.QmlBool = False
    scatterPlotAdditionalInfo: jasp.QmlBool = False
    priorPosteriorPlot: jasp.QmlBool = False
    priorPosteriorPlotAdditionalEstimationInfo: jasp.QmlBool = False
    priorPosteriorPlotAdditionalTestingInfo: jasp.QmlBool = False
    bfRobustnessPlot: jasp.QmlBool = False
    bfRobustnessPlotAdditionalInfo: jasp.QmlBool = False
    bfSequentialPlot: jasp.QmlBool = False
    bfSequentialPlotAdditionalInfo: jasp.QmlBool = False
    naAction: Literal["pairwise", "listwise"] = "pairwise"
    bayesFactorType: Literal["BF10", "BF01", "LogBF10"] = "BF10"
    setSeed: jasp.QmlBool = False
    seed: jasp.QmlInt = 1
    plotWidth: jasp.QmlInt = 480
    plotHeight: jasp.QmlInt = 320

    @field_validator("priorWidth", mode="after")
    @classmethod
    def _clamp_prior_width(cls, v: float) -> float:
        return max(0.003, float(v))


def _alt_to_rs(alt: Literal["twoSided", "greater", "less"]) -> str:
    return jbayes.normalize_hypothesis(alt)


def _bf_header_label(bf_type: str) -> str:
    if bf_type == "LogBF10":
        return "Log(BF\u2081\u2080)"
    return jbayes.bf_header(bf_type)


def _format_bf(bf10: float, log_bf10: float, bf_type: str) -> float:
    return jbayes.recode_bf(bf10, bf_type, log_bf10=log_bf10)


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
    if n >= 3 and safe_std(xv, ddof=1) > 0.0 and safe_std(yv, ddof=1) > 0.0:
        ux, _, _ = safe_scale_vec(xv)
        uy, _, _ = safe_scale_vec(yv)
        try:
            jb = _jb()
            if method == "pearson":
                base = jb.pearson_bf(ux.tolist(), uy.tolist(), kappa=prior_width, alternative="two-sided", ci_level=0.95)
            elif method == "kendall":
                base = jb.kendall_bf(ux.tolist(), uy.tolist(), kappa=prior_width, alternative="two-sided", ci_level=0.95)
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
        jb = _jb()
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
    if n >= 3 and safe_std(xv, ddof=1) > 0.0 and safe_std(yv, ddof=1) > 0.0:
        ux, _, _ = safe_scale_vec(xv)
        uy, _, _ = safe_scale_vec(yv)
        try:
            res = _jb().spearman_bf(
                ux.tolist(),
                uy.tolist(),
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
    return jbayes.make_correlation_kappa_grid(n_k)


@jasp.step(cache="auto")
def _bcor_rob_det_step(
    stat_v: float,
    n: int,
    method: str,
    alternative: Literal["twoSided", "greater", "less"],
) -> dict[str, Any]:
    """Parallel Rust BF robustness curve for Pearson/Kendall (no seed, decoupled from post/seq)."""
    alt_rs = _alt_to_rs(alternative)
    kappas = _make_rob_kappas(50)
    grid_inner = kappas[2:].tolist()
    jb = _jb()
    batch_fn = jb.pearson_robustness_curve if method == "pearson" else jb.kendall_robustness_curve
    res = batch_fn(stat_v, n, grid_inner, alternative=alt_rs)
    bfs_r = [1.0, 1.0] + [float(v) if math.isfinite(float(v)) else 1.0 for v in res["bf10"]]
    lbfs_r = [0.0, 0.0] + [float(v) if math.isfinite(float(v)) else 0.0 for v in res["log_bf10"]]
    return {"rscale": kappas.tolist(), "bf10": bfs_r, "log_bf10": lbfs_r}


def _bcor_rob_spearman_impl(
    x: np.ndarray,
    y: np.ndarray,
    alternative: Literal["twoSided", "greater", "less"],
    seed_val: int,
) -> dict[str, Any]:
    alt_rs = _alt_to_rs(alternative)
    kappas = _make_rob_kappas(15)
    x_list = x.tolist()
    y_list = y.tolist()
    jb = _jb()
    rob = jbayes.run_robustness_bf(
        kappas,
        lambda kp: jb.spearman_bf(
            x_list,
            y_list,
            kappa=float(kp),
            alternative=alt_rs,
            n_samples=400,
            n_chains=2,
            ci_level=0.95,
            seed=int(seed_val),
        ),
        pad_initial_unit=2,
        check_every=1,
        on_error_bf=1.0,
    )
    return rob.to_dict("rscale")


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
    """Parallel Rust BF sequential curve for Pearson/Kendall (no seed, decoupled from post/rob)."""
    n = len(x)
    if n < 3:
        return None
    alt_rs = _alt_to_rs(alternative)
    checkpoints = jbayes.sequential_checkpoints(
        n, min_n=3, max_points=250 if n <= 250 else 148, dense_prefix=28
    )
    jb = _jb()
    batch_fn = jb.pearson_sequential if method == "pearson" else jb.kendall_sequential
    res = batch_fn(
        x.tolist(),
        y.tolist(),
        kappa=float(prior_width),
        alternative=alt_rs,
        checkpoints=checkpoints,
    )
    seq_ns = [1, 2] + [int(v) for v in res["n"]]
    seq_bfs = [1.0, 1.0] + [
        float(v) if (math.isfinite(float(v)) and float(v) > 0.0) else 1.0 for v in res["bf10"]
    ]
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

    def _eval_prefix(m_n: int) -> dict[str, Any] | None:
        xs, ys = x[:m_n], y[:m_n]
        if safe_std(xs, ddof=1) <= 0.0 or safe_std(ys, ddof=1) <= 0.0:
            return None
        ux, _, _ = safe_scale_vec(xs)
        uy, _, _ = safe_scale_vec(ys)
        return _jb().spearman_bf(
            ux.tolist(),
            uy.tolist(),
            kappa=prior_width,
            alternative=alt_rs,
            n_samples=500,
            n_chains=2,
            ci_level=0.95,
            seed=int(seed_val),
        )

    seq = jbayes.run_sequential_bf(
        n,
        _eval_prefix,
        min_n=4,
        max_points=35,
        dense_prefix=0,
        pad_prefix_bf=1.0,
        check_every=1,
        on_error_bf=1.0,
    )
    return {"n": seq.n, "bf10": seq.bf10} if len(seq.n) >= 3 else None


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


_LOG10_SUPERSCRIPT_EXPR = (
    "'10' + replace(replace(replace(replace(replace(replace(replace(replace("
    "replace(replace(replace(format(round(log(datum.value) / LN10), 'd'), "
    "/-/g, '\u207b'), /0/g, '\u2070'), /1/g, '\u00b9'), /2/g, '\u00b2'), "
    "/3/g, '\u00b3'), /4/g, '\u2074'), /5/g, '\u2075'), /6/g, '\u2076'), "
    "/7/g, '\u2077'), /8/g, '\u2078'), /9/g, '\u2079')"
)

_BCOR_METHOD_CURVE_LABELS: dict[str, str] = {
    "pearson": "Pearson's \u03c1",
    "spearman": "Spearman's \u03c1",
    "kendall": "Kendall's \u03c4",
}


def _build_bcor_matrix_plot(
    columns: list[np.ndarray],
    var_labels: list[str],
    *,
    show_density: bool,
    use_ranks: bool,
    lower_curves: dict[tuple[int, int], list[dict[str, Any]]],
    curve_domain: list[str],
    dash_range: list[list[int]],
    x_domain: tuple[float, float],
    bottom_x_title: str,
    cell_size: int = 145,
    max_vars: int = 6,
) -> alt.VConcatChart | None:
    """Build JASP's Bayesian Correlation NxN matrix grid with row/col labels, multi-method
    lower-triangle posteriors, and at most ONE combined color+strokeDash legend."""
    p = len(columns)
    if p < 2:
        return None
    eff_p = min(p, max(2, int(max_vars)))
    base_labels = [jg.decode_label(str(lbl)) for lbl in var_labels[:eff_p]]
    labels = [f"Ranks of {lbl}" for lbl in base_labels] if use_ranks else base_labels

    def _hist_cell(vals_raw: np.ndarray, top_lbl: str | None, row_lbl: str | None) -> alt.LayerChart | alt.Chart:
        vals = np.asarray(vals_raw, dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if use_ranks and len(vals) > 0:
            vals = stats.rankdata(vals, method="average")
        title_kw: dict[str, Any] = {}
        if top_lbl is not None:
            title_kw["title"] = alt.TitleParams(text=top_lbl, anchor="middle")
        if not show_density or len(vals) < 3 or float(np.ptp(vals)) <= 0.0:
            if row_lbl is not None and top_lbl is None:
                title_kw["title"] = alt.TitleParams(text=row_lbl, orient="left", anchor="middle")
            return (
                alt.Chart(pl.DataFrame([{"lbl": ""}]))
                .mark_text()
                .encode(text="lbl:N")
                .properties(width=cell_size, height=cell_size, **title_kw)
            )
        sd_v = safe_std(vals, ddof=1)
        if math.isfinite(sd_v) and sd_v > 0.0:
            edges = jg.histogram_bin_edges(vals, bin_width_type="sturges")[0]
        else:
            edges = np.linspace(float(vals.min()), float(vals.max()), 11)
        counts, bin_edges = np.histogram(vals, bins=edges, density=True)
        hist_df = pl.DataFrame(
            {
                "bin_start": bin_edges[:-1].tolist(),
                "bin_end": bin_edges[1:].tolist(),
                "y": counts.tolist(),
            }
        )
        y_ax = alt.Axis(title=[row_lbl, "Density"]) if row_lbl is not None else alt.Axis(title=None)
        x_ax = alt.Axis(title=None)
        bar_layer = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.82, strokeWidth=0.6, clip=True)
            .encode(
                x=alt.X("bin_start:Q", bin=alt.BinParams(binned=True), axis=x_ax),
                x2="bin_end:Q",
                y=alt.Y("y:Q", axis=y_ax),
                tooltip=[
                    alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                    alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                    alt.Tooltip("y:Q", format=".4f", title="Density"),
                ],
            )
        )
        sub_layers: list[alt.Chart] = [bar_layer]
        try:
            kde = stats.gaussian_kde(vals)
            gx = np.linspace(float(vals.min()), float(vals.max()), 160)
            gy = kde(gx)
            kde_df = pl.DataFrame({"x": gx.tolist(), "y": gy.tolist()})
            sub_layers.append(
                alt.Chart(kde_df)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(
                    x=alt.X("x:Q", axis=x_ax),
                    y=alt.Y("y:Q", axis=y_ax),
                    tooltip=[
                        alt.Tooltip("x:Q", format=".3f", title="Value"),
                        alt.Tooltip("y:Q", format=".4f", title="Density"),
                    ],
                )
            )
        except Exception:
            pass
        return alt.layer(*sub_layers).properties(width=cell_size, height=cell_size, **title_kw)

    def _scatter_cell(
        xv_raw: np.ndarray,
        yv_raw: np.ndarray,
        top_lbl: str | None,
    ) -> alt.LayerChart | alt.Chart:
        xv = np.asarray(xv_raw, dtype=np.float64)
        yv = np.asarray(yv_raw, dtype=np.float64)
        ok = np.isfinite(xv) & np.isfinite(yv)
        xc, yc = xv[ok], yv[ok]
        title_kw: dict[str, Any] = {}
        if top_lbl is not None:
            title_kw["title"] = alt.TitleParams(text=top_lbl, anchor="middle")
        if len(xc) < 3:
            return (
                alt.Chart(pl.DataFrame([{"lbl": "n < 3"}]))
                .mark_text()
                .encode(text="lbl:N")
                .properties(width=cell_size, height=cell_size, **title_kw)
            )
        if use_ranks:
            xc = stats.rankdata(xc, method="average")
            yc = stats.rankdata(yc, method="average")
        pt_df = pl.DataFrame({"x": xc.tolist(), "y": yc.tolist()})
        x_e = alt.X("x:Q", title=None, scale=alt.Scale(zero=False))
        y_e = alt.Y("y:Q", title=None, scale=alt.Scale(zero=False))
        sub_layers: list[alt.Chart] = [
            alt.Chart(pt_df).mark_circle(size=22, opacity=0.6, clip=True).encode(x=x_e, y=y_e)
        ]
        if float(np.ptp(xc)) > 0.0:
            ux, mx, sx = safe_scale_vec(xc)
            uy, my, sy = safe_scale_vec(yc)
            if sx > 0.0:
                sxx = float(np.dot(ux, ux))
                slope_s = float(np.dot(ux, uy)) / sxx if sxx > 0.0 else 0.0
                gx = [float(xc.min()), float(xc.max())]
                gy = [
                    my + sy * slope_s * ((gx[0] - mx) / sx),
                    my + sy * slope_s * ((gx[1] - mx) / sx),
                ]
                sub_layers.append(
                    alt.Chart(pl.DataFrame({"x": gx, "y": gy}))
                    .mark_line(strokeWidth=1.5, clip=True)
                    .encode(x=x_e, y=y_e)
                )
        return alt.layer(*sub_layers).properties(width=cell_size, height=cell_size, **title_kw)

    def _post_cell(
        rows_c: list[dict[str, Any]] | None,
        row_lbl: str | None,
        show_x_title: bool,
    ) -> alt.LayerChart | alt.Chart:
        if not rows_c:
            title_kw: dict[str, Any] = {}
            if row_lbl is not None:
                title_kw["title"] = alt.TitleParams(text=row_lbl, orient="left", anchor="middle")
            return (
                alt.Chart(pl.DataFrame([{"lbl": ""}]))
                .mark_text()
                .encode(text="lbl:N")
                .properties(width=cell_size, height=cell_size, **title_kw)
            )
        cdf = pl.DataFrame(rows_c)
        max_d = float(cdf.get_column("density").max() or 1.0)
        if not math.isfinite(max_d) or max_d <= 0.0:
            max_d = 1.0
        y_top = max_d * 1.1
        y_ax = alt.Axis(title=[row_lbl, "Density"]) if row_lbl is not None else alt.Axis(title=None)
        line = (
            alt.Chart(cdf)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(
                x=alt.X(
                    "x:Q",
                    title=bottom_x_title if show_x_title else None,
                    scale=alt.Scale(domain=[float(x_domain[0]), float(x_domain[1])]),
                ),
                y=alt.Y("density:Q", axis=y_ax, scale=alt.Scale(domain=[0.0, y_top])),
                color=alt.Color(
                    "curve:N",
                    title=None,
                    sort=curve_domain,
                    scale=alt.Scale(domain=curve_domain),
                ),
                strokeDash=alt.StrokeDash(
                    "curve:N",
                    title=None,
                    sort=curve_domain,
                    scale=alt.Scale(domain=curve_domain, range=dash_range),
                ),
                tooltip=[
                    alt.Tooltip("curve:N", title="Curve"),
                    alt.Tooltip("x:Q", format=".3f", title="Correlation"),
                    alt.Tooltip("density:Q", format=".4f", title="Density"),
                ],
            )
        )
        return alt.layer(line).properties(width=cell_size, height=cell_size)

    has_post_curves = any(bool(v) for v in lower_curves.values())
    vrows: list[alt.HConcatChart] = []
    for i in range(eff_p):
        hcells: list[alt.TopLevelMixin] = []
        for j in range(eff_p):
            top_lbl = labels[j] if i == 0 else None
            row_lbl = labels[i] if j == 0 else None
            if i == j:
                hcells.append(_hist_cell(columns[i], top_lbl=top_lbl, row_lbl=row_lbl))
            elif i < j:
                hcells.append(_scatter_cell(columns[j], columns[i], top_lbl=top_lbl))
            else:
                hcells.append(
                    _post_cell(
                        lower_curves.get((i, j)),
                        row_lbl=row_lbl,
                        show_x_title=(i == eff_p - 1),
                    )
                )
        vrows.append(alt.hconcat(*hcells, spacing=6))

    grid = alt.vconcat(*vrows, spacing=6)
    if has_post_curves:
        return grid.resolve_scale(
            x="independent", y="independent", color="shared", strokeDash="shared"
        ).resolve_legend(color="shared", strokeDash="shared")
    return grid.resolve_scale(x="independent", y="independent")


def _build_bcor_robustness_plot(
    kappas: list[float] | np.ndarray,
    bf10: list[float] | np.ndarray,
    *,
    log_bf10: list[float] | np.ndarray | None = None,
    user_kappa: float = 1.0,
    user_bf10: float | None = None,
    user_log_bf10: float | None = None,
    hypothesis: jg.Hypothesis = "two-sided",
    bf_type: jg.BFType = "BF10",
    show_evidence_bands: bool = True,
    show_max_bf: bool = True,
    show_pizza: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.VConcatChart:
    """Stretched-beta prior width \u03ba BF robustness plot for Bayesian Correlation.

    Uses correlation-specific stretched-beta width \u03ba labels, exact (un-snapped) User prior
    and Wide (\u03ba = 1.5) / Ultrawide (\u03ba = 2) presets without duplicate overlap, and uniform
    power-of-10 log y-axis tick formatting.
    """
    k_arr = np.asarray(kappas, dtype=np.float64)
    bf_arr = np.asarray(bf10, dtype=np.float64)
    if log_bf10 is not None:
        log_arr = np.asarray(log_bf10, dtype=np.float64)
    else:
        log_arr = np.log(np.maximum(bf_arr, 1e-300))

    order = np.argsort(k_arr)
    k_arr = k_arr[order]
    bf_arr = bf_arr[order]
    log_arr = log_arr[order]

    # Resolve exact user BF/log-BF and splice exact user_kappa into the curve to avoid 1.019 snapping.
    uk = float(user_kappa)
    if user_log_bf10 is not None and math.isfinite(float(user_log_bf10)):
        u_lbf = float(user_log_bf10)
    elif user_bf10 is not None and math.isfinite(float(user_bf10)) and float(user_bf10) > 0.0:
        u_lbf = math.log(float(user_bf10))
    else:
        u_lbf = float(np.interp(uk, k_arr, log_arr))
    if user_bf10 is not None and math.isfinite(float(user_bf10)):
        u_bf = float(user_bf10)
    else:
        u_bf = math.exp(min(max(u_lbf, -745.0), 709.0))

    if k_arr.size == 0 or float(np.min(np.abs(k_arr - uk))) > 1e-9:
        k_arr = np.append(k_arr, uk)
        bf_arr = np.append(bf_arr, u_bf)
        log_arr = np.append(log_arr, u_lbf)
        ord2 = np.argsort(k_arr)
        k_arr = k_arr[ord2]
        bf_arr = bf_arr[ord2]
        log_arr = log_arr[ord2]

    plot_bf_type: jg.BFType = bf_type
    y_vals = [
        jg.bf_display_value(float(bf_arr[i]), plot_bf_type, log_bf10=float(log_arr[i]))
        for i in range(len(k_arr))
    ]
    if plot_bf_type != "LogBF10" and any((not math.isfinite(y)) or y <= 0.0 for y in y_vals):
        plot_bf_type = "LogBF10"
        y_vals = [float(v) for v in log_arr]

    y_title = jg.bf_symbol(plot_bf_type, hypothesis)
    x_max_dom = max(2.0, float(k_arr.max()))

    if plot_bf_type == "LogBF10":
        y_scale = alt.Scale(type="linear")
        y_axis = alt.Axis(title=y_title)
        y_band_min = min(min(y_vals), 0.0)
        y_band_max = max(max(y_vals), 0.0)
    else:
        fin_pos = [v for v in y_vals if math.isfinite(v) and v > 0.0]
        y_lo = min(min(fin_pos) if fin_pos else 1.0, 1.0)
        y_hi = max(max(fin_pos) if fin_pos else 1.0, 1.0)
        exp_lo = math.floor(math.log10(max(y_lo, 1e-300)))
        exp_hi = math.ceil(math.log10(max(y_hi, 1e-300)))
        if exp_lo == exp_hi:
            exp_lo -= 1
            exp_hi += 1
        n_dec = exp_hi - exp_lo
        step = 1 if n_dec <= 5 else (2 if n_dec <= 12 else math.ceil(n_dec / 6))
        e_start = math.floor(exp_lo / step) * step
        e_end = math.ceil(exp_hi / step) * step
        tick_vals = [10.0 ** e for e in range(e_start, e_end + 1, step)]
        y_band_min = 10.0 ** e_start
        y_band_max = 10.0 ** e_end
        y_scale = alt.Scale(type="log", domain=[y_band_min, y_band_max], nice=False, padding=8)
        if max(abs(e_start), abs(e_end)) >= 4:
            y_axis = alt.Axis(title=y_title, values=tick_vals, labelExpr=_LOG10_SUPERSCRIPT_EXPR)
        else:
            y_axis = alt.Axis(title=y_title, values=tick_vals, format="~g")

    def _y_at_kappa(target_k: float) -> float:
        idx_near = int(np.argmin(np.abs(k_arr - target_k)))
        if abs(float(k_arr[idx_near]) - target_k) <= 1e-9:
            return float(y_vals[idx_near])
        lbf_t = float(np.interp(target_k, k_arr, log_arr))
        if plot_bf_type == "LogBF10":
            return lbf_t
        bf_t = math.exp(min(max(lbf_t, -745.0), 709.0))
        return float(jg.bf_display_value(bf_t, plot_bf_type, log_bf10=lbf_t))

    curve_df = pl.DataFrame({"kappa": k_arr.tolist(), "y": y_vals})
    x_enc = alt.X(
        "kappa:Q",
        title="Stretched beta prior width \u03ba",
        scale=alt.Scale(domain=[0.0, x_max_dom], nice=False, padding=10),
    )
    y_enc = alt.Y("y:Q", axis=y_axis, scale=y_scale)

    line = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("kappa:Q", format=".3f", title="\u03ba"),
                alt.Tooltip("y:Q", format=".3g", title=y_title),
            ],
        )
    )

    # Exact correlation presets: User prior, Wide (κ = 1.5), Ultrawide (κ = 2), plus optional Max BF.
    uk_str = f"{uk:.3g}"
    marker_rows: list[dict[str, float | str]] = [
        {"label": f"User prior (\u03ba = {uk_str})", "kappa": uk, "y": _y_at_kappa(uk)}
    ]
    for preset_name, preset_k, preset_k_str in (
        ("Wide", 1.5, "1.5"),
        ("Ultrawide", 2.0, "2"),
    ):
        if preset_k <= x_max_dom + 1e-9 and abs(preset_k - uk) >= 1e-3:
            marker_rows.append(
                {
                    "label": f"{preset_name} (\u03ba = {preset_k_str})",
                    "kappa": preset_k,
                    "y": _y_at_kappa(preset_k),
                }
            )

    if show_max_bf:
        if bf_type == "BF01":
            best_idx = int(np.argmin(log_arr))
            max_sym = jg.bf_symbol("BF01", hypothesis)
        else:
            best_idx = int(np.argmax(log_arr))
            max_sym = jg.bf_symbol("BF10", hypothesis)
        max_k = float(k_arr[best_idx])
        max_y = float(y_vals[best_idx])
        merged = False
        for row in marker_rows:
            if abs(float(row["kappa"]) - max_k) < 1e-3:
                base_lbl = str(row["label"])
                row["label"] = f"{base_lbl.split(' (')[0]} / Max {max_sym} (\u03ba = {max_k:.3g})"
                merged = True
                break
        if not merged:
            marker_rows.append(
                {
                    "label": f"Max {max_sym} (\u03ba = {max_k:.3f})",
                    "kappa": max_k,
                    "y": max_y,
                }
            )

    marker_order = [str(r["label"]) for r in marker_rows]
    markers_df = pl.DataFrame(marker_rows)
    pts = (
        alt.Chart(markers_df)
        .mark_point(filled=True, size=90, clip=True)
        .encode(
            x="kappa:Q",
            y="y:Q",
            color=alt.Color(
                "label:N",
                title="Prior",
                sort=marker_order,
                legend=alt.Legend(labelLimit=260),
            ),
            shape=alt.Shape(
                "label:N",
                title="Prior",
                sort=marker_order,
                legend=alt.Legend(labelLimit=260),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Marker"),
                alt.Tooltip("kappa:Q", format=".3f", title="\u03ba"),
                alt.Tooltip("y:Q", format=".3g", title=y_title),
            ],
        )
    )

    layers: list[alt.Chart] = [line, pts]
    if show_evidence_bands:
        rules_df, labels_df = jg.jeffreys_thresholds_df(
            y_band_min, y_band_max, bf_type=plot_bf_type, hypothesis=hypothesis
        )
        if rules_df.height > 0:
            null_df = rules_df.filter(pl.col("is_null"))
            other_df = rules_df.filter(~pl.col("is_null"))
            if other_df.height > 0:
                layers.insert(
                    0,
                    alt.Chart(other_df)
                    .mark_rule(strokeDash=[3, 3], opacity=0.35, strokeWidth=1.0)
                    .encode(y="y:Q"),
                )
            if null_df.height > 0:
                layers.insert(
                    0,
                    alt.Chart(null_df)
                    .mark_rule(opacity=0.6, strokeWidth=1.2)
                    .encode(y="y:Q"),
                )
        if labels_df.height > 0:
            lbl_df = labels_df.with_columns(pl.lit(float(x_max_dom)).alias("x_edge"))
            layers.append(
                alt.Chart(lbl_df)
                .mark_text(align="right", dx=-4, fontSize=9.5, opacity=0.65)
                .encode(x="x_edge:Q", y="y:Q", text="evidence:N")
            )

    main_chart = alt.layer(*layers).properties(width=width, height=height)
    if not show_pizza:
        return main_chart

    hdr_sym = jg.bf_symbol(bf_type, hypothesis)
    hdr_lines = [
        f"User prior (\u03ba = {uk_str}): {hdr_sym} = {jg.format_bf_text(u_bf, bf_type, log_bf10=u_lbf)}",
        jg.jeffreys_evidence_label(u_bf, hypothesis),
    ]
    text_df = pl.DataFrame([{"line": ln, "row": idx} for idx, ln in enumerate(hdr_lines)])
    summary = (
        alt.Chart(text_df)
        .mark_text(align="left", baseline="middle", fontSize=11)
        .encode(x=alt.value(6), y=alt.Y("row:O", axis=None), text="line:N")
        .properties(width=max(180, width - 190), height=64)
    )
    pizza = jg.bf_pizza(u_bf, hypothesis=hypothesis, size=76)
    header = alt.hconcat(summary, pizza, spacing=12).resolve_scale(color="independent")
    return alt.vconcat(header, main_chart, spacing=6).resolve_scale(
        color="independent", shape="independent"
    )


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
                if len(xv) < 5 or safe_std(xv, ddof=1) <= 0.0 or safe_std(yv, ddof=1) <= 0.0:
                    continue
                ux, _, _ = safe_scale_vec(xv)
                uy, _, _ = safe_scale_vec(yv)
                X_mat = np.column_stack([np.ones_like(ux), ux, ux * ux])
                Q_poly, _ = np.linalg.qr(X_mat)
                p1 = Q_poly[:, 1]
                p2 = Q_poly[:, 2]
                try:
                    bres = _jb().bas_lm(
                        uy.tolist(),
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
        use_ranks = not opts.pearson
        lower_curves: dict[tuple[int, int], list[dict[str, Any]]] = {}
        multi_methods = len(methods) > 1
        if multi_methods:
            curve_domain = [_BCOR_METHOD_CURVE_LABELS[m] for m in methods]
            dash_palette = [[1, 0], [6, 4], [2, 2]]
            dash_range = dash_palette[: len(methods)]
            bottom_x_title = "Correlation"
        else:
            curve_domain = ["Posterior", "Prior"]
            dash_range = [[1, 0], [6, 4]]
            bottom_x_title = stat_lbls[methods[0]]

        x_dom_mat = (
            (0.0, 1.0)
            if opts.alternative == "greater"
            else ((-1.0, 0.0) if opts.alternative == "less" else (-1.0, 1.0))
        )
        if opts.matrixPlotPosterior:
            for i in range(1, min(p_len, 6)):
                for j in range(i):
                    key = f"{j}:{i}"
                    rec_m = core["pairs"][key]
                    if rec_m["n"] < 3:
                        continue
                    cell_rows: list[dict[str, Any]] = []
                    for m in methods:
                        bf_m = eval_res[key].get(m)
                        if bf_m is None:
                            continue
                        pld_m = _bcor_post_curve_step(
                            stat_v=float(bf_m["stat"]),
                            n=int(rec_m["n"]),
                            method=m,
                            log_bf10=float(bf_m["log_bf10"]),
                            bf10=float(bf_m["bf10"]),
                            prior_width=prior_w,
                            alternative=opts.alternative,
                        )
                        if pld_m is None:
                            continue
                        gx = np.asarray(pld_m["x"], dtype=np.float64)
                        po = np.asarray(pld_m["posterior"], dtype=np.float64)
                        if multi_methods:
                            lbl_c = _BCOR_METHOD_CURVE_LABELS[m]
                            for xv_c, dv_c in zip(gx.tolist(), po.tolist()):
                                if math.isfinite(xv_c) and math.isfinite(dv_c):
                                    cell_rows.append({"x": xv_c, "density": dv_c, "curve": lbl_c})
                        else:
                            pr = np.asarray(pld_m["prior"], dtype=np.float64)
                            for xv_c, dv_c in zip(gx.tolist(), po.tolist()):
                                if math.isfinite(xv_c) and math.isfinite(dv_c):
                                    cell_rows.append({"x": xv_c, "density": dv_c, "curve": "Posterior"})
                            for xv_c, dv_c in zip(gx.tolist(), pr.tolist()):
                                if math.isfinite(xv_c) and math.isfinite(dv_c):
                                    cell_rows.append({"x": xv_c, "density": dv_c, "curve": "Prior"})
                    if cell_rows:
                        lower_curves[(i, j)] = cell_rows

        grid_mp = _build_bcor_matrix_plot(
            [core["cols"][v] for v in vars_list],
            disp_vars,
            show_density=opts.matrixPlotDensity,
            use_ranks=use_ranks,
            lower_curves=lower_curves,
            curve_domain=curve_domain,
            dash_range=dash_range,
            x_domain=x_dom_mat,
            bottom_x_title=bottom_x_title,
            cell_size=145,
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
                    rob_plt = _build_bcor_robustness_plot(
                        rld["rscale"],
                        rld["bf10"],
                        log_bf10=rld.get("log_bf10"),
                        user_kappa=prior_w,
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
                        seq_plt = jbayes.build_sequential_chart(
                            sld,
                            hypothesis=alt_hyp,
                            bf_type=opts.bayesFactorType,
                            show_pizza=opts.bfSequentialPlotAdditionalInfo,
                            width=480,
                            height=320,
                        )
                        report.plot(f"bfSeq_{pk}", f"BF Sequential: {pair_lbl}", seq_plt, width=480, height=320)

    return report
