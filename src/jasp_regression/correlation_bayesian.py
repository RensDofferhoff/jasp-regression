"""Bayesian Correlation (Pearson, Kendall, Spearman Bayes factors, Credible Intervals, Plots)."""

from __future__ import annotations

import math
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


@jasp.step(cache="auto")
def _bcor_core_step(
    df_sub: pl.DataFrame,
    vars_list: list[str],
    methods: list[str],
    prior_width: float,
    na_action: Literal["pairwise", "listwise"],
    seed_val: int,
) -> dict[str, Any]:
    arr_raw = {
        v: np.asarray(df_sub.get_column(v).cast(pl.Float64).to_numpy(), dtype=np.float64)
        for v in vars_list
    }
    all_ok = np.ones(df_sub.height, dtype=bool)
    for v in vars_list:
        all_ok &= np.isfinite(arr_raw[v])
    cols_cc = {v: a[all_ok] for v, a in arr_raw.items()}
    arr_map = cols_cc if na_action == "listwise" else arr_raw

    p = len(vars_list)
    pairs: dict[str, Any] = {}
    for i in range(p - 1):
        for j in range(i + 1, p):
            key = f"{i}:{j}"
            x = arr_map[vars_list[i]]
            y = arr_map[vars_list[j]]
            ok = np.isfinite(x) & np.isfinite(y)
            xv = x[ok]
            yv = y[ok]
            n = len(xv)
            m_res: dict[str, Any] = {}
            if n >= 3 and float(np.std(xv, ddof=1)) > 0.0 and float(np.std(yv, ddof=1)) > 0.0:
                for m in methods:
                    jasp.check_cancelled()
                    try:
                        if m == "pearson":
                            m_res[m] = jb.pearson_bf(xv.tolist(), yv.tolist(), kappa=prior_width, alternative="two-sided", ci_level=0.95)
                        elif m == "kendall":
                            m_res[m] = jb.kendall_bf(xv.tolist(), yv.tolist(), kappa=prior_width, alternative="two-sided", ci_level=0.95)
                        else:
                            m_res[m] = jb.spearman_bf(xv.tolist(), yv.tolist(), kappa=prior_width, alternative="two-sided", n_samples=1000, n_chains=4, ci_level=0.95, seed=seed_val)
                    except Exception:
                        m_res[m] = None
            pairs[key] = {"n": n, "x": xv, "y": yv, "methods": m_res}

    return {"pairs": pairs, "cols": arr_map, "cols_cc": cols_cc}


@jasp.step(cache="auto")
def _bcor_eval_step(
    core: dict[str, Any],
    methods: list[str],
    prior_width: float,
    alternative: Literal["twoSided", "greater", "less"],
    ci_level: float,
    seed_val: int,
) -> dict[str, dict[str, Any]]:
    """Cheap recomputation of BF/CI when `alternative` or `ciLevel` toggles."""
    alt_rs = _alt_to_rs(alternative)
    out: dict[str, dict[str, Any]] = {}
    for key, rec in core["pairs"].items():
        out[key] = {}
        xv: np.ndarray = rec["x"]
        yv: np.ndarray = rec["y"]
        n = int(rec["n"])
        for m in methods:
            jasp.check_cancelled()
            base = rec["methods"].get(m)
            if base is None:
                out[key][m] = None
                continue
            if alt_rs == "two-sided" and abs(ci_level - 0.95) < 1e-8:
                out[key][m] = base
                continue
            try:
                if m == "pearson":
                    out[key][m] = jb.pearson_bf_from_stat(float(base["stat"]), n, kappa=prior_width, alternative=alt_rs, ci_level=ci_level)
                elif m == "kendall":
                    out[key][m] = jb.kendall_bf_from_stat(float(base["stat"]), n, kappa=prior_width, alternative=alt_rs, ci_level=ci_level)
                else:
                    out[key][m] = jb.spearman_bf(xv.tolist(), yv.tolist(), kappa=prior_width, alternative=alt_rs, n_samples=1000, n_chains=4, ci_level=ci_level, seed=seed_val)
            except Exception:
                out[key][m] = base
    return out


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
def _bcor_lines_step(
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    bf_obj: dict[str, Any],
    prior_width: float,
    alternative: Literal["twoSided", "greater", "less"],
    need_post: bool,
    need_rob: bool,
    need_seq: bool,
    seed_val: int,
) -> dict[str, Any]:
    alt_rs = _alt_to_rs(alternative)
    n = len(x)
    stat_v = float(bf_obj["stat"])

    post_data: dict[str, Any] | None = None
    if need_post:
        if method == "pearson":
            gx, pr, po, pr0, po0 = _pearson_posterior_curve(stat_v, n, prior_width, alternative, bf_obj)
        elif method == "kendall":
            gx, pr, po, pr0, po0 = _kendall_posterior_curve(stat_v, n, prior_width, alternative, bf_obj)
        else:
            # Latent normal Pearson surrogate for Spearman curve scaled by BF10
            r_eq = 2.0 * math.sin(math.pi / 6.0 * stat_v)
            r_eq = max(min(r_eq, 0.999), -0.999)
            gx, pr, po, pr0, po0 = _pearson_posterior_curve(r_eq, n, prior_width, alternative, bf_obj)
        post_data = {
            "x": gx,
            "prior": pr,
            "posterior": po,
            "prior0": pr0,
            "post0": po0,
        }

    rob_data: dict[str, Any] | None = None
    if need_rob:
        n_k = 15 if method == "spearman" else 50
        # Match Classic JASP bstats:::makeKappas(n_k): quadratic spacing near 0 -> 2.0,
        # with exact point-null limit BF10 = 1.0 at the first two boundary points near kappa = 0.
        kappas = np.sin(np.linspace(1.5 * math.pi, 2.0 * math.pi, n_k)) + 1.0
        kappas[0] = kappas[1] / 10.0
        kappas[-1] = 1.0
        kappas = 2.0 * kappas
        bfs_r: list[float] = [1.0, 1.0]
        lbfs_r: list[float] = [0.0, 0.0]
        for kp in kappas[2:]:
            jasp.check_cancelled()
            if method == "pearson":
                res = jb.pearson_bf_from_stat(stat_v, n, kappa=float(kp), alternative=alt_rs, ci_level=0.95)
            elif method == "kendall":
                res = jb.kendall_bf_from_stat(stat_v, n, kappa=float(kp), alternative=alt_rs, ci_level=0.95)
            else:
                res = jb.spearman_bf(
                    x.tolist(),
                    y.tolist(),
                    kappa=float(kp),
                    alternative=alt_rs,
                    n_samples=400,
                    n_chains=2,
                    ci_level=0.95,
                    seed=seed_val,
                )
            bf_v = float(res["bf10"])
            lbf_v = float(res["log_bf10"])
            bfs_r.append(bf_v if math.isfinite(bf_v) else 1.0)
            lbfs_r.append(lbf_v if math.isfinite(lbf_v) else 0.0)
        rob_data = {"rscale": kappas.tolist(), "bf10": bfs_r, "log_bf10": lbfs_r}

    seq_data: dict[str, Any] | None = None
    if need_seq and n >= 3:
        # Match Classic JASP bstats::computeCorSequentialLine: n = 1, 2 have BF10 = 1.0, then n = 3..N
        seq_ns: list[int] = [1, 2]
        seq_bfs: list[float] = [1.0, 1.0]
        if method == "spearman":
            if n >= 4:
                ns = sorted(set(int(round(v)) for v in np.linspace(4, n, min(n - 3, 35))))
                seq_ns.append(3)
                seq_bfs.append(1.0)
            else:
                ns = []
        elif n <= 250:
            ns = list(range(3, n + 1))
        else:
            ns = sorted(set(list(range(3, 31)) + [int(round(v)) for v in np.linspace(31, n, 120)]))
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
                elif method == "kendall":
                    res = jb.kendall_bf(xs.tolist(), ys.tolist(), kappa=prior_width, alternative=alt_rs, ci_level=0.95)
                else:
                    res = jb.spearman_bf(xs.tolist(), ys.tolist(), kappa=prior_width, alternative=alt_rs, n_samples=500, n_chains=2, ci_level=0.95, seed=seed_val)
                bf_v = float(res["bf10"])
                seq_ns.append(m_n)
                seq_bfs.append(bf_v if math.isfinite(bf_v) and bf_v > 0.0 else 1.0)
            except Exception:
                seq_ns.append(m_n)
                seq_bfs.append(1.0)
        if len(seq_ns) >= 3:
            seq_data = {"n": seq_ns, "bf10": seq_bfs}

    return {"post": post_data, "rob": rob_data, "seq": seq_data}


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
    seed_val = opts.seed if opts.setSeed else 1
    prior_w = max(0.003, float(opts.priorWidth))

    core = _bcor_core_step(
        df_sub=df_sub,
        vars_list=vars_list,
        methods=methods,
        prior_width=prior_w,
        na_action=opts.naAction,
        seed_val=seed_val,
    )
    eval_res = _bcor_eval_step(
        core=core,
        methods=methods,
        prior_width=prior_w,
        alternative=opts.alternative,
        ci_level=opts.ciLevel,
        seed_val=seed_val,
    )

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
                        lines_m = _bcor_lines_step(
                            x=rec_m["x"],
                            y=rec_m["y"],
                            method=m_first,
                            bf_obj=bf_m,
                            prior_width=prior_w,
                            alternative=opts.alternative,
                            need_post=True,
                            need_rob=False,
                            need_seq=False,
                            seed_val=seed_val,
                        )
                        pld_m = lines_m.get("post")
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
            xv, yv = rec_pair["x"], rec_pair["y"]

            bf_obj = eval_res[key].get(pm)
            if bf_obj is None:
                tmp_core = _bcor_core_step(
                    df_sub=df_sub,
                    vars_list=[vars_list[a], vars_list[b]],
                    methods=[pm],
                    prior_width=prior_w,
                    na_action=opts.naAction,
                    seed_val=seed_val,
                )
                tmp_eval = _bcor_eval_step(
                    core=tmp_core,
                    methods=[pm],
                    prior_width=prior_w,
                    alternative=opts.alternative,
                    ci_level=opts.ciLevel,
                    seed_val=seed_val,
                )
                bf_obj = tmp_eval["0:1"].get(pm)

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
                lines = _bcor_lines_step(
                    x=xv,
                    y=yv,
                    method=pm,
                    bf_obj=bf_obj,
                    prior_width=prior_w,
                    alternative=opts.alternative,
                    need_post=opts.priorPosteriorPlot,
                    need_rob=opts.bfRobustnessPlot,
                    need_seq=opts.bfSequentialPlot,
                    seed_val=seed_val,
                )

                if opts.priorPosteriorPlot and lines["post"] is not None:
                    pld = lines["post"]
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

                if opts.bfRobustnessPlot and lines["rob"] is not None:
                    rld = lines["rob"]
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

                if opts.bfSequentialPlot and lines["seq"] is not None:
                    sld = lines["seq"]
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
