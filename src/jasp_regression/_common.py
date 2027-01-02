"""Shared statistical utilities, QML option coercion, D11 safety, and Vega-Lite v6 helpers for `jasp_regression`."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy import integrate, optimize, special, stats

import jasp
from jasp import format_level_value
import jasp_graphs as jg
from jasp_graphs import correlation_matrix_grid
from jasp_stats import (
    bca_bootstrap_pval as _js_bca_bootstrap_pval,
    bca_ci_from_samples,
    concordance_vector as _js_concordance_vector,
    contrast_matrix,
    correlation_ci,
    cov2cor,
    energy_normality_test as _js_energy_normality_test,
    mardia_test,
    multivariate_shapiro,
    p_adjust as p_adjust_multi,
    royston_test,
    safe_corrcoef_matrix,
    safe_corrcoef_pair,
    safe_cov_pair,
    safe_scale_vec,
    safe_std,
    spearman_p_value,
    vovk_sellke_mpr,
)

# ── Domain-Specific QML Term Coercion Helpers ────────────────────────────────


def _extract_term_components(raw: Any) -> list[str]:
    item = jasp.qml.unwrap_qml(raw)
    if isinstance(item, dict) and "components" in item:
        item = jasp.qml.unwrap_qml(item["components"])
    if isinstance(item, str):
        return [item] if item else []
    if isinstance(item, list):
        out: list[str] = []
        for x in item:
            u = jasp.qml.unwrap_qml(x)
            if isinstance(u, str) and u:
                out.append(u)
            elif isinstance(u, list):
                out.extend(str(z) for z in u if z)
        return out
    return []


def parse_reg_blocks(
    model_terms_opt: Any,
    covariates: Sequence[str] = (),
    factors: Sequence[str] = (),
    *,
    quadratic_terms: bool = False,
    nested: bool = True,
) -> list[list[list[str]]]:
    """Parse RegressionLinear / RegressionLogistic hierarchical `modelTerms` into term blocks."""
    all_vars = list(dict.fromkeys([*(c for c in covariates if c), *(f for f in factors if f)]))
    raw = jasp.qml.unwrap_qml(model_terms_opt)

    blocks: list[list[list[str]]] = []
    if isinstance(raw, list) and len(raw) > 0:
        first = raw[0]
        first_comps = jasp.qml.unwrap_qml(first.get("components")) if isinstance(first, dict) else None
        is_block_list = (
            isinstance(first, dict)
            and "components" in first
            and (
                (isinstance(first_comps, list) and (len(first_comps) == 0 or isinstance(first_comps[0], (list, dict))))
                or "name" in first
            )
        )
        if is_block_list:
            for blk in raw:
                if not isinstance(blk, dict):
                    continue
                raw_terms = jasp.qml.unwrap_qml(blk.get("components")) or []
                parsed: list[list[str]] = []
                if isinstance(raw_terms, list):
                    for t in raw_terms:
                        comp = _extract_term_components(t)
                        if comp:
                            parsed.append(comp)
                blocks.append(parsed)
        else:
            parsed = [_extract_term_components(el) for el in raw]
            parsed = [p for p in parsed if p]
            blocks.append(parsed)
    else:
        blocks.append([[v] for v in all_vars])

    if not blocks:
        blocks.append([[v] for v in all_vars])

    if quadratic_terms and covariates:
        cov_clean = [c for c in covariates if c]
        last_i = len(blocks) - 1
        existing = {":".join(t) for t in blocks[last_i]}
        for cv in cov_clean:
            q = [cv, cv]
            qk = ":".join(q)
            if qk not in existing:
                blocks[last_i].append(q)
                existing.add(qk)

    if nested and len(blocks) > 1:
        cum_terms: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        out: list[list[list[str]]] = []
        for blk in blocks:
            for t in blk:
                tk = tuple(t)
                if tk not in seen:
                    seen.add(tk)
                    cum_terms.append(list(t))
            out.append(list(cum_terms))
        return out

    return blocks


def parse_flat_terms(
    model_terms_opt: Any,
    covariates: Sequence[str] = (),
    factors: Sequence[str] = (),
) -> tuple[list[list[str]], list[bool]]:
    """Parse GLM / Bayesian Regression flat `modelTerms` into `(terms, nuisance_flags)`."""
    all_vars = list(dict.fromkeys([*(c for c in covariates if c), *(f for f in factors if f)]))
    raw = jasp.qml.unwrap_qml(model_terms_opt)
    if not isinstance(raw, list) or len(raw) == 0:
        return ([[v] for v in all_vars], [False] * len(all_vars))

    terms: list[list[str]] = []
    nuisance: list[bool] = []
    for el in raw:
        comp = _extract_term_components(el)
        if comp:
            terms.append(comp)
            is_nuis = isinstance(el, dict) and bool(el.get("isNuisance", False))
            nuisance.append(is_nuis)
    if not terms:
        return ([[v] for v in all_vars], [False] * len(all_vars))
    return terms, nuisance


# ── Dataset Projection, Factor Levels, & D11 Safe Design Matrices ────────────


def extract_df_with_row_ids(
    data: jasp.Dataset,
    cols: Sequence[str],
    *,
    complete: bool = True,
    na_cols: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, np.ndarray, dict[str, str]]:
    """Project `cols`, attach aligned 0-based base row IDs, and return `(df, row_ids, display_map)`."""
    clean_cols = list(dict.fromkeys(c for c in cols if c))
    if not clean_cols:
        return pl.DataFrame(), np.empty(0, dtype=np.int64), {}

    sub = data.select(clean_cols)
    df = sub.to_polars()
    base_ids = sub.base_row_ids()
    if base_ids is not None and len(base_ids) == df.height:
        rids = np.asarray(base_ids, dtype=np.int64)
    else:
        rids = np.arange(df.height, dtype=np.int64)

    disp_map: dict[str, str] = {}
    for c in clean_cols:
        try:
            d = data.display_name(c)
        except Exception:
            d = ""
        disp_map[c] = d if d else jg.decode_label(c)

    if not complete:
        return df, rids, disp_map

    chk_cols = [c for c in dict.fromkeys(na_cols if na_cols is not None else clean_cols) if c in df.columns]
    if not chk_cols:
        return df, rids, disp_map

    # Track completeness with a temporary row index column in Polars.
    df_idx = df.with_columns(pl.Series("__rid_tmp", rids))
    df_idx = df_idx.drop_nulls(subset=chk_cols)
    # Also filter non-finite values on numeric columns
    num_checks: list[pl.Expr] = []
    for c in chk_cols:
        dt = df_idx.schema[c]
        if dt.is_numeric():
            num_checks.append(pl.col(c).cast(pl.Float64).is_finite())
    if num_checks:
        df_idx = df_idx.filter(pl.all_horizontal(num_checks))

    out_rids = df_idx.get_column("__rid_tmp").to_numpy().astype(np.int64)
    return df_idx.drop("__rid_tmp"), out_rids, disp_map


def factor_levels_and_codes(series: pl.Series) -> tuple[list[str], np.ndarray]:
    """Return sorted unique string levels and 0-based integer codes matching R `factor()`."""
    raw_vals = series.to_list()
    str_vals = [format_level_value(v) for v in raw_vals]
    # Preserve Categorical/Enum order if explicitly ordered, else sorted lexicographically like R factor()
    if isinstance(series.dtype, pl.Enum):
        levels = list(series.dtype.categories)
    else:
        levels = sorted(set(str_vals))
    idx_map = {lv: i for i, lv in enumerate(levels)}
    codes = np.array([idx_map[s] for s in str_vals], dtype=np.int64)
    return levels, codes


def format_term_display(term_vars: Sequence[str], disp_map: dict[str, str], sep: str = " * ") -> str:
    if len(term_vars) == 2 and term_vars[0] == term_vars[1]:
        return f"{disp_map.get(term_vars[0], jg.decode_label(term_vars[0]))}\u00b2"
    return jasp.format_term_display(
        term_vars,
        lambda v: disp_map.get(v, jg.decode_label(v)),
        sep=sep,
    )


@dataclass
class DesignMatrix:
    """Compiled numeric design matrix with R-compatible metadata and D11-safe labels."""

    X: np.ndarray
    col_names_paren: list[str]
    col_names_raw: list[str]
    assign: list[int]  # 0 for intercept, 1..n_terms for each term
    term_labels: list[str]
    term_vars: list[list[str]]
    is_numeric_col: list[bool]
    single_cov_name: list[str | None]  # original col name if single numeric main effect
    factor_levels: dict[str, list[str]]
    has_intercept: bool


def _build_dm_labels(
    terms: Sequence[Sequence[str]],
    fac_set: set[str],
    factor_levels: dict[str, list[str]],
    intercept: bool,
    disp_map: dict[str, str] | None,
) -> tuple[list[str], list[str], list[str]]:
    def _lbl(var: str) -> str:
        if disp_map is None:
            return var
        return disp_map.get(var, jg.decode_label(var))

    names_paren: list[str] = []
    names_raw: list[str] = []
    term_labels: list[str] = []
    if intercept:
        names_paren.append("(Intercept)")
        names_raw.append("(Intercept)")

    full_level_mode_used = False
    for raw_term in terms:
        t = list(raw_term)
        if len(t) == 2 and t[0] == t[1]:
            term_labels.append(f"{_lbl(t[0])}\u00b2")
        else:
            term_labels.append(" * ".join(_lbl(v) for v in t))

        if len(t) == 2 and t[0] == t[1] and t[0] not in fac_set:
            d = _lbl(t[0])
            names_paren.append(f"{d}\u00b2")
            names_raw.append(f"{d}\u00b2")
            continue

        comp_labels: list[list[tuple[str, str]]] = []
        for v in t:
            use_full = (not intercept) and (not full_level_mode_used) and (v in fac_set) and len(t) == 1
            if use_full:
                full_level_mode_used = True
            d = _lbl(v)
            if v in fac_set:
                lvls = factor_levels[v]
                start = 0 if use_full else 1
                comp_labels.append([(f"{d} ({lvls[k]})", f"{d}{lvls[k]}") for k in range(start, len(lvls))])
            else:
                comp_labels.append([(d, d)])

        for combo in itertools.product(*comp_labels):
            names_paren.append(" * ".join(p_lbl for p_lbl, _ in combo))
            names_raw.append(" * ".join(r_lbl for _, r_lbl in combo))

    return names_paren, names_raw, term_labels


def resolve_dm_labels(dm: DesignMatrix, disp_map: dict[str, str]) -> DesignMatrix:
    """Return a shallow copy of `dm` with D11-decoded display labels from `disp_map`."""
    names_paren, names_raw, term_labels = _build_dm_labels(
        dm.term_vars,
        set(dm.factor_levels.keys()),
        dm.factor_levels,
        dm.has_intercept,
        disp_map,
    )
    return DesignMatrix(
        X=dm.X,
        col_names_paren=names_paren,
        col_names_raw=names_raw,
        assign=dm.assign,
        term_labels=term_labels,
        term_vars=dm.term_vars,
        is_numeric_col=dm.is_numeric_col,
        single_cov_name=dm.single_cov_name,
        factor_levels=dm.factor_levels,
        has_intercept=dm.has_intercept,
    )


def remap_term_dict(
    data_map: dict[str, float] | None,
    raw_term_labels: Sequence[str],
    disp_term_labels: Sequence[str],
) -> dict[str, float] | None:
    """Remap raw-token term dict keys (e.g. VIFs, drop1 SS) to display labels without mutating input."""
    if data_map is None:
        return None
    lmap = dict(zip(raw_term_labels, disp_term_labels))
    return {lmap.get(k, k): v for k, v in data_map.items()}


def build_design_matrix(
    df: pl.DataFrame,
    terms: Sequence[Sequence[str]],
    factor_cols: Sequence[str],
    disp_map: dict[str, str] | None = None,
    *,
    intercept: bool = True,
    factor_levels_override: dict[str, list[str]] | None = None,
) -> DesignMatrix:
    """Construct R-style treatment-coded design matrix with optional D11-safe display labels."""
    n = df.height
    fac_set = set(factor_cols)
    factor_levels: dict[str, list[str]] = {}
    factor_codes: dict[str, np.ndarray] = {}
    num_arrays: dict[str, np.ndarray] = {}

    for col in df.columns:
        if col in fac_set:
            if factor_levels_override and col in factor_levels_override:
                lvls = list(factor_levels_override[col])
                idx_map = {lv: i for i, lv in enumerate(lvls)}
                str_vals = [format_level_value(v) for v in df.get_column(col).to_list()]
                codes = np.array([idx_map[s] for s in str_vals], dtype=np.int64)
            else:
                lvls, codes = factor_levels_and_codes(df.get_column(col))
            factor_levels[col] = lvls
            factor_codes[col] = codes
        elif df.schema[col].is_numeric():
            num_arrays[col] = np.asarray(df.get_column(col).cast(pl.Float64).to_numpy(), dtype=np.float64)

    cols_data: list[np.ndarray] = []
    assign: list[int] = []
    is_num_col: list[bool] = []
    single_cov: list[str | None] = []

    if intercept:
        cols_data.append(np.ones(n, dtype=np.float64))
        assign.append(0)
        is_num_col.append(False)
        single_cov.append(None)

    term_vars_list: list[list[str]] = []

    def _var_basis(var: str, full_levels: bool) -> list[tuple[np.ndarray, bool, str | None]]:
        if var in fac_set:
            lvls = factor_levels[var]
            codes = factor_codes[var]
            cmat = contrast_matrix(
                len(lvls), scheme="cell_means" if full_levels else "treatment"
            )
            encoded = cmat[codes]
            return [(encoded[:, k], False, None) for k in range(encoded.shape[1])]
        return [(num_arrays[var], True, var)]

    # Track whether a factor has already appeared as a main effect in no-intercept models
    full_level_mode_used = False
    for t_idx, raw_term in enumerate(terms, start=1):
        t = list(raw_term)
        term_vars_list.append(t)

        # Quadratic term [v, v]
        if len(t) == 2 and t[0] == t[1] and t[0] not in fac_set:
            cols_data.append(num_arrays[t[0]] ** 2)
            assign.append(t_idx)
            is_num_col.append(False)
            single_cov.append(None)
            continue

        # Product of component bases
        comp_bases: list[list[tuple[np.ndarray, bool, str | None]]] = []
        for v in t:
            use_full = (not intercept) and (not full_level_mode_used) and (v in fac_set) and len(t) == 1
            if use_full:
                full_level_mode_used = True
            comp_bases.append(_var_basis(v, use_full))

        for combo in itertools.product(*comp_bases):
            vec = np.ones(n, dtype=np.float64)
            for arr, _, _ in combo:
                vec = vec * arr
            is_single_num = len(combo) == 1 and combo[0][1]
            cov_orig = combo[0][2] if is_single_num else None
            cols_data.append(vec)
            assign.append(t_idx)
            is_num_col.append(is_single_num)
            single_cov.append(cov_orig)

    if cols_data:
        X = np.column_stack(cols_data)
    else:
        X = np.empty((n, 0), dtype=np.float64)

    names_paren, names_raw, term_labels = _build_dm_labels(
        term_vars_list,
        fac_set,
        factor_levels,
        intercept,
        disp_map,
    )

    return DesignMatrix(
        X=X,
        col_names_paren=names_paren,
        col_names_raw=names_raw,
        assign=assign,
        term_labels=term_labels,
        term_vars=term_vars_list,
        is_numeric_col=is_num_col,
        single_cov_name=single_cov,
        factor_levels=factor_levels,
        has_intercept=intercept,
    )


# ── Shared Classical Statistical Helpers ──────────────────────────────────────
# `vovk_sellke_mpr`, `multivariate_shapiro`, `royston_test`, `mardia_test`,
# `p_adjust_multi`, `correlation_ci`, `spearman_p_value`, `cov2cor`,
# `safe_std`, `safe_scale_vec`, `safe_corrcoef_pair`, `safe_cov_pair`, and
# `safe_corrcoef_matrix` are imported from `jasp_stats` above.


def concordance_vector(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized Kendall concordance vector delegating to `jasp_stats` with cooperative cancellation."""
    return _js_concordance_vector(x, y, check_cancelled=jasp.check_cancelled)


def bca_bootstrap_ci(
    boot_vals: np.ndarray,
    t0: float,
    jack_vals: np.ndarray | None,
    ci_level: float,
) -> tuple[float, float]:
    """BCa (with percentile fallback) confidence interval delegating to `jasp_stats.resampling`."""
    valid = boot_vals[np.isfinite(boot_vals)]
    if len(valid) < 10 or not math.isfinite(t0):
        return float("nan"), float("nan")
    jv = jack_vals if (jack_vals is not None and int(np.sum(np.isfinite(jack_vals))) >= 4) else None
    res = bca_ci_from_samples(t0, valid, jv, ci_level=ci_level, method="bca")
    return float(res.ci_lower), float(res.ci_upper)


def bca_bootstrap_pval(
    boot_vals: np.ndarray,
    t0: float,
    jack_vals: np.ndarray | None,
    null_val: float = 0.0,
) -> float:
    """Two-sided BCa (with percentile fallback) p-value delegating to `jasp_stats.resampling`."""
    return _js_bca_bootstrap_pval(boot_vals, t0, jack_vals, null_val=null_val)


def vif_from_vcov(
    vcov: np.ndarray,
    assign: Sequence[int],
    term_labels: Sequence[str],
    has_intercept: bool,
    *,
    single_term_one: bool = False,
    power_adjust: bool = True,
) -> dict[str, float] | None:
    """GVIF / VIF matching `car::vif` / Classic `.vif_default`."""
    if len(term_labels) == 1:
        if single_term_one:
            return {term_labels[0]: 1.0}
        return None
    if len(term_labels) < 2 or vcov.size == 0:
        return None
    V = vcov[1:, 1:] if has_intercept else vcov
    asg = list(assign[1:]) if has_intercept else list(assign)
    if V.shape[0] == 0:
        return None
    R = cov2cor(V)
    if not np.all(np.isfinite(R)):
        return None
    sign, logdet_r = np.linalg.slogdet(R)
    if sign <= 0 or not math.isfinite(logdet_r):
        return None
    det_r = math.exp(logdet_r)
    if det_r <= 0.0:
        return None

    out: dict[str, float] = {}
    for t_idx, t_lbl in enumerate(term_labels, start=1):
        subs = [i for i, a in enumerate(asg) if a == t_idx]
        if not subs:
            out[t_lbl] = float("nan")
            continue
        others = [i for i in range(len(asg)) if i not in subs]
        if not others:
            out[t_lbl] = 1.0
            continue
        r_sub = R[np.ix_(subs, subs)]
        r_oth = R[np.ix_(others, others)]
        gvif = float(np.linalg.det(r_sub) * np.linalg.det(r_oth) / det_r)
        df_i = len(subs)
        if df_i > 1 and power_adjust:
            # Square GVIF^(1/(2*Df)) back to (GVIF^(1/(2*Df)))^2 = GVIF^(1/Df)
            # (Fox & Monette, 1992 VIF-equivalent scale matching df=1 terms).
            gvif = max(gvif, 0.0) ** (1.0 / df_i)
        out[t_lbl] = gvif
    return out


def collinearity_diagnostics(X: np.ndarray) -> dict[str, Any] | None:
    """Belsley-Kuh-Welsch eigenvalues, condition indices, and variance proportions."""
    if X.ndim != 2 or X.shape[1] < 1:
        return None
    col_sc = np.max(np.abs(X), axis=0)
    if np.any(col_sc <= 0.0) or not np.all(np.isfinite(col_sc)):
        return None
    Xs = X / col_sc[None, :]
    norms = np.sqrt(np.sum(Xs ** 2, axis=0))
    if np.any(norms <= 0.0):
        return None
    Z = Xs / norms[None, :]
    evals, evecs = np.linalg.eigh(Z.T @ Z)
    order = np.argsort(evals)[::-1]
    eig = np.maximum(evals[order], 0.0)
    V = evecs[:, order]
    eps = np.finfo(np.float64).eps
    if eig[0] > 0.0:
        cond = np.sqrt(eig[0] / np.maximum(eig, eps))
    else:
        cond = np.full_like(eig, float("nan"))
    phi = (V ** 2) / np.maximum(eig[None, :], eps)  # (p x p): rows=vars, cols=dims
    row_sums = np.maximum(np.sum(phi, axis=1, keepdims=True), eps)
    var_prop = (phi / row_sums).T  # (n_dims x p)
    return {
        "eigenvalue": eig,
        "cond_index": cond,
        "var_proportions": var_prop,
    }


def durbin_watson_stats(resid: np.ndarray, X: np.ndarray) -> tuple[float, float, float]:
    """Durbin-Watson lag-1 AC, DW statistic, and two-sided p-value matching `lmtest::dwtest`."""
    n = len(resid)
    r_sc = float(np.max(np.abs(resid))) if n > 0 else 0.0
    if n < 3 or r_sc <= 0.0 or not math.isfinite(r_sc):
        return float("nan"), float("nan"), float("nan")
    rs = resid / r_sc
    ss = float(np.sum(rs ** 2))
    if ss <= 0.0:
        return float("nan"), float("nan"), float("nan")
    dw = float(np.sum(np.diff(rs) ** 2)) / ss
    ac = float(np.sum(rs[1:] * rs[:-1])) / ss

    # Compute tr(MA) and tr((MA)^2) in O(n * p^2) without forming n x n matrices!
    col_sc = np.max(np.abs(X), axis=0) if X.size else np.ones(X.shape[1], dtype=np.float64)
    col_sc = np.where((col_sc > 0.0) & np.isfinite(col_sc), col_sc, 1.0)
    Q, _ = np.linalg.qr(X / col_sc[None, :], mode="reduced")
    p_rank = Q.shape[1]
    df_r = n - p_rank
    if df_r <= 0:
        return ac, dw, float("nan")

    def _mul_A(M: np.ndarray) -> np.ndarray:
        out = 2.0 * M
        out[0] -= M[0]
        out[-1] -= M[-1]
        out[1:] -= M[:-1]
        out[:-1] -= M[1:]
        return out

    if n < 100 and n <= 500:
        # Exact Imhof integration for small n < 100 (matching lmtest::dwtest default exact = (n < 100))
        A = np.zeros((n, n), dtype=np.float64)
        np.fill_diagonal(A, 2.0)
        A[0, 0] = 1.0
        A[-1, -1] = 1.0
        idx = np.arange(n - 1)
        A[idx, idx + 1] = -1.0
        A[idx + 1, idx] = -1.0
        Q_full, _ = np.linalg.qr(X, mode="complete")
        U = Q_full[:, p_rank:]
        eigs_nz = np.linalg.eigvalsh(U.T @ A @ U)
        d_lam = eigs_nz - dw

        def _integrand(u: float) -> float:
            theta = 0.5 * float(np.sum(np.arctan(d_lam * u)))
            rho = math.exp(0.25 * float(np.sum(np.log1p((d_lam * u) ** 2))))
            return math.sin(theta) / (u * rho)

        try:
            val, _ = integrate.quad(_integrand, 0.0, np.inf, limit=200, epsabs=1e-9, epsrel=1e-9)
            cdf = 0.5 - val / math.pi
            p_val = float(min(max(2.0 * min(cdf, 1.0 - cdf), 0.0), 1.0))
            return ac, dw, p_val
        except Exception:
            pass

    # Normal approximation matching lmtest::dwtest(exact=FALSE) for n >= 100 (and O(np^2) exact trace!)
    AQ = _mul_A(Q)
    A2Q = _mul_A(AQ)
    tr_A = 2.0 * n - 2.0
    # sum_{i,j} A_{ij}^2 = 1^2 + 1^2 + (n-2)*4 + 2*(n-1)*1 = 6n - 8
    tr_A2 = 6.0 * n - 8.0
    QtAQ = Q.T @ AQ
    P = tr_A - float(np.trace(QtAQ))
    Q_tr = tr_A2 - 2.0 * float(np.sum(Q * A2Q)) + float(np.sum(QtAQ * QtAQ))
    mu = P / df_r
    var = 2.0 / (df_r * (df_r + 2.0)) * (Q_tr - P * mu)
    if var <= 0.0 or not math.isfinite(var):
        return ac, dw, float("nan")
    z = (dw - mu) / math.sqrt(var)
    p_val = float(2.0 * stats.norm.cdf(-abs(z)))
    return ac, dw, p_val


def energy_normality_test(mat: np.ndarray, B: int = 199) -> tuple[float, float]:
    """Szekely-Rizzo Energy test delegating to `jasp_stats.normality` with cooperative cancellation."""
    return _js_energy_normality_test(mat, B=B, check_cancelled=jasp.check_cancelled)


def hmeasure_single(y01: np.ndarray, s: np.ndarray) -> float:
    """Convex-hull prior-weighted H-measure (Hand, 2009) matching `hmeasure` R package."""
    y01 = np.asarray(y01, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    n = len(y01)
    n1 = int(np.sum(y01 == 1))
    n0 = n - n1
    if n0 == 0 or n1 == 0:
        return float("nan")
    pi1 = n1 / n
    pi0 = n0 / n
    shape1 = 2.0
    shape2 = 1.0 + (pi0 / pi1)

    def _score_dists(y_arr: np.ndarray, s_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        uniq, inv = np.unique(s_arr, return_inverse=True)
        s1 = np.bincount(inv, weights=y_arr, minlength=len(uniq)) / n1
        s0 = np.bincount(inv, weights=1 - y_arr, minlength=len(uniq)) / n0
        s1 = np.concatenate([[0.0], s1, [max(0.0, 1.0 - float(np.sum(s1)))]])
        s0 = np.concatenate([[0.0], s0, [max(0.0, 1.0 - float(np.sum(s0)))]])
        return np.cumsum(s0), np.cumsum(s1), s0, s1

    F0, F1, s0, s1 = _score_dists(y01, s)
    auc = 1.0 - float(np.sum(s0 * (F1 - 0.5 * s1)))
    if auc < 0.5:
        s = 1.0 - s
        F0, F1, s0, s1 = _score_dists(y01, s)

    xs = 1.0 - F0
    ys = np.maximum(1.0 - F1, xs)
    pts = sorted(set(zip(xs.tolist(), ys.tolist())))
    upper: list[tuple[float, float]] = []
    for p in pts:
        while len(upper) >= 2:
            x1, y1 = upper[-2]
            x2, y2 = upper[-1]
            x3, y3 = p
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) >= -1e-15:
                upper.pop()
            else:
                break
        upper.append(p)
    G0 = np.array([p[0] for p in upper], dtype=np.float64)
    G1 = np.array([p[1] for p in upper], dtype=np.float64)
    hc = len(G0)

    b00 = special.beta(shape1, shape2)
    b10 = special.beta(1.0 + shape1, shape2)
    b01 = special.beta(shape1, 1.0 + shape2)

    cost = np.zeros(hc + 1, dtype=np.float64)
    cost[0] = 0.0
    cost[hc] = 1.0
    for i in range(1, hc):
        num = pi1 * (G1[i] - G1[i - 1])
        den = pi0 * (G0[i] - G0[i - 1]) + num
        cost[i] = num / den if den != 0.0 else 0.0

    c_clip = np.clip(cost, 0.0, 1.0)
    b0 = special.betainc(1.0 + shape1, shape2, c_clip) * b10 / b00
    b1 = special.betainc(shape1, 1.0 + shape2, c_clip) * b01 / b00
    LH = float(np.sum(pi0 * (1.0 - G0) * (b0[1:] - b0[:-1]) + pi1 * G1 * (b1[1:] - b1[:-1])))
    B0 = float(special.betainc(1.0 + shape1, shape2, pi1)) * b10 / b00
    B1 = (float(special.betainc(shape1, 1.0 + shape2, 1.0)) - float(special.betainc(shape1, 1.0 + shape2, pi1))) * b01 / b00
    denom = pi0 * B0 + pi1 * B1
    if denom <= 0.0:
        return float("nan")
    return float(1.0 - LH / denom)


def classification_metrics(y01: np.ndarray, probs: np.ndarray, cutoff: float = 0.5) -> dict[str, Any]:
    """Binary classification metrics matching ROCR / Classic logistic."""
    ok = np.isfinite(y01) & np.isfinite(probs)
    y_c = y01[ok].astype(np.int64)
    p_c = probs[ok].astype(np.float64)
    pred = (p_c >= cutoff).astype(np.int64)
    tp = int(np.sum((y_c == 1) & (pred == 1)))
    tn = int(np.sum((y_c == 0) & (pred == 0)))
    fp = int(np.sum((y_c == 0) & (pred == 1)))
    fn = int(np.sum((y_c == 1) & (pred == 0)))

    acc = (tp + tn) / len(y_c) if len(y_c) > 0 else float("nan")
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    f1 = (
        2.0 * prec * sens / (prec + sens)
        if math.isfinite(prec) and math.isfinite(sens) and (prec + sens) > 0.0
        else float("nan")
    )
    brier = float(np.mean((p_c - y_c) ** 2)) if len(y_c) > 0 else float("nan")

    n1 = int(np.sum(y_c == 1))
    n0 = int(np.sum(y_c == 0))
    if n1 > 0 and n0 > 0:
        r = stats.rankdata(p_c)
        auc = float((np.sum(r[y_c == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    else:
        auc = float("nan")
    hmeas = hmeasure_single(y_c, p_c)
    return {
        "confusion": ((tn, fp), (fn, tp)),
        "accuracy": float(acc),
        "auc": float(auc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "f_measure": float(f1),
        "brier": float(brier),
        "h_measure": float(hmeas),
    }


# Re-export cross-module log-space `matched_inclusion_bfs` from `jasp_bayes`
from jasp_bayes import matched_inclusion_bfs  # noqa: E402, F401


def model_subscript_label(idx_1based: int, first_is_empty: bool) -> str:
    """Format `M₀`, `M₁`, `M₂`, ... matching Classic JASP regression tables."""
    sub_idx = idx_1based - 1 if first_is_empty else idx_1based
    subs = "₀₁₂₃₄₅₆₇₈₉"
    return "M" + "".join(subs[int(ch)] for ch in str(max(sub_idx, 0)))


def format_equation(dep_disp: str, coef_names: Sequence[str], coef_vals: Sequence[float]) -> str:
    """Format clean linear equation using decoded display names."""
    parts: list[str] = []
    for nm, val in zip(coef_names, coef_vals):
        if not math.isfinite(val):
            continue
        val_str = f"{abs(val):.3f}"
        if nm in ("(Intercept)", "Intercept"):
            parts.append(f"-{val_str}" if val < 0 else val_str)
        else:
            sgn = ("-" if val < 0 else "") if not parts else (" - " if val < 0 else " + ")
            parts.append(f"{sgn}{val_str} * {nm}")
    return f"{dep_disp} = {''.join(parts)}" if parts else f"{dep_disp} = 0.000"


# ── Shared Theme-Free Altair / Vega-Lite v6 Plot Builders ─────────────────────


def plot_factor_residuals(
    fac_vals: Sequence[Any],
    y: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | np.ndarray | None = None,
    group_order: Sequence[str] | None = None,
    x_label: str = "Factor",
    y_label: str = "Residuals",
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart | None:
    """Residual or partial-residual boxplot for a categorical/factor predictor."""
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    if n == 0 or len(fac_vals) != n:
        return None
    rids = np.asarray(row_ids, dtype=np.int64) if row_ids is not None else np.arange(n, dtype=np.int64)
    f_list: list[str] = []
    y_list: list[float] = []
    r_list: list[int] = []
    for k in range(n):
        fv = fac_vals[k]
        yv = float(y_arr[k])
        if fv is None or not math.isfinite(yv):
            continue
        f_list.append(format_level_value(fv))
        y_list.append(yv)
        r_list.append(int(rids[k]))
    if not y_list:
        return None
    if group_order is not None:
        observed = set(f_list)
        ord_use = [str(lv) for lv in group_order if str(lv) in observed]
    else:
        ord_use = list(dict.fromkeys(f_list))
    if not ord_use:
        return None
    return jg.box_plot(
        f_list,
        y_list,
        row_ids=r_list,
        group_order=ord_use,
        group_label=x_label,
        value_label=y_label,
        show_box=True,
        show_violin=False,
        show_jitter=True,
        selectable=True,
        width=width,
        height=height,
    )


def scatter_with_fit(
    x: np.ndarray,
    y: np.ndarray,
    *,
    row_ids: Sequence[int] | np.ndarray | None = None,
    x_label: str = "X",
    y_label: str = "Y",
    regression_type: Literal["linear", "smooth", "none"] = "linear",
    show_ci: bool = False,
    ci_level: float = 0.95,
    show_pi: bool = False,
    pi_level: float = 0.95,
    show_density: bool = False,
    stat_text: str | None = None,
    selectable: bool = True,
    width: int = 460,
    height: int = 340,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart:
    """Interactive `_row_id` scatter plot delegating to canonical `jg.scatter` with optional PI bands."""
    x_label = jg.decode_label(x_label)
    y_label = jg.decode_label(y_label)
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rids = np.asarray(row_ids, dtype=np.int64) if row_ids is not None else np.arange(len(xa), dtype=np.int64)

    mask = np.isfinite(xa) & np.isfinite(ya)
    xc = xa[mask]
    yc = ya[mask]
    rc = rids[mask]
    if len(xc) == 0:
        raise ValueError("scatter_with_fit requires at least one finite observation")

    use_reg = regression_type != "none"
    reg_kind = "smooth" if regression_type == "smooth" else "linear"

    # Delegate directly to canonical jg.scatter when no PI or stat header is requested
    if not show_pi and not stat_text:
        return jg.scatter(
            xc,
            yc,
            row_ids=rc.tolist(),
            x_label=x_label,
            y_label=y_label,
            add_regression=use_reg,
            regression_type=reg_kind,
            show_ci=show_ci,
            ci_level=ci_level,
            marginal=show_density,
            selectable=selectable,
            width=width,
            height=height,
        )

    base = jg.scatter(
        xc,
        yc,
        row_ids=rc.tolist(),
        x_label=x_label,
        y_label=y_label,
        add_regression=use_reg,
        regression_type=reg_kind,
        show_ci=show_ci,
        ci_level=ci_level,
        marginal=False,
        selectable=selectable,
        width=width,
        height=height,
    )

    main_chart: alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart = base
    if show_pi and regression_type == "linear" and len(xc) >= 3 and float(np.ptp(xc)) > 0.0:
        ux, mx, sx = safe_scale_vec(xc)
        uy, my, sy = safe_scale_vec(yc)
        if sx > 0.0 and sy > 0.0:
            X_m = np.column_stack([np.ones(len(ux)), ux])
            beta, *_ = np.linalg.lstsq(X_m, uy, rcond=None)
            resid = uy - X_m @ beta
            s2 = float(np.sum(resid ** 2)) / max(len(ux) - 2, 1)
            xtx_inv = np.linalg.pinv(X_m.T @ X_m)

            gx = np.linspace(float(xc.min()), float(xc.max()), 60)
            gx_u = (gx - mx) / sx
            Xg = np.column_stack([np.ones(len(gx_u)), gx_u])
            gy = my + sy * (Xg @ beta)
            se_fit_u = np.sqrt(np.maximum(s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1), 0.0))
            t_pi = float(stats.t.ppf(0.5 + 0.5 * pi_level, df=max(len(ux) - 2, 1)))
            se_pred = sy * np.sqrt(np.maximum(s2 + se_fit_u ** 2, 0.0))

            x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False))
            y_enc = alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False))
            pi_layers = [
                alt.Chart(pl.DataFrame({"x": gx.tolist(), "y": (gy - t_pi * se_pred).tolist()}))
                .mark_line(strokeDash=[4, 4], strokeWidth=1.4, opacity=0.7, clip=True)
                .encode(x=x_enc, y=y_enc),
                alt.Chart(pl.DataFrame({"x": gx.tolist(), "y": (gy + t_pi * se_pred).tolist()}))
                .mark_line(strokeDash=[4, 4], strokeWidth=1.4, opacity=0.7, clip=True)
                .encode(x=x_enc, y=y_enc),
            ]
            main_chart = alt.layer(base, *pi_layers).properties(width=width, height=height)

    if stat_text:
        hdr = (
            alt.Chart(pl.DataFrame([{"txt": stat_text}]))
            .mark_text(align="left", baseline="middle", fontSize=11)
            .encode(x=alt.value(6), text="txt:N")
            .properties(width=width, height=22)
        )
        main_chart = alt.vconcat(hdr, main_chart, spacing=4)

    if show_density and len(xc) >= 3:
        edges_x = (
            jg.histogram_bin_edges(xc, bin_width_type="sturges")[0]
            if len(xc) >= 2 and safe_std(xc, ddof=1) > 0.0
            else None
        )
        hx = jg.histogram(
            xc,
            bin_edges=edges_x,
            show_density_curve=True,
            x_label=x_label,
            y_label="Density",
            width=width,
            height=85,
        )
        return alt.vconcat(hx, main_chart, spacing=6)

    return main_chart


def plot_logistic_prob(
    x: np.ndarray,
    y01: np.ndarray | None,
    grid_x: np.ndarray,
    grid_fit: np.ndarray,
    grid_lo: np.ndarray | None = None,
    grid_hi: np.ndarray | None = None,
    *,
    row_ids: Sequence[int] | np.ndarray | None = None,
    x_label: str = "Predictor",
    y_label: str = "P(Outcome = 1)",
    show_points: bool = True,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Conditional logistic probability curve with optional CI band and `_row_id` data points.
    Z-order: [area (CI), circle (points), line (fit)].
    """
    x_label = jg.decode_label(x_label)
    y_label = jg.decode_label(y_label)
    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False))
    y_enc = alt.Y("fit:Q", title=y_label, scale=alt.Scale(domain=[0.0, 1.0]))

    layers: list[alt.Chart] = []
    if grid_lo is not None and grid_hi is not None:
        ci_df = pl.DataFrame(
            {"x": grid_x.tolist(), "lo": grid_lo.tolist(), "hi": grid_hi.tolist()}
        )
        layers.append(
            alt.Chart(ci_df)
            .mark_area(opacity=0.22, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("lo:Q", title=y_label, scale=alt.Scale(domain=[0.0, 1.0])),
                y2="hi:Q",
            )
        )

    if show_points and y01 is not None:
        ok = np.isfinite(x) & np.isfinite(y01)
        if np.any(ok):
            rc = (
                np.asarray(row_ids, dtype=np.int64)[ok]
                if row_ids is not None
                else np.arange(int(np.sum(ok)), dtype=np.int64)
            )
            pt_df = pl.DataFrame(
                {"_row_id": rc.tolist(), "x": x[ok].tolist(), "fit": y01[ok].tolist()}
            )
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            layers.append(
                alt.Chart(pt_df)
                .mark_circle(stroke="#0f172a", strokeWidth=0.6, clip=True)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    opacity=alt.when(sel).then(alt.value(0.85)).otherwise(alt.value(0.25)),
                    size=alt.when(sel).then(alt.value(60)).otherwise(alt.value(34)),
                    tooltip=[
                        alt.Tooltip("_row_id:Q", title="Row"),
                        alt.Tooltip("x:Q", format=".3f", title=x_label),
                        alt.Tooltip("fit:Q", format=".3f", title=y_label),
                    ],
                )
                .add_params(sel)
            )

    line_df = pl.DataFrame({"x": grid_x.tolist(), "fit": grid_fit.tolist()})
    layers.append(alt.Chart(line_df).mark_line(strokeWidth=2.2, clip=True).encode(x=x_enc, y=y_enc))

    return alt.layer(*layers).properties(width=width, height=height)


def plot_roc_or_pr_with_cutoffs(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    cutoffs: np.ndarray,
    *,
    x_label: str,
    y_label: str,
    diagonal: bool = True,
    show_labels: bool = False,
    cutoff_step: float = 0.2,
    width: int = 420,
    height: int = 340,
) -> alt.LayerChart:
    """ROC or Precision-Recall curve with optional cutoff label annotations."""
    base = jg.roc_curve(
        x_vals,
        y_vals,
        x_label=x_label,
        y_label=y_label,
        diagonal=diagonal,
        width=width,
        height=height,
    )
    if not show_labels or len(cutoffs) == 0:
        return base

    step = max(float(cutoff_step), 0.01)
    targets = np.arange(step, 1.0 - step * 0.49, step)
    if len(targets) == 0:
        return base
    seen_idx: list[int] = []
    for t in targets:
        idx = int(np.argmin(np.abs(cutoffs - t)))
        if idx not in seen_idx:
            seen_idx.append(idx)

    pts_df = pl.DataFrame(
        {
            "x": x_vals[seen_idx].tolist(),
            "y": y_vals[seen_idx].tolist(),
            "lbl": [f"{cutoffs[i]:.2f}" for i in seen_idx],
        }
    )
    x_enc = alt.X("x:Q", title=jg.decode_label(x_label), scale=alt.Scale(domain=[0.0, 1.0]))
    y_enc = alt.Y("y:Q", title=jg.decode_label(y_label), scale=alt.Scale(domain=[0.0, 1.0]))
    pt_layer = alt.Chart(pts_df).mark_circle(size=45, clip=True).encode(x=x_enc, y=y_enc)
    txt_layer = (
        alt.Chart(pts_df)
        .mark_text(dx=10, dy=-8, fontSize=10, clip=True)
        .encode(x=x_enc, y=y_enc, text="lbl:N")
    )
    base_layers = [
        ly.properties(data=base.data) if (ly.data is alt.Undefined and base.data is not alt.Undefined) else ly
        for ly in base.layer
    ]
    return alt.layer(*base_layers, pt_layer, txt_layer).properties(width=width, height=height)


def plot_multi_interval(
    groups: Sequence[str],
    estimates: Sequence[float],
    ci_lower: Sequence[float],
    ci_upper: Sequence[float],
    *,
    lines: Sequence[str] | None = None,
    x_label: str = "Group",
    y_label: str = "Value",
    line_label: str = "Line",
    interval_label: str = "95% CI",
    connect: bool = True,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Single or multi-series interval plot delegating to canonical jasp-graphs builders."""
    if lines is None:
        return jg.descriptives_interval(
            groups,
            estimates,
            ci_lower,
            ci_upper,
            group_label=x_label,
            value_label=y_label,
            interval_label=interval_label,
            connect_groups=connect,
            width=width,
            height=height,
        )

    x_order = list(dict.fromkeys(str(g) for g in groups))
    series_order = list(dict.fromkeys(str(l) for l in lines))
    return jg.multi_series_interval(
        [str(g) for g in groups],
        [float(v) for v in estimates],
        [str(l) for l in lines],
        ci_lower=[float(v) for v in ci_lower],
        ci_upper=[float(v) for v in ci_upper],
        x_order=x_order,
        series_order=series_order,
        x_label=x_label,
        value_label=y_label,
        series_label=line_label,
        interval_label=interval_label,
        connect=connect,
        ribbon=False,
        width=width,
        height=height,
    )


def plot_optimizer_curve(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    opt_x: float,
    opt_y: float,
    *,
    x_label: str,
    y_label: str,
    width: int = 400,
    height: int = 280,
) -> alt.LayerChart:
    """Response optimizer slice curve with optimal point marker."""
    x_label = jg.decode_label(x_label)
    y_label = jg.decode_label(y_label)
    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False))
    y_enc = alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False))

    line_df = pl.DataFrame({"x": x_vals.tolist(), "y": y_vals.tolist()})
    pt_df = pl.DataFrame({"x": [float(opt_x)], "y": [float(opt_y)]})

    l_line = alt.Chart(line_df).mark_line(strokeWidth=2.0).encode(x=x_enc, y=y_enc)
    l_pt = (
        alt.Chart(pt_df)
        .mark_point(filled=True, size=85)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title=x_label),
                alt.Tooltip("y:Q", format=".3f", title=y_label),
            ],
        )
    )
    return alt.layer(l_line, l_pt).properties(width=width, height=height)


def loess_1d(
    x: np.ndarray,
    y: np.ndarray,
    x_eval: np.ndarray,
    *,
    span: float = 0.75,
    degree: int = 2,
) -> np.ndarray:
    """Cleveland 1D local-polynomial LOESS smoother with tricube weights matching R `stats::loess`."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    xe = np.asarray(x_eval, dtype=np.float64)
    n = len(xa)
    if n == 0:
        return np.full(len(xe), float("nan"), dtype=np.float64)
    n_uniq = len(np.unique(xa))
    eff_deg = min(int(degree), max(0, n_uniq - 1))
    q = max(min(int(math.floor(float(span) * n)), n), eff_deg + 1)

    y_out = np.empty(len(xe), dtype=np.float64)
    for i, x0 in enumerate(xe):
        d = np.abs(xa - x0)
        h = float(np.partition(d, q - 1)[q - 1])
        if h <= 0.0:
            y_out[i] = float(np.mean(ya[d == 0.0]))
            continue
        u = d / h
        w = np.where(u < 1.0, (1.0 - u ** 3) ** 3, 0.0)
        pos_mask = w > 0.0
        n_pos = int(np.sum(pos_mask))
        deg_i = min(eff_deg, max(0, n_pos - 1))
        if deg_i <= 0:
            wsum = float(np.sum(w))
            y_out[i] = float(np.sum(w * ya) / wsum) if wsum > 0.0 else float(np.mean(ya))
            continue
        dx = xa[pos_mask] - x0
        sw = np.sqrt(w[pos_mask])
        yw = ya[pos_mask] * sw
        X = np.column_stack([dx ** k for k in range(deg_i + 1)])
        beta, *_ = np.linalg.lstsq(X * sw[:, None], yw, rcond=None)
        val = float(beta[0])
        if not math.isfinite(val):
            wsum = float(np.sum(w[pos_mask]))
            val = float(np.sum(w[pos_mask] * ya[pos_mask]) / wsum) if wsum > 0.0 else float(np.mean(ya))
        y_out[i] = val
    return y_out


def plot_squared_pearson_residuals(
    fitted: Sequence[float] | np.ndarray,
    sq_pearson: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | np.ndarray | None = None,
    x_label: str = "Predicted Probability",
    y_label: str = "Squared Pearson Residuals",
    span: float = 0.75,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart | alt.Chart:
    """Squared Pearson residuals vs. predicted probability with expected y = 1 rule and LOESS curve."""
    x_label = jg.decode_label(x_label)
    y_label = jg.decode_label(y_label)
    x_arr = np.asarray(fitted, dtype=np.float64)
    y_arr = np.asarray(sq_pearson, dtype=np.float64)
    rids = (
        np.asarray(row_ids, dtype=np.int64)
        if row_ids is not None
        else np.arange(len(x_arr), dtype=np.int64)
    )
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    xc = x_arr[mask]
    yc = y_arr[mask]
    rc = rids[mask]
    if len(xc) == 0:
        raise ValueError("plot_squared_pearson_residuals requires at least one finite observation")

    x_dom = [min(0.0, float(xc.min())), max(1.0, float(xc.max()))]
    x_enc = alt.X("fitted:Q", title=x_label, scale=alt.Scale(domain=x_dom, nice=False, padding=6))
    y_enc = alt.Y("residual:Q", title=y_label, scale=alt.Scale(zero=True))

    # Canonical z-order: [rule (y=1), circle (selectable points), line (LOESS)]
    ref_rule = (
        alt.Chart(pl.DataFrame({"y": [1.0]}))
        .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
        .encode(y=alt.Y("y:Q", title=y_label))
    )

    pt_df = pl.DataFrame(
        {"_row_id": rc.tolist(), "fitted": xc.tolist(), "residual": yc.tolist()}
    )
    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    pts = (
        alt.Chart(pt_df)
        .mark_circle(clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
            size=alt.when(sel).then(alt.value(65)).otherwise(alt.value(36)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("fitted:Q", format=".3f", title=x_label),
                alt.Tooltip("residual:Q", format=".3f", title=y_label),
            ],
        )
        .add_params(sel)
    )

    layers: list[alt.Chart] = [ref_rule, pts]
    if len(xc) >= 4 and len(np.unique(xc)) >= 3 and float(xc.max() - xc.min()) > 0.0:
        gx = np.linspace(float(xc.min()), float(xc.max()), 80)
        gy = loess_1d(xc, yc, gx, span=span, degree=2)
        ok_sm = np.isfinite(gy)
        if int(np.sum(ok_sm)) >= 2:
            sm_df = pl.DataFrame({"fitted": gx[ok_sm].tolist(), "residual": gy[ok_sm].tolist()})
            layers.append(
                alt.Chart(sm_df)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(x=x_enc, y=y_enc)
            )

    return alt.layer(*layers).properties(width=width, height=height)
