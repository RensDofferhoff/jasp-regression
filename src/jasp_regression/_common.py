"""Shared statistical utilities, QML option coercion, D11 safety, and Vega-Lite v6 helpers for `jasp_regression`."""

from __future__ import annotations

import functools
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
import jasp_graphs as jg

# ── QML Unwrapping & Coercion Helpers ─────────────────────────────────────────


def unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML variable/list payloads like `{'value': ..., 'types': ...}`."""
    if isinstance(val, dict) and "value" in val and (
        "types" in val or "optionKey" in val
    ):
        return val["value"]
    return val


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
        return out
    return []


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, list):
        return str(unwrap_qml(v[0]) or "") if v else ""
    return str(v)


def coerce_pairs(val: Any) -> list[tuple[str, str]]:
    """Coerce JASP QML `variablePairs` (`[[a, b], ...]` or wrapped) into `(v1, v2)` pairs."""
    v = unwrap_qml(val)
    if not isinstance(v, list):
        return []
    pairs: list[tuple[str, str]] = []
    for item in v:
        u = unwrap_qml(item)
        if isinstance(u, (list, tuple)) and len(u) >= 2:
            a = str(unwrap_qml(u[0]) or "")
            b = str(unwrap_qml(u[1]) or "")
            if a and b:
                pairs.append((a, b))
    return pairs


def coerce_float(val: Any, default: float | None = None) -> Any:
    v = unwrap_qml(val)
    if v is None or v == "":
        return default
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return default
    return val


def normalize_ci_level(val: Any) -> Any:
    v = coerce_float(val, val)
    if isinstance(v, (int, float)) and 1.0 < float(v) <= 100.0:
        return float(v) / 100.0
    return v


def _extract_term_components(raw: Any) -> list[str]:
    item = unwrap_qml(raw)
    if isinstance(item, dict) and "components" in item:
        item = unwrap_qml(item["components"])
    if isinstance(item, str):
        return [item] if item else []
    if isinstance(item, list):
        out: list[str] = []
        for x in item:
            u = unwrap_qml(x)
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
    raw = unwrap_qml(model_terms_opt)

    blocks: list[list[list[str]]] = []
    if isinstance(raw, list) and len(raw) > 0:
        first = raw[0]
        first_comps = unwrap_qml(first.get("components")) if isinstance(first, dict) else None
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
                raw_terms = unwrap_qml(blk.get("components")) or []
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
    raw = unwrap_qml(model_terms_opt)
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


def format_level_value(val: Any) -> str:
    """Format a factor level cleanly (`0`/`1` ints without `.0`, strings intact)."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isfinite(fv) and fv.is_integer():
            return str(int(fv))
        return str(fv)
    return str(val)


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
    return sep.join(disp_map.get(v, jg.decode_label(v)) for v in term_vars)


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
            start = 0 if full_levels else 1
            return [((codes == k).astype(np.float64), False, None) for k in range(start, len(lvls))]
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


def vovk_sellke_mpr(p: float) -> float:
    """Vovk-Sellke Maximum p-Ratio: 1 / (-e * p * ln(p)) for p < 1/e, else 1.0."""
    if not math.isfinite(p) or p < 0.0:
        return float("nan")
    if p <= 0.0:
        return float("inf")
    if p >= 1.0 / math.e:
        return 1.0
    return 1.0 / (-math.e * p * math.log(p))


def concordance_vector(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized Kendall concordance vector C[i] = sum_{j != i} sign((x_i - x_j)(y_i - y_j))."""
    n = len(x)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    block = 256
    for s in range(0, n, block):
        jasp.check_cancelled()
        e = min(s + block, n)
        dx = x[s:e, None] - x[None, :]
        dy = y[s:e, None] - y[None, :]
        out[s:e] = np.sum(np.sign(dx) * np.sign(dy), axis=1)
    return out


def correlation_ci(
    r: float,
    n: int,
    *,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    ci_level: float = 0.95,
    alternative: Literal["twoSided", "greater", "less"] = "twoSided",
) -> tuple[float, float]:
    """Correlation CI matching Classic jaspRegression (Fisher-z for Pearson/Spearman, concordance SE for Kendall)."""
    if not math.isfinite(r) or n < 4:
        return float("nan"), float("nan")
    alpha = 1.0 - ci_level
    z_crit = float(
        stats.norm.ppf(1.0 - alpha / 2.0)
        if alternative == "twoSided"
        else stats.norm.ppf(1.0 - alpha)
    )
    if method in ("pearson", "spearman"):
        if abs(r) >= 1.0:
            lo = 1.0 if r > 0 else -1.0
            up = lo
        else:
            z = math.atanh(r)
            se = 1.0 / math.sqrt(n - 3)
            lo = math.tanh(z - z_crit * se)
            up = math.tanh(z + z_crit * se)
    else:
        assert x is not None and y is not None
        conc = concordance_vector(x, y)
        sigma_sq = (2.0 * (n - 2) * float(np.var(conc, ddof=1)) / (n * (n - 1)) + 1.0 - r * r) * 2.0 / (n * (n - 1))
        if not math.isfinite(sigma_sq) or sigma_sq < 0.0:
            return float("nan"), float("nan")
        se = math.sqrt(sigma_sq)
        lo = max(-1.0, r - z_crit * se)
        up = min(1.0, r + z_crit * se)

    if alternative == "greater":
        up = 1.0
    elif alternative == "less":
        lo = -1.0
    return float(lo), float(up)


@functools.lru_cache(maxsize=16)
def _exact_spearman_s_pmf(n: int) -> np.ndarray:
    """Exact permutation PMF of Spearman's S = sum (R_i - i)^2 over 0..max_S for tie-free n <= 9."""
    # Works with 2*S = sum_{i=0}^{n-1} 2*(p_i - i)^2? Even simpler: sum (p_i - i)^2 is always even integer!
    # Wait: sum (R_i - i)^2 = 2 * (sum_{i<j}... wait: sum (p_i - i)^2 IS ALWAYS EVEN since sum p_i = sum i -> sum(p_i - i)=0!)
    max_s = n * (n * n - 1) // 3
    dp: dict[int, np.ndarray] = {0: np.array([1], dtype=np.int64)}
    for mask in range(1, 1 << n):
        i = mask.bit_count() - 1
        out_len = max_s + 1
        acc = np.zeros(out_len, dtype=np.int64)
        for j in range(n):
            if mask & (1 << j):
                shift = (j - i) * (j - i)
                sub = dp[mask ^ (1 << j)]
                if shift < out_len:
                    take = min(len(sub), out_len - shift)
                    acc[shift : shift + take] += sub[:take]
        dp[mask] = acc
    counts = dp[(1 << n) - 1]
    return counts.astype(np.float64) / float(math.factorial(n))


def _prho_as89_ge(js: int, n: int) -> float:
    """Best & Roberts (1975) Algorithm AS 89 upper-tail P(S >= js) for tie-free 10 <= n <= 1290 (matches R C_pRho)."""
    n3 = float(n) * (float(n) * float(n) - 1.0)
    if js <= 0:
        return 1.0
    if js > round(n3 / 3.0):
        return 0.0
    b = 1.0 / float(n)
    x = (6.0 * (float(js) - 1.0)) / n3 - 1.0
    u = x * math.sqrt(float(n) - 1.0)
    y = u * u
    c1 = 0.2274
    c2 = 0.2531
    c3 = 0.1745
    c4 = -0.0758
    c5 = 0.1033
    c6 = 0.3932
    c7 = -0.0879
    c8 = -0.0151
    c9 = 0.0072
    c10 = -0.0831
    c11 = 0.0131
    c12 = -0.00046
    t1 = b * (c1 + b * (c2 + c3 * b))
    t2 = y * b * (c4 + b * (c5 + c6 * b))
    t3 = (y ** 2) * (b ** 2) * (c7 + c8 * b)
    t4 = (y ** 3) * (b ** 2) * (c9 + c10 * b)
    t5 = (y ** 4) * (b ** 3) * c11 + (y ** 5) * (b ** 3) * c12
    p = float(stats.norm.sf(u)) + u * math.exp(-0.5 * y) * (t1 + t2 + t3 + t4 + t5)
    return min(max(p, 0.0), 1.0)


def spearman_p_value(
    rho: float,
    n: int,
    alternative: str = "twoSided",
    *,
    has_ties: bool = False,
) -> float:
    """Spearman p-value matching R `stats::cor.test` (exact DP n<=9, AS 89 10<=n<=1290 when tie-free, else t)."""
    if not math.isfinite(rho) or n < 3:
        return float("nan")

    if not has_ties and 3 <= n <= 9:
        pmf = _exact_spearman_s_pmf(n)
        n3 = float(n * (n * n - 1))
        s_obs = int(round(n3 * (1.0 - rho) / 6.0))
        s_obs = max(0, min(s_obs, len(pmf) - 1))
        # Exact S >= s_obs for "less" (rho negative => large S) and S <= s_obs for "greater" (rho positive => small S)
        p_le = float(np.sum(pmf[: s_obs + 1]))
        p_ge = float(np.sum(pmf[s_obs:]))
        if alternative == "greater":
            return min(1.0, p_le)
        if alternative == "less":
            return min(1.0, p_ge)
        half = n3 / 6.0
        if s_obs > half:
            return min(1.0, 2.0 * p_ge)
        if s_obs < half:
            return min(1.0, 2.0 * p_le)
        return 1.0

    if not has_ties and 10 <= n <= 1290:
        n3 = float(n) * (float(n) * float(n) - 1.0)
        q = n3 * (1.0 - rho) / 6.0
        # R's cor.test passes round(q) + 2*lower.tail to prho (AS 89 evaluates P(S >= js))
        js_le = int(round(q)) + 2
        js_ge = int(round(q))
        p_le = 1.0 - _prho_as89_ge(js_le, n)
        p_ge = _prho_as89_ge(js_ge, n)
        if alternative == "greater":
            return min(max(p_le, 0.0), 1.0)
        if alternative == "less":
            return min(max(p_ge, 0.0), 1.0)
        p_tail = p_ge if q > n3 / 6.0 else p_le
        return min(max(2.0 * p_tail, 0.0), 1.0)

    if abs(rho) >= 1.0:
        if alternative == "twoSided":
            return 0.0
        if (alternative == "greater" and rho > 0) or (alternative == "less" and rho < 0):
            return 0.0
        return 1.0

    t_stat = rho * math.sqrt((n - 2.0) / max(1.0 - rho * rho, 1e-15))
    if alternative == "greater":
        return float(stats.t.sf(t_stat, df=n - 2))
    if alternative == "less":
        return float(stats.t.cdf(t_stat, df=n - 2))
    return float(2.0 * stats.t.sf(abs(t_stat), df=n - 2))


def _bca_params(
    valid: np.ndarray,
    t0: float,
    jack_vals: np.ndarray | None,
) -> tuple[float, float] | None:
    if jack_vals is None or len(jack_vals) < 4:
        return None
    j_valid = jack_vals[np.isfinite(jack_vals)]
    if len(j_valid) < 4:
        return None
    prop_less = float(np.mean(valid < t0))
    if not (0.0 < prop_less < 1.0):
        return None
    z0 = float(stats.norm.ppf(prop_less))
    j_mean = float(np.mean(j_valid))
    diff = j_mean - j_valid
    denom = 6.0 * (float(np.sum(diff ** 2)) ** 1.5)
    if denom <= 1e-15:
        return None
    a = float(np.sum(diff ** 3)) / denom
    return z0, a


def bca_bootstrap_ci(
    boot_vals: np.ndarray,
    t0: float,
    jack_vals: np.ndarray | None,
    ci_level: float,
) -> tuple[float, float]:
    """BCa (with percentile fallback) confidence interval from bootstrap replicates."""
    valid = boot_vals[np.isfinite(boot_vals)]
    if len(valid) < 10 or not math.isfinite(t0):
        return float("nan"), float("nan")
    alpha = 1.0 - ci_level
    q_lo = 0.5 * alpha
    q_hi = 1.0 - 0.5 * alpha

    params = _bca_params(valid, t0, jack_vals)
    if params is not None:
        z0, a = params
        za_lo = float(stats.norm.ppf(q_lo))
        za_hi = float(stats.norm.ppf(q_hi))
        d_lo = 1.0 - a * (z0 + za_lo)
        d_hi = 1.0 - a * (z0 + za_hi)
        if abs(d_lo) > 1e-9 and abs(d_hi) > 1e-9:
            p_lo = float(stats.norm.cdf(z0 + (z0 + za_lo) / d_lo))
            p_hi = float(stats.norm.cdf(z0 + (z0 + za_hi) / d_hi))
            p_lo = min(max(p_lo, 0.001), 0.999)
            p_hi = min(max(p_hi, 0.001), 0.999)
            if p_lo < p_hi:
                return float(np.quantile(valid, p_lo)), float(np.quantile(valid, p_hi))

    return float(np.quantile(valid, q_lo)), float(np.quantile(valid, q_hi))


def bca_bootstrap_pval(
    boot_vals: np.ndarray,
    t0: float,
    jack_vals: np.ndarray | None,
    null_val: float = 0.0,
) -> float:
    """Two-sided BCa (with percentile fallback) p-value matching R `boot.pval`."""
    valid = np.sort(boot_vals[np.isfinite(boot_vals)])
    B = len(valid)
    if B < 10 or not math.isfinite(t0):
        return float("nan")
    params = _bca_params(valid, t0, jack_vals)

    def _bounds(alpha: float) -> tuple[float, float]:
        q_lo = 0.5 * alpha
        q_hi = 1.0 - 0.5 * alpha
        if params is not None:
            z0, a = params
            za_lo = float(stats.norm.ppf(q_lo))
            za_hi = float(stats.norm.ppf(q_hi))
            d_lo = 1.0 - a * (z0 + za_lo)
            d_hi = 1.0 - a * (z0 + za_hi)
            if abs(d_lo) > 1e-9 and abs(d_hi) > 1e-9:
                p_lo = float(stats.norm.cdf(z0 + (z0 + za_lo) / d_lo))
                p_hi = float(stats.norm.cdf(z0 + (z0 + za_hi) / d_hi))
                return float(np.quantile(valid, min(max(p_lo, 0.0), 1.0))), float(
                    np.quantile(valid, min(max(p_hi, 0.0), 1.0))
                )
        return float(np.quantile(valid, q_lo)), float(np.quantile(valid, q_hi))

    lo_max, hi_max = _bounds(1.0 - 1e-10)
    if lo_max <= null_val <= hi_max:
        return 1.0
    lo_min, hi_min = _bounds(1e-10)
    if not (lo_min <= null_val <= hi_min):
        return 1.0 / float(B + 1)

    lo_a, hi_a = 1e-10, 1.0 - 1e-10
    for _ in range(40):
        mid = 0.5 * (lo_a + hi_a)
        b_lo, b_hi = _bounds(mid)
        if b_lo <= null_val <= b_hi:
            lo_a = mid
        else:
            hi_a = mid
    return float(max(hi_a, 1.0 / float(B)))


def cov2cor(V: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.maximum(np.diag(V), 0.0))
    d_safe = np.where(d > 0.0, d, 1.0)
    R = V / np.outer(d_safe, d_safe)
    np.fill_diagonal(R, 1.0)
    return R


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
    norms = np.sqrt(np.sum(X ** 2, axis=0))
    if np.any(norms <= 0.0):
        return None
    Z = X / norms[None, :]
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
    ss = float(np.sum(resid ** 2))
    if n < 3 or ss <= 0.0:
        return float("nan"), float("nan"), float("nan")
    dw = float(np.sum(np.diff(resid) ** 2)) / ss
    ac = float(np.sum(resid[1:] * resid[:-1])) / ss

    # Compute tr(MA) and tr((MA)^2) in O(n * p^2) without forming n x n matrices!
    Q, _ = np.linalg.qr(X, mode="reduced")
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


def multivariate_shapiro(mat: np.ndarray) -> tuple[float, float]:
    """Villasenor-Alva & Gonzalez-Estrada generalized Shapiro-Wilk test for MVN (`mvShapiroTest`)."""
    mat = np.asarray(mat, dtype=np.float64)
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, p = mat.shape
    if p == 1:
        if n < 3 or n > 5000 or float(np.std(mat[:, 0], ddof=1)) <= 0.0:
            return float("nan"), float("nan")
        res = stats.shapiro(mat[:, 0])
        return float(res.statistic), float(res.pvalue)
    if n < 12 or n > 5000 or p < 2:
        return float("nan"), float("nan")
    S = np.cov(mat, rowvar=False)
    try:
        evals, evecs = np.linalg.eigh(S)
        if np.any(evals <= 1e-12):
            return float("nan"), float("nan")
        S_inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
        Z = (mat - np.mean(mat, axis=0)) @ S_inv_sqrt
    except np.linalg.LinAlgError:
        return float("nan"), float("nan")
    ws = [float(stats.shapiro(Z[:, j]).statistic) for j in range(p)]
    w_star = float(np.mean(ws))
    # Villasenor-Alva & Gonzalez-Estrada (2009) shifted lognormal transform on W*
    ln_n = math.log(n)
    mu = -1.5861 - 0.31082 * ln_n - 0.083751 * ln_n ** 2 + 0.0038915 * ln_n ** 3
    sd = math.exp(-0.4803 - 0.082676 * ln_n + 0.0030302 * ln_n ** 2)
    sigma2 = math.log((p - 1.0 + math.exp(sd * sd)) / p)
    mu1 = mu + 0.5 * (sd * sd) - 0.5 * sigma2
    p_val = float(stats.norm.sf(math.log(max(1.0 - w_star, 1e-12)), loc=mu1, scale=math.sqrt(sigma2)))
    return w_star, p_val


def royston_test(mat: np.ndarray) -> tuple[float, float]:
    """Royston (1995) multivariate normality test."""
    mat = np.asarray(mat, dtype=np.float64)
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, p = mat.shape
    if n < 4 or n > 2000 or p < 2:
        return float("nan"), float("nan")
    z = np.zeros(p, dtype=np.float64)
    for j in range(p):
        col = mat[:, j]
        if float(np.std(col, ddof=1)) <= 0.0:
            return float("nan"), float("nan")
        w = float(stats.shapiro(col).statistic)
        if n <= 11:
            g = -2.273 + 0.459 * n
            mu = 0.5440 - 0.39978 * n + 0.025054 * n ** 2 - 0.0006714 * n ** 3
            sd_w = math.exp(1.3822 - 0.77857 * n + 0.062767 * n ** 2 - 0.0020322 * n ** 3)
            y = -math.log(max(g - math.log(max(1.0 - w, 1e-12)), 1e-12))
        else:
            ln = math.log(n)
            mu = -1.5861 - 0.31082 * ln - 0.083751 * ln ** 2 + 0.0038915 * ln ** 3
            sd_w = math.exp(-0.4803 - 0.082676 * ln + 0.0030302 * ln ** 2)
            y = math.log(max(1.0 - w, 1e-12))
        z[j] = (y - mu) / sd_w

    r_val = stats.norm.ppf(stats.norm.cdf(-z) / 2.0) ** 2
    u = 0.715
    v = 0.21364 + 0.015124 * (math.log(n)) ** 2 - 0.0018034 * (math.log(n)) ** 3
    R = np.corrcoef(mat, rowvar=False)
    nc = (R ** 5) * (1.0 - (u / v) * (1.0 - R) ** u)
    t_off = (float(np.sum(nc)) - p) / (p ** 2 - p)
    e_val = p / (1.0 + (p - 1.0) * t_off)
    H = e_val * float(np.sum(r_val)) / p
    p_val = float(stats.chi2.sf(H, df=e_val))
    return float(H), p_val


def mardia_test(mat: np.ndarray) -> dict[str, float]:
    """Mardia's multivariate skewness and kurtosis tests."""
    mat = np.asarray(mat, dtype=np.float64)
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, p = mat.shape
    if n < 5 or p < 2:
        return {
            "skew": float("nan"),
            "skew_stat": float("nan"),
            "skew_p": float("nan"),
            "kurt": float("nan"),
            "kurt_stat": float("nan"),
            "kurt_p": float("nan"),
        }
    S = np.cov(mat, rowvar=False) * (n - 1.0) / n
    S_inv = np.linalg.pinv(S)
    xc = mat - np.mean(mat, axis=0)
    D = xc @ S_inv @ xc.T
    b1p = float(np.sum(D ** 3)) / (n ** 2)
    b2p = float(np.sum(np.diag(D) ** 2)) / n
    df_s = p * (p + 1) * (p + 2) / 6.0
    if n < 20:
        k = ((p + 1) * (n + 1) * (n + 3)) / (n * ((n + 1) * (p + 1) - 6.0))
        chi_s = n * k * b1p / 6.0
    else:
        chi_s = n * b1p / 6.0
    p_s = float(stats.chi2.sf(chi_s, df=df_s))
    z_k = (b2p - p * (p + 2.0)) / math.sqrt(8.0 * p * (p + 2.0) / n)
    p_k = float(2.0 * stats.norm.sf(abs(z_k)))
    return {
        "skew": b1p,
        "skew_stat": chi_s,
        "skew_p": p_s,
        "kurt": b2p,
        "kurt_stat": z_k,
        "kurt_p": p_k,
    }


def energy_normality_test(mat: np.ndarray, B: int = 199) -> tuple[float, float]:
    """Szekely-Rizzo Energy test for multivariate normality matching `energy::mvnorm.etest`."""
    mat = np.asarray(mat, dtype=np.float64)
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    n, d = mat.shape
    if n < 5 or d < 1:
        return float("nan"), float("nan")

    def _standardize(X: np.ndarray) -> np.ndarray | None:
        S = np.atleast_2d(np.cov(X, rowvar=False))
        evals, evecs = np.linalg.eigh(S)
        if np.any(evals <= 1e-10):
            return None
        inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
        return (X - np.mean(X, axis=0)) @ inv_sqrt

    z = _standardize(mat)
    if z is None:
        return float("nan"), float("nan")

    c_d = math.sqrt(2.0) * math.exp(math.lgamma(0.5 * (d + 1.0)) - math.lgamma(0.5 * d))
    ez_diff = math.sqrt(2.0) * c_d

    def _stat(Z: np.ndarray) -> float:
        r2 = np.sum(Z ** 2, axis=1)
        t1 = float(np.mean(c_d * special.hyp1f1(-0.5, 0.5 * d, -0.5 * r2)))
        diffs = Z[:, None, :] - Z[None, :, :]
        t3 = float(np.mean(np.sqrt(np.sum(diffs ** 2, axis=2))))
        return float(n) * (2.0 * t1 - ez_diff - t3)

    obs = _stat(z)
    rng = np.random.default_rng(1)
    ge_count = 0
    valid_b = 0
    for _ in range(B):
        jasp.check_cancelled()
        z_rep = _standardize(rng.normal(size=(n, d)))
        if z_rep is None:
            continue
        valid_b += 1
        if _stat(z_rep) >= obs:
            ge_count += 1
    p_val = (1.0 + ge_count) / (valid_b + 1.0)
    return float(obs), float(p_val)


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


def p_adjust_multi(pvals: np.ndarray, method: str) -> np.ndarray:
    """Multiple-comparison p-value adjustment (`holm`, `bonferroni`, `hommel`, `none`)."""
    m = len(pvals)
    if m <= 1 or method == "none":
        return np.clip(pvals, 0.0, 1.0)
    if method == "bonferroni":
        return np.clip(pvals * m, 0.0, 1.0)
    if method == "holm":
        order = np.argsort(pvals)
        adj = np.empty(m, dtype=np.float64)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = pvals[idx] * (m - rank)
            running_max = max(running_max, val)
            adj[idx] = min(running_max, 1.0)
        return adj
    if method == "hommel":
        # Exact Hommel (1988) step-up procedure
        order = np.argsort(pvals)
        p_s = pvals[order]
        if np.any(np.isnan(p_s)):
            return pvals.copy()
        pa = np.full(m, float(np.min(m * p_s / np.arange(1, m + 1))))
        q = pa.copy()
        for j in range(m - 1, 1, -1):
            ij = np.arange(0, m - j + 1)
            i2 = np.arange(m - j + 1, m)
            q1 = float(np.min(j * p_s[i2] / (2 + np.arange(len(i2)))))
            q[ij] = np.minimum(j * p_s[ij], q1)
            q[i2] = q[m - j]
            pa = np.maximum(pa, q)
        pa = np.maximum(pa, p_s)
        out = np.empty(m, dtype=np.float64)
        out[order] = np.clip(pa, 0.0, 1.0)
        return out
    return np.clip(pvals, 0.0, 1.0)


def matched_inclusion_bfs(
    post_probs: np.ndarray,
    prior_probs: np.ndarray,
    which_mat: np.ndarray,
) -> dict[str, np.ndarray]:
    """Matched-model inclusion Bayes factor matching Classic `BANOVAcomputMatchedInclusion`."""
    p = which_mat.shape[1]
    out_prior = np.zeros(p, dtype=np.float64)
    out_post = np.zeros(p, dtype=np.float64)
    out_bf = np.zeros(p, dtype=np.float64)

    for j in range(p):
        col_j = which_mat[:, j] > 0
        if np.all(col_j):
            out_prior[j] = 1.0
            out_post[j] = 1.0
            out_bf[j] = 1.0
            continue
        other_cols = np.delete(which_mat, j, axis=1)
        sigs = [tuple(row.tolist()) for row in other_cols]
        sigs_in = {s for s, flag in zip(sigs, col_j) if flag}
        sigs_out = {s for s, flag in zip(sigs, col_j) if not flag}
        both = sigs_in & sigs_out
        if not both:
            pr_in = float(np.sum(prior_probs[col_j]))
            po_in = float(np.sum(post_probs[col_j]))
            pr_out = float(np.sum(prior_probs[~col_j]))
            po_out = float(np.sum(post_probs[~col_j]))
        else:
            idx_in = np.array([flag and (s in both) for s, flag in zip(sigs, col_j)])
            idx_out = np.array([(not flag) and (s in both) for s, flag in zip(sigs, col_j)])
            pr_in = float(np.sum(prior_probs[idx_in]))
            po_in = float(np.sum(post_probs[idx_in]))
            pr_out = float(np.sum(prior_probs[idx_out]))
            po_out = float(np.sum(post_probs[idx_out]))

        pr_tot = pr_in + pr_out
        po_tot = po_in + po_out
        out_prior[j] = (pr_in / pr_tot) if pr_tot > 0.0 else 0.0
        out_post[j] = (po_in / po_tot) if po_tot > 0.0 else 0.0
        if pr_in > 0.0 and pr_out > 0.0 and po_out > 0.0:
            out_bf[j] = (po_in / po_out) / (pr_in / pr_out)
        elif pr_in > 0.0 and pr_out > 0.0 and po_in > 0.0:
            out_bf[j] = float("inf")
        else:
            out_bf[j] = float("nan")

    return {
        "p_incl_prior": out_prior,
        "p_excl_prior": 1.0 - out_prior,
        "p_incl": out_post,
        "p_excl": 1.0 - out_post,
        "bf_incl": out_bf,
    }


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
        X_m = np.column_stack([np.ones(len(xc)), xc])
        beta, *_ = np.linalg.lstsq(X_m, yc, rcond=None)
        resid = yc - X_m @ beta
        s2 = float(np.sum(resid ** 2)) / max(len(xc) - 2, 1)
        xtx_inv = np.linalg.pinv(X_m.T @ X_m)

        gx = np.linspace(float(xc.min()), float(xc.max()), 60)
        Xg = np.column_stack([np.ones(len(gx)), gx])
        gy = Xg @ beta
        se_fit = np.sqrt(np.maximum(s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1), 0.0))
        t_pi = float(stats.t.ppf(0.5 + 0.5 * pi_level, df=max(len(xc) - 2, 1)))
        se_pred = np.sqrt(np.maximum(s2 + se_fit ** 2, 0.0))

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
        hx = jg.histogram(xc, show_density_curve=True, x_label=x_label, y_label="Density", width=width, height=85)
        return alt.vconcat(hx, main_chart, spacing=6)

    return main_chart


def correlation_matrix_grid(
    columns: Sequence[np.ndarray],
    var_labels: Sequence[str],
    *,
    show_density: bool = True,
    stat_mat: np.ndarray | None = None,
    stat_prefix: str = "r",
    cell_size: int = 145,
    use_ranks: bool = False,
    lower_panels: dict[tuple[int, int], alt.TopLevelMixin] | None = None,
    scatter_upper: bool = False,
) -> alt.VConcatChart | None:
    """NxN correlation matrix plot with non-colliding subcharts (`selectable=False`)."""
    p = len(columns)
    if p < 2:
        return None
    max_p = min(p, 6)
    base_labels = [jg.decode_label(lbl) for lbl in var_labels[:max_p]]
    labels = [f"Ranks of {lbl}" for lbl in base_labels] if use_ranks else base_labels

    def _scatter_cell(xc: np.ndarray, yc: np.ndarray, ax_x_title: str | None, ax_y_title: str | None) -> alt.Chart | alt.LayerChart:
        if len(xc) < 3:
            return (
                alt.Chart(pl.DataFrame([{"lbl": "n < 3"}]))
                .mark_text(fontSize=10)
                .encode(text="lbl:N")
                .properties(width=cell_size, height=cell_size)
            )
        if use_ranks:
            xc = stats.rankdata(xc, method="average")
            yc = stats.rankdata(yc, method="average")
        pt_df = pl.DataFrame({"x": xc.tolist(), "y": yc.tolist()})
        x_e = alt.X("x:Q", title=ax_x_title or None, scale=alt.Scale(zero=False))
        y_e = alt.Y("y:Q", title=ax_y_title or None, scale=alt.Scale(zero=False))
        sub_layers: list[alt.Chart] = [
            alt.Chart(pt_df).mark_circle(size=22, opacity=0.6, clip=True).encode(x=x_e, y=y_e)
        ]
        if float(np.ptp(xc)) > 0.0:
            slope, inter = np.polyfit(xc, yc, 1)
            gx = [float(xc.min()), float(xc.max())]
            gy = [float(inter + slope * gx[0]), float(inter + slope * gx[1])]
            sub_layers.append(
                alt.Chart(pl.DataFrame({"x": gx, "y": gy}))
                .mark_line(strokeWidth=1.5, clip=True)
                .encode(x=x_e, y=y_e)
            )
        return alt.layer(*sub_layers).properties(width=cell_size, height=cell_size)

    vrows: list[alt.HConcatChart] = []
    for i in range(max_p):
        hcells: list[alt.TopLevelMixin] = []
        for j in range(max_p):
            if i == j:
                vals = np.asarray(columns[i], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if use_ranks and len(vals) > 0:
                    vals = stats.rankdata(vals, method="average")
                if show_density and len(vals) >= 3 and float(np.ptp(vals)) > 0.0:
                    hcells.append(
                        jg.histogram(
                            vals,
                            show_density_curve=True,
                            x_label=labels[i] if i == max_p - 1 else "",
                            y_label="Density" if j == 0 else "",
                            width=cell_size,
                            height=cell_size,
                        )
                    )
                else:
                    hcells.append(
                        alt.Chart(pl.DataFrame([{"lbl": labels[i]}]))
                        .mark_text(fontSize=11, fontWeight="bold")
                        .encode(text="lbl:N")
                        .properties(width=cell_size, height=cell_size)
                    )
            elif (i < j and scatter_upper) or (i > j and not scatter_upper):
                xv = np.asarray(columns[j], dtype=np.float64)
                yv = np.asarray(columns[i], dtype=np.float64)
                ok = np.isfinite(xv) & np.isfinite(yv)
                hcells.append(
                    _scatter_cell(
                        xv[ok],
                        yv[ok],
                        labels[j] if i == max_p - 1 else None,
                        labels[i] if j == 0 else None,
                    )
                )
            elif i > j and scatter_upper:
                panel = (lower_panels or {}).get((i, j))
                if panel is not None:
                    hcells.append(panel)
                else:
                    hcells.append(
                        alt.Chart(pl.DataFrame([{"lbl": ""}]))
                        .mark_text(fontSize=1)
                        .encode(text="lbl:N")
                        .properties(width=cell_size, height=cell_size)
                    )
            else:
                if stat_mat is not None:
                    val = float(stat_mat[i, j])
                else:
                    xv = np.asarray(columns[i], dtype=np.float64)
                    yv = np.asarray(columns[j], dtype=np.float64)
                    ok = np.isfinite(xv) & np.isfinite(yv)
                    val = float(np.corrcoef(xv[ok], yv[ok])[0, 1]) if np.sum(ok) >= 3 else float("nan")
                txt = f"{stat_prefix} = {val:.3f}" if math.isfinite(val) else "NA"
                hcells.append(
                    alt.Chart(pl.DataFrame([{"lbl": txt}]))
                    .mark_text(fontSize=11)
                    .encode(text="lbl:N")
                    .properties(width=cell_size, height=cell_size)
                )
        vrows.append(alt.hconcat(*hcells))
    return alt.vconcat(*vrows).resolve_scale(x="independent", y="independent", color="independent")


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
