"""Generalized Linear Model (6 families x 9 links, Firth/Multinomial/Ordinal, Profile CIs, EMMs, Q-Res, Export)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, Field, field_validator, model_validator
from scipy import optimize, special, stats

import jasp
import jasp_graphs as jg

from ._common import (
    DesignMatrix,
    build_design_matrix,
    coerce_float,
    coerce_single_str,
    coerce_str_list,
    cov2cor,
    extract_df_with_row_ids,
    factor_levels_and_codes,
    format_level_value,
    normalize_ci_level,
    p_adjust_multi,
    parse_flat_terms,
    plot_factor_residuals,
    plot_multi_interval,
    remap_term_dict,
    resolve_dm_labels,
    safe_std,
    scatter_with_fit,
    unwrap_qml,
    vif_from_vcov,
)


class GeneralizedLinearModelOptions(BaseModel):
    dependent: str = ""
    covariates: list[str] = Field(default_factory=list)
    factors: list[str] = Field(default_factory=list)
    weights: str = ""
    offset: str = ""
    family: Literal[
        "bernoulli", "binomial", "gaussian", "gamma", "inverseGaussian", "poisson", "other"
    ] = "bernoulli"
    link: Literal[
        "logit", "probit", "cauchit", "cloglog", "identity", "log", "sqrt", "inverse", "1/mu^2"
    ] = "logit"
    otherGlmModel: Literal["multinomialLogistic", "ordinalLogistic", "firthLogistic"] = "multinomialLogistic"
    brantTest: bool = False
    modelTerms: Any = Field(default_factory=list)
    interceptTerm: bool = True
    devianceGoodnessOfFit: bool = False
    pearsonGoodnessOfFit: bool = False
    coefficientEstimate: bool = True
    coefficientCi: bool = False
    coefficientCiLevel: float = 0.95
    quantileResidualOutlierTable: bool = False
    quantileResidualOutlierTableTopN: int = 3
    standardizedResidualOutlierTable: bool = False
    standardizedResidualOutlierTableTopN: int = 3
    studentizedResidualOutlierTable: bool = False
    studentizedResidualOutlierTableTopN: int = 3
    tolerance: bool = False
    vif: bool = False
    marginalMeansVars: list[str] = Field(default_factory=list)
    marginalMeansCi: bool = False
    marginalMeansCiWidth: float = 0.95
    marginalMeansSd: float = 1.0
    marginalMeansComparison: bool = False
    marginalMeansComparisonWith: float = 0.0
    marginalMeansResponse: bool = True
    marginalMeansContrast: bool = False
    marginalMeansPAdjustment: Literal[
        "holm", "mvt", "scheffe", "tukey", "none", "bonferroni", "hommel"
    ] = "holm"
    contrasts: list[Any] = Field(default_factory=list)
    devianceResidualVsFittedPlot: bool = False
    devianceResidualVsPredictorPlot: bool = False
    devianceResidualQqPlot: bool = False
    pearsonResidualVsFittedPlot: bool = False
    pearsonResidualVsPredictorPlot: bool = False
    pearsonResidualQqPlot: bool = False
    quantileResidualVsFittedPlot: bool = False
    quantileResidualVsPredictorPlot: bool = False
    quantileResidualQqPlot: bool = False
    partialResidualPlot: bool = False
    workingResponseVsLinearPredictorPlot: bool = False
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
    setSeed: bool = False
    seed: int = 1
    plotWidth: int = 480
    plotHeight: int = 320

    @field_validator("dependent", "weights", "offset", mode="before")
    @classmethod
    def _coerce_single(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("covariates", "factors", "marginalMeansVars", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("coefficientCiLevel", "marginalMeansCiWidth"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in (
            "quantileResidualOutlierTableTopN",
            "standardizedResidualOutlierTableTopN",
            "studentizedResidualOutlierTableTopN",
            "seed",
            "plotWidth",
            "plotHeight",
        ):
            if k in out:
                fv = coerce_float(out[k])
                if fv is not None:
                    out[k] = int(round(fv))
        return out


_ALLOWED_LINKS: dict[str, tuple[str, ...]] = {
    "bernoulli": ("logit", "probit", "cauchit", "cloglog", "log"),
    "binomial": ("logit", "probit", "cauchit", "cloglog", "log"),
    "gaussian": ("identity", "log", "inverse"),
    "gamma": ("inverse", "identity", "log"),
    "inverseGaussian": ("1/mu^2", "inverse", "identity", "log"),
    "poisson": ("log", "identity", "sqrt"),
}


def _link_fun(link: str, mu: np.ndarray) -> np.ndarray:
    if link == "identity":
        return mu
    if link == "log":
        return np.log(np.maximum(mu, 1e-15))
    if link == "sqrt":
        return np.sqrt(np.maximum(mu, 0.0))
    if link == "inverse":
        return 1.0 / np.where(np.abs(mu) > 1e-15, mu, 1e-15)
    if link == "1/mu^2":
        return 1.0 / np.maximum(mu ** 2, 1e-15)
    mu_c = np.clip(mu, 1e-15, 1.0 - 1e-15)
    if link == "logit":
        return np.log(mu_c / (1.0 - mu_c))
    if link == "probit":
        return stats.norm.ppf(mu_c)
    if link == "cauchit":
        return stats.cauchy.ppf(mu_c)
    if link == "cloglog":
        return np.log(-np.log(1.0 - mu_c))
    raise ValueError(f"Unsupported link '{link}'")


def _link_inv(link: str, eta: np.ndarray) -> np.ndarray:
    if link == "identity":
        return eta
    if link == "log":
        return np.exp(np.clip(eta, -30.0, 30.0))
    if link == "sqrt":
        return np.maximum(eta, 1e-8) ** 2
    if link == "inverse":
        return 1.0 / np.where(np.abs(eta) > 1e-12, eta, np.sign(eta) * 1e-12 + 1e-12)
    if link == "1/mu^2":
        return 1.0 / np.sqrt(np.maximum(eta, 1e-12))
    eta_c = np.clip(eta, -30.0, 30.0)
    if link == "logit":
        return special.expit(eta_c)
    if link == "probit":
        return np.clip(stats.norm.cdf(eta_c), 1e-15, 1.0 - 1e-15)
    if link == "cauchit":
        return np.clip(stats.cauchy.cdf(eta_c), 1e-15, 1.0 - 1e-15)
    if link == "cloglog":
        return np.clip(-np.expm1(-np.exp(np.clip(eta, -30.0, 7.0))), 1e-15, 1.0 - 1e-15)
    raise ValueError(f"Unsupported link '{link}'")


def _dmu_deta(link: str, eta: np.ndarray, mu: np.ndarray) -> np.ndarray:
    if link == "identity":
        return np.ones_like(eta)
    if link == "log":
        return np.maximum(mu, 1e-15)
    if link == "sqrt":
        return 2.0 * np.sqrt(np.maximum(mu, 1e-15))
    if link == "inverse":
        return -(mu ** 2)
    if link == "1/mu^2":
        return -0.5 * (mu ** 3)
    if link == "logit":
        return np.maximum(mu * (1.0 - mu), 1e-15)
    if link == "probit":
        return np.maximum(stats.norm.pdf(np.clip(eta, -30.0, 30.0)), 1e-15)
    if link == "cauchit":
        return np.maximum(stats.cauchy.pdf(np.clip(eta, -30.0, 30.0)), 1e-15)
    if link == "cloglog":
        e_eta = np.exp(np.clip(eta, -30.0, 7.0))
        return np.maximum((1.0 - mu) * e_eta, 1e-15)
    raise ValueError(f"Unsupported link '{link}'")


def _family_var(family: str, mu: np.ndarray) -> np.ndarray:
    if family == "gaussian":
        return np.ones_like(mu)
    if family in ("bernoulli", "binomial"):
        return np.maximum(mu * (1.0 - mu), 1e-15)
    if family == "poisson":
        return np.maximum(mu, 1e-15)
    if family == "gamma":
        return np.maximum(mu ** 2, 1e-15)
    if family == "inverseGaussian":
        return np.maximum(mu ** 3, 1e-15)
    raise ValueError(f"Unsupported family '{family}'")


def _dev_resids_vec(family: str, y: np.ndarray, mu: np.ndarray, w: np.ndarray) -> np.ndarray:
    if family == "gaussian":
        return w * ((y - mu) ** 2)
    if family in ("bernoulli", "binomial"):
        mu_c = np.clip(mu, 1e-15, 1.0 - 1e-15)
        t1 = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mu_c), 0.0)
        t0 = np.where(y < 1.0, (1.0 - y) * np.log(np.maximum(1.0 - y, 1e-15) / (1.0 - mu_c)), 0.0)
        return 2.0 * w * (t1 + t0)
    if family == "poisson":
        mu_c = np.maximum(mu, 1e-15)
        t = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mu_c), 0.0)
        return 2.0 * w * np.maximum(t - (y - mu_c), 0.0)
    if family == "gamma":
        mu_c = np.maximum(mu, 1e-15)
        y_c = np.maximum(y, 1e-15)
        return 2.0 * w * np.maximum(-np.log(y_c / mu_c) + (y_c - mu_c) / mu_c, 0.0)
    if family == "inverseGaussian":
        mu_c = np.maximum(mu, 1e-15)
        y_c = np.maximum(y, 1e-15)
        return w * ((y_c - mu_c) ** 2) / (y_c * (mu_c ** 2))
    raise ValueError(f"Unsupported family '{family}'")


def _valid_eta(family: str, link: str, eta: np.ndarray) -> bool:
    if not np.all(np.isfinite(eta)):
        return False
    if link in ("1/mu^2", "sqrt"):
        return bool(np.all(eta > 0.0))
    if link == "inverse":
        if family in ("gamma", "inverseGaussian"):
            return bool(np.all(eta > 0.0))
        return bool(np.all(np.abs(eta) > 1e-12))
    return True


def _valid_mu(family: str, mu: np.ndarray) -> bool:
    if not np.all(np.isfinite(mu)):
        return False
    if family in ("bernoulli", "binomial"):
        return bool(np.all((mu > 0.0) & (mu < 1.0)))
    if family in ("poisson", "gamma", "inverseGaussian"):
        return bool(np.all(mu > 0.0))
    return True


def _glm_aic_bic(
    family: str,
    y: np.ndarray,
    mu: np.ndarray,
    w: np.ndarray,
    dev: float,
    rank: int,
    n_obs: int,
    *,
    y_scale: float = 1.0,
) -> tuple[float, float]:
    """Exact R `stats::AIC(glm)` and `stats::BIC(glm)` across all 6 families."""
    w_sum = float(np.sum(w))
    if family == "gaussian":
        log_dev = math.log(max(dev, 1e-300)) + 2.0 * math.log(y_scale)
        ll = 0.5 * (float(np.sum(np.log(w))) - n_obs * (math.log(2.0 * math.pi) + 1.0 - math.log(n_obs) + log_dev))
        k_ll = rank + 1
    elif family == "bernoulli":
        mu_c = np.clip(mu, 1e-15, 1.0 - 1e-15)
        ll = float(np.sum(w * (y * np.log(mu_c) + (1.0 - y) * np.log(1.0 - mu_c))))
        k_ll = rank
    elif family == "binomial":
        mu_c = np.clip(mu, 1e-15, 1.0 - 1e-15)
        m_trials = w
        k_succ = np.round(y * m_trials)
        const = special.gammaln(m_trials + 1.0) - special.gammaln(k_succ + 1.0) - special.gammaln(m_trials - k_succ + 1.0)
        ll = float(np.sum(const + k_succ * np.log(mu_c) + (m_trials - k_succ) * np.log(1.0 - mu_c)))
        k_ll = rank
    elif family == "poisson":
        mu_c = np.maximum(mu, 1e-15)
        ll = float(np.sum(w * (y * np.log(mu_c) - mu_c - special.gammaln(y + 1.0))))
        k_ll = rank
    elif family == "gamma":
        disp_mle = max(dev / max(w_sum, 1e-12), 1e-12)
        a = 1.0 / disp_mle
        ll = float(np.sum(w * stats.gamma.logpdf(np.maximum(y, 1e-15), a=a, scale=np.maximum(mu, 1e-15) * disp_mle)))
        k_ll = rank + 1
    elif family == "inverseGaussian":
        neg_2ll = w_sum * (math.log(max(dev / max(w_sum, 1e-12), 1e-30) * 2.0 * math.pi) + 1.0) + 3.0 * float(np.sum(w * np.log(np.maximum(y, 1e-15))))
        ll = -0.5 * neg_2ll
        k_ll = rank + 1
    else:
        return float("nan"), float("nan")
    aic = -2.0 * ll + 2.0 * k_ll
    bic = -2.0 * ll + math.log(max(n_obs, 1)) * k_ll
    return float(aic), float(bic)


def _fit_edm_glm(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    offset: np.ndarray,
    family: str,
    link: str,
    *,
    has_intercept: bool,
    max_iter: int = 50,
    tol: float = 1e-9,
    start_beta: np.ndarray | None = None,
) -> dict[str, Any]:
    """Damped IRLS matching R `stats::glm.fit`."""
    n, p = X.shape
    y_scale = 1.0
    if family == "gaussian" and link == "identity" and n > 0:
        ymx = float(np.max(np.abs(y)))
        if math.isfinite(ymx) and ymx > 0.0:
            y_scale = ymx
    y_work = y / y_scale if y_scale != 1.0 else y
    off_work = offset / y_scale if y_scale != 1.0 else offset

    if p > 0:
        col_scales = np.max(np.abs(X), axis=0)
        col_scales = np.where((col_scales > 0.0) & np.isfinite(col_scales), col_scales, 1.0)
        Xs = X / col_scales[None, :]
        _, R_chk = np.linalg.qr(Xs * np.sqrt(w)[:, None], mode="reduced")
        diag_r = np.abs(np.diag(R_chk))
        r_tol = 1e-7 * (diag_r[0] if diag_r[0] > 0.0 else 1.0)
        keep_idx = [j for j in range(p) if diag_r[j] > r_tol]
        if not keep_idx:
            keep_idx = [0]
    else:
        col_scales = np.empty(0, dtype=np.float64)
        Xs = X
        keep_idx = []
    rank = len(keep_idx)
    cs_act = col_scales[keep_idx] if rank > 0 else np.empty(0, dtype=np.float64)
    Xa = Xs[:, keep_idx] if rank > 0 else np.empty((n, 0), dtype=np.float64)

    # Family initialization matching R
    if family in ("bernoulli", "binomial"):
        mu = (w * y_work + 0.5) / (w + 1.0)
    elif family == "poisson":
        mu = y_work + 0.1
    elif family in ("gamma", "inverseGaussian"):
        mu = np.maximum(y_work, 1e-4)
    else:
        mu = y_work.copy()
        if link == "log":
            mu = np.maximum(mu, 1e-4)
        elif link == "inverse":
            mu = np.where(np.abs(mu) > 1e-4, mu, 1e-4)

    use_start = False
    if start_beta is not None and rank > 0:
        start_beta_s = (start_beta * cs_act) / y_scale
        eta_try = Xa @ start_beta_s + off_work
        if _valid_eta(family, link, eta_try):
            mu_try = _link_inv(link, eta_try)
            if _valid_mu(family, mu_try):
                beta_a = start_beta_s.copy()
                eta = eta_try
                mu = mu_try
                use_start = True
    if not use_start:
        eta = _link_fun(link, mu)
        if not _valid_eta(family, link, eta) or not _valid_mu(family, _link_inv(link, eta)):
            mu_fb = np.full(n, max(float(np.mean(y_work)), 1e-4), dtype=np.float64)
            eta = _link_fun(link, mu_fb)
            mu = _link_inv(link, eta)
        if rank > 0 and start_beta is not None:
            try:
                beta_a, *_ = np.linalg.lstsq(Xa, eta - off_work, rcond=None)
                eta_ls = Xa @ beta_a + off_work
                if _valid_eta(family, link, eta_ls) and _valid_mu(family, _link_inv(link, eta_ls)):
                    eta = eta_ls
                    mu = _link_inv(link, eta)
                else:
                    beta_a = np.zeros(rank, dtype=np.float64)
            except np.linalg.LinAlgError:
                beta_a = np.zeros(rank, dtype=np.float64)
        else:
            beta_a = np.zeros(rank, dtype=np.float64)

    dev_old = float(np.sum(_dev_resids_vec(family, y_work, mu, w)))
    if rank == 0:
        eta = off_work.copy()
        if not _valid_eta(family, link, eta):
            return {
                "beta": np.empty(0), "se": np.empty(0), "stat": np.empty(0), "p": np.empty(0),
                "vcov": np.empty((0, 0)), "vcov_s": np.empty((0, 0)), "keep_idx": [], "rank": 0, "disp": 1.0,
                "disp_s": 1.0, "dev_s": float("inf"), "y_scale": y_scale,
                "est_disp": family in ("gaussian", "gamma", "inverseGaussian"),
                "fitted": np.full(n, float("nan")), "linear_pred": eta * y_scale,
                "deviance": float("inf"), "aic": float("nan"), "bic": float("nan"),
                "df_resid": n, "hat": np.zeros(n),
                "res_raw": np.full(n, float("nan")), "res_dev": np.full(n, float("nan")),
                "res_pear": np.full(n, float("nan")), "res_work": np.full(n, float("nan")),
                "res_dev_s": np.full(n, float("nan")), "res_pear_s": np.full(n, float("nan")),
            }
        mu = _link_inv(link, eta)
        if not _valid_mu(family, mu):
            return {
                "beta": np.empty(0), "se": np.empty(0), "stat": np.empty(0), "p": np.empty(0),
                "vcov": np.empty((0, 0)), "vcov_s": np.empty((0, 0)), "keep_idx": [], "rank": 0, "disp": 1.0,
                "disp_s": 1.0, "dev_s": float("inf"), "y_scale": y_scale,
                "est_disp": family in ("gaussian", "gamma", "inverseGaussian"),
                "fitted": np.full(n, float("nan")), "linear_pred": eta * y_scale,
                "deviance": float("inf"), "aic": float("nan"), "bic": float("nan"),
                "df_resid": n, "hat": np.zeros(n),
                "res_raw": np.full(n, float("nan")), "res_dev": np.full(n, float("nan")),
                "res_pear": np.full(n, float("nan")), "res_work": np.full(n, float("nan")),
                "res_dev_s": np.full(n, float("nan")), "res_pear_s": np.full(n, float("nan")),
            }
        d_i_s = _dev_resids_vec(family, y_work, mu, w)
        dev_s = float(np.sum(d_i_s))
        pear_s = np.sqrt(w) * (y_work - mu) / np.sqrt(_family_var(family, mu))
        res_dev_s = np.sign(y_work - mu) * np.sqrt(np.maximum(d_i_s, 0.0))
        df_r = n
        est_disp = family in ("gaussian", "gamma", "inverseGaussian")
        disp_s = float(np.sum(pear_s ** 2) / max(df_r, 1)) if est_disp else 1.0
        with np.errstate(over="ignore"):
            y_sc_sq = np.float64(y_scale) ** 2
            dev_final = float(np.float64(dev_s) * y_sc_sq) if y_scale != 1.0 else dev_s
            disp = float(np.float64(disp_s) * y_sc_sq) if (est_disp and y_scale != 1.0) else disp_s
        aic, bic = _glm_aic_bic(family, y_work, mu, w, dev_s, 0, n, y_scale=y_scale)
        return {
            "beta": np.empty(0),
            "se": np.empty(0),
            "stat": np.empty(0),
            "p": np.empty(0),
            "vcov": np.empty((0, 0)),
            "vcov_s": np.empty((0, 0)),
            "keep_idx": [],
            "rank": 0,
            "disp": disp,
            "disp_s": disp_s,
            "dev_s": dev_s,
            "y_scale": y_scale,
            "est_disp": est_disp,
            "fitted": mu * y_scale,
            "linear_pred": eta * y_scale,
            "deviance": dev_final,
            "aic": aic,
            "bic": bic,
            "df_resid": df_r,
            "hat": np.zeros(n),
            "res_raw": (y_work - mu) * y_scale,
            "res_dev": res_dev_s * y_scale,
            "res_pear": pear_s * y_scale,
            "res_dev_s": res_dev_s,
            "res_pear_s": pear_s,
            "res_work": ((y_work - mu) / _dmu_deta(link, eta, mu)) * y_scale,
        }

    for _it in range(max_iter):
        v_mu = _family_var(family, mu)
        dmu = _dmu_deta(link, eta, mu)
        wt = w * (dmu ** 2) / v_mu
        wt = np.maximum(wt, 1e-14)
        z_resp = (eta - off_work) + (y_work - mu) / dmu
        sq_wt = np.sqrt(wt)
        try:
            beta_new, *_ = np.linalg.lstsq(Xa * sq_wt[:, None], z_resp * sq_wt, rcond=None)
        except np.linalg.LinAlgError:
            break

        step_dir = beta_new - beta_a
        scale = 1.0
        accepted = False
        for _halve in range(25):
            cand = beta_a + scale * step_dir
            eta_c = Xa @ cand + off_work
            if _valid_eta(family, link, eta_c):
                mu_c = _link_inv(link, eta_c)
                if _valid_mu(family, mu_c):
                    dev_c = float(np.sum(_dev_resids_vec(family, y_work, mu_c, w)))
                    if math.isfinite(dev_c) and (
                        (_it == 0 and not use_start) or dev_c <= dev_old + 1e-6 or np.max(np.abs(scale * step_dir)) < tol
                    ):
                        beta_a = cand
                        eta = eta_c
                        mu = mu_c
                        rel = abs(dev_c - dev_old) / (0.1 + abs(dev_c))
                        dev_old = dev_c
                        accepted = True
                        break
            scale *= 0.5
        if not accepted:
            break
        if scale == 1.0 and rel < tol:
            break

    eta = Xa @ beta_a + off_work
    mu = _link_inv(link, eta)
    d_i_s = _dev_resids_vec(family, y_work, mu, w)
    dev_s = float(np.sum(d_i_s))
    v_mu = _family_var(family, mu)
    dmu = _dmu_deta(link, eta, mu)
    wt = np.maximum(w * (dmu ** 2) / v_mu, 1e-14)
    sq_wt = np.sqrt(wt)
    Q, R = np.linalg.qr(Xa * sq_wt[:, None], mode="reduced")
    R_inv = np.linalg.inv(R)
    xtwx_inv_s = R_inv @ R_inv.T
    hat = np.sum(Q ** 2, axis=1)

    res_pear_s = np.sqrt(w) * (y_work - mu) / np.sqrt(v_mu)
    res_dev_s = np.sign(y_work - mu) * np.sqrt(np.maximum(d_i_s, 0.0))
    res_work = ((y_work - mu) / dmu) * y_scale
    res_raw = (y_work - mu) * y_scale

    df_r = n - rank
    est_disp = family in ("gaussian", "gamma", "inverseGaussian")
    disp_s = float(np.sum(res_pear_s ** 2) / df_r) if (est_disp and df_r > 0) else 1.0
    vcov_a_s = disp_s * xtwx_inv_s

    beta = np.full(p, float("nan"), dtype=np.float64)
    se = np.full(p, float("nan"), dtype=np.float64)
    stat_v = np.full(p, float("nan"), dtype=np.float64)
    pvals = np.full(p, float("nan"), dtype=np.float64)
    vcov = np.full((p, p), float("nan"), dtype=np.float64)
    vcov_s = np.full((p, p), float("nan"), dtype=np.float64)

    se_a_s = np.sqrt(np.maximum(np.diag(vcov_a_s), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_a = beta_a / np.where(se_a_s > 0.0, se_a_s, float("nan"))
    p_a = (
        2.0 * stats.t.sf(np.abs(t_a), df=max(df_r, 1))
        if est_disp
        else 2.0 * stats.norm.sf(np.abs(t_a))
    )

    beta[keep_idx] = (beta_a * y_scale) / cs_act
    se[keep_idx] = (se_a_s * y_scale) / cs_act
    stat_v[keep_idx] = t_a
    pvals[keep_idx] = p_a
    vcov_s[np.ix_(keep_idx, keep_idx)] = vcov_a_s
    with np.errstate(over="ignore", invalid="ignore"):
        y_sc_sq = np.float64(y_scale) ** 2
        sv = np.float64(y_scale) / cs_act
        vcov[np.ix_(keep_idx, keep_idx)] = (vcov_a_s * sv[:, None]) * sv[None, :]
        dev_final = float(np.float64(dev_s) * y_sc_sq) if y_scale != 1.0 else dev_s
        disp = float(np.float64(disp_s) * y_sc_sq) if (est_disp and y_scale != 1.0) else disp_s

    aic, bic = _glm_aic_bic(family, y_work, mu, w, dev_s, rank, n, y_scale=y_scale)
    return {
        "beta": beta,
        "se": se,
        "stat": stat_v,
        "p": pvals,
        "vcov": vcov,
        "vcov_s": vcov_s,
        "keep_idx": keep_idx,
        "rank": int(rank),
        "disp": float(disp),
        "disp_s": float(disp_s),
        "dev_s": float(dev_s),
        "y_scale": float(y_scale),
        "est_disp": est_disp,
        "fitted": mu * y_scale,
        "linear_pred": eta * y_scale,
        "deviance": float(dev_final),
        "aic": aic,
        "bic": bic,
        "df_resid": int(df_r),
        "hat": hat,
        "res_raw": res_raw,
        "res_dev": res_dev_s * y_scale,
        "res_pear": res_pear_s * y_scale,
        "res_dev_s": res_dev_s,
        "res_pear_s": res_pear_s,
        "res_work": res_work,
    }


def _profile_ci_glm(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    offset: np.ndarray,
    family: str,
    link: str,
    fit_res: dict[str, Any],
    ci_level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Profile-likelihood CIs matching `MASS::confint.glm` (t threshold for dispersion families)."""
    p = X.shape[1]
    keep_idx = fit_res["keep_idx"]
    disp_s = max(float(fit_res.get("disp_s", fit_res["disp"])), 1e-300)
    # Match MASS::confint.glm (normal profile deviance threshold scaled by dispersion)
    crit = float(stats.norm.ppf(0.5 + 0.5 * ci_level))
    thresh_s = (crit ** 2) * disp_s
    d_min_s = float(fit_res.get("dev_s", fit_res["deviance"]))

    lo = np.full(p, float("nan"), dtype=np.float64)
    hi = np.full(p, float("nan"), dtype=np.float64)

    for k in keep_idx:
        b_hat = float(fit_res["beta"][k])
        se_k = float(fit_res["se"][k])
        if not math.isfinite(b_hat) or not math.isfinite(se_k) or se_k <= 0.0:
            continue
        other_cols = [c for c in keep_idx if c != k]
        Xo = X[:, other_cols] if other_cols else np.empty((len(y), 0), dtype=np.float64)
        xk = X[:, k]
        b_other_init = np.array([fit_res["beta"][c] for c in other_cols], dtype=np.float64)
        vcov_full = fit_res.get("vcov")
        if vcov_full is not None and len(other_cols) > 0 and math.isfinite(float(vcov_full[k, k])) and float(vcov_full[k, k]) > 0.0:
            tan_slope = np.array([float(vcov_full[c, k]) / float(vcov_full[k, k]) for c in other_cols], dtype=np.float64)
            if not np.all(np.isfinite(tan_slope)):
                tan_slope = np.zeros(len(other_cols), dtype=np.float64)
        else:
            tan_slope = np.zeros(len(other_cols), dtype=np.float64)

        def _prof_obj_z(z_step: float) -> float:
            bk_val = b_hat + z_step * se_k
            off_k = offset + xk * bk_val
            b_warm = (b_other_init + tan_slope * (z_step * se_k)) if len(other_cols) > 0 else None
            sub = _fit_edm_glm(
                Xo,
                y,
                w,
                off_k,
                family,
                link,
                has_intercept=False,
                max_iter=35,
                start_beta=b_warm,
            )
            d_sub_s = float(sub.get("dev_s", sub["deviance"]))
            if not math.isfinite(d_sub_s):
                return 1e9
            return d_sub_s - d_min_s - thresh_s

        wald_lo = b_hat - crit * se_k
        wald_hi = b_hat + crit * se_k
        for side, step_dir in (("lo", -1.0), ("hi", 1.0)):
            bound = wald_lo if side == "lo" else wald_hi
            found = float("nan")
            za = 0.0
            zb = step_dir * max(crit * 1.15, 1e-4)
            try:
                fb = _prof_obj_z(zb)
                tries = 0
                while fb < 0.0 and tries < 6:
                    za = zb
                    zb = step_dir * ((tries + 2) * 1.5 * crit)
                    fb = _prof_obj_z(zb)
                    tries += 1
                if fb >= 0.0:
                    lo_br, hi_br = (zb, za) if zb < za else (za, zb)
                    z_sol = float(optimize.brentq(_prof_obj_z, lo_br, hi_br, xtol=1e-6, maxiter=35))
                    found = b_hat + z_sol * se_k
            except Exception:
                found = bound
            if not math.isfinite(found):
                found = bound
            if side == "lo":
                lo[k] = found
            else:
                hi[k] = found

    return lo, hi


def _solve_firth_penalized(
    X: np.ndarray,
    y: np.ndarray,
    w_prior: np.ndarray,
    offset: np.ndarray,
    mask_free: list[bool],
    fixed_idx: int | None = None,
    fixed_val: float = 0.0,
    init_beta: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve Firth penalized likelihood logistic regression via modified score & NR with step-halving."""
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64) if init_beta is None else init_beta.copy()
    if fixed_idx is not None:
        beta[fixed_idx] = fixed_val
    free_idx = [j for j in range(p) if mask_free[j]]

    def _eval(b_vec: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eta = np.clip(X @ b_vec + offset, -30.0, 30.0)
        mu = np.clip(special.expit(eta), 1e-12, 1.0 - 1e-12)
        wt = np.maximum(w_prior * mu * (1.0 - mu), 1e-14)
        Xw = X * np.sqrt(wt)[:, None]
        Q, _ = np.linalg.qr(Xw, mode="reduced")
        h = np.sum(Q ** 2, axis=1)
        info = Xw.T @ Xw
        sgn, ld = np.linalg.slogdet(info + 1e-12 * np.eye(p))
        if sgn <= 0:
            return -1e18, eta, mu, h, info
        ll = float(np.sum(w_prior * (y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)))) + 0.5 * float(ld)
        return ll, eta, mu, h, info

    ll_cur, _, mu, h, info = _eval(beta)
    if free_idx:
        for _ in range(50):
            score = X.T @ (w_prior * (y - mu) + h * (0.5 - mu))
            u_f = score[free_idx]
            I_ff = info[np.ix_(free_idx, free_idx)]
            try:
                step_f = np.linalg.solve(I_ff, u_f)
            except np.linalg.LinAlgError:
                step_f = np.linalg.pinv(I_ff) @ u_f
            max_s = float(np.max(np.abs(step_f)))
            if max_s > 5.0:
                step_f = step_f * (5.0 / max_s)
            scale = 1.0
            accepted = False
            for _ in range(25):
                cand = beta.copy()
                cand[free_idx] += scale * step_f
                ll_c, _, mu_c, h_c, info_c = _eval(cand)
                if ll_c >= ll_cur - 1e-9:
                    beta = cand
                    ll_cur, mu, h, info = ll_c, mu_c, h_c, info_c
                    accepted = True
                    break
                scale *= 0.5
            if not accepted or (scale == 1.0 and max_s < 1e-9):
                break
    return beta, ll_cur, info


def _fit_firth_logistic(
    X: np.ndarray,
    y01: np.ndarray,
    w: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact Firth penalized likelihood logistic regression (`logistf`) with penalized LR chi2."""
    n, p = X.shape
    y = y01.astype(np.float64)
    w_prior = np.ones(n, dtype=np.float64) if w is None else w
    off = np.zeros(n, dtype=np.float64) if offset is None else offset

    if p == 0:
        eta = off.copy()
        mu = np.clip(special.expit(eta), 1e-12, 1.0 - 1e-12)
        ll = float(np.sum(w_prior * (y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu))))
        return {
            "beta": np.empty(0), "se": np.empty(0), "stat": np.empty(0), "p": np.empty(0),
            "vcov": np.empty((0, 0)), "loglik": ll, "fitted": mu, "linear_pred": eta,
            "hat": np.zeros(n), "X": X, "y": y, "w_prior": w_prior, "offset": off,
        }

    beta, ll_full, info_base = _solve_firth_penalized(X, y, w_prior, off, [True] * p)
    eta = np.clip(X @ beta + off, -30.0, 30.0)
    mu = np.clip(special.expit(eta), 1e-12, 1.0 - 1e-12)
    wt = np.maximum(w_prior * mu * (1.0 - mu), 1e-14)
    Q, _ = np.linalg.qr(X * np.sqrt(wt)[:, None], mode="reduced")
    hat = np.sum(Q ** 2, axis=1)
    # logistf splits obs i into (w_i + h_i) pseudo-trials, matching fit$var to 1e-8
    w_aug = (w_prior + hat) * mu * (1.0 - mu)
    info_aug = (X * np.maximum(w_aug, 1e-14)[:, None]).T @ X
    vcov = np.linalg.pinv(info_aug)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    chi2_vals = np.empty(p, dtype=np.float64)
    pvals = np.empty(p, dtype=np.float64)
    for k in range(p):
        mask = [j != k for j in range(p)]
        _, ll_sub, _ = _solve_firth_penalized(X, y, w_prior, off, mask, k, 0.0, beta)
        chi2_k = max(0.0, 2.0 * (ll_full - ll_sub))
        chi2_vals[k] = chi2_k
        pvals[k] = float(stats.chi2.sf(chi2_k, df=1))

    return {
        "beta": beta,
        "se": se,
        "stat": chi2_vals,
        "p": pvals,
        "vcov": vcov,
        "loglik": ll_full,
        "fitted": mu,
        "linear_pred": eta,
        "hat": hat,
        "X": X,
        "y": y,
        "w_prior": w_prior,
        "offset": off,
    }


def _profile_ci_firth(fit_firth: dict[str, Any], ci_level: float) -> tuple[np.ndarray, np.ndarray]:
    """Profile penalized-likelihood CIs matching `confint(logistf)`."""
    X = fit_firth["X"]
    y = fit_firth["y"]
    w_prior = fit_firth["w_prior"]
    off = fit_firth["offset"]
    beta = fit_firth["beta"]
    se = fit_firth["se"]
    ll_full = float(fit_firth["loglik"])
    p = len(beta)
    crit = float(stats.chi2.ppf(ci_level, df=1))
    z_c = float(stats.norm.ppf(0.5 + 0.5 * ci_level))
    lo = np.full(p, float("nan"), dtype=np.float64)
    hi = np.full(p, float("nan"), dtype=np.float64)
    for k in range(p):
        b_hat = float(beta[k])
        se_k = float(se[k])
        if not math.isfinite(b_hat) or not math.isfinite(se_k) or se_k <= 0.0:
            continue
        mask = [j != k for j in range(p)]

        def _obj(v: float, idx_k: int = k, mk: list[bool] = mask) -> float:
            _, ll_v, _ = _solve_firth_penalized(X, y, w_prior, off, mk, idx_k, v, beta)
            return 2.0 * (ll_full - ll_v) - crit

        for side, sgn in (("lo", -1.0), ("hi", 1.0)):
            a = b_hat
            b = b_hat + sgn * max(z_c * se_k * 1.15, 1e-3)
            try:
                fb = _obj(b)
                tries = 0
                while fb < 0.0 and tries < 8:
                    a = b
                    b = b_hat + sgn * ((tries + 2) * 1.5 * max(z_c * se_k, 0.1))
                    fb = _obj(b)
                    tries += 1
                if fb >= 0.0:
                    lo_br, hi_br = (b, a) if b < a else (a, b)
                    val = float(optimize.brentq(_obj, lo_br, hi_br, xtol=1e-6, maxiter=35))
                else:
                    val = b_hat + sgn * z_c * se_k
            except Exception:
                val = b_hat + sgn * z_c * se_k
            if side == "lo":
                lo[k] = val
            else:
                hi[k] = val
    return lo, hi


def _fit_multinomial_logistic(
    X: np.ndarray,
    y_codes: np.ndarray,
    n_classes: int,
    base_names: Sequence[str],
    class_names: Sequence[str],
    w: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Multinomial logistic regression (`VGAM::multinomial()`, last level reference) with exact Hessian."""
    n, p = X.shape
    km1 = n_classes - 1
    ref_idx = n_classes - 1
    w_vec = np.ones(n, dtype=np.float64) if w is None else w
    off = np.zeros(n, dtype=np.float64) if offset is None else offset

    def _neg_ll_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        B = theta.reshape(km1, p)
        logits_km1 = X @ B.T + off[:, None]
        logits = np.hstack([logits_km1, np.zeros((n, 1), dtype=np.float64)])
        lse = special.logsumexp(logits, axis=1, keepdims=True)
        log_probs = logits - lse
        ll = float(np.sum(w_vec * log_probs[np.arange(n), y_codes]))
        probs = np.exp(log_probs[:, :km1])
        Y_oh = np.zeros((n, km1), dtype=np.float64)
        for c in range(km1):
            Y_oh[y_codes == c, c] = 1.0
        grad = -((w_vec[:, None] * (Y_oh - probs)).T @ X)
        return -ll, grad.ravel()

    res = optimize.minimize(_neg_ll_grad, np.zeros(km1 * p, dtype=np.float64), jac=True, method="BFGS", options={"gtol": 1e-8})
    theta = np.asarray(res.x, dtype=np.float64)
    B = theta.reshape(km1, p)
    logits = np.hstack([X @ B.T + off[:, None], np.zeros((n, 1), dtype=np.float64)])
    probs = np.exp(logits - special.logsumexp(logits, axis=1, keepdims=True))
    ll = -float(res.fun)

    # Exact analytical block Hessian matching VGAM Fisher Information
    P_km1 = probs[:, :km1]
    H = np.zeros((km1 * p, km1 * p), dtype=np.float64)
    for c in range(km1):
        for d in range(c, km1):
            wt_cd = w_vec * (P_km1[:, c] * ((1.0 if c == d else 0.0) - P_km1[:, d]))
            blk = (X * wt_cd[:, None]).T @ X
            H[c * p : (c + 1) * p, d * p : (d + 1) * p] = blk
            if c != d:
                H[d * p : (d + 1) * p, c * p : (c + 1) * p] = blk.T

    vcov = np.linalg.pinv(H)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    zvals = theta / np.where(se > 0.0, se, float("nan"))
    pvals = 2.0 * stats.norm.sf(np.abs(zvals))

    names: list[str] = []
    beta_ord: list[float] = []
    se_ord: list[float] = []
    z_ord: list[float] = []
    p_ord: list[float] = []
    perm: list[int] = []
    for j, nm in enumerate(base_names):
        for c in range(km1):
            idx = c * p + j
            perm.append(idx)
            names.append(f"{nm}:{class_names[c]} vs {class_names[ref_idx]}" if c < len(class_names) else f"{nm}:{c + 1}")
            beta_ord.append(float(theta[idx]))
            se_ord.append(float(se[idx]))
            z_ord.append(float(zvals[idx]))
            p_ord.append(float(pvals[idx]))

    vcov_ord = vcov[np.ix_(perm, perm)]
    return {
        "names": names,
        "beta": np.asarray(beta_ord, dtype=np.float64),
        "se": np.asarray(se_ord, dtype=np.float64),
        "stat": np.asarray(z_ord, dtype=np.float64),
        "p": np.asarray(p_ord, dtype=np.float64),
        "vcov": vcov_ord,
        "loglik": ll,
        "deviance": -2.0 * ll,
        "n_par": km1 * p,
        "fitted": probs[:, 0],
        "linear_pred": logits[:, 0],
    }


def _fit_ordinal_logistic(
    X_no_int: np.ndarray,
    y_codes: np.ndarray,
    n_classes: int,
    pred_names: Sequence[str],
    w: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Proportional odds cumulative logit (`VGAM::cumulative(parallel=TRUE)`): logit P(Y<=j) = alpha_j + X*beta."""
    n, p_pred = X_no_int.shape
    km1 = n_classes - 1
    w_vec = np.ones(n, dtype=np.float64) if w is None else w
    off = np.zeros(n, dtype=np.float64) if offset is None else offset

    def _unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        alphas = np.empty(km1, dtype=np.float64)
        alphas[0] = theta[0]
        if km1 > 1:
            alphas[1:] = alphas[0] + np.cumsum(np.exp(np.clip(theta[1:km1], -15.0, 15.0)))
        slopes = theta[km1:]
        return alphas, slopes

    def _neg_ll(theta: np.ndarray) -> float:
        alphas, slopes = _unpack(theta)
        eta_x = (X_no_int @ slopes if p_pred > 0 else np.zeros(n, dtype=np.float64)) + off
        eta_mat = alphas[None, :] + eta_x[:, None]
        F_mat = special.expit(np.clip(eta_mat, -35.0, 35.0))
        F_ext = np.hstack([np.zeros((n, 1)), F_mat, np.ones((n, 1))])
        pi_obs = np.maximum(F_ext[np.arange(n), y_codes + 1] - F_ext[np.arange(n), y_codes], 1e-15)
        return -float(np.sum(w_vec * np.log(pi_obs)))

    init = np.zeros(km1 + p_pred, dtype=np.float64)
    cum = np.cumsum([float(np.sum(w_vec[y_codes == c])) / max(float(np.sum(w_vec)), 1e-12) for c in range(km1)])
    cum = np.clip(cum, 0.05, 0.95)
    a0 = np.log(cum / (1.0 - cum))
    init[0] = a0[0]
    for c in range(1, km1):
        init[c] = math.log(max(a0[c] - a0[c - 1], 0.05))

    res = optimize.minimize(_neg_ll, init, method="BFGS", options={"gtol": 1e-8})
    alphas, slopes = _unpack(res.x)
    theta_nat = np.concatenate([alphas, slopes])

    def _neg_ll_nat(th: np.ndarray) -> tuple[float, np.ndarray]:
        al = th[:km1]
        sl = th[km1:]
        ex = (X_no_int @ sl if p_pred > 0 else np.zeros(n, dtype=np.float64)) + off
        eta_mat = al[None, :] + ex[:, None]
        F_mat = special.expit(np.clip(eta_mat, -35.0, 35.0))
        f_mat = F_mat * (1.0 - F_mat)
        F_ext = np.hstack([np.zeros((n, 1)), F_mat, np.ones((n, 1))])
        f_ext = np.hstack([np.zeros((n, 1)), f_mat, np.zeros((n, 1))])
        pi_obs = np.maximum(F_ext[np.arange(n), y_codes + 1] - F_ext[np.arange(n), y_codes], 1e-15)
        ll_val = float(np.sum(w_vec * np.log(pi_obs)))
        # Gradient wrt alphas and slopes
        g_al = np.zeros(km1, dtype=np.float64)
        g_eta = np.zeros(n, dtype=np.float64)
        for i in range(n):
            yi = int(y_codes[i])
            inv_p = w_vec[i] / pi_obs[i]
            f_hi = float(f_ext[i, yi + 1])
            f_lo = float(f_ext[i, yi])
            if yi < km1:
                g_al[yi] += inv_p * f_hi
            if yi > 0:
                g_al[yi - 1] -= inv_p * f_lo
            g_eta[i] = inv_p * (f_hi - f_lo)
        g_sl = X_no_int.T @ g_eta if p_pred > 0 else np.empty(0, dtype=np.float64)
        return -ll_val, -np.concatenate([g_al, g_sl])

    # Polish in natural space with BFGS + analytical gradient
    try:
        res_nat = optimize.minimize(_neg_ll_nat, theta_nat, jac=True, method="BFGS", options={"gtol": 1e-9})
        al_p = res_nat.x[:km1]
        if (km1 == 1 or np.all(np.diff(al_p) > 0.0)) and float(res_nat.fun) <= float(res.fun) + 1e-8:
            theta_nat = np.asarray(res_nat.x, dtype=np.float64)
    except Exception:
        pass

    alphas = theta_nat[:km1]
    slopes = theta_nat[km1:]
    ex_fit = (X_no_int @ slopes if p_pred > 0 else np.zeros(n, dtype=np.float64)) + off
    eta_mat = alphas[None, :] + ex_fit[:, None]
    F_mat = special.expit(np.clip(eta_mat, -35.0, 35.0))
    f_mat = F_mat * (1.0 - F_mat)
    F_ext = np.hstack([np.zeros((n, 1)), F_mat, np.ones((n, 1))])
    pi_all = np.maximum(F_ext[:, 1:] - F_ext[:, :-1], 1e-15)
    f0, _ = _neg_ll_nat(theta_nat)

    # Exact analytical Expected Fisher Information matrix (matches VGAM::summaryvglm SEs)
    m_tot = len(theta_nat)
    info = np.zeros((m_tot, m_tot), dtype=np.float64)
    # Accumulate sum_c (w_i / pi_{ic}) * (d pi_{ic} / d theta)(d pi_{ic} / d theta)^T vectorized
    wt_aa = np.zeros((n, km1, km1), dtype=np.float64)
    wt_ab = np.zeros((n, km1), dtype=np.float64)
    wt_bb = np.zeros(n, dtype=np.float64)
    f_ext = np.hstack([np.zeros((n, 1)), f_mat, np.zeros((n, 1))])
    for c in range(n_classes):
        inv_pic = w_vec / pi_all[:, c]
        f_hi_c = f_ext[:, c + 1]
        f_lo_c = f_ext[:, c]
        df_c = f_hi_c - f_lo_c
        wt_bb += inv_pic * (df_c ** 2)
        if c < km1:
            wt_aa[:, c, c] += inv_pic * (f_hi_c ** 2)
            wt_ab[:, c] += inv_pic * f_hi_c * df_c
        if c > 0:
            wt_aa[:, c - 1, c - 1] += inv_pic * (f_lo_c ** 2)
            wt_ab[:, c - 1] -= inv_pic * f_lo_c * df_c
        if 0 < c < km1:
            cross = -inv_pic * f_hi_c * f_lo_c
            wt_aa[:, c, c - 1] += cross
            wt_aa[:, c - 1, c] += cross

    info[:km1, :km1] = np.sum(wt_aa, axis=0)
    if p_pred > 0:
        info_ab = wt_ab.T @ X_no_int
        info[:km1, km1:] = info_ab
        info[km1:, :km1] = info_ab.T
        info[km1:, km1:] = (X_no_int * wt_bb[:, None]).T @ X_no_int

    vcov = np.linalg.pinv(info)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    zvals = theta_nat / np.where(se > 0.0, se, float("nan"))
    pvals = 2.0 * stats.norm.sf(np.abs(zvals))
    names = [f"(Intercept) * {c + 1}" for c in range(km1)] + list(pred_names)
    p_first = special.expit(alphas[0] + ex_fit)
    return {
        "names": names,
        "beta": theta_nat,
        "se": se,
        "stat": zvals,
        "p": pvals,
        "vcov": vcov,
        "loglik": -float(f0),
        "deviance": 2.0 * float(f0),
        "n_par": m_tot,
        "fitted": p_first,
        "linear_pred": alphas[0] + ex_fit,
    }


def _compute_brant_test(
    X_no_int: np.ndarray,
    y_codes: np.ndarray,
    n_classes: int,
    pred_names: Sequence[str],
) -> tuple[list[dict[str, Any]] | None, str | None, bool]:
    """Brant test for proportional odds (`commonglm.R:.glmBrantTest`, matching STATA brant)."""
    n, p_pred = X_no_int.shape
    num_thresh = n_classes - 1
    if p_pred == 0:
        return None, "The Brant test requires at least one predictor in the model.", False
    if num_thresh < 1:
        return None, "The Brant test requires at least two outcome categories.", False

    X_glm = np.column_stack([np.ones(n, dtype=np.float64), X_no_int])
    w_ones = np.ones(n, dtype=np.float64)
    off_zero = np.zeros(n, dtype=np.float64)

    betas: list[np.ndarray] = []
    pis: list[np.ndarray] = []
    for t_idx in range(num_thresh):
        y_bin = (y_codes > t_idx).astype(np.float64)
        fit_b = _fit_edm_glm(X_glm, y_bin, w_ones, off_zero, "bernoulli", "logit", has_intercept=True, max_iter=60)
        probs_b = fit_b["fitted"]
        if not np.all(np.isfinite(probs_b)) or np.any((probs_b < 1e-8) | (probs_b > 1.0 - 1e-8)):
            return None, "Brant test failed: An underlying binary model exhibits perfect or near-perfect prediction.", False
        betas.append(fit_b["beta"][1:])
        pis.append(probs_b)

    beta_tilde = np.concatenate(betas)
    cov_tot = np.zeros((num_thresh * p_pred, num_thresh * p_pred), dtype=np.float64)
    invs: list[np.ndarray] = []
    for r in range(num_thresh):
        wr = pis[r] * (1.0 - pis[r])
        invs.append(np.linalg.pinv((X_glm * wr[:, None]).T @ X_glm))

    for r in range(num_thresh):
        ir = invs[r]
        idx_r = slice(r * p_pred, (r + 1) * p_pred)
        for c in range(r, num_thresh):
            ic = invs[c]
            w_cross = pis[c] - pis[r] * pis[c]
            m_cross = (X_glm * w_cross[:, None]).T @ X_glm
            blk = (ir @ m_cross @ ic)[1:, 1:]
            idx_c = slice(c * p_pred, (c + 1) * p_pred)
            cov_tot[idx_r, idx_c] = blk
            if r != c:
                cov_tot[idx_c, idx_r] = blk.T

    D = np.hstack([np.ones((num_thresh - 1, 1)), -np.eye(num_thresh - 1)]) if num_thresh > 1 else np.ones((1, 1))
    D_omni = np.kron(D, np.eye(p_pred))

    def _chisq_row(lbl: str, b_vec: np.ndarray, cov_m: np.ndarray, C: np.ndarray) -> dict[str, Any]:
        if C.shape[0] == 0 or C.shape[1] == 0 or cov_m.shape[0] == 0:
            return {"variable": lbl, "chiSq": float("nan"), "df": None, "p": float("nan")}
        cb = C @ b_vec
        cc = C @ cov_m @ C.T
        try:
            stat = float(cb @ np.linalg.solve(cc, cb))
        except np.linalg.LinAlgError:
            stat = float(cb @ np.linalg.pinv(cc) @ cb)
        df_c = int(C.shape[0])
        pval = float(stats.chi2.sf(stat, df=df_c)) if stat >= 0.0 else 1.0
        return {"variable": lbl, "chiSq": stat, "df": df_c, "p": pval}

    rows: list[dict[str, Any]] = [_chisq_row("Omnibus", beta_tilde, cov_tot, D_omni)]
    for j, nm in enumerate(pred_names):
        seq_idx = [j + t * p_pred for t in range(num_thresh)]
        C_sub = D_omni[:, seq_idx]
        keep_r = np.any(C_sub != 0.0, axis=1)
        C_sub = C_sub[keep_r, :]
        rows.append(_chisq_row(nm, beta_tilde[seq_idx], cov_tot[np.ix_(seq_idx, seq_idx)], C_sub))

    has_neg = any(math.isfinite(r["chiSq"]) and r["chiSq"] < 0.0 for r in rows)
    return rows, None, has_neg


def _quantile_residuals(
    family: str,
    y: np.ndarray,
    mu: np.ndarray,
    w: np.ndarray,
    disp: float,
    seed: int,
) -> np.ndarray:
    """Randomized quantile residuals (Dunn & Smyth 1996) matching `statmod::qresid`."""
    rng = np.random.default_rng(seed)
    n = len(y)
    if family == "gaussian":
        sd = math.sqrt(max(disp, 1e-12))
        u = np.clip(stats.norm.cdf((y - mu) / sd), 1e-15, 1.0 - 1e-15)
        return np.asarray(stats.norm.ppf(u), dtype=np.float64)
    if family == "gamma":
        shape = 1.0 / max(disp, 1e-12)
        u = np.clip(stats.gamma.cdf(y, a=shape, scale=np.maximum(mu, 1e-12) * max(disp, 1e-12)), 1e-15, 1.0 - 1e-15)
        return np.asarray(stats.norm.ppf(u), dtype=np.float64)
    if family == "inverseGaussian":
        lam = 1.0 / max(disp, 1e-12)
        mu_pos = np.maximum(mu, 1e-12)
        u = np.clip(stats.invgauss.cdf(y / mu_pos, mu=1.0 / (lam * mu_pos), scale=lam * mu_pos), 1e-15, 1.0 - 1e-15)
        return np.asarray(stats.norm.ppf(u), dtype=np.float64)
    if family in ("bernoulli", "binomial"):
        m = w if family == "binomial" else np.ones(n, dtype=np.float64)
        k = np.round(y * m)
        a = np.where(k > 0, stats.binom.cdf(k - 1, n=m, p=np.clip(mu, 1e-12, 1.0 - 1e-12)), 0.0)
        b = stats.binom.cdf(k, n=m, p=np.clip(mu, 1e-12, 1.0 - 1e-12))
        u = np.clip(rng.uniform(a, np.maximum(b, a + 1e-15)), 1e-15, 1.0 - 1e-15)
        return np.asarray(stats.norm.ppf(u), dtype=np.float64)
    if family == "poisson":
        a = np.where(y > 0, stats.poisson.cdf(y - 1, mu=np.maximum(mu, 1e-12)), 0.0)
        b = stats.poisson.cdf(y, mu=np.maximum(mu, 1e-12))
        u = np.clip(rng.uniform(a, np.maximum(b, a + 1e-15)), 1e-15, 1.0 - 1e-15)
        return np.asarray(stats.norm.ppf(u), dtype=np.float64)
    return np.zeros(n, dtype=np.float64)


@jasp.step(cache="auto")
def _glm_fit_step(
    df_sub: pl.DataFrame,
    dep: str,
    y_num: np.ndarray,
    y_codes: np.ndarray | None,
    n_classes: int,
    w_col: str,
    off_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    terms: list[list[str]],
    nuisance: list[bool],
    family: str,
    link: str,
    other_model: str,
    intercept: bool,
) -> dict[str, Any]:
    n = df_sub.height
    w_vec = (
        np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if w_col
        else np.ones(n, dtype=np.float64)
    )
    off_vec = (
        np.asarray(df_sub.get_column(off_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if off_col
        else np.zeros(n, dtype=np.float64)
    )

    null_terms = [t for t, is_n in zip(terms, nuisance) if is_n]
    dm_null = build_design_matrix(df_sub, null_terms, factor_cols, disp_map=None, intercept=intercept, factor_levels_override=factor_levels)
    dm_full = build_design_matrix(df_sub, terms, factor_cols, disp_map=None, intercept=intercept, factor_levels_override=factor_levels)

    if family != "other":
        m_null = _fit_edm_glm(dm_null.X, y_num, w_vec, off_vec, family, link, has_intercept=intercept)
        m_full = _fit_edm_glm(dm_full.X, y_num, w_vec, off_vec, family, link, has_intercept=intercept)

        dev_diff_s = max(0.0, m_null["dev_s"] - m_full["dev_s"])
        df_diff = m_null["df_resid"] - m_full["df_resid"]
        uses_f = bool(m_full["est_disp"])
        disp_s_eff = float(m_full["disp_s"])
        if df_diff > 0 and m_full["df_resid"] > 0:
            if uses_f:
                stat_mod = (dev_diff_s / df_diff) / disp_s_eff if disp_s_eff > 0.0 else float("nan")
                p_mod = float(stats.f.sf(stat_mod, df_diff, m_full["df_resid"])) if math.isfinite(stat_mod) else float("nan")
            else:
                stat_mod = dev_diff_s
                p_mod = float(stats.chi2.sf(dev_diff_s, df_diff))
        else:
            stat_mod = float("nan")
            p_mod = float("nan")

        hat = m_full["hat"]
        one_minus_h = np.maximum(1.0 - hat, 1e-12)
        df_r = max(int(m_full["df_resid"]), 1)
        sq_d = math.sqrt(max(disp_s_eff, 1e-300))
        rstd_dev = m_full["res_dev_s"] / (sq_d * np.sqrt(one_minus_h))
        rstd_pear = m_full["res_pear_s"] / (sq_d * np.sqrt(one_minus_h))
        rank = max(m_full["rank"], 1)
        cooks = (rstd_pear ** 2) * hat / (rank * one_minus_h)
        e_pear_s = m_full["res_pear_s"]

        if uses_f:
            si = np.sqrt(np.maximum((df_r * max(disp_s_eff, 1e-300) - (e_pear_s ** 2) / one_minus_h) / max(df_r - 1, 1), 1e-300))
            rstud = e_pear_s / (si * np.sqrt(one_minus_h))
            dffits = e_pear_s * np.sqrt(hat) / (si * one_minus_h)
            covratio = ((si / sq_d) ** (2.0 * rank)) / one_minus_h
        else:
            rstud = rstd_pear
            dffits = e_pear_s * np.sqrt(hat) / one_minus_h
            covratio = 1.0 / (one_minus_h * (((max(df_r - 1, 0) + (rstd_pear ** 2)) / float(df_r)) ** rank))

        dfbetas_mat = np.full((n, dm_full.X.shape[1]), float("nan"), dtype=np.float64)
        keep_idx = m_full["keep_idx"]
        if keep_idx:
            Xa = dm_full.X[:, keep_idx]
            cs_k = np.max(np.abs(Xa), axis=0)
            cs_k = np.where((cs_k > 0.0) & np.isfinite(cs_k), cs_k, 1.0)
            Xa_s = Xa / cs_k[None, :]
            va_s = m_full["vcov_s"][np.ix_(keep_idx, keep_idx)]
            denom = np.sqrt(np.maximum(np.diag(va_s), 1e-300))
            y_sc_m = float(m_full["y_scale"])
            dmu = _dmu_deta(link, m_full["linear_pred"] / y_sc_m, m_full["fitted"] / y_sc_m)
            vmu = _family_var(family, m_full["fitted"] / y_sc_m)
            db_raw = (Xa_s @ va_s) * (w_vec * (dmu / vmu) * (m_full["res_raw"] / y_sc_m) / one_minus_h)[:, None]
            if uses_f:
                dfbetas_mat[:, keep_idx] = (db_raw / (si[:, None] / sq_d)) / denom[None, :]
            else:
                dfbetas_mat[:, keep_idx] = db_raw / denom[None, :]

        with np.errstate(over="ignore"):
            pear_stat_val = float(np.float64(np.sum(e_pear_s ** 2)) * (np.float64(m_full["y_scale"]) ** 2)) if m_full["y_scale"] != 1.0 else float(np.sum(e_pear_s ** 2))
        return {
            "kind": "glm",
            "family": family,
            "link": link,
            "uses_f": uses_f,
            "dm_full": dm_full,
            "w_vec": w_vec,
            "off_vec": off_vec,
            "y": y_num,
            "null_deviance": m_null["deviance"],
            "null_aic": m_null["aic"],
            "null_bic": m_null["bic"],
            "null_df": m_null["df_resid"],
            "full_deviance": m_full["deviance"],
            "full_aic": m_full["aic"],
            "full_bic": m_full["bic"],
            "full_df": m_full["df_resid"],
            "chi": stat_mod,
            "ddf": int(df_diff),
            "p_mod": p_mod,
            "pearson_stat": pear_stat_val,
            "m_full": m_full,
            "rstandard_dev": rstd_dev,
            "rstandard_pear": rstd_pear,
            "rstudent": rstud,
            "cooks": cooks,
            "dffits": dffits,
            "covratio": covratio,
            "dfbetas": dfbetas_mat,
            "vifs": vif_from_vcov(
                m_full["vcov_s"],
                dm_full.assign,
                dm_full.term_labels,
                dm_full.has_intercept,
                single_term_one=False,
                power_adjust=False,
            ),
        }

    # Other models
    assert y_codes is not None
    n_cls = int(n_classes)
    if other_model == "firthLogistic":
        m0 = _fit_firth_logistic(dm_null.X, y_codes, w=w_vec, offset=off_vec)
        m1 = _fit_firth_logistic(dm_full.X, y_codes, w=w_vec, offset=off_vec)
        chi_v = max(0.0, 2.0 * (m1["loglik"] - m0["loglik"]))
        df_d = len(m1["beta"]) - len(m0["beta"])
        p_v = float(stats.chi2.sf(chi_v, df_d)) if df_d > 0 else float("nan")
        k0, k1 = len(m0["beta"]), len(m1["beta"])
        return {
            "kind": "firthLogistic",
            "family": "other",
            "link": "logit",
            "uses_f": False,
            "dm_full": dm_full,
            "m_firth": m1,
            "beta": m1["beta"],
            "se": m1["se"],
            "stat": m1["stat"],
            "p": m1["p"],
            "vcov": m1["vcov"],
            "null_deviance": -2.0 * m0["loglik"],
            "null_aic": -2.0 * m0["loglik"] + 2.0 * k0,
            "null_bic": -2.0 * m0["loglik"] + math.log(n) * k0,
            "null_df": n - k0,
            "full_deviance": -2.0 * m1["loglik"],
            "full_aic": -2.0 * m1["loglik"] + 2.0 * k1,
            "full_bic": -2.0 * m1["loglik"] + math.log(n) * k1,
            "full_df": n - k1,
            "chi": chi_v,
            "ddf": int(df_d),
            "p_mod": p_v,
            "pearson_stat": float("nan"),
            "fitted": m1["fitted"],
            "linear_pred": m1["linear_pred"],
            "hat": m1["hat"],
            "rstandard_dev": np.full(n, float("nan")),
            "rstudent": np.full(n, float("nan")),
            "vifs": None,
        }

    dummy_cls = [str(c) for c in range(n_cls)]
    if other_model == "multinomialLogistic":
        m0 = _fit_multinomial_logistic(dm_null.X, y_codes, n_cls, dm_null.col_names_raw, dummy_cls, w=w_vec, offset=off_vec)
        m1 = _fit_multinomial_logistic(dm_full.X, y_codes, n_cls, dm_full.col_names_raw, dummy_cls, w=w_vec, offset=off_vec)
    else:
        X0_noint = dm_null.X[:, 1:] if dm_null.has_intercept else dm_null.X
        X1_noint = dm_full.X[:, 1:] if dm_full.has_intercept else dm_full.X
        n0_names = dm_null.col_names_raw[1:] if dm_null.has_intercept else dm_null.col_names_raw
        n1_names = dm_full.col_names_raw[1:] if dm_full.has_intercept else dm_full.col_names_raw
        m0 = _fit_ordinal_logistic(X0_noint, y_codes, n_cls, n0_names, w=w_vec, offset=off_vec)
        m1 = _fit_ordinal_logistic(X1_noint, y_codes, n_cls, n1_names, w=w_vec, offset=off_vec)

    chi_v = max(0.0, m0["deviance"] - m1["deviance"])
    df_d = m1["n_par"] - m0["n_par"]
    p_v = float(stats.chi2.sf(chi_v, df_d)) if df_d > 0 else float("nan")
    return {
        "kind": other_model,
        "family": "other",
        "link": "logit",
        "uses_f": False,
        "dm_full": dm_full,
        "beta": m1["beta"],
        "se": m1["se"],
        "stat": m1["stat"],
        "p": m1["p"],
        "vcov": m1["vcov"],
        "null_deviance": m0["deviance"],
        "null_aic": m0["deviance"] + 2.0 * m0["n_par"],
        "null_bic": m0["deviance"] + math.log(n) * m0["n_par"],
        "null_df": n * (n_cls - 1) - m0["n_par"],
        "full_deviance": m1["deviance"],
        "full_aic": m1["deviance"] + 2.0 * m1["n_par"],
        "full_bic": m1["deviance"] + math.log(n) * m1["n_par"],
        "full_df": n * (n_cls - 1) - m1["n_par"],
        "chi": chi_v,
        "ddf": int(df_d),
        "p_mod": p_v,
        "pearson_stat": float("nan"),
        "fitted": m1["fitted"],
        "linear_pred": m1["linear_pred"],
        "hat": np.full(n, float("nan")),
        "rstandard_dev": np.full(n, float("nan")),
        "rstudent": np.full(n, float("nan")),
        "vifs": None,
    }


@jasp.step(cache="auto")
def _glm_ci_step(fit_res: dict[str, Any], ci_level: float) -> tuple[np.ndarray, np.ndarray]:
    if fit_res["kind"] == "glm":
        mf = fit_res["m_full"]
        dm = fit_res["dm_full"]
        return _profile_ci_glm(
            dm.X,
            fit_res["y"],
            fit_res["w_vec"],
            fit_res["off_vec"],
            fit_res["family"],
            fit_res["link"],
            mf,
            ci_level,
        )
    if fit_res["kind"] == "firthLogistic":
        return _profile_ci_firth(fit_res["m_firth"], ci_level)
    z = float(stats.norm.ppf(0.5 + 0.5 * ci_level))
    est = fit_res["beta"]
    se = fit_res["se"]
    return est - z * se, est + z * se


def _parse_contrast_coeff(val: Any) -> float | None:
    u = unwrap_qml(val)
    if isinstance(u, (int, float)):
        fv = float(u)
        return fv if math.isfinite(fv) else None
    if isinstance(u, str):
        s = u.strip()
        if not s:
            return None
        try:
            if "/" in s:
                parts = s.split("/", 1)
                return float(parts[0].strip()) / float(parts[1].strip())
            return float(s)
        except Exception:
            return None
    return None


@jasp.step(cache="auto")
def _glm_emm_grid_step(
    fit_res: dict[str, Any],
    df_sub: pl.DataFrame,
    emm_vars: list[str],
    covs: list[str],
    facs: list[str],
    factor_levels: dict[str, list[str]],
    terms: list[list[str]],
    intercept: bool,
    sd_mult: float,
) -> dict[str, Any] | None:
    """Compute core EMM reference grid & link-scale covariance (decoupled from UI/CI/scale/contrasts)."""
    if fit_res["kind"] != "glm":
        return None
    mf = fit_res["m_full"]
    keep_idx = mf["keep_idx"]
    if not keep_idx:
        return None
    beta_a = mf["beta"][keep_idx]
    vcov_a = mf["vcov"][np.ix_(keep_idx, keep_idx)]
    est_disp = bool(mf["est_disp"])
    df_r = max(int(fit_res["full_df"]), 1)
    link = str(fit_res["link"])

    grid_levels: dict[str, list[Any]] = {}
    cov_means: dict[str, float] = {}
    for c in covs:
        arr = np.asarray(df_sub.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
        mn = float(np.mean(arr))
        sdv = safe_std(arr, ddof=1) if len(arr) > 1 else 0.0
        cov_means[c] = mn
        if c in emm_vars:
            if sd_mult > 0.0 and sdv > 0.0:
                grid_levels[c] = [mn - sd_mult * sdv, mn, mn + sd_mult * sdv]
            else:
                grid_levels[c] = [mn]

    non_emm_facs = [f for f in facs if f not in emm_vars]
    emm_facs = [f for f in emm_vars if f in facs]
    emm_covs = [c for c in emm_vars if c in covs]

    emm_grid_axes: list[list[Any]] = []
    for v in emm_vars:
        if v in emm_facs:
            emm_grid_axes.append(factor_levels[v])
        elif v in emm_covs:
            emm_grid_axes.append(grid_levels[v])

    emm_combos = list(itertools.product(*emm_grid_axes))
    non_fac_combos = list(itertools.product(*(factor_levels[f] for f in non_emm_facs))) if non_emm_facs else [()]
    mean_off = float(np.mean(fit_res["off_vec"])) if len(fit_res["off_vec"]) > 0 else 0.0

    L_rows: list[np.ndarray] = []
    eta_list: list[float] = []
    se_link_list: list[float] = []
    mu_list: list[float] = []
    dmu_list: list[float] = []
    labels_combo: list[str] = []
    combos_vals: list[list[Any]] = []

    for ec in emm_combos:
        ref_rows: list[dict[str, Any]] = []
        for nfc in non_fac_combos:
            r_dict: dict[str, Any] = {c: cov_means[c] for c in covs}
            for v, val in zip(emm_vars, ec):
                r_dict[v] = val
            for nf, val in zip(non_emm_facs, nfc):
                r_dict[nf] = val
            ref_rows.append(r_dict)
        ref_df = pl.DataFrame(ref_rows)
        dm_ref = build_design_matrix(
            ref_df,
            terms,
            facs,
            disp_map=None,
            intercept=intercept,
            factor_levels_override=factor_levels,
        )
        L_row = np.mean(dm_ref.X[:, keep_idx], axis=0)
        L_rows.append(L_row)
        eta = float(L_row @ beta_a) + mean_off
        se_link = math.sqrt(max(float(L_row @ vcov_a @ L_row), 0.0))
        mu = float(_link_inv(link, np.array([eta]))[0])
        dmu_signed = float(_dmu_deta(link, np.array([eta]), np.array([mu]))[0])
        eta_list.append(eta)
        se_link_list.append(se_link)
        mu_list.append(mu)
        dmu_list.append(dmu_signed)
        lbl_parts = [format_level_value(val) if isinstance(val, str) else f"{float(val):.3f}" for val in ec]
        labels_combo.append(", ".join(lbl_parts))
        combos_vals.append([format_level_value(val) if v in facs else float(val) for v, val in zip(emm_vars, ec)])

    L_mat = np.vstack(L_rows)
    V_link = L_mat @ vcov_a @ L_mat.T
    return {
        "emm_vars": emm_vars,
        "est_disp": est_disp,
        "df_r": df_r,
        "link": link,
        "labels_combo": labels_combo,
        "combos_vals": combos_vals,
        "V_link": V_link,
        "eta_vec": np.asarray(eta_list, dtype=np.float64),
        "se_link_vec": np.asarray(se_link_list, dtype=np.float64),
        "mu_vec": np.asarray(mu_list, dtype=np.float64),
        "dmu_vec": np.asarray(dmu_list, dtype=np.float64),
    }


def _format_glm_emm_and_contrasts(
    grid: dict[str, Any],
    ci_width: float,
    on_response: bool,
    comp_null: float,
    p_adj: str,
    contrasts_opt: list[Any],
) -> dict[str, Any]:
    """Cheap post-processing of cached EMM grid for CI width, scale, null comparison, p-adjustment, and contrasts."""
    est_disp = bool(grid["est_disp"])
    df_r = int(grid["df_r"])
    link = str(grid["link"])
    eta_vec: np.ndarray = grid["eta_vec"]
    se_link_vec: np.ndarray = grid["se_link_vec"]
    mu_vec: np.ndarray = grid["mu_vec"]
    dmu_vec: np.ndarray = grid["dmu_vec"]
    V_link: np.ndarray = grid["V_link"]
    labels_combo: list[str] = grid["labels_combo"]
    combos_vals: list[list[Any]] = grid["combos_vals"]

    z_crit = (
        float(stats.t.ppf(0.5 + 0.5 * ci_width, df=df_r))
        if est_disp
        else float(stats.norm.ppf(0.5 + 0.5 * ci_width))
    )

    rows_emm: list[dict[str, Any]] = []
    for k in range(len(combos_vals)):
        eta = float(eta_vec[k])
        se_link = float(se_link_vec[k])
        mu = float(mu_vec[k])
        dmu_signed = float(dmu_vec[k])
        if on_response:
            se_out = abs(dmu_signed) * se_link
            lo_out = float(_link_inv(link, np.array([eta - z_crit * se_link]))[0])
            hi_out = float(_link_inv(link, np.array([eta + z_crit * se_link]))[0])
            if lo_out > hi_out:
                lo_out, hi_out = hi_out, lo_out
            est_out = mu
        else:
            est_out = eta
            se_out = se_link
            lo_out = eta - z_crit * se_link
            hi_out = eta + z_crit * se_link

        # R `emmeans::test(emm, null = comp_null)` evaluates on the linear predictor (link) scale
        stat_v = (eta - float(comp_null)) / se_link if se_link > 0.0 else float("nan")
        p_raw = (
            float(2.0 * stats.t.sf(abs(stat_v), df=df_r))
            if (est_disp and math.isfinite(stat_v))
            else (float(2.0 * stats.norm.sf(abs(stat_v))) if math.isfinite(stat_v) else float("nan"))
        )
        rows_emm.append(
            {
                "vals": combos_vals[k],
                "estimate": est_out,
                "se": se_out,
                "lowerCI": lo_out,
                "upperCI": hi_out,
                "stat": stat_v,
                "p_raw": p_raw,
            }
        )

    raw_ps = np.array([r["p_raw"] for r in rows_emm], dtype=np.float64)
    adj_ps = p_adjust_multi(raw_ps, p_adj if p_adj in ("holm", "bonferroni", "hommel", "none") else "holm")
    for r, ap in zip(rows_emm, adj_ps):
        r["p"] = float(ap)

    k_emm = len(rows_emm)
    V_resp = (dmu_vec[:, None] * V_link) * dmu_vec[None, :]
    est_vec = mu_vec if on_response else eta_vec
    V_use = V_resp if on_response else V_link

    custom_vecs: list[tuple[str, np.ndarray]] = []
    for c_item in contrasts_opt:
        if not isinstance(c_item, dict):
            continue
        is_c = unwrap_qml(c_item.get("isContrast"))
        if not is_c:
            continue
        raw_vals = unwrap_qml(c_item.get("values"))
        if not isinstance(raw_vals, list) or len(raw_vals) != k_emm:
            continue
        parsed = [_parse_contrast_coeff(v) for v in raw_vals]
        if any(pv is None for pv in parsed):
            continue
        vec = np.asarray([float(pv) for pv in parsed], dtype=np.float64)
        if np.all(vec == 0.0):
            continue
        cname = str(unwrap_qml(c_item.get("name")) or f"Contrast {len(custom_vecs) + 1}")
        custom_vecs.append((cname, vec))

    if not custom_vecs and k_emm >= 2:
        for i in range(k_emm - 1):
            for j in range(i + 1, k_emm):
                vec = np.zeros(k_emm, dtype=np.float64)
                vec[i] = 1.0
                vec[j] = -1.0
                custom_vecs.append((f"{labels_combo[i]} - {labels_combo[j]}", vec))

    pw_rows: list[dict[str, Any]] = []
    if custom_vecs:
        C_mat = np.vstack([v for _, v in custom_vecs])
        est_c_all = C_mat @ est_vec
        V_c = C_mat @ V_use @ C_mat.T
        se_c_all = np.sqrt(np.maximum(np.diag(V_c), 0.0))
        t_c_all = np.where(se_c_all > 0.0, est_c_all / se_c_all, float("nan"))

        m_c = len(custom_vecs)
        raw_pw_p = np.empty(m_c, dtype=np.float64)
        for idx_c, t_c in enumerate(t_c_all):
            if not math.isfinite(t_c):
                raw_pw_p[idx_c] = float("nan")
            elif p_adj == "tukey":
                df_tuk = df_r if est_disp else 1e6
                raw_pw_p[idx_c] = float(stats.studentized_range.sf(abs(t_c) * math.sqrt(2.0), max(k_emm, 2), df_tuk))
            elif p_adj == "scheffe":
                df_den = df_r if est_disp else 1e6
                rk = max(k_emm - 1, 1)
                raw_pw_p[idx_c] = float(stats.f.sf((t_c ** 2) / rk, rk, df_den))
            else:
                raw_pw_p[idx_c] = (
                    float(2.0 * stats.t.sf(abs(t_c), df=df_r))
                    if est_disp
                    else float(2.0 * stats.norm.sf(abs(t_c)))
                )

        if p_adj == "mvt" and m_c >= 2 and m_c <= 15:
            R_c = cov2cor(V_c)
            adj_pw_p = np.empty(m_c, dtype=np.float64)
            for idx_c, t_c in enumerate(t_c_all):
                if not math.isfinite(t_c):
                    adj_pw_p[idx_c] = float("nan")
                else:
                    at = abs(float(t_c))
                    try:
                        p_in = float(
                            stats.multivariate_normal.cdf(
                                np.full(m_c, at),
                                lower_limit=np.full(m_c, -at),
                                mean=np.zeros(m_c),
                                cov=R_c,
                            )
                        )
                        adj_pw_p[idx_c] = min(max(1.0 - p_in, 0.0), 1.0)
                    except Exception:
                        adj_pw_p[idx_c] = raw_pw_p[idx_c]
        elif p_adj in ("tukey", "scheffe"):
            adj_pw_p = raw_pw_p
        else:
            adj_pw_p = p_adjust_multi(
                raw_pw_p,
                p_adj if p_adj in ("holm", "bonferroni", "hommel", "none") else "holm",
            )

        for idx_c, (cname, _) in enumerate(custom_vecs):
            pw_rows.append(
                {
                    "contrast": cname,
                    "estimate": float(est_c_all[idx_c]),
                    "se": float(se_c_all[idx_c]),
                    "df": float(df_r) if est_disp else "\u221e",
                    "stat": float(t_c_all[idx_c]),
                    "p": float(adj_pw_p[idx_c]),
                }
            )

    return {"emm_vars": grid["emm_vars"], "est_disp": est_disp, "rows": rows_emm, "contrasts": pw_rows}


def _ordered_dep_levels_and_codes(series: pl.Series) -> tuple[list[str], np.ndarray]:
    """Extract ordered outcome levels: preserve pl.Enum / numeric order, else lexicographic."""
    if isinstance(series.dtype, pl.Enum):
        return factor_levels_and_codes(series)
    raw_vals = series.to_list()
    str_vals = [format_level_value(v) for v in raw_vals]
    uniq = set(str_vals)
    # Sort numerically if all unique non-empty levels parse as finite floats (e.g. '1'..'10')
    try:
        pairs = [(float(s), s) for s in uniq]
        if all(math.isfinite(fv) for fv, _ in pairs):
            levels = [s for _, s in sorted(pairs, key=lambda x: x[0])]
            idx_map = {lv: i for i, lv in enumerate(levels)}
            codes = np.array([idx_map[s] for s in str_vals], dtype=np.int64)
            return levels, codes
    except ValueError:
        pass
    levels = sorted(uniq)
    idx_map = {lv: i for i, lv in enumerate(levels)}
    codes = np.array([idx_map[s] for s in str_vals], dtype=np.int64)
    return levels, codes


def _const_info_transform(family: str, mu: np.ndarray) -> tuple[np.ndarray, str]:
    """Constant-information (variance-stabilizing) transformation for GLM residual plots."""
    if family in ("bernoulli", "binomial"):
        x_t = np.arcsin(np.sqrt(np.clip(mu, 0.0, 1.0)))
        return x_t, "arcsin(sqrt(Fitted values))"
    if family == "poisson":
        return np.sqrt(np.maximum(mu, 0.0)), "sqrt(Fitted values)"
    if family == "gamma":
        return np.log(np.maximum(mu, 1e-12)), "log(Fitted values)"
    if family == "inverseGaussian":
        return 1.0 / np.sqrt(np.maximum(mu, 1e-12)), "1/sqrt(Fitted values)"
    return mu, "Fitted values"


@jasp.analysis("GeneralizedLinearModel")
def GeneralizedLinearModel(data: jasp.Dataset, opts: GeneralizedLinearModelOptions) -> jasp.Report:
    report = jasp.Report()
    dep = opts.dependent.strip()
    if not dep:
        return report

    if opts.family != "other" and opts.link not in _ALLOWED_LINKS.get(opts.family, ()):
        raise ValueError(f"Unsupported link '{opts.link}' for family '{opts.family}'.")

    covs = list(dict.fromkeys(c for c in opts.covariates if c))
    facs = list(dict.fromkeys(f for f in opts.factors if f))
    w_col = opts.weights.strip()
    off_col = opts.offset.strip()
    terms, nuisance = parse_flat_terms(opts.modelTerms, covariates=covs, factors=facs)
    term_vars = list(dict.fromkeys(v for t in terms for v in t))
    used_vars = list(dict.fromkeys(v for v in (dep, *covs, *facs, w_col, off_col, *term_vars) if v))

    df_sub, rids, disp_map = extract_df_with_row_ids(data, used_vars, complete=True, na_cols=used_vars)
    if df_sub.height < 3:
        raise ValueError("Not enough complete observations to fit the generalized linear model.")

    dep_levels: list[str] = []
    y_codes: np.ndarray | None = None
    y_num = np.zeros(df_sub.height, dtype=np.float64)

    if opts.family == "bernoulli":
        dep_levels, y_codes = _ordered_dep_levels_and_codes(df_sub.get_column(dep))
        if len(dep_levels) != 2:
            raise ValueError("The Bernoulli family requires the dependent variable to have exactly 2 levels.")
        y_num = y_codes.astype(np.float64)
    elif opts.family == "other":
        dep_levels, y_codes = _ordered_dep_levels_and_codes(df_sub.get_column(dep))
        if opts.otherGlmModel == "firthLogistic" and len(dep_levels) != 2:
            raise ValueError("Firth Logistic requires a binary dependent variable.")
        if len(dep_levels) < 2:
            raise ValueError("Dependent variable must have at least 2 levels.")
    else:
        y_num = np.asarray(df_sub.get_column(dep).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if opts.family == "binomial":
            if not w_col:
                raise ValueError("The Binomial family requires positive integer trial weights.")
            w_arr = np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
            if np.any(w_arr <= 0.0) or np.any(np.abs(w_arr - np.round(w_arr)) > 1e-8):
                raise ValueError("The Binomial family requires positive integer trial weights.")
            if np.any((y_num < 0.0) | (y_num > 1.0)):
                raise ValueError("The Binomial family requires proportions between 0 and 1.")
        elif opts.family in ("gamma", "inverseGaussian"):
            if np.any(y_num <= 0.0):
                raise ValueError("The Gamma and Inverse Gaussian families require a positive dependent variable.")
        elif opts.family == "poisson":
            if np.any(y_num < 0.0) or np.any(np.abs(y_num - np.round(y_num)) > 1e-8):
                raise ValueError("The Poisson family requires non-negative integer counts.")
        elif opts.family == "gaussian" and opts.link == "log" and np.any(y_num <= 0.0):
            raise ValueError("Gaussian family with log link requires a positive dependent variable.")

    if w_col and opts.family != "binomial":
        w_arr = np.asarray(df_sub.get_column(w_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        if np.any(w_arr <= 0.0):
            raise ValueError("Weights must be strictly positive.")

    factor_levels: dict[str, list[str]] = {}
    for fc in facs:
        lvls, _ = factor_levels_and_codes(df_sub.get_column(fc))
        factor_levels[fc] = lvls

    fit_res_raw = _glm_fit_step(
        df_sub=df_sub,
        dep=dep,
        y_num=y_num,
        y_codes=y_codes,
        n_classes=len(dep_levels),
        w_col=w_col,
        off_col=off_col,
        factor_cols=facs,
        factor_levels=factor_levels,
        terms=terms,
        nuisance=nuisance,
        family=opts.family,
        link=opts.link,
        other_model=opts.otherGlmModel,
        intercept=opts.interceptTerm,
    )

    # Decode display labels at report time without mutating cached step output
    raw_dm_full: DesignMatrix = fit_res_raw["dm_full"]
    disp_dm_full = resolve_dm_labels(raw_dm_full, disp_map)
    fit_res = dict(fit_res_raw)
    fit_res["dm_full"] = disp_dm_full
    if fit_res_raw.get("vifs") is not None:
        fit_res["vifs"] = remap_term_dict(fit_res_raw["vifs"], raw_dm_full.term_labels, disp_dm_full.term_labels)
    if fit_res_raw["kind"] == "firthLogistic":
        fit_res["names"] = disp_dm_full.col_names_raw
    elif fit_res_raw["kind"] == "multinomialLogistic":
        km1 = len(dep_levels) - 1
        ref_idx = len(dep_levels) - 1
        fit_res["names"] = [
            f"{nm}:{dep_levels[c]} vs {dep_levels[ref_idx]}" if c < len(dep_levels) else f"{nm}:{c + 1}"
            for nm in disp_dm_full.col_names_raw
            for c in range(km1)
        ]
    elif fit_res_raw["kind"] == "ordinalLogistic":
        km1 = len(dep_levels) - 1
        pred_names = disp_dm_full.col_names_raw[1:] if disp_dm_full.has_intercept else disp_dm_full.col_names_raw
        fit_res["names"] = [f"(Intercept) * {c + 1}" for c in range(km1)] + list(pred_names)

    dep_disp = disp_map[dep]

    # 1. Model Summary Table (F-test for dispersion families + `ddf` column)
    chi_title = "F" if fit_res.get("uses_f") else "\u03a7\u00b2"
    sum_fns: list[dict[str, Any]] = []
    if fit_res.get("uses_f"):
        sum_fns.append({"id": "f_df", "text": "The F-test uses df and the residual df of H\u2081 as its degrees of freedom."})
    report.table(
        "modelSummary",
        f"Model Summary - {dep_disp}",
        columns=[
            {"key": "mod", "label": "Model", "type": "string"},
            {"key": "dev", "label": "Deviance", "type": "number"},
            {"key": "aic", "label": "AIC", "type": "number"},
            {"key": "bic", "label": "BIC", "type": "number"},
            {"key": "dof", "label": "df", "type": "int"},
            {"key": "chi", "label": chi_title, "type": "number"},
            {"key": "ddf", "label": "df", "type": "int"},
            {"key": "pvl", "label": "p", "type": "pvalue"},
        ],
        rows=[
            {
                "mod": "H\u2080",
                "dev": fit_res["null_deviance"],
                "aic": fit_res["null_aic"],
                "bic": fit_res["null_bic"],
                "dof": fit_res["null_df"],
                "chi": None,
                "ddf": None,
                "pvl": None,
            },
            {
                "mod": "H\u2081",
                "dev": fit_res["full_deviance"],
                "aic": fit_res["full_aic"],
                "bic": fit_res["full_bic"],
                "dof": fit_res["full_df"],
                "chi": fit_res["chi"],
                "ddf": fit_res["ddf"],
                "pvl": fit_res["p_mod"],
            },
        ],
        footnotes=sum_fns,
    )

    # 2. Goodness-of-Fit Table
    gof_rows: list[dict[str, Any]] = []
    if opts.devianceGoodnessOfFit:
        p_d = float(stats.chi2.sf(fit_res["full_deviance"], fit_res["full_df"])) if fit_res["full_df"] > 0 else float("nan")
        gof_rows.append({"gofType": "Deviance", "gof": fit_res["full_deviance"], "dof": fit_res["full_df"], "pval": p_d})
    if opts.pearsonGoodnessOfFit and math.isfinite(fit_res["pearson_stat"]):
        p_p = float(stats.chi2.sf(fit_res["pearson_stat"], fit_res["full_df"])) if fit_res["full_df"] > 0 else float("nan")
        gof_rows.append({"gofType": "Pearson", "gof": fit_res["pearson_stat"], "dof": fit_res["full_df"], "pval": p_p})
    if gof_rows:
        report.table(
            "modelFitTable",
            "Model Fit",
            columns=[
                {"key": "gofType", "label": "", "type": "string"},
                {"key": "gof", "label": "Statistic", "type": "number"},
                {"key": "dof", "label": "df", "type": "int"},
                {"key": "pval", "label": "p", "type": "pvalue"},
            ],
            rows=gof_rows,
        )

    # 3. Parameter Estimates Table
    if opts.coefficientEstimate:
        ci_res = _glm_ci_step(fit_res=fit_res_raw, ci_level=opts.coefficientCiLevel) if opts.coefficientCi else None
        ci_pct = f"{opts.coefficientCiLevel * 100:g}"
        ci_over = f"{ci_pct}% CI"
        if fit_res["kind"] == "firthLogistic":
            stat_lbl = "\u03a7\u00b2"
        elif opts.family in ("gaussian", "gamma", "inverseGaussian"):
            stat_lbl = "t"
        else:
            stat_lbl = "z"
        est_cols: list[dict[str, Any]] = [
            {"key": "param", "label": "", "type": "string"},
            {"key": "est", "label": "Estimate", "type": "number"},
            {"key": "se", "label": "Standard Error", "type": "number"},
            {"key": "testStat", "label": stat_lbl, "type": "number"},
            {"key": "pval", "label": "p", "type": "pvalue"},
        ]
        if opts.coefficientCi:
            est_cols.extend(
                [
                    {"key": "ciLow", "label": "Lower", "type": "number", "overtitle": ci_over},
                    {"key": "ciUpp", "label": "Upper", "type": "number", "overtitle": ci_over},
                ]
            )

        if fit_res["kind"] == "glm":
            mf = fit_res["m_full"]
            names = fit_res["dm_full"].col_names_raw
            betas, ses, stats_v, pvs = mf["beta"], mf["se"], mf["stat"], mf["p"]
        else:
            names = fit_res["names"]
            betas, ses, stats_v, pvs = fit_res["beta"], fit_res["se"], fit_res["stat"], fit_res["p"]

        est_rows: list[dict[str, Any]] = []
        for k, nm in enumerate(names):
            row: dict[str, Any] = {
                "param": nm,
                "est": float(betas[k]),
                "se": float(ses[k]),
                "testStat": float(stats_v[k]),
                "pval": float(pvs[k]),
            }
            if ci_res is not None:
                lo_a, hi_a = ci_res
                row["ciLow"] = float(lo_a[k])
                row["ciUpp"] = float(hi_a[k])
            est_rows.append(row)
        report.table("estimatesTable", "Coefficients", columns=est_cols, rows=est_rows)

    # 3b. Brant Test for Proportional Odds Assumption (PR #511)
    if opts.brantTest and opts.family == "other" and opts.otherGlmModel == "ordinalLogistic":
        assert y_codes is not None
        dm_full_br = fit_res["dm_full"]
        X_br = dm_full_br.X[:, 1:] if dm_full_br.has_intercept else dm_full_br.X
        p_names_br = dm_full_br.col_names_raw[1:] if dm_full_br.has_intercept else dm_full_br.col_names_raw
        if X_br.shape[1] == 0:
            report.callout("brantError", "The Brant test requires at least one predictor in the model.", level="error")
        elif off_col:
            report.callout("brantError", "The Brant test does not support offset terms.", level="error")
        elif w_col:
            report.callout("brantError", "The Brant test does not support weighted models.", level="error")
        else:
            br_rows, br_err, br_neg = _compute_brant_test(X_br, y_codes, len(dep_levels), p_names_br)
            if br_err is not None:
                report.callout("brantError", br_err, level="error")
            elif br_rows is not None:
                br_fns = [{"id": "brant_h0", "text": "H0: The proportional odds (parallel lines) assumption holds."}]
                if br_neg:
                    br_fns.append(
                        {
                            "id": "brant_neg",
                            "text": "Negative \u03a7\u00b2 statistics are computational artifacts indicating ill-conditioned covariance.",
                        }
                    )
                report.table(
                    "brantTable",
                    "Brant Test for Proportional Odds Assumption",
                    columns=[
                        {"key": "variable", "label": "", "type": "string"},
                        {"key": "chiSq", "label": "\u03a7\u00b2", "type": "number"},
                        {"key": "df", "label": "df", "type": "int"},
                        {"key": "p", "label": "p", "type": "pvalue"},
                    ],
                    rows=br_rows,
                    footnotes=br_fns,
                )

    # 4. Multicollinearity Diagnostics
    if (opts.vif or opts.tolerance) and fit_res.get("vifs") is not None:
        mc_cols: list[dict[str, Any]] = [{"key": "var", "label": "", "type": "string"}]
        if opts.tolerance:
            mc_cols.append({"key": "tolerance", "label": "Tolerance", "type": "number"})
        if opts.vif:
            mc_cols.append({"key": "VIF", "label": "VIF", "type": "number"})
        mc_rows: list[dict[str, Any]] = []
        for t_lbl, v in fit_res["vifs"].items():
            row: dict[str, Any] = {"var": t_lbl}
            if opts.tolerance:
                row["tolerance"] = 1.0 / v if math.isfinite(v) and v > 0.0 else float("nan")
            if opts.vif:
                row["VIF"] = float(v)
            mc_rows.append(row)
        report.table("multicolliTable", "Multicollinearity Diagnostics", columns=mc_cols, rows=mc_rows)

    # 5. Estimated Marginal Means & Contrasts
    emm_vars = [v for v in dict.fromkeys(opts.marginalMeansVars) if v in used_vars and v != dep]
    if emm_vars and fit_res["kind"] == "glm":
        em_grid = _glm_emm_grid_step(
            fit_res=fit_res_raw,
            df_sub=df_sub,
            emm_vars=emm_vars,
            covs=covs,
            facs=facs,
            factor_levels=factor_levels,
            terms=terms,
            intercept=opts.interceptTerm,
            sd_mult=opts.marginalMeansSd,
        )
        em_res = (
            _format_glm_emm_and_contrasts(
                em_grid,
                ci_width=opts.marginalMeansCiWidth,
                on_response=opts.marginalMeansResponse,
                comp_null=opts.marginalMeansComparisonWith,
                p_adj=opts.marginalMeansPAdjustment,
                contrasts_opt=opts.contrasts,
            )
            if em_grid is not None
            else None
        )
        if em_res is not None:
            ci_pct = f"{opts.marginalMeansCiWidth * 100:g}"
            ci_over = f"{ci_pct}% CI"
            emm_cols: list[dict[str, Any]] = []
            if opts.marginalMeansContrast:
                emm_cols.append({"key": "Level", "label": "Level", "type": "int"})
            emm_cols.extend(
                [
                    {
                        "key": f"f{j + 1}",
                        "label": disp_map[v],
                        "type": "number" if v in covs else "string",
                    }
                    for j, v in enumerate(em_res["emm_vars"])
                ]
            )
            emm_cols.extend(
                [
                    {"key": "estimate", "label": "Marginal Mean", "type": "number"},
                    {"key": "se", "label": "SE", "type": "number"},
                ]
            )
            if opts.marginalMeansCi:
                emm_cols.extend(
                    [
                        {"key": "lowerCI", "label": "Lower", "type": "number", "overtitle": ci_over},
                        {"key": "upperCI", "label": "Upper", "type": "number", "overtitle": ci_over},
                    ]
                )
            if opts.marginalMeansComparison:
                stat_title_e = "t" if em_res["est_disp"] else "z"
                emm_cols.extend(
                    [
                        {"key": "stat", "label": stat_title_e, "type": "number"},
                        {"key": "p", "label": "p", "type": "pvalue"},
                    ]
                )
            emm_rows: list[dict[str, Any]] = []
            for r_idx, r in enumerate(em_res["rows"], start=1):
                row: dict[str, Any] = {"estimate": r["estimate"], "se": r["se"]}
                if opts.marginalMeansContrast:
                    row["Level"] = r_idx
                for j, val in enumerate(r["vals"]):
                    row[f"f{j + 1}"] = val
                if opts.marginalMeansCi:
                    row["lowerCI"] = r["lowerCI"]
                    row["upperCI"] = r["upperCI"]
                if opts.marginalMeansComparison:
                    row["stat"] = r["stat"]
                    row["p"] = r["p"]
                emm_rows.append(row)
            report.table("emmSummary", "Estimated Marginal Means", columns=emm_cols, rows=emm_rows)

            if opts.marginalMeansContrast and em_res["contrasts"]:
                stat_title_c = "t" if em_res["est_disp"] else "z"
                report.table(
                    "emmContrasts",
                    "Contrasts",
                    columns=[
                        {"key": "contrast", "label": "", "type": "string"},
                        {"key": "estimate", "label": "Estimate", "type": "number"},
                        {"key": "se", "label": "SE", "type": "number"},
                        {"key": "df", "label": "df", "type": "number" if em_res["est_disp"] else "string"},
                        {"key": "stat", "label": stat_title_c, "type": "number"},
                        {"key": "p", "label": "p", "type": "pvalue"},
                    ],
                    rows=em_res["contrasts"],
                )

    # 6. Quantile Residuals & Outliers & Casewise Diagnostics
    mf_opt = fit_res.get("m_full")
    need_qres = any(
        (
            opts.quantileResidualOutlierTable,
            opts.quantileResidualVsFittedPlot,
            opts.quantileResidualVsPredictorPlot,
            opts.quantileResidualQqPlot,
        )
    )
    qres: np.ndarray | None = None
    qres_std: np.ndarray | None = None
    if need_qres and fit_res["kind"] == "glm" and mf_opt is not None:
        seed_val = opts.seed if opts.setSeed else 1
        qres = _quantile_residuals(
            opts.family,
            fit_res["y"],
            mf_opt["fitted"],
            fit_res["w_vec"],
            mf_opt["disp"],
            seed_val,
        )
        one_minus_h_q = np.maximum(1.0 - mf_opt["hat"], 1e-12)
        qres_std = qres / np.sqrt(one_minus_h_q)

    def _emit_top_outliers(tid: str, title: str, vec: np.ndarray, top_n: int) -> None:
        if len(vec) == 0 or not np.any(np.isfinite(vec)):
            return
        safe_abs = np.where(np.isfinite(vec), np.abs(vec), -1.0)
        ord_idx = np.argsort(safe_abs)[::-1][: min(len(vec), top_n)]
        rows_o = [{"case": int(rids[k]) + 1, "residual": float(vec[k])} for k in ord_idx]
        report.table(
            tid,
            title,
            columns=[
                {"key": "case", "label": "Case Number", "type": "int"},
                {"key": "residual", "label": "Residual", "type": "number"},
            ],
            rows=rows_o,
        )

    if opts.quantileResidualOutlierTable and qres_std is not None:
        _emit_top_outliers("quantileOutliers", "Quantile Residual Outliers", qres_std, opts.quantileResidualOutlierTableTopN)
    if opts.standardizedResidualOutlierTable:
        _emit_top_outliers("stdOutliers", "Standardized Deviance Residual Outliers", fit_res["rstandard_dev"], opts.standardizedResidualOutlierTableTopN)
    if opts.studentizedResidualOutlierTable:
        _emit_top_outliers("studOutliers", "Studentized Deviance Residual Outliers", fit_res["rstudent"], opts.studentizedResidualOutlierTableTopN)

    if opts.residualCasewiseDiagnostic and fit_res["kind"] == "glm" and mf_opt is not None:
        n_obs = len(fit_res["y"])
        r_std = fit_res["rstandard_dev"]
        dm_cw: DesignMatrix = fit_res["dm_full"]
        mahal = np.full(n_obs, float("nan"), dtype=np.float64)
        pred_cols_idx = [k for k in mf_opt["keep_idx"] if dm_cw.assign[k] > 0]
        if pred_cols_idx:
            Xm = dm_cw.X[:, pred_cols_idx]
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
            keep_obs = [i for i in range(n_obs) if abs(r_std[i]) > opts.residualCasewiseDiagnosticZThreshold]
        elif opts.residualCasewiseDiagnosticType == "cooksDistance":
            keep_obs = [i for i in range(n_obs) if fit_res["cooks"][i] > opts.residualCasewiseDiagnosticCooksDistanceThreshold]
        else:
            keep_obs = list(range(n_obs))

        dep_vals_cw: Sequence[Any] = (
            [dep_levels[int(c)] for c in y_codes]
            if (opts.family == "bernoulli" and y_codes is not None)
            else fit_res["y"].tolist()
        )
        cw_cols: list[dict[str, Any]] = [
            {"key": "caseN", "label": "Case Number", "type": "int"},
            {"key": "stdResidual", "label": "Std. Residual", "type": "number"},
            {"key": "dependent", "label": dep_disp, "type": "string" if opts.family == "bernoulli" else "number"},
            {"key": "predicted", "label": "Predicted Value", "type": "number"},
            {"key": "residual", "label": "Residual", "type": "number"},
            {"key": "cooksDistance", "label": "Cook's Distance", "type": "number"},
        ]
        if opts.dffits:
            cw_cols.append({"key": "dffits", "label": "DFFITS", "type": "number"})
        if opts.covarianceRatio:
            cw_cols.append({"key": "covarianceRatio", "label": "Covariance Ratio", "type": "number"})
        if opts.leverage:
            cw_cols.append({"key": "leverage", "label": "Leverage", "type": "number"})
        if opts.mahalanobis:
            cw_cols.append({"key": "mahalanobis", "label": "Mahalanobis", "type": "number"})
        if opts.dfbetas:
            for k in mf_opt["keep_idx"]:
                cw_cols.append({"key": f"DFBETAS_{dm_cw.col_names_raw[k]}", "label": f"DFBETA ({dm_cw.col_names_paren[k]})", "type": "number"})

        cw_rows: list[dict[str, Any]] = []
        for idx in keep_obs:
            row: dict[str, Any] = {
                "caseN": int(rids[idx]) + 1,
                "stdResidual": float(r_std[idx]),
                "dependent": dep_vals_cw[idx],
                "predicted": float(mf_opt["fitted"][idx]),
                "residual": float(mf_opt["res_work"][idx]),
                "cooksDistance": float(fit_res["cooks"][idx]),
            }
            if opts.dffits:
                row["dffits"] = float(fit_res["dffits"][idx])
            if opts.covarianceRatio:
                row["covarianceRatio"] = float(fit_res["covratio"][idx])
            if opts.leverage:
                row["leverage"] = float(mf_opt["hat"][idx])
            if opts.mahalanobis:
                row["mahalanobis"] = float(mahal[idx])
            if opts.dfbetas:
                for k in mf_opt["keep_idx"]:
                    row[f"DFBETAS_{dm_cw.col_names_raw[k]}"] = float(fit_res["dfbetas"][idx, k])
            cw_rows.append(row)
        report.table("casewiseTable", "Casewise Diagnostics", columns=cw_cols, rows=cw_rows)

    # 7. Diagnostic Plots (`commonglm.R`: standardized residuals + .constInfoTransform + factor support)
    if fit_res["kind"] == "glm" and mf_opt is not None:
        dm_full: DesignMatrix = fit_res["dm_full"]
        eta = mf_opt["linear_pred"]
        mu_trans, mu_trans_lbl = _const_info_transform(opts.family, mf_opt["fitted"])
        all_preds = list(dict.fromkeys([*covs, *facs]))

        def _pred_resid_plot(pv: str, y_arr: np.ndarray, y_lbl: str, pid: str, ptitle: str) -> None:
            if pv in facs:
                plt_f = plot_factor_residuals(
                    df_sub.get_column(pv).to_list(),
                    y_arr,
                    row_ids=rids,
                    group_order=factor_levels.get(pv),
                    x_label=disp_map[pv],
                    y_label=y_lbl,
                    width=460,
                    height=320,
                )
                if plt_f is not None:
                    report.plot(pid, ptitle, plt_f, width=460, height=320)
            else:
                xv = np.asarray(df_sub.get_column(pv).cast(pl.Float64).to_numpy(), dtype=np.float64)
                report.plot(
                    pid,
                    ptitle,
                    jg.residuals_plot(xv, y_arr, row_ids=rids, x_label=disp_map[pv], y_label=y_lbl, width=460, height=320),
                    width=460,
                    height=320,
                )

        if opts.devianceResidualVsFittedPlot:
            report.plot(
                "devVsFitted",
                "Deviance Residuals vs. Fitted",
                jg.residuals_plot(mu_trans, fit_res["rstandard_dev"], row_ids=rids, x_label=mu_trans_lbl, y_label="Standardized Deviance Residual", width=460, height=320),
                width=460,
                height=320,
            )
        if opts.devianceResidualVsPredictorPlot:
            for j, pv in enumerate(all_preds, start=1):
                _pred_resid_plot(pv, fit_res["rstandard_dev"], "Standardized Deviance Residual", f"devVsPred_{j}", f"Deviance Residuals vs. {disp_map[pv]}")
        if opts.devianceResidualQqPlot:
            report.plot(
                "devQq",
                "Deviance Residual Q-Q Plot",
                jg.qq_plot(fit_res["rstandard_dev"], row_ids=rids, y_label="Std. Deviance Residuals", standardize=False, width=440, height=320),
                width=440,
                height=320,
            )
        if opts.pearsonResidualVsFittedPlot:
            report.plot(
                "pearVsFitted",
                "Pearson Residuals vs. Fitted",
                jg.residuals_plot(mu_trans, fit_res["rstandard_pear"], row_ids=rids, x_label=mu_trans_lbl, y_label="Standardized Pearson Residual", width=460, height=320),
                width=460,
                height=320,
            )
        if opts.pearsonResidualVsPredictorPlot:
            for j, pv in enumerate(all_preds, start=1):
                _pred_resid_plot(pv, fit_res["rstandard_pear"], "Standardized Pearson Residual", f"pearVsPred_{j}", f"Pearson Residuals vs. {disp_map[pv]}")
        if opts.pearsonResidualQqPlot:
            report.plot(
                "pearQq",
                "Pearson Residual Q-Q Plot",
                jg.qq_plot(fit_res["rstandard_pear"], row_ids=rids, y_label="Std. Pearson Residuals", standardize=False, width=440, height=320),
                width=440,
                height=320,
            )
        if opts.quantileResidualVsFittedPlot and qres_std is not None:
            report.plot(
                "quantVsFitted",
                "Quantile Residuals vs. Fitted",
                jg.residuals_plot(mu_trans, qres_std, row_ids=rids, x_label=mu_trans_lbl, y_label="Standardized Quantile Residual", width=460, height=320),
                width=460,
                height=320,
            )
        if opts.quantileResidualVsPredictorPlot and qres_std is not None:
            for j, pv in enumerate(all_preds, start=1):
                _pred_resid_plot(pv, qres_std, "Standardized Quantile Residual", f"quantVsPred_{j}", f"Quantile Residuals vs. {disp_map[pv]}")
        if opts.quantileResidualQqPlot and qres_std is not None:
            report.plot(
                "quantQq",
                "Quantile Residual Q-Q Plot",
                jg.qq_plot(qres_std, row_ids=rids, y_label="Std. Quantile Residuals", standardize=False, width=440, height=320),
                width=440,
                height=320,
            )
        if opts.workingResponseVsLinearPredictorPlot:
            z_work = eta + mf_opt["res_work"]
            report.plot(
                "workingRespPlot",
                "Working Response vs. Linear Predictor",
                jg.residuals_plot(eta, z_work, row_ids=rids, x_label="Linear Predictor", y_label="Working Response", zero_line=False, width=460, height=320),
                width=460,
                height=320,
            )
        if opts.partialResidualPlot:
            wt_irls = np.maximum(
                fit_res["w_vec"] * (_dmu_deta(opts.link, eta, mf_opt["fitted"]) ** 2) / _family_var(opts.family, mf_opt["fitted"]),
                1e-14,
            )
            wt_sum = float(np.sum(wt_irls))
            pr_idx = 0
            for t_idx, t_vars in enumerate(terms, start=1):
                if len(t_vars) != 1:
                    continue
                pv = t_vars[0]
                t_cols = [c_i for c_i, a in enumerate(dm_full.assign) if a == t_idx and math.isfinite(mf_opt["beta"][c_i])]
                if not t_cols:
                    continue
                pr_idx += 1
                contrib = dm_full.X[:, t_cols] @ mf_opt["beta"][t_cols]
                contrib_c = contrib - float(np.sum(wt_irls * contrib) / wt_sum)
                pr_y = mf_opt["res_work"] + contrib_c
                if pv in facs:
                    _pred_resid_plot(pv, pr_y, f"Partial residual for {disp_map[pv]}", f"glmPartialPlot_{pr_idx}", f"Partial Plot: {disp_map[pv]}")
                else:
                    xv = np.asarray(df_sub.get_column(pv).cast(pl.Float64).to_numpy(), dtype=np.float64)
                    report.plot(
                        f"glmPartialPlot_{pr_idx}",
                        f"Partial Plot: {disp_map[pv]}",
                        jg.residuals_plot(xv, pr_y, row_ids=rids, x_label=disp_map[pv], y_label=f"Partial residual for {disp_map[pv]}", zero_line=False, add_smooth=True, width=460, height=320),
                        width=460,
                        height=320,
                    )

    # 8. Export Residuals & Predictions (`raw` saves working residuals matching R `model$residuals`)
    if opts.residualsSavedToData and opts.residualsSavedToDataColumn.strip():
        if mf_opt is not None:
            r_save = {
                "raw": mf_opt["res_work"],
                "standard": fit_res["rstandard_dev"],
                "student": fit_res["rstudent"],
            }[opts.residualsSavedToDataType]
        else:
            r_save = fit_res["rstandard_dev"]
        report.output_column(
            "residualsSaved",
            name=opts.residualsSavedToDataColumn.strip(),
            values=np.asarray(r_save, dtype=np.float64).tolist(),
            target=data,
            column_type="scale",
            row_ids=rids,
            description=f"GLM residuals ({opts.residualsSavedToDataType})",
        )

    if opts.predictionsSavedToData and opts.predictionsSavedToDataColumn.strip():
        pred_vals = mf_opt["fitted"] if mf_opt is not None else fit_res["fitted"]
        report.output_column(
            "predictionsSaved",
            name=opts.predictionsSavedToDataColumn.strip(),
            values=np.asarray(pred_vals, dtype=np.float64).tolist(),
            target=data,
            column_type="scale",
            row_ids=rids,
            description="GLM predicted values",
        )

    return report
