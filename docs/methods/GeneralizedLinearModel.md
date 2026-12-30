# Methods Card: Generalized Linear Model (`GeneralizedLinearModel`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, 6 exponential-dispersion GLM families across 9 links, Firth / Multinomial / Ordinal extensions, Brant proportional-odds testing, profile-likelihood confidence intervals, estimated marginal means and contrasts, Dunn–Smyth quantile residuals, plots, and column exports in `jasp-regression` (`src/jasp_regression/generalized_linear_model.py`, `_common.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 02: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md) and [Chapter 03: Linear Models, GLMs, Mixed Models & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)).

- **Analysis ID(s):** `GeneralizedLinearModel`
- **Source:** `python/modules/jasp-regression/src/jasp_regression/generalized_linear_model.py`, `python/modules/jasp-regression/src/jasp_regression/_common.py`
- **Core `jasp-stats` Engines:** `fit_glm_irls`, `link_fun`, `link_inv`, `dmu_deta`, `variance_fun`, `unit_deviance`, `contrast_matrix`, `qr_independent_cols`, `p_adjust`, `cov2cor`, `safe_std` — linked to [Chapter 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md) and [Chapter 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspRegression` (`GeneralizedLinearModel`), R `stats` (`glm.fit`, `anova.glm`), `MASS` (`confint.glm`), `logistf` (`logistf`), `VGAM` (`vglm`, `multinomial`, `cumulative`), `brant` (`brant`), `emmeans` (`emmeans`, `contrast`, `test`), `statmod` (`qresid`), `car` (`vif`)

---

## 1. Statistical Models, Test Statistics & Formulas

### 1.1 Exponential Dispersion Model (EDM) GLMs (`family != "other"`)
`_fit_edm_glm` rescales predictor columns to $O(1)$ (and scales $y$ for Gaussian identity) and fits damped IRLS via `jasp_stats.glm.fit_glm_irls` with linear predictor $\eta_i = x_i^\top \beta + o_i$ (optional offset $o_i$) and prior weights $w_i > 0$. Supported `(family, link)` pairs and variance functions $V(\mu)$:

| Family | Allowed Links (`_ALLOWED_LINKS`) | $V(\mu)$ | Dispersion $\phi$ | Parameter & Model Tests |
|---|---|---|---|---|
| `bernoulli`, `binomial` | `logit`, `probit`, `cauchit`, `cloglog`, `log` | $\mu(1 - \mu)$ | Fixed $\phi = 1$ | Wald $z$, Deviance $\chi^2$ |
| `poisson` | `log`, `identity`, `sqrt` | $\mu$ | Fixed $\phi = 1$ | Wald $z$, Deviance $\chi^2$ |
| `gaussian` | `identity`, `log`, `inverse` | $1$ | Pearson $\hat{\phi} = \chi^2_P / \mathrm{df}_r$ | Student $t_{\mathrm{df}_r}$, Scaled $F$ |
| `gamma` | `inverse`, `identity`, `log` | $\mu^2$ | Pearson $\hat{\phi} = \chi^2_P / \mathrm{df}_r$ | Student $t_{\mathrm{df}_r}$, Scaled $F$ |
| `inverseGaussian` | `1/mu^2`, `inverse`, `identity`, `log` | $\mu^3$ | Pearson $\hat{\phi} = \chi^2_P / \mathrm{df}_r$ | Student $t_{\mathrm{df}_r}$, Scaled $F$ |

Model summary compares $H_0$ (intercept + nuisance terms) against $H_1$ (all `modelTerms`). For estimated-dispersion families (`gaussian`, `gamma`, `inverseGaussian`), the overall comparison uses $F = \frac{(D_0 - D_1)/\Delta\mathrm{df}}{\hat{\phi}} \sim F_{\Delta\mathrm{df}, \mathrm{df}_{r,1}}$; for fixed-dispersion families, $\chi^2 = D_0 - D_1 \sim \chi^2_{\Delta\mathrm{df}}$. Optional Goodness-of-Fit tests evaluate residual deviance $D_1$ and Pearson $\chi^2_P = \sum_i w_i (y_i - \hat{\mu}_i)^2 / V(\hat{\mu}_i)$ against $\chi^2_{\mathrm{df}_{r,1}}$.

### 1.2 Profile-Likelihood Confidence Intervals (`_profile_ci_glm`)
Matching `MASS::confint.glm`, for each active parameter $k$ the profile deviance $D_{\mathrm{prof}}(\beta_k) = \min_{\beta_{-k}} D(\beta_k, \beta_{-k})$ (evaluated by fixing $\beta_k x_{\cdot k}$ as an added offset) is solved to root $D_{\mathrm{prof}}(\beta_k) - D_{\min} = z_{(1+L_{\mathrm{CI}})/2}^2 \hat{\phi}$ via `scipy.optimize.brentq` (`xtol = 1e-6`, `maxiter = 35`), falling back to the symmetric normal Wald bound if bracketing fails.

### 1.3 Specialized Models (`family = "other"`)
- **Firth Penalized Logistic Regression (`otherGlmModel = "firthLogistic"`):** Matches `logistf` by maximizing the Jeffreys-invariant penalized log-likelihood via modified Newton–Raphson with step-halving (`_solve_firth_penalized`, `_fit_firth_logistic`):
```math
\ell^{\ast}(\beta) = \sum_{i=1}^n w_i \bigl[y_i \ln \mu_i + (1 - y_i)\ln(1 - \mu_i)\bigr] + \frac{1}{2}\ln\det\bigl(I(\beta)\bigr),
\qquad
U^{\ast}(\beta) = X^\top \bigl[w(y - \mu) + h(0.5 - \mu)\bigr],
```
  with augmented covariance $V = (X^\top \mathrm{diag}((w + h)\mu(1 - \mu)) X)^+$, penalized likelihood-ratio $\chi^2_1 = 2(\ell^{\ast}_{\mathrm{full}} - \ell^{\ast}_{\beta_k = 0})$ per coefficient, and profile penalized-likelihood CIs (`_profile_ci_firth`) solving $2(\ell^{\ast}_{\mathrm{full}} - \ell^{\ast}(\beta_k)) = \chi^2_{1, L_{\mathrm{CI}}}$.
- **Multinomial Logistic Regression (`otherGlmModel = "multinomialLogistic"`):** Matches `VGAM::multinomial()` with the **last** ordered level $K$ as reference: $\ln(P(Y = c \mid x) / P(Y = K \mid x)) = x^\top \beta_c + o$ for $c = 1, \dots, K - 1$. Maximized via BFGS with exact analytical gradient, exact analytical $(K - 1)p \times (K - 1)p$ block Fisher information Hessian $H_{(c,d)} = X^\top \mathrm{diag}(w P_c (\delta_{cd} - P_d)) X$, Wald $z$ tests, and Wald $z$ CIs.
- **Ordinal Proportional-Odds Logistic Regression (`otherGlmModel = "ordinalLogistic"`):** Matches `VGAM::cumulative(parallel = TRUE)` sign convention (`+ x^\top \beta`):
```math
\mathrm{logit}\,P(Y \le c \mid x) = \alpha_c + x^\top \beta + o,
\qquad
c = 1, \dots, K - 1,
\qquad
\alpha_1 < \alpha_2 < \dots < \alpha_{K-1}.
```
  Optimized via BFGS in unconstrained log-increment threshold space followed by natural-space BFGS polish, exact analytical Expected Fisher Information covariance (`_fit_ordinal_logistic`), Wald $z$ tests, and Wald $z$ CIs.
- **Brant Test for Proportional Odds (`brantTest = True`):** Matches Stata `brant` / `jaspRegression` (`_compute_brant_test`) by fitting $K - 1$ binary logit regressions on indicators $\mathbb{I}(Y > c)$, assembling the asymptotic block covariance $\widehat{\mathrm{Cov}}(\hat{\beta}^{(r)}, \hat{\beta}^{(c)}) = [I_r^{-1} (X^\top \mathrm{diag}(\hat{\pi}_c - \hat{\pi}_r \hat{\pi}_c) X) I_c^{-1}]_{\setminus 0, \setminus 0}$ ($r \le c$), and evaluating quadratic forms $(C \tilde{\beta})^\top (C \widehat{\Sigma} C^\top)^{-1} (C \tilde{\beta}) \sim \chi^2_{\mathrm{rank}(C)}$ for the omnibus Kronecker contrast $D_{\mathrm{omni}} = [\mathbf{1}_{K-2}, -I_{K-2}] \otimes I_p$ and each individual predictor.

### 1.4 Estimated Marginal Means (EMMs) & Contrasts (EDM GLMs)
`_glm_emm_grid_step` builds the equal-weight reference grid over `marginalMeansVars` (factor levels for factors; $\bar{x} - k s, \bar{x}, \bar{x} + k s$ with $k = \mathrm{marginalMeansSd}$ for covariates), averaging equally over all non-EMM factor combinations and holding non-EMM covariates and offset at their sample means. On the link scale, $\hat{\eta} = L\hat{\beta} + \bar{o}$ with covariance $V_{\mathrm{link}} = L \widehat{\mathrm{Cov}}(\hat{\beta}) L^\top$. When `marginalMeansResponse = True`, point estimates are $\hat{\mu} = g^{-1}(\hat{\eta})$, delta-method SEs are $|g^{-1\prime}(\hat{\eta})| \cdot \mathrm{SE}_\eta$, and CIs back-transform link-scale endpoints $g^{-1}(\hat{\eta} \pm c \mathrm{SE}_\eta)$ ($t_{\mathrm{df}_r}$ for estimated dispersion, $z$ for fixed dispersion). Null comparisons (`marginalMeansComparisonWith`) test $(\hat{\eta}_m - \eta_0)/\mathrm{SE}_{\eta, m}$ on the link scale (matching `emmeans::test`). Contrasts (`C_mat @ est_vec`, custom formula weights or default all pairwise differences) adjust $p$ values via `holm`, `bonferroni`, `hommel`, `none` (`p_adjust`), `tukey` (studentized range), `scheffe` ($F$ test), or `mvt` (equicoordinate multivariate normal CDF for $2 \le m_c \le 15$).

### 1.5 Diagnostics, Dunn–Smyth Quantile Residuals & Constant-Information Plots
For EDM GLMs, standardized deviance/Pearson residuals divide by $\sqrt{\hat{\phi}(1 - h_i)}$. Studentized residuals, DFFITS, COVRATIO, and 1-step DFBETAS use leave-one-out scale $s_{(-i)} = \sqrt{(\mathrm{df}_r \hat{\phi} - e_{P, i}^2/(1 - h_i))/(\mathrm{df}_r - 1)}$ for dispersion families and fixed $\phi = 1$ formulas otherwise. Randomized quantile residuals (`_quantile_residuals`, matching `statmod::qresid`) draw $u_i = F(y_i; \hat{\mu}_i, \hat{\phi})$ for continuous families and $u_i \sim \mathrm{Uniform}(F(y_i - 1), F(y_i))$ for Bernoulli/Binomial/Poisson (`seed` if `setSeed=True` else `1`), transforming $r_{Q, i} = \Phi^{-1}(u_i)$ and standardizing by $1/\sqrt{1 - h_i}$. Fitted-value axes on residual plots apply the variance-stabilizing constant-information transform (`_const_info_transform`): $\arcsin(\sqrt{\hat{\mu}})$ (Bernoulli/Binomial), $\sqrt{\hat{\mu}}$ (Poisson), $\ln(\hat{\mu})$ (Gamma), $1/\sqrt{\hat{\mu}}$ (Inverse Gaussian), or $\hat{\mu}$ (Gaussian).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `dependent`, `covariates`, `factors`, `weights`, `offset` | `""`, `[]`, `[]`, `""`, `""` | Response, continuous covariates, treatment-coded factors, positive weights (mandatory integer trials for `binomial`), and optional additive linear-predictor offset. |
| `family`, `link`, `otherGlmModel` | `"bernoulli"`, `"logit"`, `"multinomialLogistic"` | Dispatches to 6 EDM families (`_fit_edm_glm`) or `other` (`firthLogistic`, `multinomialLogistic`, `ordinalLogistic`). |
| `modelTerms`, `interceptTerm` | `[]`, `True` | Flat list of `{components, isNuisance}` (`parse_flat_terms`); nuisance terms define $H_0$. |
| `devianceGoodnessOfFit`, `pearsonGoodnessOfFit` | `False`, `False` | Emits `modelFitTable` with residual Deviance and/or Pearson $\chi^2$ goodness-of-fit tests. |
| `coefficientEstimate`, `coefficientCi`, `coefficientCiLevel` | `True`, `False`, `0.95` | Emits `estimatesTable` ($z$, $t$, or Firth $\chi^2$) with profile-likelihood CIs (EDM/Firth) or Wald CIs (Multinomial/Ordinal). |
| `brantTest` | `False` | Emits `brantTable` when `family="other"` and `otherGlmModel="ordinalLogistic"` (errors cleanly if offset, weights, or 0 predictors). |
| `tolerance`, `vif` | `False`, `False` | Emits `multicolliTable` (raw GVIF via `vif_from_vcov(..., single_term_one=False, power_adjust=False)`, EDM models with $\ge 2$ terms). |
| `marginalMeansVars`, `marginalMeans{Ci,CiWidth,Sd,Comparison,ComparisonWith,Response,Contrast,PAdjustment}`, `contrasts` | `[]`, `False`, `0.95`, `1.0`, `False`, `0.0`, `True`, `False`, `"holm"`, `[]` | Emits `emmSummary` and optional `emmContrasts` for EDM GLMs via `_glm_emm_grid_step` + `_format_glm_emm_and_contrasts`. |
| `{quantile,standardized,studentized}ResidualOutlierTable`, `*TopN` | `False`, `3` | Top $N$ largest absolute residual tables (`quantileOutliers`, `stdOutliers`, `studOutliers`). |
| `residualCasewiseDiagnostic*`, `dfbetas`, `dffits`, `covarianceRatio`, `leverage`, `mahalanobis`, `residualStatistic` | `False` (`"outliersOutside"`, `3.0`, `1.0`) | Emits `casewiseTable` for EDM GLMs filtered by standardized deviance residual, Cook's distance, or all cases (`residualStatistic` accepted for QML compatibility). |
| `{deviance,pearson,quantile}Residual{VsFitted,VsPredictor,Qq}Plot`, `partialResidualPlot`, `workingResponseVsLinearPredictorPlot` | all `False` | Diagnostic Vega-Lite v6 plots for EDM GLMs (using standardized residuals, `_const_info_transform`, and centered IRLS-weighted partial residuals). |
| `setSeed`, `seed` | `False`, `1` | Controls RNG seed for Dunn–Smyth randomized quantile residuals (`1` when `setSeed = False`). |
| `residualsSavedToData*`, `predictionsSavedToData*` | `False`, `""`, `"raw"` | Exports residuals (`"raw"` = working, `"standard"` = standardized deviance, `"student"` = studentized) and fitted values as `scale` columns. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Family & domain guardrails:** Validates `(family, link)` against `_ALLOWED_LINKS`, complete rows $n \ge 3$, and strict family domains: `bernoulli` and `firthLogistic` require exactly 2 dependent levels; `multinomialLogistic` and `ordinalLogistic` require $\ge 2$ levels; `binomial` requires positive integer weights and $y \in [0, 1]$; `gamma` and `inverseGaussian` require $y > 0$; `poisson` requires non-negative integer counts; `gaussian` with `log` link requires $y > 0$; non-binomial `weights` must be strictly positive.
2. **Dependent & factor level ordering:** `_ordered_dep_levels_and_codes` preserves `pl.Enum` order if set, sorts numerically when all unique non-empty labels parse as finite floats (so `"1".."10"` stay in numeric order for ordinal models), and falls back to lexicographic sorting. Factor predictors use `factor_levels_and_codes` and treatment coding.
3. **Three-stage `@jasp.step` caching:**
   - `_glm_fit_step(cache="auto")` fits $H_0$ and $H_1$ on raw tokens; display labels resolve afterward (`resolve_dm_labels`, `remap_term_dict`).
   - `_glm_ci_step(cache="auto")` isolates profile-likelihood root-finding so toggling CIs or other options never refits the GLM.
   - `_glm_emm_grid_step(cache="auto")` caches the link-scale EMM reference grid and covariance; CI width, response/link scale toggle, null comparison, $p$ adjustment, and contrasts run cheaply outside the step.

---

## 4. Output Tables, Plots & Footnotes

- **Tables (up to 10):** `modelSummary` ($H_0$ vs $H_1$; footnote `f_df` for estimated-dispersion $F$ tests), `modelFitTable` (Deviance/Pearson GOF), `estimatesTable`, `brantTable` (footnotes `brant_h0` and `brant_neg` if ill-conditioned negative $\chi^2$ occurs; error callout `brantError` on separation/weights/offset), `multicolliTable`, `emmSummary`, `emmContrasts`, `quantileOutliers`, `stdOutliers`, `studOutliers`, and `casewiseTable`.
- **Plots (EDM GLMs):** `devVsFitted`, `devVsPred_<j>`, `devQq`, `pearVsFitted`, `pearVsPred_<j>`, `pearQq`, `quantVsFitted`, `quantVsPred_<j>`, `quantQq`, `workingRespPlot`, and `glmPartialPlot_<j>` (categorical predictors render factor boxplots via `plot_factor_residuals`).
- **Data Exports:** `residualsSaved` and `predictionsSaved` aligned to `base_row_ids`.

---

## 5. Known Differences vs. `jaspRegression` R & CRAN Packages

| Area | `jaspRegression` R (`stats`, `MASS`, `VGAM`, `logistf`, `emmeans`, `statmod`) | `jasp-regression` (`jasp-stats`) |
|---|---|---|
| **Ordinal parameterization** | `VGAM::cumulative(parallel=TRUE)` uses $\mathrm{logit} P(Y \le c) = \alpha_c + x^\top \beta$ (opposite slope sign to `MASS::polr`). | Matches `VGAM::cumulative(parallel=TRUE)` sign convention exactly (`_fit_ordinal_logistic` in `generalized_linear_model.py`, rather than `jasp_stats.glm.fit_polr`). |
| **Multivariate $t$ EMM adjustment (`mvt`)** | `emmeans` integrates exact multivariate Student $t$ (`mvtnorm::pmvt`) for estimated-dispersion families and arbitrary contrast count. | Integrates equicoordinate multivariate normal CDF (`scipy.stats.multivariate_normal.cdf`) for $2 \le m_c \le 15$, falling back to unadjusted $p$ outside that range or on integration failure. |
| **Profile-likelihood CI fallback** | `MASS::confint.glm` interpolates profiled signed deviance roots via cubic splines (`profile.glm`). | Solves each endpoint directly via `scipy.optimize.brentq` (`xtol = 1e-6`, `maxiter = 35`) on exact refit deviance, falling back cleanly to the Wald bound if bracketing fails. |
| **Quantile residual RNG** | `statmod::qresid` uses R's active RNG stream when `setSeed = False`. | Uses `np.random.default_rng(opts.seed)` when `setSeed = True` and deterministic `seed = 1` when `setSeed = False` for reproducible diagnostics. |
| **Non-EDM diagnostics** | `VGAM` and `logistf` models have limited residual diagnostics compared to `glm`. | EMMs, GVIF, quantile/casewise tables, and diagnostic plots are restricted to the 6 EDM families (`kind == "glm"`); `firthLogistic`, `multinomialLogistic`, and `ordinalLogistic` emit Model Summary, Coefficients (with CIs), Brant test (ordinal), and prediction exports. |
