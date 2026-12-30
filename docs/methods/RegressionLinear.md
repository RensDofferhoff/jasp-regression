# Methods Card: Linear Regression (`RegressionLinear`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, hierarchical and stepwise OLS/WLS estimation, collinearity and influence diagnostics, BCa bootstrapping, response optimization, plots, and column exports in `jasp-regression` (`src/jasp_regression/regression_linear.py`, `_common.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 02: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md), and [Chapter 03: Linear Models, GLMs, Mixed Models & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)).

- **Analysis ID(s):** `RegressionLinear`
- **Source:** `python/modules/jasp-regression/src/jasp_regression/regression_linear.py`, `python/modules/jasp-regression/src/jasp_regression/_common.py`
- **Core `jasp-stats` Engines:** `contrast_matrix`, `qr_independent_cols`, `bca_ci_from_samples`, `bca_bootstrap_pval`, `boot_norm_inter`, `cov2cor`, `vovk_sellke_mpr`, `safe_scale_vec`, `safe_std` — linked to [Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md), and [Chapter 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspRegression` (`RegressionLinear`), R `stats` (`lm`, `anova`, `influence.measures`, `AIC`, `BIC`), `car` (`vif`), `lmtest` (`dwtest`), `boot` (`boot`, `boot.ci`), `desirability` / `stats::optim`

---

## 1. Statistical Models, Test Statistics & Formulas

### 1.1 Weighted Ordinary Least Squares (OLS / WLS) & Information Criteria
For response $y \in \mathbb{R}^n$, treatment-coded design matrix $X \in \mathbb{R}^{n \times p}$, and strictly positive observation weights $w_i > 0$ (default $w_i = 1$), `_fit_ols_core` scales $X_w = W^{1/2} X$ column-wise to $O(1)$, selects linearly independent columns left-to-right via Modified Gram–Schmidt (`qr_independent_cols(..., tol=1e-7)`, rank $r$), and solves the reduced QR normal equations:
```math
\hat{\beta} = \arg\min_{\beta} \sum_{i=1}^n w_i \bigl(y_i - x_i^\top \beta\bigr)^2,
\qquad
\widehat{\mathrm{Cov}}(\hat{\beta}) = s^2 (X_{\mathrm{act}}^\top W X_{\mathrm{act}})^{-1},
\qquad
s^2 = \frac{\mathrm{SS}_{\mathrm{resid}}}{n - r},
```
where $\mathrm{SS}_{\mathrm{resid}} = \sum_{i=1}^n w_i e_i^2$, $e_i = y_i - \hat{y}_i$, and $\mathrm{df}_{\mathrm{resid}} = n - r$. Total sum of squares uses the weighted mean $\bar{y}_w = (\sum w_i y_i)/(\sum w_i)$ with $\mathrm{df}_{\mathrm{tot}} = n - 1$ when `interceptTerm = True`, or uncentered $\sum w_i y_i^2$ with $\mathrm{df}_{\mathrm{tot}} = n$ when `interceptTerm = False`:
```math
R^2 = \max\!\left(0,\; \frac{\mathrm{SS}_{\mathrm{tot}} - \mathrm{SS}_{\mathrm{resid}}}{\mathrm{SS}_{\mathrm{tot}}}\right),
\qquad
R^2_{\mathrm{adj}} = 1 - (1 - R^2)\frac{\mathrm{df}_{\mathrm{tot}}}{\mathrm{df}_{\mathrm{resid}}},
\qquad
F = \frac{\mathrm{SS}_{\mathrm{reg}} / \mathrm{df}_{\mathrm{reg}}}{\mathrm{SS}_{\mathrm{resid}} / \mathrm{df}_{\mathrm{resid}}} \sim F_{\mathrm{df}_{\mathrm{reg}},\, \mathrm{df}_{\mathrm{resid}}}.
```
Gaussian log-likelihood, AIC, and BIC match R `stats::AIC(lm)` / `stats::BIC(lm)` with $k = r + 1$ parameters (computed in log-space to avoid overflow):
```math
\ell = \frac{1}{2}\left[\sum_{i=1}^n \ln w_i - n\left(\ln(2\pi) + 1 - \ln n + \ln \mathrm{SS}_{\mathrm{resid}}\right)\right],
\qquad
\mathrm{AIC} = -2\ell + 2(r + 1),
\qquad
\mathrm{BIC} = -2\ell + (\ln n)(r + 1).
```
Sequential model-change $F$ tests compare adjacent models $M_{m-1}$ and $M_m$ via $F_{\mathrm{change}} = \frac{|\mathrm{SS}_{\mathrm{resid}, m-1} - \mathrm{SS}_{\mathrm{resid}, m}| / \mathrm{df}_1}{\mathrm{SS}_{\mathrm{resid}, \mathrm{larger}} / \mathrm{df}_2}$ with $\mathrm{df}_1 = |\mathrm{df}_{\mathrm{resid}, m-1} - \mathrm{df}_{\mathrm{resid}, m}|$.

### 1.2 Stepwise Selection with Strong Marginal Heredity
When `method` is `"forward"`, `"backward"`, or `"stepwise"`, `_step_lm_models` treats `blocks[0]` as nuisance terms (if at least 2 blocks exist) and selects from the remaining candidate pool in `blocks[-1]`. Candidate additions and removals respect strong marginal heredity (no interaction or quadratic term is added before its subterms, nor is a subterm dropped while a higher-order superterm remains active). Each step evaluates the partial $F$ test (and $p$ value) comparing the candidate model against the current model under `"pValue"` (`p_entry = 0.05`, `p_rem = 0.10`) or `"fValue"` (`f_entry = 3.84`, `f_rem = 2.71`).

### 1.3 Coefficients, Standardized Betas, Part/Partial Correlations & BCa Bootstrap
- **Parameter inference:** $t_k = \hat{\beta}_k / \mathrm{SE}_k$, two-sided $p_k = 2 P(t_{\mathrm{df}_{\mathrm{resid}}} \ge |t_k|)$, and symmetric CI $\hat{\beta}_k \pm t_{(1 + L_{\mathrm{CI}})/2, \mathrm{df}_{\mathrm{resid}}} \mathrm{SE}_k$.
- **Standardized coefficients ($\beta^{\ast}$):** Reported only for non-quadratic terms composed purely of numeric covariates (omitted for intercept, factors, factor interactions, and quadratic terms): $\beta^{\ast}_k = \hat{\beta}_k (s_{X_k} / s_y)$, where $s$ is unweighted `ddof=1` SD or weighted population SD $\sqrt{\sum w_i (u_i - \bar{u}_w)^2 / \sum w_i}$ under WLS.
- **Part & partial correlations:** For 1-df terms, computed directly from $t_k$:
```math
r_{\mathrm{partial}} = \mathrm{sign}(t_k)\sqrt{\frac{t_k^2}{t_k^2 + \mathrm{df}_{\mathrm{resid}}}},
\qquad
r_{\mathrm{part}} = t_k \sqrt{\frac{\max(0, 1 - R^2)}{\mathrm{df}_{\mathrm{resid}}}}.
```
  For multi-df factor terms, computed from Type III drop-1 sum of squares $\mathrm{SS}_{\mathrm{drop1}}$: $r_{\mathrm{partial}} = \sqrt{\mathrm{SS}_{\mathrm{drop1}} / (\mathrm{SS}_{\mathrm{drop1}} + \mathrm{SS}_{\mathrm{resid}})}$ and $r_{\mathrm{part}} = \sqrt{\mathrm{SS}_{\mathrm{drop1}} / \mathrm{SS}_{\mathrm{tot}}}$.
- **BCa Bootstrap (`_lm_boot_block_step`):** Case resampling of $R_{\mathrm{boot}}$ samples (`seed = 1`) reports bootstrap median estimate, $\mathrm{Bias} = \bar{\beta}^{\ast} - \hat{\beta}_0$, bootstrap SE (`ddof=1`), two-sided BCa $p$ value (`bca_bootstrap_pval`), and BCa CI (`bca_bootstrap_ci` / `jasp_stats.resampling.bca_ci_from_samples` using `boot_norm_inter`). Leave-one-out jackknife acceleration uses the exact weighted Sherman–Morrison update:
```math
\hat{\beta}_{(-i)} = \hat{\beta}_0 - \frac{w_i e_i}{1 - h_i} (X^\top W X)^+ x_i.
```

### 1.4 Collinearity, Autocorrelation & Casewise Influence Diagnostics
- **VIF & Tolerance (`vif_from_vcov`):** Computed from the non-intercept coefficient correlation matrix $R = \mathrm{cov2cor}(V_{\setminus 0})$ matching `car::vif` / Fox & Monette (1992):
```math
\mathrm{GVIF}_j = \frac{\det(R_{S_j, S_j})\,\det(R_{S_j^c, S_j^c})}{\det(R)},
\qquad
\mathrm{VIF}_j = \mathrm{GVIF}_j^{1 / \mathrm{df}_j},
\qquad
\mathrm{Tolerance}_j = \frac{1}{\mathrm{VIF}_j},
```
  with single-term models assigned $\mathrm{VIF} = 1$.
- **Collinearity Diagnostics (`collinearity_diagnostics`):** Belsley–Kuh–Welsch eigendecomposition of $Z^\top Z$ where each active design column is scaled to unit Euclidean norm. Reports eigenvalues $\lambda_1 \ge \dots \ge \lambda_r$, condition indices $\kappa_j = \sqrt{\lambda_1 / \lambda_j}$, and variance-decomposition proportions $\pi_{jk} = (v_{kj}^2 / \lambda_j) / \sum_{l=1}^r (v_{kl}^2 / \lambda_l)$.
- **Durbin–Watson (`durbin_watson_stats`):** Lag-1 residual autocorrelation $\hat{\rho}_1 = (\sum_{i=2}^n e_i e_{i-1})/(\sum_{i=1}^n e_i^2)$ and $\mathrm{DW} = (\sum_{i=2}^n (e_i - e_{i-1})^2)/(\sum_{i=1}^n e_i^2)$. Two-sided $p$ value uses exact Imhof numerical integration (`scipy.integrate.quad`) for $n < 100$ and $O(n r^2)$ exact-moment normal approximation for $n \ge 100$ (matching `lmtest::dwtest`); $p$ is reported as `NaN` when WLS weights are supplied.
- **Residuals & Influence (matching R `stats::influence.measures`):** With leverage $h_i = \lVert Q_{i\cdot} \rVert_2^2$, standardized residual $r_{\mathrm{std}, i} = \frac{\sqrt{w_i} e_i}{s \sqrt{1 - h_i}}$, and externally studentized residual $r_{\mathrm{stud}, i} = r_{\mathrm{std}, i}\sqrt{\frac{\mathrm{df}_r - 1}{\mathrm{df}_r - r_{\mathrm{std}, i}^2}}$:
```math
D_i = \frac{r_{\mathrm{std}, i}^2}{r}\frac{h_i}{1 - h_i},
\qquad
\mathrm{DFFITS}_i = r_{\mathrm{stud}, i}\sqrt{\frac{h_i}{1 - h_i}},
\qquad
\mathrm{COVRATIO}_i = \left(\frac{\mathrm{df}_r - r_{\mathrm{std}, i}^2}{\mathrm{df}_r - 1}\right)^r \frac{1}{1 - h_i},
```
  plus leave-one-out $\mathrm{DFBETA}_{ij}$ scaled by $s_{(-i)}\sqrt{[(X_w^\top X_w)^{-1}]_{jj}}$ and predictor Mahalanobis distance $M_i = (x_i - \bar{x})^\top S_X^+ (x_i - \bar{x})$ on active non-intercept columns.

### 1.5 Response Optimizer (Derringer–Suich Desirability)
For goals `"maximize"`, `"minimize"`, or `"target"` with bounds $[L, U]$, target $T$, and weight $\omega = \max(\mathrm{responseOptimizerWeight}, 0.1)$, the desirability $d(\hat{y}) \in [0, 1]$ is maximized jointly via `scipy.optimize.minimize(..., method="L-BFGS-B")` over covariate empirical ranges $[\min x_j, \max x_j]$ across all Cartesian combinations of active factor levels (capped at 512 combinations).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `dependent`, `covariates`, `factors`, `weights` | `""`, `[]`, `[]`, `""` | Numeric outcome, continuous predictors (`min_numeric_levels=2`), categorical factors (`min_levels=2`, treatment-coded), and optional strictly positive WLS weights. |
| `method`, `modelTerms`, `nested`, `interceptTerm`, `quadraticTerms` | `"enter"`, `[]`, `True`, `True`, `False` | Model sequence: `"enter"` fits hierarchical blocks (`parse_reg_blocks`, cumulative if `nested=True`); `"forward"`/`"backward"`/`"stepwise"` runs `_step_lm_models`. `quadraticTerms` appends $x_j^2$ to the final block. |
| `steppingMethodCriteriaType`, `steppingMethodCriteria{PEntry,PRemoval,FEntry,FRemoval}` | `"pValue"`, `0.05`, `0.10`, `3.84`, `2.71` | Partial $F$ / $p$ entry and removal thresholds for stepwise methods. |
| `rSquaredChange`, `fChange`, `modelAICBIC`, `residualDurbinWatson` | all `False` | Appends $\Delta R^2$, $\Delta F$ + `df1`/`df2`/`p`, `AIC`/`BIC`, and Durbin–Watson columns to `summaryTable`. |
| `modelFit`, `descriptives`, `equationTable` | all `False` | Emits `anovaTable`, `descriptivesTable` (`dependent` + `covariates`), and formatted `equationTable`. |
| `coefficientEstimate`, `coefficientCi`, `coefficientCiLevel`, `collinearityStatistic`, `vovkSellke` | `True`, `False`, `0.95`, `False`, `False` | Controls `coeffTable`, Student $t$ CIs, Tolerance/VIF columns, and Vovk–Sellke MPR. |
| `coefficientBootstrap`, `coefficientBootstrapSamples` | `False`, `5000` | Emits `bootstrapCoeffTable` via per-block `_lm_boot_block_step` (`seed=1`) with BCa CIs and BCa $p$ values. |
| `partAndPartialCorrelation`, `covarianceMatrix`, `collinearityDiagnostic` | all `False` | Emits `partialCorTable`, upper-triangle `covarianceMatrixTable` (excluding intercept), and Belsley–Kuh–Welsch `collinearityDiagTable`. |
| `residualStatistic`, `residualCasewiseDiagnostic`, `residualCasewiseDiagnosticType`, `residualCasewiseDiagnostic{ZThreshold,CooksDistanceThreshold}` | `False`, `False`, `"outliersOutside"`, `3.0`, `1.0` | Emits `residualStatisticsTable` and filtered `casewiseTable` (`|rstandard| > z`, `cooks > thresh`, or `"allCases"`). |
| `dfbetas`, `dffits`, `covarianceRatio`, `leverage`, `mahalanobis` | all `False` | Appends per-case influence columns to `casewiseTable`. |
| `naAction` | `"listwise"` | Declared option (`"listwise"` or `"pairwise"`); implementation currently performs listwise deletion across all active variables (Section 3 & 5). |
| `residualVs{Fitted,Dependent,Covariate}Plot`, `residualHistogramPlot`, `residualHistogramStandardizedPlot`, `residualQqPlot`, `qqPlotCi`, `qqPlotCiLevel` | `False` (CI `0.95`) | Diagnostic Vega-Lite v6 plots on final model residuals (standardized residuals for Q-Q plot and optional histogram). |
| `partialResidualPlot`, `partialResidualPlot{Ci,CiLevel,PredictionInterval,PredictionIntervalLevel}` | `False`, `False`, `0.95`, `False`, `0.95` | Added-variable partial regression scatter plots (disabled with info callout if interactions present or for factors). |
| `marginalPlot`, `marginalPlot{Ci,CiLevel,PredictionInterval,PredictionIntervalLevel}` | `False`, `False`, `0.95`, `False`, `0.95` | Model-predicted marginal response curves across each active covariate (holding others at means / reference factor level) and interval plots for factors. |
| `descriptivePlot{HorizontalAxis,SeparateLines,SeparatePlot}`, `descriptivePlotScale{GroupingMethod,Groups,GroupLabels}`, `descriptivePlot{DataPoints,ErrorBar,CiLevel}` | `""` × 3, `"sd"`, `3`, `[]`, `True`, `True`, `0.95` | Observed descriptive plots: continuous horizontal axis fits per-group linear regressions (with optional scatter points & CI); categorical horizontal axis plots group means $\pm t$ CI. Scale moderators binned by SD offsets or quantiles. |
| `optimizationSolutionTable`, `optimizationPlot`, `optimizationPlotCustomParameters`, `optimizationPlotCustomParameterValues`, `responseOptimizer*` | `False`, `False`, `False`, `[]`, `"maximize"`, `1.0` | Derringer–Suich desirability optimizer table and 1D slice curves (optionally pinned at custom predictor values). |
| `residualsSavedToData*`, `predictionsSavedToData*` | `False`, `""`, `"raw"` | Exports final-model residuals (`"raw"`, `"standard"`, `"student"`) and fitted values as `scale` columns aligned to `base_row_ids`. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Empty & validation guards:** Returns an empty report if `dependent` is blank or no covariates, factors, or terms are specified. Raises `ValueError` if complete observations $n < 2$, `dependent` is non-numeric, or any WLS weight satisfies $w_i \le 0$.
2. **Listwise completeness & `_row_id` tracking:** `extract_df_with_row_ids(data, used_vars, complete=True, na_cols=used_vars)` drops rows with nulls or non-finite values across all active regression and descriptive-plot variables while preserving original 0-based `base_row_ids`.
3. **Factor ordering & coding:** `factor_levels_and_codes` preserves `pl.Enum` category order when present, otherwise sorts unique string levels lexicographically matching R `factor()`. Factors use R treatment coding (`contrast_matrix(..., scheme="treatment")`, first level reference); in no-intercept models, the first main-effect factor expands to full cell-means indicators.
4. **D11-safe caching:** `_lm_fit_step(cache="auto")` runs on raw column tokens and decodes display names (`resolve_dm_labels`, `remap_term_dict`) at report time without mutating cached dicts. Bootstrap resampling loops per model block **outside** `_lm_boot_block_step(cache="always", seed=1)` projecting only block variables, and computes BCa CIs and $p$ values outside the step so changing `coefficientCiLevel` hits cache.

---

## 4. Output Tables, Plots & Footnotes

- **Tables (up to 11):** `summaryTable`, `anovaTable`, `coeffTable`, `bootstrapCoeffTable` (footnote `boot_n` noting replicate count and bootstrap median estimate), `partialCorTable`, `descriptivesTable`, `equationTable`, `covarianceMatrixTable` (across all predictor-bearing models, upper triangle excluding intercept), `collinearityDiagTable`, `residualStatisticsTable`, `casewiseTable`, and `optimizationSolutionTable`.
- **Plots:** `residualVsFittedPlot`, `residualVsDependentPlot`, `residualVsCovariatePlot_<j>`, `residualHistogramPlot` (Sturges bin edges + density curve), `residualQqPlot`, `partialResidualPlot_<j>` (added-variable OLS residual scatter plots; info callouts `partialPlotsNotSupported` / `partialPlotFactor_<v>` when inapplicable), `marginalPlot_<j>`, `descriptivePlot` / `descriptivePlot_<k>` (error callout `descPlotDupLabels` on duplicate custom scale-bin labels), and `optimizationPlot_<j>`.
- **Data Exports:** `residualsSaved` (`raw`, `standard`, `student`) and `predictionsSaved` (`scale` columns aligned to `base_row_ids`).

---

## 5. Known Differences vs. `jaspRegression` R & CRAN Packages

| Area | `jaspRegression` R (`stats`, `lmtest`, `boot`, `car`) | `jasp-regression` (`jasp-stats`) |
|---|---|---|
| **Missing values (`naAction = "pairwise"`)** | Supports pairwise covariance-matrix estimation for some linear regression summaries. | Always applies listwise complete-case deletion via `extract_df_with_row_ids(..., complete=True)` regardless of `naAction`. |
| **Bootstrap jackknife & RNG** | `boot::boot` + `boot::boot.ci(..., type="bca")` computes empirical influence values via `empinf` under R's RNG. | Uses exact weighted Sherman–Morrison LOO jackknife for BCa acceleration, `boot_norm_inter` interpolation, and deterministic `np.random.default_rng(1)` per block. |
| **Durbin–Watson under WLS & large $n$** | `lmtest::dwtest` runs Pan's/Imhof algorithm for $n < 100$ and normal approximation for $n \ge 100$. | Matches Imhof integration ($n < 100$) and $O(n r^2)$ exact-moment normal approximation ($n \ge 100$), and sets `DW_p = NaN` when WLS weights are supplied. |
| **Response optimizer factorial cap** | Evaluates optimization across model factor levels via `optim`. | Runs L-BFGS-B across the Cartesian product of active factor levels, capped at the first 512 combinations for large factorial designs. |
| **Rank-deficient collinearity** | R `lm.fit` uses LINPACK pivoted QR (`tol = 1e-7`) to drop aliased columns. | Uses scale-invariant left-to-right Modified Gram–Schmidt (`qr_independent_cols(..., tol=1e-7)`) for identical rank detection without overflow on extreme scales ($10^{\pm 200}$). |
