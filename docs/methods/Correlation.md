# Methods Card: Correlation (`Correlation`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, bivariate and partial correlation estimators, confidence intervals, multivariate normality checks, tables, and Vega-Lite v6 plots in `jasp-regression` (`src/jasp_regression/correlation.py`, `_common.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 02: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)).

- **Analysis ID(s):** `Correlation`
- **Source:** `python/modules/jasp-regression/src/jasp_regression/correlation.py`, `python/modules/jasp-regression/src/jasp_regression/_common.py`
- **Core `jasp-stats` Engines:** `safe_corrcoef_pair`, `safe_corrcoef_matrix`, `safe_cov_pair`, `safe_scale_vec`, `safe_std`, `spearman_p_value`, `correlation_ci`, `concordance_vector`, `partial_corr_one`, `residualize_pair`, `vovk_sellke_mpr`, `multivariate_shapiro`, `royston_test`, `mardia_test`, `energy_normality_test` — linked to [Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)
- **Reference R Implementation:** `jaspRegression` (`Correlation`), R `stats` (`cor.test`, `cov`), `ppcor` (`pcor.test`), `mvShapiroTest` (`mvShapiro.Test`), `MVN` (`mvn`), `energy` (`mvnorm.etest`)

---

## 1. Statistical Models, Test Statistics & Formulas

### 1.1 Zero-Order Correlations & Significance Tests
For a complete pair $(x_i, y_i)_{i=1}^n$ with $n \ge 3$ and positive sample standard deviations ($s_x > 0$, $s_y > 0$ via `safe_std`), `_cor_pair_core_step` evaluates each selected coefficient:

- **Pearson $r$:** Scale-invariant standardized dot product (`safe_corrcoef_pair` on `safe_scale_vec` outputs $u_x, u_y$) with exact Student $t$ test (`scipy.stats.pearsonr`, $\mathrm{df} = n - 2$):
```math
r = \frac{u_x^\top u_y}{\|u_x\|_2 \|u_y\|_2},
\qquad
t = r \sqrt{\frac{n - 2}{1 - r^2}} \sim t_{n - 2}.
```
- **Spearman $\rho$:** Pearson correlation on average ranks (`scipy.stats.spearmanr`). The $p$ value delegates to `jasp_stats.spearman_p_value` matching R `stats::cor.test`:
  1. Tie-free $3 \le n \le 9$: exact permutation PMF of $S = \sum_{i=1}^n (R_i - i)^2$ via cached bitmask dynamic programming (`_exact_spearman_s_pmf`), with $S_{\mathrm{obs}} = \mathrm{round}(n(n^2-1)(1-\rho)/6)$.
  2. Tie-free $10 \le n \le 1290$: Best & Roberts (1975) Algorithm AS 89 Edgeworth expansion (`_prho_as89_ge`).
  3. Ties present or $n > 1290$: Student $t_{n - 2}$ approximation $t = \rho\sqrt{(n-2)/\max(1-\rho^2, 10^{-15})}$.
- **Kendall $\tau_B$:** Tie-adjusted concordance coefficient and exact/asymptotic $p$ value via `scipy.stats.kendalltau(x, y, variant="b", alternative=...)`.

All three methods support `"twoSided"`, `"greater"` ($\rho > 0$), and `"less"` ($\rho < 0$) alternatives. Sample covariance uses unbiased denominator $n - 1$ (`safe_cov_pair`), and optional Vovk–Sellke Maximum $p$ Ratio (`vovk_sellke_mpr`) reports:
```math
\mathrm{VS\text{-}MPR}(p) = \begin{cases} \dfrac{1}{-e \, p \ln p}, & 0 < p < e^{-1}, \\ 1, & p \ge e^{-1}. \end{cases}
```

### 1.2 Partial Correlations (`partialOutVariables` non-empty)
Conditioning on $g_p$ numeric covariates $Z \in \mathbb{R}^{n \times g_p}$ ($n > g_p + 2$), `jasp_stats.partial_corr_one` mirrors `ppcor::pcor.test` by forming the $(2 + g_p) \times (2 + g_p)$ correlation matrix $R$ of $[x, y, Z]$ (Pearson on raw values, Spearman on column ranks, or pairwise Kendall $\tau_B$), inverting $P = R^{-1}$ (with `pinv` fallback), and computing:
```math
r_{xy \cdot Z} = \frac{-P_{01}}{\sqrt{P_{00} P_{11}}}.
```
- **Pearson and Spearman partial $p$ values:** Student $t$ distribution with $\mathrm{df} = n - 2 - g_p$:
```math
t = r_{xy \cdot Z} \sqrt{\frac{n - 2 - g_p}{1 - r_{xy \cdot Z}^2}} \sim t_{n - 2 - g_p}.
```
- **Kendall partial $p$ values:** Normal approximation using effective sample size $n_{\mathrm{eff}} = n - g_p \ge 2$:
```math
z = \frac{\tau_{xy \cdot Z}}{\sqrt{\dfrac{2(2 n_{\mathrm{eff}} + 5)}{9 n_{\mathrm{eff}}(n_{\mathrm{eff}} - 1)}}}.
```
- **Plot residualization (`residualize_pair`):** Scatter plots of partial correlations plot OLS residuals of $x$ and $y$ regressed on $[1, Z]$ in scale-safe standardized coordinates.

### 1.3 Confidence Intervals & Effect Size (Fisher $z$)
- **Analytic CIs (`correlation_ci`, zero-order only, $n \ge 4$):** Let $z_{\mathrm{crit}} = \Phi^{-1}(1 - \alpha/2)$ for `"twoSided"` and $\Phi^{-1}(1 - \alpha)$ for one-sided tests ($\alpha = 1 - L_{\mathrm{CI}}$).
  - **Pearson & Spearman:** Fisher $z$ transformation $z_r = \mathrm{arctanh}(r)$, $\mathrm{SE} = (n - 3)^{-1/2}$, $[\tanh(z_r - z_{\mathrm{crit}}\mathrm{SE}), \tanh(z_r + z_{\mathrm{crit}}\mathrm{SE})]$.
  - **Kendall $\tau_B$:** Concordance-vector variance (`concordance_vector`, $C_i = \sum_{j \ne i}\mathrm{sign}((x_i - x_j)(y_i - y_j))$):
```math
\hat{\sigma}_{\tau}^2 = \frac{2}{n(n - 1)}\left[\frac{2(n - 2)\,\mathrm{Var}(C)}{n(n - 1)} + 1 - \tau_B^2\right],
\qquad
\mathrm{CI} = \bigl[\max(-1,\, \tau_B - z_{\mathrm{crit}}\hat{\sigma}_{\tau}),\; \min(1,\, \tau_B + z_{\mathrm{crit}}\hat{\sigma}_{\tau})\bigr].
```
  - For `"greater"`, the upper bound is fixed to $1$; for `"less"`, the lower bound is fixed to $-1$.
  - For partial correlations without bootstrap, analytic CIs are omitted (`None` / blank).
- **Bootstrap CIs (`ciBootstrap = True`, $n \ge 4$):** `_cor_pair_boot_draws_step` draws $B = \max(100, \mathrm{ciBootstrapSamples})$ pairs (and matching $Z$ rows for partial correlations) with replacement using `np.random.default_rng(1)` and forms equal-tailed percentile quantiles at $\alpha/2$ and $1 - \alpha/2$ (requires $\ge 10$ finite draws).
- **Fisher $z$ Effect Size & SE (`_corr_effect_size_and_se`):** Reports $z_r = \mathrm{arctanh}(r)$ (or `NaN` if $|r| \ge 1$). Standard errors match `jaspRegression` (`correlation.R`):
  - **Pearson (zero-order or partial):** $\mathrm{SE}(z_r) = (n - 3 - g_p)^{-1/2}$ when $n - 3 - g_p > 0$.
  - **Spearman (zero-order, $n > 2$):** $\mathrm{SE}(z_r) = \sqrt{(n - 2)^{-1} + |z_r| / (6n + \sqrt{4n})}$; `NaN` for partial Spearman.
  - **Kendall (zero-order, $n \ge 2$):** With $s_1 = \arcsin(\sin(\frac{\pi}{2}\tau_B))$ and $s_2 = \arcsin(\frac{1}{2}\sin(\frac{\pi}{2}\tau_B))$:
```math
\mathrm{SE}_{\mathrm{Kendall}} = \sqrt{\max\!\left(0,\; \frac{2}{n(n - 1)}\left[1 - \frac{4 s_1^2}{\pi^2} + 2(n - 2)\left(\frac{1}{9} - \frac{4 s_2^2}{\pi^2}\right)\right]\right)},
```
    and `NaN` for partial Kendall.

### 1.4 Multivariate & Pairwise Normality Checks
All four checks delegate to `jasp_stats.normality` (see [Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)):
- **Generalized Shapiro–Wilk (`multivariate_shapiro`, $12 \le n \le 5000$, $p \ge 2$):** Villaseñor-Alva & González-Estrada (2009) whitened average $W^{\ast} = \frac{1}{p}\sum_{j=1}^p W(Z_{\cdot j})$ with log-normal upper-tail approximation matching `mvShapiroTest`.
- **Royston $H$ (`royston_test`, $4 \le n \le 2000$, $p \ge 2$):** Royston (1995) correlated $\chi^2_e$ combination of transformed marginal Shapiro–Wilk statistics matching `MVN`.
- **Mardia Skewness & Kurtosis (`mardia_test`, $n \ge 5$, $p \ge 2$):** Using MLE covariance $S_{\mathrm{MLE}} = \frac{n-1}{n} S$ and Mahalanobis matrix $D = X_c S_{\mathrm{MLE}}^{-1} X_c^\top$:
```math
b_{1,p} = \frac{1}{n^2}\sum_{i,j} D_{ij}^3,
\qquad
\chi^2_{\mathrm{skew}} = \frac{n k_n b_{1,p}}{6} \sim \chi^2_{p(p+1)(p+2)/6},
\qquad
b_{2,p} = \frac{1}{n}\sum_{i=1}^n D_{ii}^2,
\qquad
z_{\mathrm{kurt}} = \frac{b_{2,p} - p(p + 2)}{\sqrt{8p(p + 2)/n}},
```
  with small-sample multiplier $k_n = \frac{(p+1)(n+1)(n+3)}{n((n+1)(p+1)-6)}$ for $n < 20$ and $k_n = 1$ for $n \ge 20$.
- **Székely–Rizzo Energy Test (`energy_normality_test`, $n \ge 5$):** Standardized $E$ statistic using confluent hypergeometric ${}_1F_1(-\frac{1}{2}, \frac{d}{2}, -\frac{1}{2}\lVert z_i \rVert^2)$ and $B = 199$ parametric Monte Carlo replicates (`seed = 1`), $p = (1 + \sum_{b=1}^{B_{\mathrm{valid}}} \mathbb{I}(E_b \ge E_{\mathrm{obs}})) / (B_{\mathrm{valid}} + 1)$.

---

## 2. QML Option Mapping & Defaults

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `variables`, `partialOutVariables` | `[]`, `[]` | Numeric scale variables (`min_numeric_levels=2`, deduplicated; conditioning variables excluded from `variables`). |
| `pearson`, `spearman`, `kendallsTauB` | `True`, `False`, `False` | Active correlation methods; if all `False`, emits info callout `noMethod`. |
| `pairwiseDisplay` | `True` | `True` outputs long pairwise table (`Variable - Variable`); `False` outputs upper-triangular matrix table (with em-dash on diagonal) and matrix scatter grid for $p \ge 3$. |
| `alternative` | `"twoSided"` | One of `"twoSided"`, `"greater"`, `"less"`; affects $p$ values, VS-MPR, and analytic CIs. |
| `significanceReport`, `significanceFlagged`, `vovkSellke` | `True`, `False`, `False` | Shows $p$ column, adds significance-threshold footnote (`sig`), and appends `vovk_sellke_mpr(p)` column. |
| `ci`, `ciLevel`, `ciBootstrap`, `ciBootstrapSamples` | `False`, `0.95`, `False`, `1000` | Confidence intervals (analytic via `correlation_ci` or percentile bootstrap via `_cor_pair_boot_draws_step`, clamped $\ge 100$). |
| `effectSize`, `sampleSize`, `covariance` | `False`, `False`, `False` | Appends Fisher $z$ + SE columns, pairwise complete $n$, and raw sample covariance ($ddof=1$). |
| `naAction` | `"pairwise"` | `"pairwise"` drops non-finite values per `(pair, partialOutVariables)`; `"listwise"` filters complete cases across all selected + partial variables first. |
| `meansAndSd`, `crossProducts` | `False`, `False` | Emits `descriptivesTable` (`N`, `Mean`, `SD`, `SE`) over all variables and `crossProductsTable` ($\mathrm{SS}_{ij} = (n_{ij}-1)\mathrm{Cov}_{ij}$, pairwise). |
| `assumptionCheckMultivariate{Shapiro,Royston,Mardia,Energy}` | all `False` | Emits `multivariateAssumptionsTable` across all `variables` (for partial Shapiro, evaluates `All`, `Conditioned`, `Conditioning`, and `Residuals` blocks). |
| `assumptionCheckPairwise{Shapiro,Royston,Mardia,Energy}` | all `False` | Emits `pairwiseAssumptionsTable` per `(i, j)` pair on its complete $(x, y)$ rows. |
| `scatterPlot`, `scatterPlotDensity`, `scatterPlotStatistic`, `scatterPlotCi`, `scatterPlotCiLevel`, `scatterPlotPredictionInterval`, `scatterPlotPredictionIntervalLevel` | `False`, `False`, `False`, `False`, `0.95`, `False`, `0.95` | Interactive `_row_id` linear-fit scatter plot(s) (`scatter_with_fit`) or $p \times p$ `correlation_matrix_grid` (when $p \ge 3$ and `pairwiseDisplay = False`). |
| `heatmapPlot` | `False` | Emits one annotated diverging red–blue correlation heatmap (`jg.heatmap`, domain $[-1, 1]$) per active method. |
| `plotWidth`, `plotHeight` | `480`, `320` | Declared plot sizing options (plots currently use fixed `460x340`, `480x440`, and `440x360` dimensions). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Empty & minimum-variable guards:** Returns an empty `jasp.Report` when fewer than 2 unique variables are selected. Variables are numeric scale columns (no categorical factor levels).
2. **Missing values & non-finite filtering:** `extract_df_with_row_ids(data, all_cols, complete=False)` preserves 0-based `base_row_ids` for interactive selection. Under `"listwise"`, rows with any non-finite value across `variables + partialOutVariables` are removed up front; under `"pairwise"`, each pair filters `isfinite(x) & isfinite(y)` (plus `all(isfinite(Z))` when partialing out). `meansAndSd` and `crossProducts` always operate on finite values from `df_sub` (independent of `naAction`).
3. **Extreme-scale safety:** `safe_corrcoef_pair`, `safe_cov_pair`, `safe_scale_vec`, and normality helpers normalize column magnitudes before dot products or matrix inversion so inputs at $10^{\pm 200}$ avoid floating-point overflow/underflow.
4. **D11-safe labels:** All variable display names decode via `data.display_name(col)` / `jg.decode_label(col)`.
5. **Per-pair `@jasp.step` caching:** Loops over canonical pairs `(va, vb)` with `va <= vb` and individual methods **outside** `_cor_pair_core_step(cache="auto")`, projecting only `[va, vb, *sorted(partialOutVariables)]`. `_cor_pair_core_step` caches all three alternative $p$ values simultaneously so toggling `alternative`, `vovkSellke`, `effectSize`, `pairwiseDisplay`, or plot options hits cache. Seeded bootstrap draws (`_cor_pair_boot_draws_step`, `cache="always"`, `seed=1`) are decoupled from `ciLevel`, so changing `ciLevel` recomputes only quantiles.

---

## 4. Output Tables, Plots & Footnotes

- **Tables (up to 5):**
  1. `mainTable` (*`<Method>'s Correlations`*, *`Correlation Table`*, or *`Partial Correlations (conditioning on ...)`*): pairwise or upper-triangular matrix layout with optional `n`, `p`, `VS-MPR`, `Lower/Upper <ci>% CI`, `Effect size (Fisher's z)`, `SE Effect size`, and `Covariance`. Footnote `sig` emitted when `significanceFlagged = True`.
  2. `descriptivesTable` (*Descriptives*): `[Variable, N, Mean, SD, SE]` across `variables` and `partialOutVariables`.
  3. `crossProductsTable` (*Cross-Product Deviations and Covariances*): upper triangle including diagonal (`i <= j`), columns `[Variable 1, Variable 2, n, Cross-products, Covariance]`.
  4. `multivariateAssumptionsTable` (*Multivariate Normality Tests*): `[Test, Statistic, p]` (prepends empty-labeled `vars` column when `has_partial` and `assumptionCheckMultivariateShapiro`).
  5. `pairwiseAssumptionsTable` (*Pairwise Normality Tests*): `[Variable Pair, Test, Statistic, p]`.
- **Plots:**
  - `scatterPlot` / `scatterPlot_<i>_<j>`: linear OLS fit with optional CI band, dashed prediction-interval lines (`scatter_with_fit`), top marginal histogram/KDE (`scatterPlotDensity`), and correlation/CI header text (`scatterPlotStatistic`); uses partial residuals labeled `<var> (Residuals)` when conditioning variables are present. For $p \ge 3$ and `pairwiseDisplay = False`, renders `correlation_matrix_grid` for the first active method.
  - `heatmap_<method>`: annotated $[-1, 1]$ heatmap per active method (`NaN` cells replaced by `0.0` for rendering).

---

## 5. Known Differences vs. `jaspRegression` R & CRAN Packages

| Area | `jaspRegression` R (`stats`, `ppcor`, `MVN`, `energy`) | `jasp-regression` (`jasp-stats`) |
|---|---|---|
| **Significance flagging** | Appends `*`, `**`, `***` markers directly to correlation cells when `significanceFlagged = True`. | Emits the explanatory significance footnote (`sig`) without mutating numeric cell values so typed columns remain numeric. |
| **Bootstrap CIs** | Supports seed control via global R RNG and one-sided bootstrap quantile bounds under directional alternatives. | Uses deterministic `np.random.default_rng(1)` inside `_cor_pair_boot_draws_step` and always reports equal-tailed two-sided percentile quantiles $[\alpha/2, 1-\alpha/2]$. |
| **Energy normality test** | `energy::mvnorm.etest` uses R's `R = 199` (or configurable replicates) under the active R RNG state. | Deterministic `B = 199` parametric bootstrap replicates under `np.random.default_rng(1)` with cooperative cancellation. |
| **Partial correlation covariance** | `jaspRegression` displays raw or residual covariance depending on table mode. | `mainTable` always reports the complete-case raw covariance `safe_cov_pair(x, y, ddof=1)` over the pair's valid rows; `partial_corr_one` computes residual covariance separately. |
| **Matrix scatter grid ($p \ge 3$, `pairwiseDisplay = False`)** | Displays all selected correlation coefficients in upper-triangle cells of the matrix plot. | Displays the first active method's correlation matrix in `correlation_matrix_grid` (individual pairwise scatter plots with `scatterPlotStatistic = True` show all active methods). |
