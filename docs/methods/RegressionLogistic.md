# Methods Card: Binary Logistic Regression (`RegressionLogistic`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, hierarchical and AIC-stepwise IRLS estimation, Wald and robust HC0 inference, pseudo $R^2$ indices, BCa bootstrapping, classification metrics, ROC/PR curves, diagnostics, and column exports in `jasp-regression` (`src/jasp_regression/regression_logistic.py`, `_common.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 02: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md) and [Chapter 03: Linear Models, GLMs, Mixed Models & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)).

- **Analysis ID(s):** `RegressionLogistic`
- **Source:** `python/modules/jasp-regression/src/jasp_regression/regression_logistic.py`, `python/modules/jasp-regression/src/jasp_regression/_common.py`
- **Core `jasp-stats` Engines:** `fit_glm_irls`, `unit_deviance`, `contrast_matrix`, `qr_independent_cols`, `bca_ci_from_samples`, `cov2cor`, `vovk_sellke_mpr`, `safe_std` — linked to [Chapter 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md) and [Chapter 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspRegression` (`RegressionLogistic`), R `stats` (`glm`, `step`, `residuals.glm`, `influence.measures`), `sandwich` (`vcovHC(..., type="HC0")`), `car` (`vif`), `ROCR`, `hmeasure`, `boot`

---

## 1. Statistical Models, Test Statistics & Formulas

### 1.1 Binary Logistic Model, Damped IRLS & HC0 Robust Covariance
The binary dependent variable (validated to have exactly 2 levels) encodes `dep_levels[0]` as $0$ and `dep_levels[1]` as $1$. For design matrix $X \in \mathbb{R}^{n \times p}$ and positive prior weights $w_i > 0$ (default $w_i = 1$), `fit_logistic_irls` rescales columns of $X$ to $O(1)$ and delegates to `jasp_stats.glm.fit_glm_irls(..., family="binomial", link="logit", max_iter=50, tol=1e-10)`:
```math
\eta_i = x_i^\top \beta,
\qquad
\mu_i = P(Y_i = 1 \mid x_i) = \frac{1}{1 + e^{-\eta_i}},
\qquad
D = 2 \sum_{i=1}^n w_i \left[y_i \ln\frac{y_i}{\hat{\mu}_i} + (1 - y_i)\ln\frac{1 - y_i}{1 - \hat{\mu}_i}\right].
```
At convergence (rank $r$, working weight $v_i = w_i \hat{\mu}_i(1 - \hat{\mu}_i)$), model-based covariance is $V_{\mathrm{MLE}} = (X_{\mathrm{act}}^\top \mathrm{diag}(v) X_{\mathrm{act}})^{-1}$. When `robustSe = True`, HC0 sandwich standard errors are computed from score contributions $u_i = w_i(y_i - \hat{\mu}_i)$:
```math
V_{\mathrm{HC0}} = V_{\mathrm{MLE}} \left(\sum_{i=1}^n u_i^2 \, x_{\mathrm{act}, i} x_{\mathrm{act}, i}^\top\right) V_{\mathrm{MLE}}.
```
For each active parameter $k$, Wald inference uses $z_k = \hat{\beta}_k / \mathrm{SE}_k$ (with $\mathrm{SE}_k$ model-based or HC0), Wald statistic $W_k = z_k^2$ ($\mathrm{df} = 1$), two-sided $p_k = 2\Phi(-|z_k|)$, Odds Ratio $\exp(\hat{\beta}_k)$, and symmetric Wald CI $\hat{\beta}_k \pm z_{(1 + L_{\mathrm{CI}})/2}\mathrm{SE}_k$ (exponentiated to Odds Ratio scale when `coefficientCiAsOddsRatio = True`).

### 1.2 Model Comparison, AIC/BIC, Stepwise Selection & Pseudo $R^2$
Information criteria follow R `stats::glm`: $\mathrm{AIC} = -2\ell + 2r$ and $\mathrm{BIC} = -2\ell + (\ln n) r$, with $\mathrm{df}_{\mathrm{resid}} = n - r$. Sequential blocks compare model $m$ against model $m - 1$ by likelihood-ratio test:
```math
\Delta \chi^2 = |D_{m-1} - D_m|,
\qquad
\Delta \mathrm{df} = |\mathrm{df}_{\mathrm{resid}, m-1} - \mathrm{df}_{\mathrm{resid}, m}|,
\qquad
p = P\bigl(\chi^2_{\Delta \mathrm{df}} \ge \Delta \chi^2\bigr).
```
When `method` is `"forward"`, `"backward"`, or `"stepwise"`, `_step_glm_models` greedily minimizes AIC (requiring $\Delta\mathrm{AIC} < -10^{-8}$ per move), keeping `blocks[0]` fixed as nuisance terms when $\ge 2$ blocks are supplied.

Pseudo $R^2$ indices in `modelSummary` use baseline deviance $D_0 = D_{M_0}$ (matching `jaspRegression` R):
```math
R^2_{\mathrm{McFadden}} = 1 - \frac{D_m}{D_0},
\qquad
R^2_{\mathrm{CS}} = 1 - \exp\!\left(\frac{D_m - D_0}{n}\right),
\qquad
R^2_{\mathrm{Nagelkerke}} = \frac{R^2_{\mathrm{CS}}}{1 - \exp(-D_0 / n)},
\qquad
R^2_{\mathrm{Tjur}} = \bar{\hat{\mu}}_{y=1} - \bar{\hat{\mu}}_{y=0}.
```

### 1.3 X-Standardized Coefficients & BCa Bootstrap
- **Standardized coefficients (`coefficientStandardized = True`):** Continuous covariates are z-standardized (`ddof=1`) while categorical factors remain untouched (`_standardize_df_covariates`), and the logistic model is refit via IRLS; the intercept reports `NaN`.
- **Bootstrap (`_logit_boot_block_step`, `_logit_boot_std_block_step`):** Case resampling (`R_boot` draws, `seed = 1`, skipping degenerate single-class draws) reports bootstrap median estimate, $\mathrm{Bias} = \bar{\beta}^{\ast} - \hat{\beta}_0$, SE (`ddof=1` of $\beta^{\ast}$, or median of bootstrapped HC0 SEs if `robustSe = True`), median $\exp(\beta^{\ast})$ Odds Ratio, and BCa CI (`bca_bootstrap_ci`) using the 1-step GLM leave-one-out jackknife $\hat{\beta}_{(-i)} = \hat{\beta}_0 - \frac{w_i(y_i - \hat{\mu}_i)}{1 - h_i} V_{\mathrm{MLE}} x_i$.

### 1.4 Residuals, Influence, Multicollinearity & Classification Metrics
With IRLS hat-matrix diagonal $h_i = \lVert Q_{i\cdot} \rVert_2^2$ (where $Q$ is the QR factor of $X_{\mathrm{act}} \mathrm{diag}(\sqrt{v})$):
- **Residuals:** Signed deviance $r_{D, i} = \mathrm{sign}(y_i - \hat{\mu}_i)\sqrt{d_i}$, Pearson $r_{P, i} = \sqrt{w_i}(y_i - \hat{\mu}_i)/\sqrt{\hat{\mu}_i(1-\hat{\mu}_i)}$, working $r_{W, i} = (y_i - \hat{\mu}_i)/(\hat{\mu}_i(1-\hat{\mu}_i))$, standardized deviance $r_{\mathrm{std}, D, i} = r_{D, i}/\sqrt{1 - h_i}$, and standardized/studentized Pearson $r_{\mathrm{std}, P, i} = r_{\mathrm{stud}, i} = r_{P, i}/\sqrt{1 - h_i}$ (matching R `stats:::rstudent.glm` for fixed dispersion $\phi = 1$).
- **Influence:** Cook's distance $D_i = \frac{r_{\mathrm{std}, P, i}^2 h_i}{r(1 - h_i)}$, $\mathrm{DFFITS}_i = \frac{r_{P, i}\sqrt{h_i}}{1 - h_i}$, $\mathrm{COVRATIO}_i = \frac{1}{(1 - h_i)[(\max(\mathrm{df}_r - 1, 0) + r_{\mathrm{std}, P, i}^2)/\mathrm{df}_r]^r}$, 1-step GLM DFBETAS, predictor Mahalanobis distance, and raw GVIF (`vif_from_vcov(..., single_term_one=False, power_adjust=False)`, `Tolerance = 1 / VIF`).
- **Classification & Discrimination (`classification_metrics`, `hmeasure_single`):** Predictions threshold at $\hat{\mu}_i \ge 0.5$ to form $(TN, FP, FN, TP)$, yielding Accuracy, Sensitivity, Specificity, Precision, $F_1 = 2\cdot\mathrm{Prec}\cdot\mathrm{Sens}/(\mathrm{Prec} + \mathrm{Sens})$, Brier score $\frac{1}{n}\sum (\hat{\mu}_i - y_i)^2$, Mann–Whitney rank AUC $\frac{\sum_{y_i=1} \mathrm{rank}(\hat{\mu}_i) - n_1(n_1 + 1)/2}{n_1 n_0}$, and Hand (2009) convex-hull $H$ measure under a $\mathrm{Beta}(2, 1 + \pi_0/\pi_1)$ severity-ratio prior (orienting scores to $\mathrm{AUC} \ge 0.5$).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `dependent`, `covariates`, `factors`, `weights` | `""`, `[]`, `[]`, `""` | Binary outcome (exact 2 levels), continuous covariates (`min_numeric_levels=2`), treatment-coded factors (`min_levels=2`), optional strictly positive weights. |
| `method`, `modelTerms`, `nested`, `interceptTerm`, `quadraticTerms` | `"enter"`, `[]`, `True`, `True`, `False` | Hierarchical blocks (`"enter"`) or AIC-based `"forward"`/`"backward"`/`"stepwise"` selection (`_step_glm_models`). |
| `coefficientEstimate`, `coefficientStandardized`, `oddsRatio`, `robustSe`, `vovkSellke` | `True`, `False`, `False`, `False`, `False` | Controls `estimatesTable`, X-standardized refit, $\exp(\hat{\beta})$ column, HC0 sandwich SEs, and Vovk–Sellke MPR. |
| `coefficientCi`, `coefficientCiLevel`, `coefficientCiAsOddsRatio` | `False`, `0.95`, `True` | Wald (or BCa bootstrap) CIs; exponentiated to Odds Ratio scale by default (`True`). |
| `coefficientBootstrap`, `coefficientBootstrapSamples` | `False`, `5000` | Emits `estimatesTableBootstrapping` via per-block `_logit_boot_block_step` (plus `_logit_boot_std_block_step` if standardized). |
| `descriptives`, `multicollinearity`, `confusionMatrix` | all `False` | Emits `factorDescriptives` (when factors present), `multicolliTable` (final model GVIF/Tolerance, requires $\ge 2$ terms), and `confusionMatrix` (cutoff `0.5`). |
| `accuracy`, `auc`, `sensitivity`, `specificity`, `precision`, `fMeasure`, `brierScore`, `hMeasure` | all `False` | Appends requested rows to `performanceMetrics` table for the final model. |
| `residualCasewiseDiagnostic`, `residualCasewiseDiagnosticType`, `residualCasewiseDiagnostic{ZThreshold,CooksDistanceThreshold}`, `residualType` | `False`, `"outliersOutside"`, `3.0`, `1.0`, `"deviance"` | Filters `casewiseTable` by `|rstandard_dev|` or `|rstandard_pear|` (`residualType`), Cook's distance, or all cases. |
| `dfbetas`, `dffits`, `covarianceRatio`, `leverage`, `mahalanobis` | all `False` | Appends optional influence diagnostic columns to `casewiseTable`. |
| `residualStatistic` | `False` | Accepted for QML schema compatibility; not emitted as a separate table in binary logistic regression. |
| `conditionalEstimatePlot`, `conditionalEstimatePlotCi`, `conditionalEstimatePlotPoints` | `False`, `0.95`, `False` | Conditional predicted probability curves (logit-scale CI back-transformed via `expit`, other covariates at means / factors at reference level). |
| `residualVsFittedPlot`, `residualVsPredictorPlot`, `squaredPearsonResidualVsFittedPlot`, `independentVsPredictedPlot*` | all `False` | Diagnostic scatter/boxplot charts (`residualType` selects standardized deviance vs. Pearson); `independentVsPredictedPlot` plots predicted probability (smooth) or logit (linear), optionally including 2-way interactions (`independentVsPredictedPlotIncludeInteractions`). |
| `rocPlot`, `rocPlotCutoffStep`, `rocPlotCutoffLabel`, `precisionRecallPlot`, `precisionRecallPlotCutoffStep`, `precisionRecallPlotCutoffLabel` | `False`, `0.2`, `False`, `False`, `0.2`, `False` | Exact empirical ROC and Precision–Recall step curves (`plot_roc_or_pr_with_cutoffs`) with optional cutoff annotations. |
| `residualsSavedToData*`, `predictionsSavedToData*` | `False`, `""`, `"raw"` | Exports final-model residuals (`"raw"` = working, `"standard"` = standardized deviance, `"student"` = standardized Pearson) and predicted probabilities. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Validation guards:** Returns an empty report if `dependent` is blank. Raises `ValueError` if complete cases $n < 3$ or any weight $w_i \le 0$. Raises `jasp.OptionValidationError` (`min_levels` or `max_levels`) if `dependent` does not have exactly 2 levels after listwise filtering.
2. **Level encoding & factor ordering:** `factor_levels_and_codes` preserves `pl.Enum` order when set, else sorts lexicographically; the second level (`dep_levels[1]`) is coded as class $1$ and documented via table footnote `lvl`. Factors use R treatment coding (`contrast_matrix(..., scheme="treatment")`).
3. **Separation & scaling safeguards:** Design columns are scaled to $O(1)$ prior to `fit_glm_irls` (and unscaled afterward) to maintain accuracy across extreme predictor scales. Complete/quasi-complete separation in binary binomial IRLS is detected when all margins $(2y_i - 1)\eta_i > 0$ with $|\hat{\beta}_s| > 15$ or $|\eta_i| > 18$, terminating step-halving cleanly without numerical blowup.
4. **Step caching:** `_logit_fit_step(cache="auto")` fits all model blocks using raw tokens and resolves display names at report time (`resolve_dm_labels`, `remap_term_dict`). Bootstrapping loops per block **outside** `_logit_boot_block_step(cache="always", seed=1)` and `_logit_boot_std_block_step(cache="always", seed=1)`, keeping CI level, `oddsRatio`, `coefficientCiAsOddsRatio`, and `robustSe` switches cache-friendly.

---

## 4. Output Tables, Plots & Footnotes

- **Tables (up to 7):**
  1. `modelSummary` (*Model Summary - `<dependent>`*): `[Model, Deviance, AIC, BIC, df, ΔΧ², df, p, McFadden R², Nagelkerke R², Tjur R², Cox & Snell R²]` (`Nagelkerke` and `Cox & Snell` are blank on row 0 when Model 0 has no predictors).
  2. `estimatesTable` (*Coefficients*): Wald estimates, SE / Robust SE, optional Standardized & Odds Ratio, `z`, Wald test (`Wald Statistic`, `df`, `p`), optional `VS-MPR` and Wald CI; footnote `lvl` specifies which dependent level is coded as class 1.
  3. `estimatesTableBootstrapping` (*Bootstrap Coefficients*): bootstrap median, bias, SE / Robust SE, optional Standardized, Odds Ratio, and BCa CI; footnote `boot_n` documents replicate count and median estimator.
  4. `factorDescriptives` (*Factor Descriptives*): `[Factor, Level, N]`.
  5. `multicolliTable` (*Multicollinearity Diagnostics*): `[Term, Tolerance, VIF]` (emitted when final model has $\ge 2$ terms).
  6. `confusionMatrix` (*Confusion Matrix*) and `performanceMetrics` (*Performance Metrics*).
  7. `casewiseTable` (*Casewise Diagnostics*): working residual in `residual`, standardized residual (`residualType`) in `stdResidual`, plus Cook's distance and requested influence metrics.
- **Plots:** `conditionalEstimatePlot_<j>`, `residualVsFittedPlot`, `residualVsPredictorPlot_<j>`, `squaredPearsonPlot`, `indepVsPredPlot_<j>`, `rocPlot`, and `prPlot`.
- **Data Exports:** `residualsSaved` and `predictionsSaved` (`scale` columns aligned to `base_row_ids`).

---

## 5. Known Differences vs. `jaspRegression` R & CRAN Packages

| Area | `jaspRegression` R (`stats`, `sandwich`, `car`, `boot`, `ROCR`) | `jasp-regression` (`jasp-stats`) |
|---|---|---|
| **Multicollinearity (`VIF`)** | `car::vif` returns `GVIF` and `GVIF^(1/(2*Df))` for multi-df factors. | Calls `vif_from_vcov(..., single_term_one=False, power_adjust=False)`, reporting raw $\mathrm{GVIF}$ (unadjusted power) and `Tolerance = 1 / GVIF`, and omitting the table for single-term models. |
| **Stepwise heredity** | `MASS::stepAIC` respects R `terms` marginality hierarchy automatically. | `_step_glm_models` performs greedy AIC forward/backward/stepwise selection over candidate terms directly without an explicit marginality filter on interaction subterms. |
| **Bootstrap inference** | `boot::boot` + `boot.ci` uses empirical influence values under R's RNG. | Uses 1-step GLM leave-one-out jackknife for BCa acceleration under deterministic `np.random.default_rng(1)` per block; bootstrap table omits bootstrap $p$ values. |
| **Exported `"raw"` residuals** | `model$residuals` in R `glm` returns working residuals $(y - \hat{\mu}) / (\hat{\mu}(1-\hat{\mu}))$. | Matches R exactly: `residualsSavedToDataType = "raw"` exports working residuals (`residuals_work`), `"standard"` exports standardized deviance, and `"student"` exports standardized Pearson residuals. |
| **Goodness-of-fit tests** | Some logistic workflows offer Hosmer–Lemeshow decile $\chi^2$ checks externally. | `RegressionLogistic` reports deviance, $\Delta\chi^2$ LRT, four pseudo $R^2$ metrics, Brier score, AUC, and Hand $H$ measure (Hosmer–Lemeshow is not an option in `RegressionLogisticOptions`). |
