# Methods Card: Bayesian Logistic Regression (`RegressionLogisticBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, binary outcome and factor coding, heredity, tables, plots, and data exports in `jasp-regression` (`src/jasp_regression/regression_logistic_bayesian.py`, `regression_bayesian_common.py`, `_common.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 04: Bayesian Linear & Logistic Regression with BMA](../../../../../tmp/jaspbayes-rs/docs/methods/04-regression-bas.md) and [Chapter 07: BMA & Posterior Summarization](../../../../../tmp/jaspbayes-rs/docs/methods/07-bma-posteriors.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `RegressionLogisticBayesian`
- **Source:** `python/modules/jasp-regression/src/jasp_regression/regression_logistic_bayesian.py`, `regression_bayesian_common.py`, `_common.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs :: bas_glm_logistic`) — Chapter 04 Equations `(0.1)`–`(0.3)`, `(2.1)`–`(2.5)`, `(3.1)`–`(3.3)`; Chapter 07 Equations `(2.1)`–`(2.5)`
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Sections 1–2)
- **Reference R Implementation:** `jaspRegression` + `BAS 2.1.0` (`bas.glm`, `coef.bas`, `confint.coef.bas`, `predict.basglm`)

---

## 1. Statistical Model & Analysis Scope

`RegressionLogisticBayesian` performs Bayesian variable selection and model averaging for a binary dependent variable $y_i \in \lbrace 0, 1\rbrace$ with optional positive weights $w_i > 0$ (default $w_i = 1$) under the logit link $\mathrm{logit}\bigl(P(Y_i = 1 \mid x_i)\bigr) = \beta_0 + x_{i,M}^\top \beta_M$:

- **Per-model IRLS & Laplace marginal likelihood:** Each candidate model $M$ is fitted via damped Newton–Raphson / IRLS with Cholesky + SVD Moore–Penrose SEs and Li & Clyde (2018) Schur-complement Wald statistic $Q$ (Chapter 04 Eq. `(2.1)`, `@method:reg-logistic-irls`). Marginal likelihoods and posterior shrinkage factors dispatch across all 8 `BasLogisticPrior` variants (Eq. `(2.2)`–`(2.5)`, `@method:reg-logistic-log-marg`, `@method:reg-logistic-tcch-bf`, `@method:reg-logistic-inc-gamma`, `@method:reg-logistic-tcch-quad`):
  - **tCCH mixture family:** `cch` (JASP default $\alpha = 0.5, \beta = 2.0, s = 0.0$), `robust` (Bayarri et al., 2012), `betaPrime` (Maruyama & George, 2011), and `intrinsic` (Womack et al., 2014; QML value `"instrinsic"`).
  - **Fixed $g$, EB, & IC priors:** `gPrior` ($g = n$ or custom $g > 0$), `ebLocal`, `bic`, and `aic`.
- **Factor grouping, nuisance closure & heredity:** Continuous `covariates` and treatment-coded `factors` enter `TermSpace` (Eq. `(0.1)`, `@method:reg-term-space`) with multi-column factor dummies grouped atomically in `groups`, `isNuisance` terms forced in `include_always`, and strong marginal heredity enforced via `parents`, under all 5 `BasModelPrior` families (Eq. `(0.2)`, `@method:reg-model-prior`).
- **Search & BMA assembly:** Exact parallel enumeration up to `exact_max_p = 13` free selection units ($2^{13} = 8{,}192$ models) or 4-chain parallel reversible $\mathrm{MC}^3$ with exact full-space prior normalization (Eq. `(0.3)`, `(3.1)`, `@method:reg-exact-prior-summary`, `@method:reg-bas-glm-logistic`), log-space BMA moments (Eq. `(3.2)`, `@method:reg-assemble-bma`), and deterministic Gaussian spike-and-slab CrIs (Eq. `(3.3)`, `@method:reg-bma-mixture-ci`).

---

## 2. QML Option Mapping & Defaults

`RegressionLogisticBayesianOptions` unwraps QML envelopes (`coerce_single_str`, `coerce_str_list`), auto-divides `posteriorSummaryPlotCiLevel` in $(1, 100]$ by $100$, normalizes `gPriorType = "custom"` to `"userDefined"`, supports legacy `gPriorAlpha` fallback when `gPriorType` is omitted under `"gPrior"`, and rounds integer fields.

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `dependent`, `covariates`, `factors`, `weights` | `""`, `[]`, `[]`, `""` | Binary outcome (exactly 2 observed levels), continuous covariates, categorical factors, and optional positive weights ($w_i > 0$). |
| `modelTerms` | `[]` *(auto)* | Flat `{components, isNuisance}` list (`parse_flat_terms`); defaults to main effects of all covariates and factors (`isNuisance = False`). Supports factor/covariate interactions and quadratic covariate terms (`[v, v]`). |
| `bayesFactorType` | `"BF10"` | Log-space display transform (`jasp_bayes.recode_bf`) for `BF` in `modelComparisonTable` and `BF_incl` in `postSumTable` (`BFₘ` stays linear). |
| `bayesFactorOrder`, `modelsShown`, `numModelsShown` | `"bestModelTop"`, `"limited"`, `10` | Reference model at row 0 (`"bestModelTop"` vs. `"nullModelTop"`); `"limited"` caps displayed rows at `max(numModelsShown, 1)` without truncating BMA. |
| `posteriorSummaryTable`, `effectsType` | `False`, `"allModels"` | Emits `postSumTable`. `"allModels"` reads exact log-space `p_incl`/`bf_incl` from `bas_res["coefficients"]` (fallback `jasp_bayes.inclusion_bfs`, Ch. 07 Eq. `(2.1)`–`(2.2)`); `"matchedModels"` collapses each factor group to one representative column before calling `matched_inclusion_bfs` (Ch. 07 Eq. `(2.3)`–`(2.5)`), then broadcasts across the group. |
| `summaryType`, `posteriorSummaryPlotCiLevel`, `posteriorSummaryPlot`, `posteriorSummaryPlotWithoutIntercept` | `"averaged"`, `0.95`, `False`, `False` | Estimator (`"averaged"`, `"best"`, `"median"`, `"complex"`), CrI level, and coefficient forest plot (`jg.forest_plot`, optionally omitting `Intercept`). |
| `descriptives` | `False` | Emits `descriptivesTable` (*Covariate Descriptives*, when `covariates` non-empty) and `factorDescriptivesTable` (*DV/Factor Descriptives* level counts `N`). |
| `priorRegressionCoefficients` | `"cch"` | Maps via `_GLM_PRIOR_MAP` to `bas_glm_logistic`: `"cch"`, `"robust"`, `"betaPrime"` (`"beta-prime"`), `"instrinsic"` / `"intrinsic"` (`"intrinsic"`), `"gPrior"` (`"g-prior"`), `"ebLocal"` (`"eb-local"`), `"bic"`, `"aic"`. |
| `cchPriorAlpha`, `cchPriorBeta`, `cchPriorS`, `gPriorType`, `gPriorAlpha` | `0.5`, `2.0`, `0.0`, `"n"`, `1.0` | tCCH parameters $(\alpha, \beta, s)$ for `"cch"`; for `"gPrior"`, uses $g = n$ when `gPriorType = "n"` (or `None`), else `max(gPriorAlpha, 1e-6)`. |
| `modelPrior` + `betaBinomialParam{A,B}`, `wilsonParamLambda`, `castilloParamU`, `bernoulliParam` | `"uniformSize"`, `1.0`, `1.0`, `1.0`, `1.0`, `0.5` | `"uniformSize"` and `"betaBinomial"` map to `"beta-binomial"` ($a = b = 1$ gives uniform over model size); `"uniform"`, `"wilson"`, `"castillo"`, `"bernoulli"` map 1:1 to `BasModelPrior` (Eq. `(0.2)`). |
| `samplingMethod`, `numberOfModels`, `samples`, `numericalAccuracy` | `"bas"`, `0`, `0`, `1000` | `"bas"` sets `exact_max_p = 13` (`mcmc_iters = 5000` if triggered); `"mcmc"` forces 4-chain $\mathrm{MC}^3$ (`exact_max_p = 0`, `mcmc_iters = max(samples, 3000)`). `numberOfModels` and `numericalAccuracy` are accepted for QML compatibility and unused. |
| `setSeed`, `seed` | `False`, `1` | Applies when `uses_mcmc` is `True` (`samplingMethod == "mcmc"` or $> 13$ design columns): `True` caches under `seed`; `False` draws `secrets.randbelow(2**31)` uncached. |
| `inclusionProbabilitiesPlot`, `marginalPosteriorPlot`, `logPosteriorOddsPlot`, `modelComplexityPlot`, `modelProbabilitiesPlot`, `residualsVsFittedPlot`, `qqPlot` | all `False` | Seven diagnostic, model-space, and posterior density Vega-Lite v6 plots (Section 4). |
| `residualsSavedToData*`, `residualSdsSavedToData*` | `False`, `""`, `False`, `""` | Exports response residuals $y_i - \hat{p}_i$ and delta-method probability SDs aligned to `base_row_ids` for the active `summaryType`. |

---

## 3. Preprocessing, Coding, Heredity, Guardrails & Caching

1. **Empty & validation guards:** Returns an empty report if `dependent` is blank, `terms` is empty, or `dm.X.shape[1] < 2`. Raises `ValueError` if complete observations $n < 3$, `dependent` does not have **exactly 2 observed levels**, or any weight satisfies $w_i \le 0$.
2. **Strict listwise filtering & `_row_id` tracking:** `extract_df_with_row_ids(data, used_vars, complete=True, na_cols=used_vars)` drops rows with nulls on any used variable or non-finite values on numeric columns, preserving 0-based `base_row_ids`.
3. **Binary outcome & factor level ordering (`factor_levels_and_codes`):**
   - Preserves Arrow `pl.Enum` category order when the series dtype is `pl.Enum`; otherwise sorts unique formatted level labels lexicographically (formatting whole floats cleanly as integers and booleans as `"FALSE"` / `"TRUE"`, matching R `factor()`).
   - `dependent` maps level `0` $\to 0$ (reference) and level `1` $\to 1$ (event).
   - Each predictor factor in `factors` is treatment-coded (`build_design_matrix(..., intercept=True, factor_levels_override=fac_levels)`) into $L - 1$ dummy columns for levels $1, \dots, L - 1$ relative to level `0`, labeled `<Factor> (<level>)` (`dm.col_names_paren`, interactions joined with `" * "`). All variable names decode cleanly via `data.display_name` / `jg.decode_label`.
4. **Atomic factor groups & strong marginal heredity (`build_groups_and_parents`):** All dummy columns belonging to one factor main effect or interaction are grouped into a single `groups` unit so they enter/exit together; interaction columns receive all strict sub-term columns in `parents`. Nuisance terms expand across all of their dummy columns into `include_always` (closed transitively in `TermSpace::new`).
5. **Three-stage `@jasp.step` caching:** Normalizes inactive prior and model-prior hyperparameters to `None` before Stage 1 (`_bas_glm_exact_step` with `cache="auto"`, `_bas_glm_mcmc_step` with `cache="always"`, or uncached `_bas_glm_impl`), followed by `_bas_cond_step` (`cache="auto"`) and `_bas_summary_step` (`cache="auto"`). *(Note: `uses_mcmc = (samplingMethod == "mcmc") or (dm.X.shape[1] - 1 > 13)` triggers the MCMC wrapper when total dummy columns exceed 13, though Rust's `bas_glm_logistic` still performs exact enumeration under `"bas"` if the free selection-unit count $p_f \le 13$.)*

---

## 4. Tables, Plots & Auxiliary Formulas

### Tables (4)
1. **`modelComparisonTable` (*Model Comparison - `<dependent>`*):** Columns `[Models, P(M), P(M|data), BFₘ, BF symbol, R²]`. Here `R²` reports **McFadden's pseudo $R^2$**, computed from each model's binomial deviance $D(\hat{\beta}_M)$ (`m["fit_stat"]`) and the weighted intercept-only null deviance $D_0$:
```math
D_0 = -2 \sum_{i=1}^n w_i \Bigl(y_i \ln \bar{p}_0 + (1 - y_i)\ln(1 - \bar{p}_0)\Bigr),
\qquad
R_{\mathrm{McF}}^2(M) = \max\!\left(0,\; 1 - \frac{D(\hat{\beta}_M)}{D_0}\right),
```
   with $\bar{p}_0 = \mathrm{clamp}(\bar{y}_w, 10^{-15}, 1 - 10^{-15})$.
2. **`postSumTable` (*Posterior Summaries of Coefficients*):** Columns `[Coefficient, P(incl), P(excl), P(incl|data), P(excl|data), BF_incl symbol, Mean, SD, Lower, Upper]` (overtitle `<ci>% Credible Interval`). Under `"matchedModels"`, all dummy columns of a grouped factor share identical matched inclusion probabilities and $\mathrm{BF}_{\mathrm{incl}}$.
3. **`descriptivesTable` (*Covariate Descriptives*):** `[Variable, N, Mean, SD]` (`ddof=1`) for `covariates` (emitted only when `covariates` is non-empty).
4. **`factorDescriptivesTable` (*DV/Factor Descriptives*):** `[DV/Factor, Level, N]` showing observed level counts for `dependent` and each factor in `factors`.

### Estimator CrIs, Fisher-Orthogonal Shrinkage & Response-Scale Predictions
- **BMA CrIs (`summaryType = "averaged"`):** Uses exact Rust BMA means, total-variance SDs (Eq. `(3.2)`), and deterministic Gaussian spike-and-slab mixture CrIs (`bma_mixture_ci` Eq. `(3.3)` at `0.95`; Python `_mixture_ci(..., df=None)` via `brentq` at any other `ciLevel`).
- **Single-model CrIs (`"best"`, `"complex"`, `"median"`):** Uses conditional Gaussian moments from `bas_glm_logistic` (refitting MPM via `_fit_single_model_pred` with posterior-average shrinkage if unvisited), with Student $t_{\mathrm{df}_M}$ critical values ($\mathrm{df}_M = n - 1 - k$ for `aic`/`bic`, $\mathrm{df}_M = n - 1$ for all other priors) in `_bas_summary_step` because non-finite Rust `df_resid = +inf` maps to `model_dfs_bas`.
- **Fisher-orthogonal response predictions & delta-method SDs (`_fit_single_model_pred`):** Across the top descending-posterior models covering at least 99.99% mass (stopping when cumulative mass $\ge 1 - 10^{-4}$ and $P(M_i \mid y) < 10^{-6}$, up to `4,096` models, plus `best`, `complex`, and `median`), fits weighted IRLS (up to 30 iterations, tol `1e-8`, $\eta \in [-25, 25]$) to obtain MLE $\hat{\beta}_M$, Fisher weights $w_{f,i} = w_i \max(\mu_i(1 - \mu_i), 10^{-12})$, $W_f = \sum_i w_{f,i}$, Fisher covariance $V_M = (X_M^\top \mathrm{diag}(w_f) X_M)^{-1}$, and Fisher-weighted predictor means $\bar{x}_w = W_f^{-1}\sum_i w_{f,i} x_{i,\setminus 0}$. Applying Li & Clyde (2018) / `BAS::predict.basglm` orthogonalized shrinkage ($\eta_M = 1$ for IC, $\sqrt{\kappa_M}$ otherwise):
```math
\begin{aligned}
\tilde{\beta}_0 &= \hat{\beta}_0 + (1 - \kappa_M)\,\bar{x}_w^\top \hat{\beta}_{\setminus 0}, &
\hat{p}_{M,i} &= \sigma\!\bigl(\tilde{\beta}_0 + \kappa_M\, x_{i,\setminus 0}^\top \hat{\beta}_{\setminus 0}\bigr), \\[4pt]
v_{\eta, M}(x_i) &= \frac{1}{W_f} + \eta_M^2\,(x_{i,\setminus 0} - \bar{x}_w)^\top V_{M,\setminus 0}(x_{i,\setminus 0} - \bar{x}_w), &
v_{p, M}(x_i) &= \bigl(\hat{p}_{M,i}(1 - \hat{p}_{M,i})\bigr)^2 v_{\eta, M}(x_i).
\end{aligned}
```
  BMA response predictions and delta-method predictive SDs aggregate via $\hat{p}_{\mathrm{BMA},i} = \sum_{m \in \mathcal{K}} \tilde{w}_m \hat{p}_{m,i}$, response residual $r_i = y_i - \hat{p}_{\mathrm{BMA},i}$, and $\mathrm{SD}_{\mathrm{pred, BMA}}(x_i) = \sqrt{\sum_{m \in \mathcal{K}} \tilde{w}_m [v_{p, m}(x_i) + (\hat{p}_{m,i} - \hat{p}_{\mathrm{BMA},i})^2]}$ (single-model exports use $\sqrt{v_{p, M}(x_i)}$; Bernoulli observation variance $\hat{p}(1-\hat{p})$ is not added).
- **Plots (7) & Data Export:** Same 7 Vega-Lite v6 plots as `RegressionLinearBayesian` (`residualsVsFittedPlot` and standardized `qqPlot` plot BMA response residuals $y_i - \hat{p}_{\mathrm{BMA},i}$ with interactive `_row_id` selection) and 2 exported `scale` columns honoring `summaryType`.

---

## 5. Known Differences vs. `jaspRegression` R & `BAS 2.1.0`

| Area | `jaspRegression` + `BAS 2.1.0` | `jasp-regression` + `jaspBayesCore` |
|---|---|---|
| **`Intrinsic` Shrinkage & `EB-local` Continuity** | `BAS 2.1.0` carries a `6.1e-4` approximation error in `Intrinsic` shrinkage ($k \ge 2$) and drops $-Q/(2(1+\hat{g}))$ when $Q/k \le 1$, causing a $+k/2$ jump discontinuity in `EB-local`. | Exact logit-space tCCH shrinkage matches 35-digit `mpmath` to `0.00e+00`, and `EB-local` evaluates Eq. `(2.2)` continuously at $\hat{g} = 0$ (matching the $g \to 0^+$ limit). |
| **Large $Q$ Stability & Separated Fits** | Cephes/series tCCH evaluation can overflow or fail at large $n$ / $Q$; IRLS variance can degrade under separation. | Exact unit incomplete-gamma fast path + logit-space quadrature (Eq. `(2.4)`–`(2.5)`) remain accurate to `2.5e-11` even at $Q = 615$, and SVD Moore–Penrose SEs prevent ridge inflation under separation (Eq. `(2.1)`). |
| **Deterministic CrIs & Model Search** | Monte Carlo `confint.coef.bas` (`numericalAccuracy` draws) and `BAS` without-replacement sampling (`numberOfModels`). | Deterministic Gaussian spike-and-slab root-finding for BMA CrIs (`numericalAccuracy` unused) and exact parallel enumeration ($p_f \le 13$) + 4-chain reversible $\mathrm{MC}^3$ with exact full-space priors (`numberOfModels` unused). |
| **Single-Model CrIs & MPM Boundary** | `confint.coef.bas` uses normal or Student $t$ single-model intervals and MPM $P(\mathrm{incl} \mid y) \ge 0.5$. | BMA uses exact Gaussian mixture quantiles, while single-model estimators (`best`, `complex`, `median`) use Student $t_{\mathrm{df}_M}$ critical values ($\mathrm{df}_M = n - 1$ for non-IC, $n - 1 - k$ for IC); MPM uses strict $> 0.5$. |
| **Defaults, Aliases & Plot Details** | QML defaults `CCH(0.5, 2, 0)` and passes value `"instrinsic"`; `LogBF10` logs `BFₘ`; `inclusionProbabilitiesPlot` overlays prior line. | Matches JASP QML defaults (`CCH(0.5, 2, 0)`) and accepts both `"instrinsic"` and `"intrinsic"`. `BFₘ` stays linear, `inclusionProbabilitiesPlot` omits the prior reference line, and exported `residualSdsSaved` reports delta-method uncertainty of $\hat{p}_i$ without Bernoulli variance. |
