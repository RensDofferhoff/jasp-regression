# Methods Card: Bayesian Linear Regression (`RegressionLinearBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, heredity, tables, plots, and data exports in `jasp-regression` (`src/jasp_regression/regression_linear_bayesian.py`, `regression_bayesian_common.py`, `_common.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 04: Bayesian Linear & Logistic Regression with BMA](../../../../../tmp/jaspbayes-rs/docs/methods/04-regression-bas.md) and [Chapter 07: BMA & Posterior Summarization](../../../../../tmp/jaspbayes-rs/docs/methods/07-bma-posteriors.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `RegressionLinearBayesian`
- **Source:** `python/modules/jasp-regression/src/jasp_regression/regression_linear_bayesian.py`, `regression_bayesian_common.py`, `_common.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs :: bas_lm`) — Chapter 04 Equations `(0.1)`–`(0.3)`, `(1.1)`–`(1.7)`, `(3.1)`–`(3.3)`; Chapter 07 Equations `(2.1)`–`(2.5)`
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Sections 1–2)
- **Reference R Implementation:** `jaspRegression` + `BAS 2.1.0` (`bas.lm`, `coef.bas`, `confint.coef.bas`, `predict.bas`)

---

## 1. Statistical Model & Analysis Scope

`RegressionLinearBayesian` performs Bayesian variable selection and model averaging under the weighted centered Gaussian linear model (Chapter 04 Eq. `(1.1)`–`(1.2)`, `@method:reg-linear-suff-stats`):
```math
y \mid \alpha, \beta_M, \sigma^2 \sim \mathcal{N}\!\bigl(\alpha\mathbf{1}_n + \tilde{X}_M \beta_M,\, \sigma^2 W^{-1}\bigr),
\qquad
p(\alpha, \sigma^2) \propto \frac{1}{\sigma^2},
\qquad
\beta_M \mid g, \sigma^2 \sim \mathcal{N}\!\bigl(\mathbf{0},\, g\sigma^2 S_{XX,M}^{-1}\bigr),
```
with positive observation weights $w_i > 0$ (default $w_i = 1$) and $S_{XX,M} = \tilde{X}_M^\top \mathrm{diag}(w) \tilde{X}_M$.

- **Coefficient priors (9 options):** Eight priors dispatch directly to `jaspbayes_rs.bas_lm` (`@method:reg-linear-log-marg`, `@method:reg-linear-g-quad`, Eq. `(1.2)`–`(1.6)`): `jzs` (default, $r = 0.354$), `gPrior` ($g = n$ or custom $g > 0$), `ebLocal`, `hyperG`, `hyperGLaplace`, `hyperGN`, `bic`, and `aic`. The ninth option, **`ebGlobal`**, is optimized in Python (`_bas_lm_impl`) by maximizing the model-averaged log marginal likelihood $\ln \sum_{M \in \mathcal{M}} P(M) m(y \mid M, g)$ over $\ln g \in [-3, 11]$ via bounded Brent search (`scipy.optimize.minimize_scalar(..., method="bounded", options={"maxiter": 20})`) and re-evaluating `bas_lm(..., prior="g-prior", alpha=g_opt)`.
- **Model space, nuisance terms & heredity:** Candidate models respect `include_always` nuisance closure, term column grouping (`groups`), and strong marginal heredity (`parents`) (`TermSpace`, Eq. `(0.1)`, `@method:reg-term-space`), weighted by any of the 5 `BasModelPrior` families (Eq. `(0.2)`, `@method:reg-model-prior`).
- **Search & BMA assembly:** Exact parallel enumeration runs whenever `samplingMethod = "bas"` and $p \le 16$ (`exact_max_p = 16`, up to $2^{16} = 65{,}536$ models); larger spaces or `samplingMethod = "mcmc"` run 4-chain parallel reversible $\mathrm{MC}^3$ with exact full-space prior normalization (Eq. `(0.3)`, `(3.1)`, `@method:reg-exact-prior-summary`, `@method:reg-bas-lm`). Log-space BMA moments and deterministic spike-and-slab Student $t$ CrIs follow Eq. `(3.2)`–`(3.3)` (`@method:reg-assemble-bma`, `@method:reg-bma-mixture-ci`).

---

## 2. QML Option Mapping & Defaults

`RegressionLinearBayesianOptions` unwraps QML variable envelopes (`coerce_single_str`, `coerce_str_list`), auto-divides `posteriorSummaryPlotCiLevel` in $(1, 100]$ by $100$, normalizes `gPriorType = "custom"` to `"userDefined"`, supports legacy `gPriorAlpha` fallback, and rounds integer fields.

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `dependent`, `covariates`, `weights` | `""`, `[]`, `""` | Numeric scale outcome, continuous covariates (deduplicated), and optional strictly positive WLS weights ($w_i > 0$). |
| `modelTerms` | `[]` *(auto)* | Flat list of `{components, isNuisance}` (`parse_flat_terms`); defaults to all covariate main effects (`isNuisance = False`). Supports interaction products and quadratic terms (`[v, v]` $\to x^2$). |
| `bayesFactorType` | `"BF10"` | Log-space display transform (`jasp_bayes.recode_bf`) for `BF` in `modelComparisonTable` and `BF_incl` in `postSumTable` (`BFₘ` stays linear). |
| `bayesFactorOrder`, `modelsShown`, `numModelsShown` | `"bestModelTop"`, `"limited"`, `10` | Reference model at row 0 (`"bestModelTop"` vs. `"nullModelTop"` using minimum-dimension model); `"limited"` caps displayed rows at `max(numModelsShown, 1)` without truncating BMA. |
| `posteriorSummaryTable`, `effectsType` | `False`, `"allModels"` | Emits `postSumTable`. `"allModels"` reads exact log-space `p_incl`/`bf_incl` from `bas_res["coefficients"]` (fallback `jasp_bayes.inclusion_bfs`, Ch. 07 Eq. `(2.1)`–`(2.2)`); `"matchedModels"` uses `matched_inclusion_bfs` (Ch. 07 Eq. `(2.3)`–`(2.5)`). |
| `summaryType`, `posteriorSummaryPlotCiLevel` | `"averaged"`, `0.95` | Estimator for `postSumTable`, `posteriorSummaryPlot`, and exported columns: `"averaged"` (BMA), `"best"` (HPM), `"median"` (MPM, $P(\mathrm{incl} \mid y) > 0.5$), or `"complex"` (highest-dimension model). |
| `posteriorSummaryPlot`, `posteriorSummaryPlotWithoutIntercept`, `descriptives` | `False`, `False`, `False` | Forest plot (`jg.forest_plot`) of selected-estimator means & CrIs (optionally omitting `Intercept`) and `descriptivesTable` (`N`, `Mean`, `SD` for `dependent` and `covariates`). |
| `priorRegressionCoefficients` | `"jzs"` | Dispatches to `bas_lm` (`"jzs"`, `"g-prior"`, `"eb-local"`, `"hyper-g"`, `"hyper-g-laplace"`, `"hyper-g-n"`, `"bic"`, `"aic"`) or Python bounded-Brent `"ebGlobal"`. |
| `jzsRScale`, `gPriorType`, `gPriorG`, `hyperGAlpha`, `hyperGLaplaceAlpha`, `hyperGNAlpha`, `gPriorAlpha` | `0.354`, `"n"`, `1.0`, `3.0`, `3.0`, `3.0`, `3.0` | `jzsRScale` ($\ge 10^{-4}$); `gPrior` uses $g = n$ (`"n"`) or `max(gPriorG, 1e-6)` (`"userDefined"`); `hyper*Alpha` clamped $\ge 2 + 10^{-6}$. Legacy `gPriorAlpha` populates `gPriorG` / `hyper*Alpha` when newer fields are absent. |
| `modelPrior` + `betaBinomialParam{A,B}`, `wilsonParamLambda`, `castilloParamU`, `bernoulliParam` | `"uniformSize"`, `1.0`, `1.0`, `1.0`, `1.0`, `0.5` | `"uniformSize"` and `"betaBinomial"` map to `"beta-binomial"` ($a = b = 1$ gives uniform over model size); `"uniform"`, `"wilson"`, `"castillo"`, `"bernoulli"` map 1:1 to `BasModelPrior` (Eq. `(0.2)`). |
| `samplingMethod`, `numberOfModels`, `samples`, `numericalAccuracy` | `"bas"`, `0`, `0`, `1000` | `"bas"` uses exact enumeration for $p \le 16$ and 4-chain $\mathrm{MC}^3$ (`mcmc_iters = 10000`) for $p > 16$; `"mcmc"` forces 4-chain $\mathrm{MC}^3$ (`exact_max_p = 0`, `mcmc_iters = max(samples, 5000)`). `numberOfModels` and `numericalAccuracy` are accepted for QML compatibility and unused. |
| `setSeed`, `seed` | `False`, `1` | Applies only when `uses_mcmc` is `True` (`samplingMethod == "mcmc"` or $p > 16$): `True` caches under `seed`; `False` draws `secrets.randbelow(2**31)` uncached. |
| `inclusionProbabilitiesPlot`, `marginalPosteriorPlot`, `logPosteriorOddsPlot`, `modelComplexityPlot`, `modelProbabilitiesPlot`, `residualsVsFittedPlot`, `qqPlot` | all `False` | Seven diagnostic, model-space, and posterior density Vega-Lite v6 plots (Section 4). |
| `residualsSavedToData*`, `residualSdsSavedToData*` | `False`, `""`, `False`, `""` | Exports residuals and predictive residual SDs as new `scale` columns aligned to `base_row_ids` for the active `summaryType`. |

---

## 3. Preprocessing, Design Matrix, Heredity, Guardrails & Caching

1. **Empty & validation guards:** Returns an empty report if `dependent` is blank, `terms` is empty, or the design matrix has fewer than 2 columns (`dm.X.shape[1] < 2`). Raises `ValueError` if complete observations $n < 3$, `dependent` is non-numeric, or any WLS weight satisfies $w_i \le 0$.
2. **Strict listwise filtering & `_row_id` tracking:** `extract_df_with_row_ids(data, used_vars, complete=True, na_cols=used_vars)` drops rows with nulls or non-finite values (`NaN`, `±Inf`) across `[dependent, *covariates, weights, *term_vars]` while keeping original 0-based `base_row_ids` for interactive plots and exported columns.
3. **Design matrix, nuisance expansion & strong marginal heredity:** `build_design_matrix(df_sub, terms, [], disp_map, intercept=True)` builds covariate main effects, elementwise interactions (`" * "`), and quadratic squares (`"²"`). `nuisance` flags expand per design column into 0-based `include_always`. `build_groups_and_parents` records column groups and builds strong marginal heredity `parents` from multiset term containment (so e.g. $x_1$ is a required parent of both $x_1 \cdot x_2$ and $x_1^2$).
4. **D11-safe labels:** All variable names decode via `data.display_name` / `jg.decode_label`. Intercept displays as `"Intercept"`. In `modelComparisonTable`, nuisance predictors are omitted from non-null model labels, and the baseline model is labeled `"Null model (incl. nuisance)"` if any nuisance term exists (else `"Null model"`).
5. **Three-stage `@jasp.step` caching:**
   - Inactive prior and model-prior hyperparameters are normalized to `None` before dispatch so editing unused fields preserves CAS hits.
   - Stage 1 runs `_bas_lm_exact_step` (`cache="auto"`) when $p \le 16$ and `samplingMethod == "bas"`, `_bas_lm_mcmc_step` (`cache="always"`) when MCMC is active with `setSeed = True`, or uncached `_bas_lm_impl` when MCMC is active with `setSeed = False`.
   - Stage 2 (`_bas_cond_step`, `cache="auto"`) reuses exact `cond_mean`, `cond_sd`, and `df_resid` from Rust across all models and computes per-model predictions and predictive variances.
   - Stage 3 (`_bas_summary_step`, `cache="auto"`) computes estimator means, SDs, and CrIs so switching `summaryType` or `posteriorSummaryPlotCiLevel` never re-runs `bas_lm` or `_bas_cond_step`.

---

## 4. Tables, Plots & Auxiliary Formulas

### Tables (3)
1. **`modelComparisonTable` (*Model Comparison - `<dependent>`*):** Columns `[Models, P(M), P(M|data), BFₘ, BF symbol, R²]`. Models sort descending by `post_prob` (moving the minimum-dimension model to row 0 under `nullModelTop`); `BF` evaluates `log_marg - log_marg[ref_idx]` (log-odds fallback if non-finite), `BFₘ` reports linear `m["bf_m"]`, and `R²` reports weighted $R^2$ (`m["fit_stat"]`).
2. **`postSumTable` (*Posterior Summaries of Coefficients*):** Columns `[Coefficient, P(incl), P(excl), P(incl|data), P(excl|data), BF_incl symbol, Mean, SD, Lower, Upper]` (overtitle `<ci>% Credible Interval`). Intercept and nuisance rows always display `P(incl) = 1`, `P(excl) = 0`, and `BF_incl = 1` (`0` under `LogBF10`).
3. **`descriptivesTable` (*Descriptives*):** Columns `[Variable, N, Mean, SD]` (`ddof=1`) for `dependent` and each covariate in `covariates`.

### Estimator CrIs, Predictions & Predictive Residual SDs (`_bas_cond_step`, `_bas_summary_step`)
- **BMA (`summaryType = "averaged"`):** Uses exact Rust BMA mean and total-variance SD (Eq. `(3.2)`). At `ciLevel = 0.95`, reuses Rust `bma_mixture_ci` (Eq. `(3.3)`); at any other `ciLevel`, Python `_mixture_ci` solves the exact same Student $t_{\nu_m}$ spike-and-slab mixture CDF over all $n_{\mathrm{models}}$ via `scipy.optimize.brentq` (`xtol = 1e-10`).
- **Single-model estimators (`"best"`, `"complex"`, `"median"`):** `"best"` selects $\arg\max_m P(M_m \mid y)$; `"complex"` selects $\arg\max_m |M_m|$; `"median"` (MPM) selects predictors with strict $P(\mathrm{incl}_k \mid y) > 0.5$ (if unvisited, refits via `_fit_single_model_pred` using posterior-average shrinkage $\bar{\kappa} = \sum_m P(M_m \mid y)\kappa_m$). Conditional moments follow centered $X$ parameterization (Eq. `(1.7)`), and equal-tailed CrIs use $\hat{\beta}_{j \mid M} \pm t_{(1+L_{\mathrm{CI}})/2, \mathrm{df}_M} \mathrm{SD}_{j \mid M}$ with $\mathrm{df}_M = n - 1 - k$ for `aic`/`bic` and $\mathrm{df}_M = n - 1$ for all $g$ and mixture of $g$ priors.
- **Fitted values & predictive residual SDs:** Linear BMA fitted values use the exact zero-truncation identity across 100% of models:
```math
\hat{y}_{\mathrm{BMA}} = \bar{y}_w + \bigl(X_{\setminus 0} - \bar{X}_w\bigr)\,\bar{\beta}_{\mathrm{BMA},\setminus 0}.
```
  Per-model prediction variances are accumulated over the top descending-posterior models covering at least 99.99% mass (stopping once cumulative mass $\ge 1 - 10^{-4}$ and $P(M_i \mid y) < 10^{-6}$, up to `4,096` models, plus `best`, `complex`, and `median`). For model $M$ with weighted-centered predictors $\Delta x_{i,M}$, OLS slope covariance $V_M$, residual variance $s_M^2$, and $\eta_M = 1$ (IC) or $\sqrt{\kappa_M}$ ($g$ priors):
```math
v_{\mathrm{fit}, M}(x_i) = \frac{s_M^2}{W} + \eta_M^2\,\Delta x_{i,M}^\top V_M \Delta x_{i,M},
\qquad
\mathrm{SD}_{\mathrm{pred, BMA}}(x_i) = \sqrt{\sum_{m \in \mathcal{K}} \tilde{w}_m \Bigl[v_{\mathrm{fit}, m}(x_i) + (\hat{y}_{m,i} - \hat{y}_{\mathrm{BMA},i})^2 + s_m^2\Bigr]},
```
  and $\sqrt{v_{\mathrm{fit}, M}(x_i) + s_M^2}$ for single-model exports (`best`, `complex`, `median`).

### Plots (7) & Data Export
- `posteriorSummaryPlot` (`jg.forest_plot`), `inclusionProbabilitiesPlot` (`jg.bar_plot` of $P(\mathrm{incl} \mid y)$), `marginalPosterior_<k>` (200-point Gaussian mixture slab $\sum_{m : k \in M_m} P(M_m \mid y) \mathcal{N}(x; \hat{\beta}_{k \mid M_m}, \mathrm{SD}_{k \mid M_m}^2)$ via `jg.marginal_posterior` with `sum_res` Mean/CrI), `logPosteriorOddsPlot` (heatmap of $\max(\ln(P(M_i \mid y)/P(M_{\mathrm{best}} \mid y)), -20)$ over up to top 20 models), `modelComplexityPlot` (scatter + per-dimension mean line of `log_marg` vs. predictor count $k$), `modelProbabilitiesPlot` (cumulative posterior probability vs. model rank), and interactive `_row_id` `residualsVsFittedPlot` & standardized `qqPlot` (always using BMA residuals `resid_bma`). Exported columns `residualsSaved` and `residualSdsSaved` honor the active `summaryType`.

---

## 5. Known Differences vs. `jaspRegression` R & `BAS 2.1.0`

| Area | `jaspRegression` + `BAS 2.1.0` | `jasp-regression` + `jaspBayesCore` |
|---|---|---|
| **`hyperGN` & BMA CrIs** | Uses Laplace approximation for `hyper-g-n` (`~2.3e-2` error on $\ln\mathrm{BF}_{10}$) and `nsim = numericalAccuracy` Monte Carlo draws for `confint.coef.bas`. | Exact paired 1D quadrature for `hyperGN` (Ch. 04 Eq. `(1.5)`, error $\le 8.9 \times 10^{-15}$) and deterministic `bma_mixture_ci` / `_mixture_ci` root-finding (`numericalAccuracy` unused). |
| **`ebGlobal` Estimation** | EM algorithm (`EB.global.bma`) over enumerated or EB-local sampled models. | Bounded Brent maximization of exact model-averaged $\ln \sum_M P(M) m(y \mid M, g)$ over $\ln g \in [-3, 11]$ (`maxiter = 20`). |
| **Model Search (`samplingMethod`)** | Bayesian Adaptive Sampling without replacement (`method = "BAS"`) bounded by `numberOfModels`. | Exact parallel enumeration for $p \le 16$; 4-chain strictly reversible $\mathrm{MC}^3$ with exact full-space prior normalization (Eq. `(0.3)`, `(3.1)`) for $p > 16$ or `"mcmc"` (`numberOfModels` unused). |
| **MPM Rule & `BIC`/`AIC` Constant** | MPM includes predictors with $P(\mathrm{incl} \mid y) \ge 0.5$; `BIC`/`AIC` `log_marg` omits $+\frac{n}{2}\ln n$. | MPM uses strict $P(\mathrm{incl} \mid y) > 0.5$; `BIC`/`AIC` uses $-\frac{n}{2}\ln(\mathrm{RSS}/n) - c_k$ (identical BFs and posteriors; shifts `modelComplexityPlot` y-axis by $+\frac{n}{2}\ln n$). |
| **Table & Plot Conventions** | Displays `log(BFₘ)` under `LogBF10`, overlays prior-probability dotted line on `inclusionProbabilitiesPlot`, and plots Student $t$ slab + spike at 0 on `marginalPosteriorPlot`. | `BFₘ` always displays linear `bf_m`; `inclusionProbabilitiesPlot` plots posterior bars without a prior line; `marginalPosteriorPlot` renders a continuous Gaussian mixture slab with `zero_line=True` and Mean/CrI annotation. |
