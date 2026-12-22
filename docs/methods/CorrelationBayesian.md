# Methods Card: Bayesian Correlation (`CorrelationBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, missing-value handling, tables, plots, and footnotes in `jasp-regression` (`src/jasp_regression/correlation_bayesian.py`, `_common.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 02: Bayesian Correlation](../../../../../tmp/jaspbayes-rs/docs/methods/02-correlation.md) and [Chapter 04: Bayesian Linear & Logistic Regression with BMA](../../../../../tmp/jaspbayes-rs/docs/methods/04-regression-bas.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `CorrelationBayesian`
- **Source:** `python/modules/jasp-regression/src/jasp_regression/correlation_bayesian.py`, `_common.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 02 Equations `(0.1)`–`(0.2)`, `(1.1)`–`(1.7)`, `(2.1)`–`(2.5)`, `(3.1)`–`(3.7)`; Chapter 04 Equations `(1.1)`, `(1.3)` (for `linearityTest`)
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Sections 1, 3)
- **Reference R Implementation:** `jaspRegression` + `bstats` (`bcor.test`, `makeKappas`), `BayesFactor 0.9.12-4.8` (`correlationBF`), `BAS 2.1.0` (`bas.lm` for linearity test), `stats::cor`

---

## 1. Statistical Model & Hypotheses

For every unordered pair $(X_i, X_j)$ ($1 \le i < j \le p$) of selected continuous variables, `CorrelationBayesian` tests $\mathcal{H}_0: \rho = 0$ (or $\tau = 0$, $\rho_s = 0$) against the two-sided alternative $\mathcal{H}_1: \rho \neq 0$ (`twoSided`), positive directional alternative $\mathcal{H}_+: \rho > 0$ (`greater`), or negative directional alternative $\mathcal{H}_-: \rho < 0$ (`less`). All three correlation families share the symmetric stretched Beta prior on $(-1, 1)$ with width $\kappa > 0$ (`priorWidth`, $a = 1/\kappa$, Chapter 02 Eq. `(0.1)`), half-space directional truncation $2 p(\rho \mid \kappa) \mathbf{1}[\rho \gtrless 0]$, and unified hyperbolic parameterization (Eq. `(0.2)`):

- **Pearson's $\rho$ (`pearson = True`):** Bivariate normal model with Jeffreys right-Haar nuisance prior, sample $r$ (Eq. `(1.1)`, `@method:corr-pearson-r`), Ly, Verhagen, & Wagenmakers (2016) closed-form ${}_2F_1$ two-sided BF with conditional Euler transform and logit-space Euler beta integral (Eq. `(1.2)`–`(1.4)`, `@method:corr-pearson-bf`, `@method:corr-pearson-2f1`), and unclamped Fisher $z$ likelihood ratio + direct half-space quadrature for directional BFs and exact quantiles (Eq. `(1.5)`–`(1.6)`, `@method:corr-pearson-lik-ratio`).
- **Kendall's $\tau_b$ (`kendall = False`):** Tie-adjusted $\tau_b$ (Eq. `(2.1)`, `@method:corr-kendall-tau`), van Doorn et al. (2018) asymptotic Gaussian $T^{\ast}$ likelihood (Eq. `(2.2)`), Greiner-induced prior (Eq. `(2.3)`), and singularity-free Gudermannian quadrature on each half-line (Eq. `(2.4)`–`(2.5)`, `@method:corr-kendall-bf`).
- **Spearman's $\rho_s$ (`spearman = False`):** Midrank $\hat{\rho}_s$ (Eq. `(3.1)`, `@method:corr-spearman-rho`), van Doorn et al. (2020) latent bivariate-normal rank model sampled via 4-chain parallel Metropolis-within-Gibbs with tie-block bounds, cancellation-free Fisher $z$ conditional log-posterior, per-draw 48-step Simpson Rao–Blackwellized Savage–Dickey BFs, unsplit $\hat{R}$, and truncated-normal opposing-tail quantile fallback (Eq. `(3.2)`–`(3.7)`, `@method:corr-spearman-cond-post`, `@method:corr-spearman-rb-integral`, `@method:corr-spearman-bf`).
- **Linearity test (`linearityTest = False`):** Compares quadratic vs. linear regression on orthonormal degree-2 polynomials of $x$ via `jaspbayes_rs.bas_lm` under the JZS prior ($r = 0.354$, Chapter 04 Eq. `(1.1)`, `(1.3)`).

---

## 2. QML Option Mapping & Defaults

`CorrelationBayesianOptions` unwraps QML variable/pair envelopes (`coerce_str_list`, `coerce_pairs`), parses `priorWidth` via `jasp.parse_formula_num` (clamped $\ge 0.003$), auto-divides `ciLevel` in $(1, 100]$ by $100$, and rounds integer fields (`seed`, `plotWidth`, `plotHeight`).

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `variables` | `[]` | Scale variables ($\ge 2$ required; deduplicated preserving order); all $\binom{p}{2}$ pairs are evaluated. |
| `pearson`, `spearman`, `kendall` | `True`, `False`, `False` | Active correlation methods dispatched to `pearson_bf` / `pearson_bf_from_stat`, `spearman_bf` (`n_samples=1000`, `n_chains=4`), and `kendall_bf` / `kendall_bf_from_stat`. Emits `noMethod` info callout if all three are `False`. |
| `alternative` | `"twoSided"` | `"twoSided"`, `"greater"`, or `"less"` (normalized via `jasp_bayes.normalize_hypothesis`). |
| `bayesFactorType` | `"BF10"` | Display transform via `jasp_bayes.recode_bf`: `"BF10"`, `"BF01"`, or `"LogBF10"`. Table column header uses `"BF₁₀"`, `"BF₀₁"`, or `"Log(BF₁₀)"`. |
| `priorWidth` | `1.0` | Stretched Beta prior width $\kappa$ (Eq. `(0.1)`, clamped $\kappa \ge 0.003$; QML range `[0.003, 2]`). |
| `pairwiseDisplay`, `bayesFactorReport`, `supportCorrelationFlagged` | `True`, `True`, `False` | `pairwiseDisplay=True` emits pairwise rows (`Bayesian Correlation Pairs`); `False` emits an upper-triangular matrix (`Bayesian Correlation Table`). `supportCorrelationFlagged` adds `*`/`**`/`***` evidence flags ($\mathrm{BF}_{10} \ge 10, 30, 100$) in pairwise display and attaches footnote `bf_flag`. |
| `sampleSize`, `posteriorMedian`, `ci`, `ciLevel` | `False`, `False`, `False`, `0.95` | Optional table columns/rows for pairwise $n$, posterior median, and equal-tailed credible interval at `ciLevel`. |
| `linearityTest` | `False` | Emits `linearityTable` (*Linearity Test*) via `bas_lm(..., prior="jzs", rscale=0.354, model_prior="beta-binomial", include_always=[0])`. |
| `matrixPlot`, `matrixPlotDensity`, `matrixPlotPosterior` | `False`, `False`, `False` | Emits `matrixPlot` (`correlation_matrix_grid`, first $\min(p, 6)$ variables): upper-triangle OLS scatterplots, optional diagonal histogram + KDE, optional lower-triangle prior/posterior panels for `methods[0]`. Rank-transformed whenever `pearson = False`. |
| `variablePairs`, `pairsMethod` | `[]`, `"pearson"` | Explicit pairs for individual plots (auto-defaults to `[(vars[0], vars[1])]` when empty and $p = 2$). `pairsMethod` selects `"pearson"`, `"spearman"`, or `"kendall"` (evaluated on demand if unchecked above). |
| `scatterPlot`, `scatterPlotAdditionalInfo` | `False`, `False` *(QML scatter `True`)* | Interactive `_row_id` linear-fit scatterplot (`scatter_with_fit`; CI ribbon shown only when `pearson = True`; rank axes when `pearson = False`). Additional info prepends `stat = ..., BF = ...`. |
| `priorPosteriorPlot`, `priorPosteriorPlotAdditionalEstimationInfo`, `priorPosteriorPlotAdditionalTestingInfo` | `False`, `False`, `False` *(QML info `True`)* | Prior/posterior density plot (`jg.prior_and_posterior`) with optional CrI annotation (`show_cri`) and pizza + Savage–Dickey dots (`show_pizza`, `show_savage_dickey`). |
| `bfRobustnessPlot`, `bfRobustnessPlotAdditionalInfo` | `False`, `False` *(QML info `True`)* | Stretched Beta $\kappa \in (0, 2]$ robustness sweep (`build_robustness_chart`): 50-point Rayon kernel (`@method:corr-pearson-robustness`, `@method:corr-kendall-robustness`) or 15-point Spearman sweep (`n_samples=400`, `n_chains=2`). |
| `bfSequentialPlot`, `bfSequentialPlotAdditionalInfo` | `False`, `False` *(QML info `True`)* | Sequential BF trajectory (`build_sequential_chart`): Rayon prefix kernels (`@method:corr-pearson-sequential`, `@method:corr-kendall-sequential`) or 35-checkpoint Spearman loop (`n_samples=500`, `n_chains=2`). |
| `naAction` | `"pairwise"` | `"pairwise"` filters finite observations per pair `(va, vb)`; `"listwise"` restricts `df_use` to rows finite across all selected `variables`. |
| `setSeed`, `seed` | `False`, `1` | Controls Spearman MCMC seed only (Pearson and Kendall are deterministic). `setSeed=True` passes `seed` into cached `@jasp.step(cache="always")`; `False` draws `secrets.randbelow(2**31)` uncached. |
| `plotWidth`, `plotHeight` | `480`, `320` | Rounded integer plot dimensions (parsed and clamped internally; individual plots currently pass fixed layout sizes). |

---

## 3. Preprocessing, Missingness, Guardrails & Caching

1. **Selection & method guards:** Deduplicates `variables`; returns an empty report when fewer than 2 variables are selected. Emits the `noMethod` info callout if none of `pearson`, `spearman`, `kendall` is selected.
2. **Missing-value filtering (`naAction`):** Projects all selected variables via `extract_df_with_row_ids(..., complete=False)` so original 0-based `base_row_ids` remain intact for interactive scatterplots. Each column casts to `Float64` and checks `np.isfinite` (excluding `null`, `NaN`, and `±Inf`). Under `"pairwise"`, each pair uses all rows finite on both columns; under `"listwise"`, `df_use` retains only rows finite across all `variables`. *(Note: `linearityTest` always builds complete cases `cols_cc` across all selected `variables`, while `scatterPlot` filters pairwise on `df_sub` regardless of `naAction`.)*
3. **Per-pair degeneracy guardrails:** Every pair evaluation requires $n \ge 3$ and strictly positive sample SDs ($s_x > 0$, $s_y > 0$, `ddof=1`). Failing pairs yield `None`, rendering `NaN` cells (and skipping density/robustness/sequential plots for that pair) without aborting other pairs.
4. **D11 safety & canonical pair ordering:** All variable labels decode via `data.display_name(col)` / `jg.decode_label(col)`. Before step dispatch, each pair is canonicalized to `(va, vb)` with `va <= vb` so reversing variable order reuses the same CAS key while restoring original `(x, y)` orientation for scatterplots.
5. **Decoupled per-pair `@jasp.step` caching:** Loops over canonical pairs and methods *outside* `@jasp.step`, passing only the 2-column slice `df_use.select([va, vb])`.
   - **Pearson & Kendall (two-stage):** `_bcor_pair_base_step` (`cache="auto"`) computes the two-sided, 95% CI base result without a seed; `_bcor_pair_eval_step` (`cache="auto"`) cheaply recomputes from sufficient statistic `stat` via `pearson_bf_from_stat` / `kendall_bf_from_stat` when `alternative` or `ciLevel` changes (short-circuiting on two-sided 95%).
   - **Spearman:** `_bcor_spearman_step`, `_bcor_rob_spearman_step`, and `_bcor_seq_spearman_step` use `cache="always"` when `setSeed = True`, and bypass CAS with a fresh `secrets.randbelow(2**31)` seed when `setSeed = False`.
   - **Plot isolation:** `_bcor_post_curve_step`, `_bcor_rob_det_step`, and `_bcor_seq_det_step` are independent `@jasp.step(cache="auto")` units so toggling one plot or `ciLevel` never invalidates unrelated curves or main BFs.

---

## 4. Tables, Plots & Auxiliary Formulas

### Tables & Footnotes
1. **`corBayesTable` (*Bayesian Correlation Pairs* / *Bayesian Correlation Table*):**
   - `pairwiseDisplay = True`: Columns `[Variable, "", Variable]`, optional `n`, then per active method (grouped by method `overtitle` when $\ge 2$ methods): `Pearson's r` / `Spearman's rho` / `Kendall's tau`, optional BF, optional evidence flag (`*` if $\mathrm{BF}_{10} \ge 10$, `**` if $\ge 30$, `***` if $\ge 100$), optional `Posterior Median`, optional `Lower/Upper <ci>% CI`.
   - `pairwiseDisplay = False`: Upper-triangular matrix with `"—"` on the diagonal, blank (`None`) below the diagonal, and stacked per-variable rows (`n`, stat, BF, Posterior median, Upper CI, Lower CI; flag rows are not emitted in matrix mode).
   - **Footnote `bf_flag`:** Attached whenever `supportCorrelationFlagged = True`: *"`*` BF₁₀ > 10 (strong), `**` BF₁₀ > 30 (very strong), `***` BF₁₀ > 100 (extreme evidence for H₁)."*
2. **`linearityTable` (*Linearity Test*):** For each pair $(j, i)$ ($0 \le i < j < p$) with $n \ge 5$ and $s_x > 0$ on `cols_cc`, centers $x_c = x - \bar{x}$, forms orthonormal columns $[q_0, p_1, p_2]$ via QR decomposition of $[1, x_c, x_c^2]$ (matching R `poly(x, 2)`), calls `bas_lm(y, [p1, p2], prior="jzs", rscale=0.354, model_prior="beta-binomial", include_always=[0])`, and formats $\ln\mathrm{BF}_{\mathrm{quad,lin}} = \ln m([p_1, p_2]) - \ln m([p_1])$ via `_format_bf`.

### Auxiliary Posterior Curves, Robustness Grids & Sequential Checkpoints
- **Prior & posterior plot curves (`_bcor_post_curve_step`):**
  - *Pearson:* Evaluates Eq. `(0.1)` and the exact Ly et al. (2016) reduced likelihood ratio on a uniform grid ($320$ points on $[-0.992, 0.992]$ two-sided; $240$ points on $[0, 0.992]$ or $[-0.992, 0]$ with directional multiplier $2$) via `scipy.special.hyp2f1(0.5, 0.5, n - 0.5, z)`, normalized by Rust's `log_bf10`, with `post0 = prior0 / max(bf10, 1e-300)`.
  - *Kendall:* Evaluates Eq. `(2.3)` and Eq. `(2.2)` on $[-0.99, 0.99]$ ($320$ / $240$ points) normalized by Rust's `log_bf10`.
  - *Spearman:* Reconstructs a smooth density curve via Kruskal's inverse bivariate-normal surrogate $r_{\mathrm{eq}} = \mathrm{clamp}\bigl(2\sin(\frac{\pi}{6}\hat{\rho}_s), -0.999, 0.999\bigr)$ fed into `_pearson_posterior_curve`, anchored to `spearman_bf`'s Rao–Blackwellized `bf10`, `log_bf10`, median, and CrI.
- **Robustness $\kappa$ grid (`jasp_bayes.make_correlation_kappa_grid`, `WORKFLOWS.md` Section 3):** Uses $k_i = \sin(\frac{3\pi}{2} + \frac{\pi}{2}\frac{i}{m-1}) + 1$ ($k_0 = k_1/10$, $k_{m-1} = 1$, $\kappa_i = 2 k_i \in (0, 2]$) with $m = 50$ for Pearson/Kendall and $m = 15$ for Spearman. The first two near-zero points are padded to $\mathrm{BF}_{10} = 1$ ($\ln\mathrm{BF}_{10} = 0$), and non-finite points fall back to `1.0`.
- **Sequential checkpoints (`WORKFLOWS.md` Section 3):** Pearson/Kendall pad $n \in \lbrace 1, 2\rbrace$ at $\mathrm{BF}_{10} = 1$ and evaluate `sequential_checkpoints(n, min_n=3, max_points=250 if n <= 250 else 148, dense_prefix=28)` via Rayon (`Eq. (1.7)`). Spearman pads $n \in \lbrace 1, 2, 3\rbrace$ at `1.0` and evaluates up to $35$ checkpoints (`min_n=4`, `dense_prefix=0`, `n_samples=500`, `n_chains=2`).

---

## 5. Known Differences vs. `jaspRegression` R, `bstats`, `BayesFactor 0.9.12-4.8` & `BAS 2.1.0`

| Area | `jaspRegression` + `bstats` / `BayesFactor 0.9.12-4.8` | `jasp-regression` + `jaspBayesCore` |
|---|---|---|
| **Pearson Extreme $r$ & One-Sided Tails** | `BayesFactor::correlationBF` fails with `NA` at $r=0.99, n=100$, uses Jeffreys' asymptotic likelihood for one-sided tests, and underflows opposing tails to `0`. | Conditional Euler transform + logit Euler beta integral (Eq. `(1.3)`–`(1.4)`) and unclamped Fisher $z$ half-space quadrature (Eq. `(1.5)`–`(1.6)`) match 35-digit `mpmath` to $\le 3.7 \times 10^{-13}$ (and `bstats::bcor.test` to ~14 digits in regular regimes). |
| **Kendall Endpoint Singularities ($\kappa > 2$)** | `bstats` / `jaspRegression` integrates Eq. `(2.3)` directly on $[-1, 1]$ via `stats::integrate`, suffering $\cos(\pi\tau/2)^{2a-1}$ endpoint singularities for $\kappa > 2$ and opposing-tail underflow. | Gudermannian substitution Eq. `(2.4)`–`(2.5)` eliminates all endpoint singularities analytically across all $\kappa > 0$ and integrates each half-line around its constrained mode. |
| **Spearman Inference & Posterior Plot** | Single-chain Gibbs + non-parametric `logspline` KDE for both Savage–Dickey BFs and posterior density curves (can break down or invert signs far from $0$). | 4-chain parallel tie-block Gibbs + exact log-space Rao–Blackwellized Savage–Dickey BFs + truncated-normal opposing-tail CrI fallback (Eq. `(3.3)`–`(3.7)`). Plots use a smooth Kruskal-transformed Pearson curve anchored to the exact RB `bf10`, median, and CrI; robustness/sequential Spearman curves use lighter grids (`15` $\kappa$ points / `35` checkpoints). |
| **Table BF Headers & Matrix Flags** | Directional BF headers display `BF₊₀` / `BF₋₀` in tables; matrix mode can annotate flagged cells directly. | Table BF headers always show `BF₁₀`, `BF₀₁`, or `Log(BF₁₀)` (plots display directional symbols); `supportCorrelationFlagged` prints `*`/`**`/`***` symbols in pairwise display only (matrix mode omits flag rows while keeping `bf_flag`). |
| **Sequential Subsampling & NA Scope** | Evaluates every $n = 1 \dots N$; applies `naAction` uniformly across scatterplots and auxiliary tests. | For $n > 250$, keeps `n = 3..30` dense and strides up to `148` checkpoints (always retaining $n$). `linearityTest` always uses listwise complete cases across all `variables`, while `scatterPlot` filters pairwise on `df_sub`. |
