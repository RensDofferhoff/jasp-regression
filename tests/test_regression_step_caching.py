"""Targeted CAS step-caching boundary unit tests for `jasp-regression`."""

from __future__ import annotations

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

import jasp
import jasp.testing as jt
from jasp_regression import (
    Correlation,
    CorrelationBayesian,
    GeneralizedLinearModel,
    RegressionLinear,
    RegressionLinearBayesian,
    RegressionLogistic,
    RegressionLogisticBayesian,
    correlation as corr_mod,
    correlation_bayesian as bcorr_mod,
    generalized_linear_model as glm_mod,
    regression_linear as lm_mod,
    regression_linear_bayesian as blm_mod,
    regression_logistic as logit_mod,
    regression_logistic_bayesian as blogit_mod,
)


def _sample_df() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(size=n)
    x2 = 0.5 * x1 + rng.normal(scale=0.8, size=n)
    x3 = rng.normal(size=n)
    y = 1.5 * x1 - 0.7 * x2 + rng.normal(scale=0.9, size=n)
    yb = (y > np.median(y)).astype(np.int64)
    g = np.where(rng.normal(size=n) > 0, "A", "B")
    return pl.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y, "yb": yb, "g": g})


def test_step_signatures_strip_ui_maps_and_have_always_cache() -> None:
    assert "disp_map" not in inspect.signature(lm_mod._lm_fit_step).parameters
    assert "disp_map" not in inspect.signature(lm_mod._lm_boot_block_step).parameters
    assert "ci_level" not in inspect.signature(lm_mod._lm_boot_block_step).parameters
    assert "disp_map" not in inspect.signature(logit_mod._logit_fit_step).parameters
    assert "disp_map" not in inspect.signature(logit_mod._logit_boot_block_step).parameters
    assert "ci_level" not in inspect.signature(logit_mod._logit_boot_block_step).parameters
    assert "robust_se" not in inspect.signature(logit_mod._logit_boot_block_step).parameters
    assert "disp_map" not in inspect.signature(glm_mod._glm_fit_step).parameters
    assert "disp_map" not in inspect.signature(glm_mod._glm_emm_grid_step).parameters
    for p in ("ci_width", "on_response", "comp_null", "p_adj", "contrasts_opt"):
        assert p not in inspect.signature(glm_mod._glm_emm_grid_step).parameters

    assert corr_mod._cor_pair_boot_draws_step.__jasp_step_policy__ == "always"
    assert bcorr_mod._bcor_spearman_step.__jasp_step_policy__ == "always"
    assert bcorr_mod._bcor_rob_spearman_step.__jasp_step_policy__ == "always"
    assert bcorr_mod._bcor_seq_spearman_step.__jasp_step_policy__ == "always"
    assert lm_mod._lm_boot_block_step.__jasp_step_policy__ == "always"
    assert logit_mod._logit_boot_block_step.__jasp_step_policy__ == "always"
    assert logit_mod._logit_boot_std_block_step.__jasp_step_policy__ == "always"
    assert blm_mod._bas_lm_mcmc_step.__jasp_step_policy__ == "always"
    assert blogit_mod._bas_glm_mcmc_step.__jasp_step_policy__ == "always"


def test_correlation_per_pair_canonical_and_boot_decoupling(tmp_path: Path) -> None:
    df = _sample_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")

    base_opts = {
        "variables": ["x1", "x2"],
        "pearson": True,
        "ci": True,
        "ciBootstrap": True,
        "ciBootstrapSamples": 100,
        "ciLevel": 0.95,
        "alternative": "twoSided",
    }
    r1 = jt.run(Correlation, df, base_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "r1")
    assert r1.stats.misses_persisted == 2 and r1.stats.hits == 0

    # Reorder [x1, x2] -> [x2, x1]: canonical sorted key hits 100% cache on core + boot draws
    r2 = jt.run(
        Correlation,
        df,
        {**base_opts, "variables": ["x2", "x1"]},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "r2",
    )
    assert r2.stats.hits == 2 and r2.stats.misses_persisted == 0

    # Tweaking ciLevel & alternative hits 100% cache on both core and raw bootstrap draws
    r3 = jt.run(
        Correlation,
        df,
        {**base_opts, "ciLevel": 0.90, "alternative": "greater"},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "r3",
    )
    assert r3.stats.hits == 2 and r3.stats.misses_persisted == 0

    # Adding x3 in pairwise mode hits cache on (x1, x2) and computes only 2 new pairs (4 steps)
    r4 = jt.run(
        Correlation,
        df,
        {**base_opts, "variables": ["x1", "x2", "x3"]},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "r4",
    )
    assert r4.stats.hits == 2 and r4.stats.misses_persisted == 4


def test_correlation_bayesian_split_plots_and_unseeded_spearman(tmp_path: Path) -> None:
    df = _sample_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")

    opts_post = {
        "variables": ["x1", "x2"],
        "pearson": True,
        "priorPosteriorPlot": True,
        "bfRobustnessPlot": False,
        "bfSequentialPlot": False,
    }
    r1 = jt.run(CorrelationBayesian, df, opts_post, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "bc1")
    assert r1.stats.misses_persisted == 3  # base, eval, post_curve

    # Turning on robustness hits all 3 previous steps and misses only robustness
    r_rob = jt.run(
        CorrelationBayesian,
        df,
        {**opts_post, "bfRobustnessPlot": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "bc2",
    )
    assert r_rob.stats.hits == 3 and r_rob.stats.misses_persisted == 1

    # Reordering variables [x1, x2] -> [x2, x1] hits 100% cache across all 4 steps
    r_reord = jt.run(
        CorrelationBayesian,
        df,
        {**opts_post, "variables": ["x2", "x1"], "bfRobustnessPlot": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "bc3",
    )
    assert r_reord.stats.hits == 4 and r_reord.stats.misses_persisted == 0

    # Unseeded Spearman bypasses CAS (never invokes _bcor_spearman_step); seeded Spearman hits CAS
    sp_opts = {"variables": ["x1", "x2"], "pearson": False, "spearman": True, "setSeed": False, "seed": 7}
    with patch.object(bcorr_mod, "_bcor_spearman_step", wraps=bcorr_mod._bcor_spearman_step) as spy:
        r_u1 = jt.run(CorrelationBayesian, df, sp_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "sp_u1")
        r_u2 = jt.run(
            CorrelationBayesian,
            df,
            {**sp_opts, "seed": 99},
            cache=cas,
            cas_threshold_ms=0.0,
            tmp_path=tmp_path / "sp_u2",
        )
        assert spy.call_count == 0
        assert r_u1.stats.hits == 0 and r_u1.stats.misses_persisted == 0
        assert r_u2.stats.hits == 0 and r_u2.stats.misses_persisted == 0

    sp_seeded = {**sp_opts, "setSeed": True, "seed": 7}
    r_s1 = jt.run(CorrelationBayesian, df, sp_seeded, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "sp_s1")
    r_s2 = jt.run(CorrelationBayesian, df, sp_seeded, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "sp_s2")
    assert r_s1.stats.misses_persisted == 1 and r_s2.stats.hits == 1


def test_lm_and_logistic_boot_block_and_ci_decoupling(tmp_path: Path) -> None:
    df = _sample_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")

    lm_opts = {
        "dependent": "y",
        "covariates": ["x1", "x2"],
        "modelTerms": [{"components": [["x1"]], "name": "model0"}],
        "coefficientBootstrap": True,
        "coefficientBootstrapSamples": 100,
        "coefficientCi": True,
        "coefficientCiLevel": 0.95,
    }
    r_lm1 = jt.run(RegressionLinear, df, lm_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "lm1")
    assert r_lm1.stats.misses_persisted == 2  # fit + boot block 0

    r_lm_ci = jt.run(
        RegressionLinear,
        df,
        {**lm_opts, "coefficientCiLevel": 0.90},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "lm2",
    )
    assert r_lm_ci.stats.hits == 2 and r_lm_ci.stats.misses_persisted == 0

    # Adding block 2 hits cache on block 1's bootstrap; misses fit (blocks list changed) + block 2's bootstrap
    r_lm_b2 = jt.run(
        RegressionLinear,
        df,
        {
            **lm_opts,
            "modelTerms": [
                {"components": [["x1"]], "name": "model0"},
                {"components": [["x1"], ["x2"]], "name": "model1"},
            ],
        },
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "lm3",
    )
    assert r_lm_b2.stats.hits == 1 and r_lm_b2.stats.misses_persisted == 2

    logit_opts = {
        "dependent": "yb",
        "covariates": ["x1", "x2"],
        "modelTerms": [{"components": [["x1"]], "name": "model0"}],
        "coefficientBootstrap": True,
        "coefficientBootstrapSamples": 100,
        "coefficientCi": True,
        "coefficientCiLevel": 0.95,
        "robustSe": False,
        "coefficientStandardized": False,
    }
    r_lg1 = jt.run(RegressionLogistic, df, logit_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "lg1")
    assert r_lg1.stats.misses_persisted == 2  # fit + boot block 0

    # Toggling ciLevel, robustSe, and coefficientStandardized hits fit + base boot, misses only std boot
    r_lg_tog = jt.run(
        RegressionLogistic,
        df,
        {**logit_opts, "coefficientCiLevel": 0.90, "robustSe": True, "coefficientStandardized": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "lg2",
    )
    assert r_lg_tog.stats.hits == 2 and r_lg_tog.stats.misses_persisted == 1


def test_glm_emm_formatting_decoupled_from_grid(tmp_path: Path) -> None:
    df = _sample_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    opts = {
        "dependent": "y",
        "covariates": ["x1"],
        "factors": ["g"],
        "modelTerms": [{"components": ["x1"]}, {"components": ["g"]}],
        "family": "gaussian",
        "link": "identity",
        "marginalMeansVars": ["g"],
        "marginalMeansCi": True,
        "marginalMeansCiWidth": 0.95,
        "marginalMeansResponse": False,
        "marginalMeansComparison": True,
        "marginalMeansComparisonWith": 0.0,
        "marginalMeansPAdjustment": "holm",
        "marginalMeansContrast": True,
    }
    r1 = jt.run(GeneralizedLinearModel, df, opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "g1")
    assert r1.stats.misses_persisted == 2  # fit + emm grid

    r2 = jt.run(
        GeneralizedLinearModel,
        df,
        {
            **opts,
            "marginalMeansCiWidth": 0.90,
            "marginalMeansResponse": True,
            "marginalMeansComparisonWith": 0.5,
            "marginalMeansPAdjustment": "bonferroni",
        },
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "g2",
    )
    assert r2.stats.hits == 2 and r2.stats.misses_persisted == 0


def test_bas_inactive_prior_normalization_and_unseeded_mcmc(tmp_path: Path) -> None:
    df = _sample_df()
    cas = jasp.LocalDiskCas(tmp_path / "cas")

    blm_opts = {
        "dependent": "y",
        "covariates": ["x1", "x2"],
        "priorRegressionCoefficients": "jzs",
        "jzsRScale": 0.354,
        "hyperGAlpha": 3.0,
        "gPriorG": 1.0,
        "modelPrior": "uniformSize",
        "betaBinomialParamA": 1.0,
        "bernoulliParam": 0.5,
    }
    r_blm1 = jt.run(RegressionLinearBayesian, df, blm_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "blm1")
    r_blm2 = jt.run(
        RegressionLinearBayesian,
        df,
        {
            **blm_opts,
            "hyperGAlpha": 9.0,
            "gPriorG": 42.0,
            "betaBinomialParamA": 5.0,
            "bernoulliParam": 0.2,
        },
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "blm2",
    )
    assert r_blm1.stats.misses_persisted >= 1
    assert r_blm2.stats.misses_persisted == 0 and r_blm2.stats.hits == r_blm1.stats.misses_persisted

    blogit_opts = {
        "dependent": "yb",
        "covariates": ["x1", "x2"],
        "priorRegressionCoefficients": "aic",
        "cchPriorAlpha": 0.5,
        "cchPriorBeta": 2.0,
        "gPriorAlpha": 1.0,
        "modelPrior": "uniform",
        "wilsonParamLambda": 1.0,
        "castilloParamU": 1.0,
    }
    r_blg1 = jt.run(
        RegressionLogisticBayesian, df, blogit_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "blg1"
    )
    r_blg2 = jt.run(
        RegressionLogisticBayesian,
        df,
        {
            **blogit_opts,
            "cchPriorAlpha": 3.5,
            "cchPriorBeta": 8.0,
            "gPriorAlpha": 25.0,
            "wilsonParamLambda": 4.0,
            "castilloParamU": 6.0,
        },
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "blg2",
    )
    assert r_blg1.stats.misses_persisted >= 1
    assert r_blg2.stats.misses_persisted == 0 and r_blg2.stats.hits == r_blg1.stats.misses_persisted

    # MCMC mode: unseeded bypasses CAS; seeded persists with cache="always"
    mcmc_u = {**blm_opts, "samplingMethod": "mcmc", "samples": 200, "setSeed": False, "seed": 1}
    with patch.object(blm_mod, "_bas_lm_mcmc_step", wraps=blm_mod._bas_lm_mcmc_step) as spy_lm:
        jt.run(RegressionLinearBayesian, df, mcmc_u, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "mlm_u")
        assert spy_lm.call_count == 0
    with patch.object(blogit_mod, "_bas_glm_mcmc_step", wraps=blogit_mod._bas_glm_mcmc_step) as spy_lg:
        jt.run(
            RegressionLogisticBayesian,
            df,
            {**blogit_opts, "samplingMethod": "mcmc", "samples": 200, "setSeed": False, "seed": 1},
            cache=cas,
            cas_threshold_ms=0.0,
            tmp_path=tmp_path / "mlg_u",
        )
        assert spy_lg.call_count == 0

    mcmc_s = {**mcmc_u, "setSeed": True, "seed": 11}
    r_ms1 = jt.run(RegressionLinearBayesian, df, mcmc_s, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "mlm_s1")
    r_ms2 = jt.run(RegressionLinearBayesian, df, mcmc_s, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "mlm_s2")
    assert r_ms1.stats.misses_persisted == 1
    assert r_ms2.stats.misses_persisted == 0 and r_ms2.stats.hits == r_ms1.stats.hits + r_ms1.stats.misses_persisted
