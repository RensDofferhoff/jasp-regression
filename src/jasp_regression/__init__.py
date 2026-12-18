"""NEO JASP Python Regression module (`jaspRegressionNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .correlation import Correlation, CorrelationOptions
from .correlation_bayesian import CorrelationBayesian, CorrelationBayesianOptions
from .generalized_linear_model import GeneralizedLinearModel, GeneralizedLinearModelOptions
from .regression_linear import RegressionLinear, RegressionLinearOptions
from .regression_linear_bayesian import (
    RegressionLinearBayesian,
    RegressionLinearBayesianOptions,
)
from .regression_logistic import RegressionLogistic, RegressionLogisticOptions
from .regression_logistic_bayesian import (
    RegressionLogisticBayesian,
    RegressionLogisticBayesianOptions,
)

_UI_DIR = Path(str(files("jasp_regression") / "jaspRegressionNeo"))

MODULE = jasp.JaspModule(
    name="jaspRegressionNeo",
    version="0.1.0",
    analyses={
        "Correlation": Correlation,
        "RegressionLinear": RegressionLinear,
        "RegressionLogistic": RegressionLogistic,
        "GeneralizedLinearModel": GeneralizedLinearModel,
        "CorrelationBayesian": CorrelationBayesian,
        "RegressionLinearBayesian": RegressionLinearBayesian,
        "RegressionLogisticBayesian": RegressionLogisticBayesian,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "Correlation",
    "CorrelationBayesian",
    "CorrelationBayesianOptions",
    "CorrelationOptions",
    "GeneralizedLinearModel",
    "GeneralizedLinearModelOptions",
    "MODULE",
    "RegressionLinear",
    "RegressionLinearBayesian",
    "RegressionLinearBayesianOptions",
    "RegressionLinearOptions",
    "RegressionLogistic",
    "RegressionLogisticBayesian",
    "RegressionLogisticBayesianOptions",
    "RegressionLogisticOptions",
]
