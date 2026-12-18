# jasp-regression

Classical & Bayesian Correlation, Linear Regression, Logistic Regression, and GLM module for NEO JASP (Python SDK + jasp-graphs + jaspbayes-rs).

Built on [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) + [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs) + [`jasp-stats/jaspBayesCore`](https://github.com/jasp-stats/jaspBayesCore).

## Analyses Included
- `Correlation`
- `RegressionLinear`
- `RegressionLogistic`
- `GeneralizedLinearModel`
- `CorrelationBayesian`
- `RegressionLinearBayesian`
- `RegressionLogisticBayesian`

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
uv pip install git+https://github.com/RensDofferhoff/jasp-regression.git

# Run module test suite
pytest tests
```
