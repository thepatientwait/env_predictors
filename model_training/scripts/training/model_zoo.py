"""The sample-level model types: how each is built, how its hyperparameters are named and how its feature importances are read.

  rf     RandomForestRegressor
  gb     GradientBoostingRegressor
  ridge  Ridge regression            (median imputation + standardisation + Ridge)
  en     ElasticNet                  (median imputation + standardisation + ElasticNet)
  mlp    MLPRegressor                (median imputation + standardisation + MLP)

Linear models and the MLP are sensitive to feature scale (the features span 1e-9 ... 1e7), so they are sklearn Pipelines with steps
`impute`, `scale` and `model`; their hyperparameters are written in hyperparameters.yaml under the natural name (`alpha`) and addressed
as `model__alpha` by `prefix_params`. Pipelines are pickled like any other estimator (no custom classes, so downstream environments
need only scikit-learn).

feature_importance(model, n_features) returns importances that sum to 1 for every model type, so the importance cut-off of the
feature-level ensembles means the same thing for all of them:
  forests / boosting  impurity importances
  ridge / en          |coefficient| on standardised features (comparable across features)
  mlp                 summed |weight| of the first layer per feature (a crude proxy; use with care)

This file is copied into scripts/analysis/ (scripts of one rule group see only their own directory); tests/test_model_zoo.py checks the copies agree.
"""
from importlib import import_module

import numpy as np

# name -> (module, class, scaled, fixed parameters)
MODEL_SPECS = {
    "rf":    ("sklearn.ensemble",       "RandomForestRegressor",     False, {}),
    "gb":    ("sklearn.ensemble",       "GradientBoostingRegressor", False, {}),
    "ridge": ("sklearn.linear_model",   "Ridge",                     True,  {}),
    "en":    ("sklearn.linear_model",   "ElasticNet",                True,  {"max_iter": 20000, "tol": 1e-3}),
    "mlp":   ("sklearn.neural_network", "MLPRegressor",              True,  {"max_iter": 500, "early_stopping": True, "random_state": 0}),
}
STEP = "model"


def known(name):
    if name not in MODEL_SPECS:
        raise ValueError(f"unknown model type {name!r}; known: {sorted(MODEL_SPECS)}")


def is_scaled(name):
    known(name)
    return MODEL_SPECS[name][2]


def build(name, **params):
    """A new estimator of model type `name`; `params` are already addressed (see prefix_params)."""
    known(name)
    module, cls, scaled, fixed = MODEL_SPECS[name]
    estimator = getattr(import_module(module), cls)(**fixed)
    if not scaled:
        return estimator.set_params(**params) if params else estimator
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), (STEP, estimator)])
    return pipe.set_params(**params) if params else pipe


def prefix_params(name, params):
    """Parameter grid / values of hyperparameters.yaml -> names the built estimator understands."""
    known(name)
    if not is_scaled(name):
        return dict(params)
    return {(k if "__" in k else f"{STEP}__{k}"): v for k, v in params.items()}


def final_estimator(model):
    """The regressor inside a Pipeline (or the estimator itself)."""
    return model.named_steps[STEP] if hasattr(model, "named_steps") else model


def feature_importance(model, n_features=None):
    est = final_estimator(model)
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        imp = np.abs(np.ravel(est.coef_)).astype(float)
    elif hasattr(est, "coefs_"):
        imp = np.abs(est.coefs_[0]).sum(axis=1).astype(float)
    else:
        raise ValueError(f"no feature importances for {type(est).__name__}")
    total = imp.sum()
    return imp / total if total > 0 else imp


def has_trees(model):
    """True for random forests (leaf indices and per-tree structure available); boosting has trees but no per-tree leaf support."""
    return type(final_estimator(model)).__module__.startswith("sklearn.ensemble._forest")


def fit_weighted(model, X, y, sample_weight=None):
    """fit with sample weights, routing them to the regressor inside a Pipeline."""
    if sample_weight is None:
        return model.fit(X, y)
    if hasattr(model, "named_steps"):
        return model.fit(X, y, **{f"{STEP}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)
