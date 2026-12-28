"""Models with one interface: fit(train_df) -> self, predict(df) -> array.

Every model owns its Preprocessor, so preprocessing is always fitted on the train
part of the current fold only (no leakage from validation into medians / scaler).
"""

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from hyperopt import hp
from hyperopt.pyll import scope
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVR
from xgboost import XGBRegressor

from sales_prediction.split import ID_COLS, TARGET, Preprocessor
from sales_prediction.validation import CLIP


class SalesModel(ABC):
    """Base class: sampling of train rows, preprocessing, clipping of predictions.

    Subclasses set:
        name - short name for reports
        default_params - hyperparameters used without tuning
        param_space - hyperopt search space
        preprocessing - kwargs for Preprocessor
        max_train_rows - train rows are randomly sampled down to this (None = all)

    drop_features - features the model does not use (result of feature selection)
    """

    name = "model"
    default_params: ClassVar[dict] = {}
    param_space: ClassVar[dict] = {}
    preprocessing: ClassVar[dict] = {}
    max_train_rows = None

    def __init__(self, random_state=42, drop_features=(), **params):
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {unknown}")
        self.params = {**self.default_params, **params}
        self.random_state = random_state
        self.drop_features = list(drop_features)

    def get_params(self):
        return dict(self.params)

    def _sample(self, train):
        if self.max_train_rows and len(train) > self.max_train_rows:
            return train.sample(self.max_train_rows, random_state=self.random_state)
        return train

    def fit(self, train):
        train = self._sample(train)
        self.preprocessor = Preprocessor(
            **self.preprocessing, drop_cols=ID_COLS + self.drop_features
        ).fit(train)
        X = self.preprocessor.transform(train)
        self.estimator = self.build()
        self.estimator.fit(X, train[TARGET].to_numpy("float32"))
        return self

    def predict(self, df):
        X = self.preprocessor.transform(df)
        return np.clip(self.estimator.predict(X), *CLIP)

    @abstractmethod
    def build(self):
        """Returns a new unfitted sklearn-like estimator."""

    def __repr__(self):
        return f"{type(self).__name__}({self.params})"


class LagBaseline(SalesModel):
    """Naive forecast without training: mean of past sales of the pair.

    lag_cols - lag features to average, NaN (pair not in the grid) counts as 0
    """

    lag_cols: ClassVar[list] = []

    def fit(self, train):
        return self

    def predict(self, df):
        pred = df[self.lag_cols].fillna(0).mean(axis=1)
        return np.clip(pred.to_numpy(), *CLIP)

    def build(self):
        return None


class LastMonthBaseline(LagBaseline):
    """Prediction = sales of the pair in the previous month."""

    name = "baseline_lag1"
    lag_cols: ClassVar[list] = ["cnt_lag_1"]


class LastYearBaseline(LagBaseline):
    """Prediction = sales of the pair in the same month a year ago (seasonality)."""

    name = "baseline_lag12"
    lag_cols: ClassVar[list] = ["cnt_lag_12"]


class RecentMeanBaseline(LagBaseline):
    """Prediction = mean sales of the pair over the last 3 months."""

    name = "baseline_mean3"
    lag_cols: ClassVar[list] = ["cnt_lag_1", "cnt_lag_2", "cnt_lag_3"]


class LinearRegressionModel(SalesModel):
    """Linear regression on scaled features with one-hot categories."""

    name = "linear_regression"
    default_params: ClassVar[dict] = {"alpha": 0.0}
    param_space: ClassVar[dict] = {
        "alpha": hp.choice("alpha", [0.0, 0.1, 1.0, 10.0, 100.0, 1000.0])
    }
    preprocessing: ClassVar[dict] = {"fill_na": True, "scale": True, "one_hot": True}
    max_train_rows = 2_000_000

    def build(self):
        if self.params["alpha"] == 0:
            return LinearRegression()
        return Ridge(alpha=self.params["alpha"])


class SVRModel(SalesModel):
    """Support vector regression with an RBF kernel"""

    name = "svr"
    default_params: ClassVar[dict] = {
        "C": 1.0,
        "epsilon": 0.1,
        "gamma": 0.01,
        "n_components": 300,
    }
    param_space: ClassVar[dict] = {
        "C": hp.loguniform("C", np.log(0.01), np.log(10)),
        "epsilon": hp.choice("epsilon", [0.0, 0.05, 0.1, 0.3]),
        "gamma": hp.loguniform("gamma", np.log(1e-3), np.log(1e-1)),
        "n_components": hp.choice("n_components", [200, 300, 500]),
    }
    preprocessing: ClassVar[dict] = {"fill_na": True, "scale": True, "one_hot": True}
    max_train_rows = 200_000

    def build(self):
        p = self.params
        return make_pipeline(
            Nystroem(
                kernel="rbf",
                gamma=p["gamma"],
                n_components=p["n_components"],
                random_state=self.random_state,
            ),
            LinearSVR(
                C=p["C"],
                epsilon=p["epsilon"],
                loss="epsilon_insensitive",
                dual=True,
                max_iter=5000,
                random_state=self.random_state,
            ),
        )


class MLPModel(SalesModel):
    """Small neural network (multi-layer perceptron).

    Same preprocessing as the linear model. Trained with mini-batches, so it
    can use much more rows than SVR. Stops when the score on a 10% part of the
    train rows stops improving.
    """

    name = "mlp"
    default_params: ClassVar[dict] = {
        "hidden_layer_sizes": (64, 32),
        "alpha": 1e-4,
        "learning_rate_init": 1e-3,
    }
    param_space: ClassVar[dict] = {
        "hidden_layer_sizes": hp.choice(
            "hidden_layer_sizes", [(32,), (64, 32), (128, 64)]
        ),
        "alpha": hp.loguniform("alpha", np.log(1e-5), np.log(1e-2)),
        "learning_rate_init": hp.loguniform(
            "learning_rate_init", np.log(1e-4), np.log(1e-2)
        ),
    }
    preprocessing: ClassVar[dict] = {"fill_na": True, "scale": True, "one_hot": True}
    max_train_rows = 1_000_000

    def build(self):
        return MLPRegressor(
            **self.params,
            batch_size=1024,
            max_iter=30,
            early_stopping=True,
            n_iter_no_change=3,
            random_state=self.random_state,
        )


class RandomForestModel(SalesModel):
    """Random forest"""

    name = "random_forest"
    default_params: ClassVar[dict] = {
        "n_estimators": 100,
        "max_depth": 14,
        "min_samples_leaf": 20,
        "max_features": 0.5,
        "max_samples": 0.2,
    }
    param_space: ClassVar[dict] = {
        "n_estimators": scope.int(hp.quniform("n_estimators", 50, 200, 10)),
        "max_depth": hp.choice("max_depth", [8, 10, 12, 14, 16, 20]),
        "min_samples_leaf": hp.choice("min_samples_leaf", [5, 10, 20, 50, 100]),
        "max_features": hp.choice("max_features", [0.3, 0.5, 0.7, "sqrt"]),
        "max_samples": hp.choice("max_samples", [0.1, 0.2, 0.3]),
    }
    preprocessing: ClassVar[dict] = {"fill_na": True}
    max_train_rows = 1_000_000

    def build(self):
        return RandomForestRegressor(
            **self.params, n_jobs=-1, random_state=self.random_state
        )


class XGBoostModel(SalesModel):
    """Gradient boosting. Missing values are handled natively."""

    name = "xgboost"
    default_params: ClassVar[dict] = {
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 8,
        "min_child_weight": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 1.0,
    }
    param_space: ClassVar[dict] = {
        "n_estimators": scope.int(hp.quniform("n_estimators", 200, 600, 50)),
        "learning_rate": hp.loguniform("learning_rate", np.log(0.02), np.log(0.2)),
        "max_depth": scope.int(hp.quniform("max_depth", 5, 10, 1)),
        "min_child_weight": hp.choice("min_child_weight", [1, 10, 50, 100, 300]),
        "subsample": hp.uniform("subsample", 0.6, 1.0),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.4, 1.0),
        "reg_lambda": hp.loguniform("reg_lambda", np.log(0.1), np.log(10)),
    }
    preprocessing: ClassVar[dict] = {}
    max_train_rows = None

    def build(self):
        return XGBRegressor(
            **self.params,
            tree_method="hist",
            n_jobs=-1,
            random_state=self.random_state,
        )

    def feature_importance(self):
        names = self.preprocessor.feature_names
        return dict(
            sorted(
                zip(names, self.estimator.feature_importances_),
                key=lambda kv: -kv[1],
            )
        )


MODELS = {
    cls.name: cls
    for cls in [
        LastMonthBaseline,
        LastYearBaseline,
        RecentMeanBaseline,
        LinearRegressionModel,
        SVRModel,
        MLPModel,
        RandomForestModel,
        XGBoostModel,
    ]
}
