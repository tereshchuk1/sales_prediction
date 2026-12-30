"""Validation schema.

    months 12 .. 32 -> cross-validation (model selection, hyperparameter tuning)
    month 33 -> holdout, the main estimate of the quality (closest month to the test)
    month 34 -> test (no target, Kaggle submission)

Every fold has the same shape as production: train on past months, predict the next one.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from sales_prediction.split import BLOCK, TARGET, MonthTimeSeriesSplit

CLIP = (0, 20)  # target is clipped like in the competition


def rmse(y_true, y_pred):
    """RMSE on clipped predictions."""
    y_pred = np.clip(y_pred, *CLIP)
    return float(np.sqrt(np.mean((np.asarray(y_true) - y_pred) ** 2)))


@dataclass
class FoldResult:
    val_month: int
    score: float
    fit_seconds: float


@dataclass
class ValidationResult:
    model: str
    params: dict
    folds: list = field(default_factory=list)

    @property
    def mean(self):
        # mean score
        return float(np.mean([f.score for f in self.folds]))

    @property
    def std(self):
        # std between months
        return float(np.std([f.score for f in self.folds]))

    @property
    def weighted_mean(self):
        # later months are closer to the forecast month: weights 1, 2, ..., k,
        # so an easy early month (july) does not lower the estimate too much
        folds = sorted(self.folds, key=lambda f: f.val_month)
        weights = np.arange(1, len(folds) + 1)
        return float(np.average([f.score for f in folds], weights=weights))

    @property
    def worst(self):
        # pessimistic estimate: the hardest month
        return max(f.score for f in self.folds)

    @property
    def fit_seconds(self):
        # number of seconds for education
        return sum(f.fit_seconds for f in self.folds)

    def summary(self):
        folds = ", ".join(f"{f.val_month}: {f.score:.4f}" for f in self.folds)
        return (
            f"{self.model:<18} rmse {self.mean:.4f} +- {self.std:.4f}, "
            f"weighted {self.weighted_mean:.4f}, worst {self.worst:.4f}  [{folds}]"
        )


class Validator:
    """Time-based validation of models with fit(train_df) / predict(df).

    n_splits - number of CV folds, each fold validates on one month
    window - number of train months (sliding window), None = all past months
    holdout_month - month that CV never sees
    eval_pairs - (shop_id, item_id) pairs the error is measured on, e.g. the pairs
        of the test file (None = all pairs of the validation month)
    holdout - rows of the holdout month (None = rows of this month in df)
    """

    def __init__(
        self,
        n_splits=3,
        window=None,
        holdout_month=33,
        eval_pairs=None,
        holdout=None,
    ):
        self.holdout = holdout
        self.window = window
        self.holdout_month = holdout_month
        self.cv = MonthTimeSeriesSplit(n_splits, window)
        self.eval_keys = None if eval_pairs is None else self._pair_keys(eval_pairs)

    @staticmethod
    def _pair_keys(df):
        # one number per (shop, item) pair, item_id < 100 000
        return df["shop_id"].to_numpy("int64") * 100_000 + df["item_id"].to_numpy(
            "int64"
        )

    def scored_rows(self, val):
        """Rows of the validation month the error is measured on."""
        if self.eval_keys is None:
            return val
        return val[np.isin(self._pair_keys(val), self.eval_keys)]

    def folds(self, df):
        # CV only sees months before the holdout
        part = df[df[BLOCK] < self.holdout_month]
        for train_idx, val_idx in self.cv.split(part):
            yield part.loc[train_idx], part.loc[val_idx]

    def holdout_split(self, df):
        train = df[df[BLOCK] < self.holdout_month]
        if self.window:
            train = train[train[BLOCK] >= self.holdout_month - self.window]
        if self.holdout is not None:
            return train, self.holdout
        return train, df[df[BLOCK] == self.holdout_month]

    def describe(self, df):
        """Months and row counts of every fold and of the holdout."""
        splits = [*self.folds(df), self.holdout_split(df)]
        return "\n".join(
            f"train months {tr[BLOCK].min()}-{tr[BLOCK].max()} ({len(tr):,} rows) "
            f"-> validation {va[BLOCK].iloc[0]} ({len(va):,} rows, "
            f"{len(self.scored_rows(va)):,} scored)"
            for tr, va in splits
        )

    def _fit_score(self, model, train, val):
        start = time.perf_counter()
        model.fit(train)
        val = self.scored_rows(val)
        score = rmse(val[TARGET], model.predict(val))
        return FoldResult(int(val[BLOCK].iloc[0]), score, time.perf_counter() - start)

    def cross_validate(self, model, df):
        result = ValidationResult(model.name, model.get_params())
        result.folds = [self._fit_score(model, tr, va) for tr, va in self.folds(df)]
        return result

    def evaluate_holdout(self, model, df):
        result = ValidationResult(model.name, model.get_params())
        result.folds = [self._fit_score(model, *self.holdout_split(df))]
        return result
