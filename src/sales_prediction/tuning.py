"""Hyperparameter optimization (Hyperopt) scored by the time-based cross-validation."""

from functools import partial

import numpy as np
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, tpe


class HyperoptTuner:
    """Bayesian search (TPE) over model_cls.param_space.

    Every candidate is scored with validator.cross_validate (weighted mean RMSE
    over the folds, later months weigh more), so tuning never sees the holdout month.
    The default parameters are always tried first, so tuning can't end up worse.
    Only the first n_startup candidates are random, the next ones are chosen
    near the best candidates found so far.
    """

    def __init__(
        self,
        model_cls,
        validator,
        n_trials=10,
        random_state=42,
        n_startup=3,
        verbose=True,
    ):
        self.model_cls = model_cls
        self.validator = validator
        self.n_trials = n_trials
        self.random_state = random_state
        self.n_startup = n_startup
        self.verbose = verbose
        self.results = []

    def _score(self, params, df):
        params = {k: v.item() if hasattr(v, "item") else v for k, v in params.items()}
        params = {**self.model_cls.default_params, **params}
        model = self.model_cls(random_state=self.random_state, **params)
        res = self.validator.cross_validate(model, df)
        self.results.append(res)
        if self.verbose:
            print(
                f"[{self.model_cls.name} {len(self.results)}/{self.n_trials}] "
                f"rmse {res.weighted_mean:.4f} (mean {res.mean:.4f} +- {res.std:.4f})"
                f" ({res.fit_seconds:.0f}s) {params}",
                flush=True,
            )
        return {"loss": res.weighted_mean, "status": STATUS_OK}

    def fit(self, df):
        self.results = []
        self._score(dict(self.model_cls.default_params), df)
        if self.model_cls.param_space and self.n_trials > 1:
            fmin(
                fn=lambda params: self._score(params, df),
                space=self.model_cls.param_space,
                algo=partial(tpe.suggest, n_startup_jobs=self.n_startup),
                max_evals=self.n_trials - 1,
                trials=Trials(),
                rstate=np.random.default_rng(self.random_state),
                show_progressbar=False,
            )
        return self

    @property
    def best(self):
        return min(self.results, key=lambda r: r.weighted_mean)

    @property
    def best_params(self):
        return self.best.params

    def best_model(self):
        return self.model_cls(random_state=self.random_state, **self.best_params)

    def history(self):
        rows = [
            {
                "model": r.model,
                "rmse_weighted": r.weighted_mean,
                "rmse_mean": r.mean,
                "rmse_std": r.std,
                **r.params,
            }
            for r in self.results
        ]
        return pd.DataFrame(rows).sort_values("rmse_weighted")
