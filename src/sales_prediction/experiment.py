"""Model selection: compare models, tune hyperparameters, pick the best one.

Run: uv run python -m sales_prediction.experiment [--trials 8] [--submission]

Stages
    1. all models with default parameters, 3-fold time CV (validation months 30, 31, 32)
    2. random search for every model, 2-fold time CV (months 31, 32) to save time
    3. tuned models again on the 3-fold CV (weighted mean RMSE, weights 1, 2, 3:
       the easy july counts less)
    4. every tuned model is checked on the holdout month 33 and the best model
       is chosen by it: october is the closest month to the test month november
    5. best model on month 33: prediction vs actual plot; then it is trained on
       the last months up to 33 and saved to models

The error is measured only on the (shop, item) pairs of the test file.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd

from sales_prediction.models import MODELS
from sales_prediction.plots import plot_prediction_vs_actual
from sales_prediction.split import BLOCK, TARGET
from sales_prediction.tuning import RandomSearchTuner
from sales_prediction.validation import Validator

warnings.filterwarnings("ignore", category=FutureWarning)


class ModelSelectionExperiment:
    def __init__(
        self,
        features_path="data/features.parquet",
        ids_path="data/test_ids.parquet",
        report_dir="reports",
        model_dir="models",
        models=tuple(MODELS),
        window=12,
        n_trials=8,
        random_state=42,
    ):
        self.features_path = features_path
        self.ids_path = ids_path
        self.report_dir = Path(report_dir)
        self.model_dir = Path(model_dir)
        self.model_classes = {name: MODELS[name] for name in models}
        self.n_trials = n_trials
        self.random_state = random_state
        # sliding window of 12 months: same train size in every fold,
        # keeps one full seasonal cycle and keeps training time reasonable
        # the error is measured on the pairs of the test file, like the submission
        test_pairs = pd.read_parquet(ids_path)[["shop_id", "item_id"]]
        self.validator = Validator(n_splits=3, window=window, eval_pairs=test_pairs)
        self.tune_validator = Validator(
            n_splits=2, window=window, eval_pairs=test_pairs
        )
        self.default_results = {}
        self.tuners = {}
        self.tuned_results = {}
        self.holdout_results = {}

    def load(self):
        self.df = pd.read_parquet(self.features_path)
        print(f"features: {self.df.shape}")
        print(self.validator.describe(self.df))
        self.report_dir.mkdir(exist_ok=True)
        return self

    def compare_defaults(self):
        print("\n=== 1. default parameters, 3-fold CV ===")
        for name, cls in self.model_classes.items():
            res = self.validator.cross_validate(
                cls(random_state=self.random_state), self.df
            )
            self.default_results[name] = res
            print(res.summary(), f"({res.fit_seconds:.0f}s)", flush=True)
        return self

    def tune(self):
        print("\n=== 2. random search, 2-fold CV ===")
        for name, cls in self.model_classes.items():
            if not cls.param_space:
                continue
            tuner = RandomSearchTuner(
                cls, self.tune_validator, self.n_trials, self.random_state
            )
            self.tuners[name] = tuner.fit(self.df)
            print(
                f"  best {name}: {tuner.best.weighted_mean:.4f} {tuner.best_params}",
                flush=True,
            )
        return self

    def best_model(self, name):
        if name in self.tuners:
            return self.tuners[name].best_model()
        return self.model_classes[name](random_state=self.random_state)

    def compare_tuned(self):
        print("\n=== 3. tuned models, 3-fold CV ===")
        for name in self.model_classes:
            model = self.best_model(name)
            if model.get_params() == self.default_results[name].params:
                res = self.default_results[name]  # tuning kept the defaults
            else:
                res = self.validator.cross_validate(model, self.df)
            self.tuned_results[name] = res
            print(res.summary(), flush=True)
        return self

    def check_holdout(self):
        print("\n=== 4. holdout month 33 ===")
        _, val = self.validator.holdout_split(self.df)
        self.holdout_val = val = self.validator.scored_rows(val)
        fitted = {}
        for name in self.model_classes:
            model = self.best_model(name)
            res = self.validator.evaluate_holdout(model, self.df)
            self.holdout_results[name] = res
            print(res.summary(), flush=True)
            fitted[name] = model  # trained on months before 33
        self.best_name = min(
            self.holdout_results, key=lambda n: self.holdout_results[n].mean
        )
        self.holdout_model = fitted[self.best_name]
        print(f"best model on month 33: {self.best_name}")
        return self

    def plot_holdout(self):
        """Prediction vs actual of the best model on month 33 (test pairs only)."""
        val = self.holdout_val
        pred = self.holdout_model.predict(val)
        path = self.report_dir / "holdout_prediction_vs_actual.png"
        plot_prediction_vs_actual(val, pred, path, f"{self.best_name}, month 33")
        val[["shop_id", "item_id", TARGET]].assign(prediction=pred).to_csv(
            self.report_dir / "holdout_predictions.csv", index=False
        )
        print(f"saved {path}")
        return self

    def fit_final(self):
        """Best model trained on the last `window` months up to 33, saved to disk."""
        print("\n=== 5. final model ===")
        last = self.validator.holdout_month
        train = self.df[self.df[BLOCK] <= last]
        if self.validator.window:
            train = train[train[BLOCK] > last - self.validator.window]
        self.final_model = self.best_model(self.best_name).fit(train)
        self.model_dir.mkdir(exist_ok=True)
        path = self.model_dir / f"{self.best_name}.joblib"
        joblib.dump(self.final_model, path)
        print(f"saved {path} (train months {train[BLOCK].min()}-{last})")
        return self

    def make_submission(self):
        test = self.df[self.df[BLOCK] == self.validator.holdout_month + 1]
        pred = test[["shop_id", "item_id"]].assign(
            item_cnt_month=self.final_model.predict(test)
        )
        ids = pd.read_parquet(self.ids_path)
        sub = ids.merge(pred, on=["shop_id", "item_id"], how="left")
        # all test pairs are in the grid, but be safe
        sub["item_cnt_month"] = sub["item_cnt_month"].fillna(0)
        path = self.report_dir / "submission.csv"
        sub[["ID", "item_cnt_month"]].to_csv(path, index=False)
        print(f"saved {path} ({len(sub)} rows)")
        return self

    def results_table(self):
        rows = []
        for name in self.model_classes:
            d, t, h = (
                self.default_results[name],
                self.tuned_results[name],
                self.holdout_results.get(name),
            )
            row = {
                "model": name,
                # main estimate: october, the closest month to the test
                "holdout_33": h.mean if h else None,
                "cv_weighted": t.weighted_mean,
                "cv_mean": t.mean,
                "cv_std": t.std,
                "cv_worst": t.worst,
                "cv_default_weighted": d.weighted_mean,
                **{f"fold_{f.val_month}": f.score for f in t.folds},
                "fit_seconds_3_folds": t.fit_seconds,
            }
            rows.append(row)
        sort_by = "holdout_33" if self.holdout_results else "cv_weighted"
        return pd.DataFrame(rows).sort_values(sort_by).reset_index(drop=True)

    def save(self):
        self.report_dir.mkdir(exist_ok=True)
        table = self.results_table()
        table.to_csv(self.report_dir / "model_comparison.csv", index=False)
        for name, tuner in self.tuners.items():
            tuner.history().to_csv(self.report_dir / f"tuning_{name}.csv", index=False)
        best_params = {n: self.best_model(n).get_params() for n in self.model_classes}
        (self.report_dir / "best_params.json").write_text(
            json.dumps(best_params, indent=2)
        )
        print("\n", table.round(4).to_string(index=False))
        return self

    def run(self, submission=False):
        start = time.perf_counter()
        self.load()
        self.compare_defaults().tune().compare_tuned().check_holdout().save()
        self.plot_holdout().fit_final()
        if submission:
            self.make_submission()
        print(f"\ndone in {(time.perf_counter() - start) / 60:.1f} min")
        return self


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials", type=int, default=8, help="random search trials per model"
    )
    parser.add_argument("--window", type=int, default=12, help="train months per fold")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--submission", action="store_true")
    args = parser.parse_args()
    ModelSelectionExperiment(
        models=args.models, window=args.window, n_trials=args.trials
    ).run(submission=args.submission)


if __name__ == "__main__":
    main()
