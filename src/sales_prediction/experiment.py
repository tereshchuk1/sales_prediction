"""Model selection: compare models, tune hyperparameters, pick the best one.

Run: uv run python -m sales_prediction.experiment [--trials 8] [--submission]

Stages
    0. baseline feature relevance after feature extraction: Boruta + random forest
    1. all models with default parameters, 3-fold time CV (validation months 30, 31, 32)
    2. hyperopt (TPE) for every model, 2-fold time CV (months 31, 32) to save time
    3. tuned models again on the 3-fold CV (weighted mean RMSE, weights 1, 2, 3:
       the easy july counts less)
    4. every tuned model is checked on the holdout month 33 and the best model
       is chosen by it: october is the closest month to the test month november;
       permutation importance of every tuned model on this month
       --final-model NAME takes this model instead of the best one
    5. feature selection for the best model: features useless for this model are
       dropped if the model trained again without them is not worse on the CV and
       on month 33
    6. best model on month 33: prediction vs actual and residual plots, SHAP
       explanations, error analysis; then it is trained on the last months up to
       33 and saved to models

The error is measured only on the (shop, item) pairs of the test file. Month 33 has
all of them: a pair whose item was not sold in october has 0 sales.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd

from sales_prediction.analysis import (
    BorutaSelector,
    ErrorAnalysis,
    FeatureSelector,
    ShapExplainer,
    permutation_importance,
)
from sales_prediction.models import MODELS
from sales_prediction.plots import plot_prediction_vs_actual, plot_residuals
from sales_prediction.split import BLOCK, TARGET
from sales_prediction.tuning import HyperoptTuner
from sales_prediction.validation import Validator

warnings.filterwarnings("ignore", category=FutureWarning)


class ModelSelectionExperiment:
    def __init__(
        self,
        features_path="data/features.parquet",
        ids_path="data/test_ids.parquet",
        holdout_path="data/holdout.parquet",
        report_dir="reports",
        model_dir="models",
        models=tuple(MODELS),
        window=12,
        n_trials=8,
        random_state=42,
        final_name=None,
    ):
        self.final_name = final_name  # None = the best model on month 33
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
        # october with all test pairs, not only with the items sold in october
        holdout = pd.read_parquet(holdout_path)
        self.in_grid = holdout.pop("in_grid").to_numpy()
        self.validator = Validator(
            n_splits=3, window=window, eval_pairs=test_pairs, holdout=holdout
        )
        self.tune_validator = Validator(
            n_splits=2, window=window, eval_pairs=test_pairs
        )
        self.default_results = {}
        self.tuners = {}
        self.tuned_results = {}
        self.holdout_results = {}
        self.importances = {}
        self.drop_features = []

    def load(self):
        self.df = pd.read_parquet(self.features_path)
        print(f"features: {self.df.shape}")
        print(self.validator.describe(self.df))
        self.report_dir.mkdir(exist_ok=True)
        return self

    def feature_relevance(self):
        print("\n=== 0. feature relevance: Boruta + random forest ===")
        train, _ = self.validator.holdout_split(self.df)  # months before 33 only
        table = BorutaSelector(random_state=self.random_state).fit(train).table
        table.to_csv(self.report_dir / "feature_importance_boruta.csv", index=False)
        print(table.round(4).to_string(index=False))
        print(table["boruta"].value_counts().to_string())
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
        print("\n=== 2. hyperopt, 2-fold CV ===")
        for name, cls in self.model_classes.items():
            if not cls.param_space:
                continue
            tuner = HyperoptTuner(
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
            # importance of the end model: rmse growth when a feature is shuffled
            self.importances[name] = permutation_importance(
                model, val, random_state=self.random_state
            )
            fitted[name] = model  # trained on months before 33
        best = min(self.holdout_results, key=lambda n: self.holdout_results[n].mean)
        self.best_name = self.final_name or best
        self.holdout_model = fitted[self.best_name]
        print(f"best model on month 33: {best}, used further: {self.best_name}")
        table = pd.DataFrame(self.importances)
        table.to_csv(self.report_dir / "feature_importance_models.csv")
        print("\npermutation importance (rmse growth), top 15 of the best model")
        print(table.sort_values(self.best_name, ascending=False).head(15).round(4))
        return self

    def selected_model(self, random_state=None, drop_features=None):
        """New best model with tuned params and only the selected features."""
        return self.model_classes[self.best_name](
            random_state=self.random_state if random_state is None else random_state,
            drop_features=self.drop_features
            if drop_features is None
            else drop_features,
            **self.best_model(self.best_name).get_params(),
        )

    def select_features(self):
        print("\n=== 5. feature selection for the best model ===")
        selector = FeatureSelector(self.selected_model, self.validator).fit(self.df)
        selector.importance.to_csv(self.report_dir / "feature_selection_importance.csv")
        selector.results.to_csv(self.report_dir / "feature_selection.csv", index=False)
        table = selector.results.groupby("features")[["cv_weighted", "holdout_33"]]
        print(table.agg(["mean", "std"]).round(4).to_string())
        print(f"dropped {len(selector.dropped)}: {selector.dropped}")
        self.drop_features = selector.dropped
        if self.drop_features:
            train, _ = self.validator.holdout_split(self.df)
            self.holdout_model = self.selected_model().fit(train)
        return self

    def plot_holdout(self):
        """Predictions of the best model on month 33: vs actual and residuals."""
        val = self.holdout_val
        pred = self.holdout_model.predict(val)
        path = self.report_dir / "holdout_prediction_vs_actual.png"
        plot_prediction_vs_actual(val, pred, path, f"{self.best_name}, month 33")
        plot_residuals(
            val,
            pred,
            self.report_dir / "holdout_residuals.png",
            f"{self.best_name}, month 33",
        )
        val[["shop_id", "item_id", TARGET]].assign(prediction=pred).to_csv(
            self.report_dir / "holdout_predictions.csv", index=False
        )
        print(f"saved {path}")
        return self

    def explain(self):
        """SHAP of the best model: all features + two single predictions of month 33."""
        print("\n=== 6a. SHAP explanations ===")
        model, val = self.holdout_model, self.holdout_val
        train, _ = self.validator.holdout_split(self.df)
        explainer = ShapExplainer(model, train, random_state=self.random_state)
        rows, values = explainer.explain_sample(val, self.random_state)
        explainer.summary_plot(values, self.report_dir / "shap_summary.png")
        explainer.dependence_plot(rows, values, self.report_dir / "shap_dependence.png")
        err = (model.predict(val) - val[TARGET].to_numpy()) ** 2
        examples = {
            "largest_error": val.iloc[[err.argmax()]],
            "sold_pair": val[val[TARGET] > 0].sample(1, random_state=self.random_state),
        }
        for kind, row in examples.items():
            r = row.iloc[0]
            title = (
                f"{kind}: shop {r['shop_id']}, item {r['item_id']}, "
                f"actual {r[TARGET]:.0f}"
            )
            text = explainer.explain_row(
                row, self.report_dir / f"shap_{kind}.png", title
            )
            print(f"{title}\n{text}")
        return self

    def analyze_errors(self):
        print("\n=== 6b. error analysis ===")
        val = self.holdout_val
        pred = self.holdout_model.predict(val)
        report = ErrorAnalysis(val, pred, self.in_grid).report()
        (self.report_dir / "error_analysis.txt").write_text(report, encoding="utf-8")
        print(report)
        return self

    def fit_final(self):
        """Best model trained on the last `window` months up to 33, saved to disk."""
        print("\n=== 6. final model ===")
        last = self.validator.holdout_month
        train = self.df[self.df[BLOCK] <= last]
        if self.validator.window:
            train = train[train[BLOCK] > last - self.validator.window]
        self.final_model = self.selected_model().fit(train)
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
        self.load().feature_relevance()  # Boruta
        self.compare_defaults().tune().compare_tuned().check_holdout().save()
        self.select_features()
        self.plot_holdout().explain().analyze_errors().fit_final()  # SHAP, error analysis
        if submission:
            self.make_submission()
        print(f"\ndone in {(time.perf_counter() - start) / 60:.1f} min")
        return self


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials", type=int, default=8, help="hyperopt trials per model"
    )
    parser.add_argument("--window", type=int, default=12, help="train months per fold")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--submission", action="store_true")
    parser.add_argument(
        "--final-model", choices=list(MODELS), help="default: best on month 33"
    )
    args = parser.parse_args()
    if args.final_model and args.final_model not in args.models:
        parser.error("--final-model must be one of --models")
    ModelSelectionExperiment(
        models=args.models,
        window=args.window,
        n_trials=args.trials,
        final_name=args.final_model,
    ).run(submission=args.submission)


if __name__ == "__main__":
    main()
