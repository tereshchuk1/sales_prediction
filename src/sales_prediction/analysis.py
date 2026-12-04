"""Feature importance, explainability (SHAP) and error analysis of the models."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from boruta import BorutaPy
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from xgboost import XGBRegressor

from sales_prediction.split import BLOCK, ID_COLS, TARGET, Preprocessor
from sales_prediction.validation import rmse

plt.switch_backend("Agg")

# models with a fast exact shap explainer (trees and linear models)
FAST_SHAP = (XGBRegressor, RandomForestRegressor, LinearRegression, Ridge)


def feature_columns(df):
    return [c for c in df.columns if c not in [BLOCK, TARGET, *ID_COLS]]


class BorutaSelector:
    """Baseline relevance of the features right after feature extraction.

    Boruta: every feature is copied and shuffled ("shadow" feature), a random forest
    is trained on both; a feature is relevant (confirmed) if it is more important
    than the best shadow feature again and again, irrelevant (rejected) if it is
    not. Runs on a sample of the train rows only.
    """

    def __init__(self, n_rows=100_000, max_iter=30, random_state=42):
        self.n_rows = n_rows
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, train):
        sample = train.sample(
            min(self.n_rows, len(train)), random_state=self.random_state
        )
        prep = Preprocessor(fill_na=True).fit(sample)
        X, y = prep.transform(sample), sample[TARGET].to_numpy()
        forest = RandomForestRegressor(
            max_depth=7, n_jobs=-1, random_state=self.random_state
        )
        boruta = BorutaPy(
            forest,
            n_estimators="auto",
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(X, y)
        decision = np.select(
            [boruta.support_, boruta.support_weak_],
            ["confirmed", "tentative"],
            "rejected",
        )
        # importance of the same random forest trained once on the real features
        forest.set_params(n_estimators=100).fit(X, y)
        self.table = (
            pd.DataFrame(
                {
                    "feature": prep.feature_names,
                    "boruta": decision,
                    "boruta_rank": boruta.ranking_,
                    "rf_importance": forest.feature_importances_,
                }
            )
            .sort_values("rf_importance", ascending=False)
            .reset_index(drop=True)
        )
        return self


def permutation_importance(model, df, n_rows=50_000, random_state=42):
    """RMSE growth when one feature is shuffled: works for every model type."""
    rng = np.random.default_rng(random_state)
    sample = df.sample(min(n_rows, len(df)), random_state=random_state)
    base = rmse(sample[TARGET], model.predict(sample))
    result = {}
    for col in feature_columns(sample):
        shuffled = sample.copy()
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        result[col] = rmse(sample[TARGET], model.predict(shuffled)) - base
    return pd.Series(result).sort_values(ascending=False)


class ShapExplainer:
    """SHAP values of a fitted SalesModel: how every feature moves a prediction.

    prediction = base value (mean prediction) + sum of the SHAP values of the row.
    Explains the raw model output, before the predictions are clipped to [0, 20].
    """

    def __init__(self, model, background, n_background=200, random_state=42):
        self.model = model
        bg = background.sample(n_background, random_state=random_state)
        X_bg = model.preprocessor.transform(bg)
        if isinstance(model.estimator, FAST_SHAP):  # exact and fast explainers
            self.explainer = shap.Explainer(model.estimator, X_bg)
            self.n_summary = 2000
        else:  # svr, mlp: model-agnostic explainer, slow -> fewer rows
            self.explainer = shap.Explainer(model.estimator.predict, X_bg[:50])
            self.n_summary = 200

    def explain(self, rows):
        values = self.explainer(self.model.preprocessor.transform(rows))
        values.feature_names = self.model.preprocessor.feature_names
        return values

    def summary_plot(self, rows, path, random_state=42):
        rows = rows.sample(min(self.n_summary, len(rows)), random_state=random_state)
        shap.plots.beeswarm(self.explain(rows), max_display=20, show=False)
        plt.gcf().savefig(path, dpi=120, bbox_inches="tight")
        plt.close("all")

    def explain_row(self, row, path, title):
        """Waterfall plot + text: contribution of every feature to one prediction."""
        values = self.explain(row)[0]
        shap.plots.waterfall(values, max_display=12, show=False)
        plt.title(title, fontsize=10)
        plt.gcf().savefig(path, dpi=120, bbox_inches="tight")
        plt.close("all")
        contrib = pd.Series(values.values, index=values.feature_names)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:8]
        lines = [f"  base value (mean prediction) {values.base_values:+.3f}"]
        lines += [f"  {name:<28} {v:+.3f}" for name, v in top.items()]
        lines.append(
            f"  = prediction {values.base_values + contrib.sum():.3f} "
            f"(clipped to [0, 20])"
        )
        return "\n".join(lines)


class ErrorAnalysis:
    """Where the model makes its error on one month (rows with features + predictions)."""

    def __init__(self, val, pred):
        self.df = val.assign(pred=pred, error=pred - val[TARGET].to_numpy())
        self.df["sq_error"] = self.df["error"] ** 2
        self.total_se = self.df["sq_error"].sum()

    def by_group(self, key):
        g = self.df.groupby(key, observed=True)
        return pd.DataFrame(
            {
                "rows_share": g.size() / len(self.df),
                "rmse": np.sqrt(g["sq_error"].mean()),
                "bias": g["error"].mean(),  # < 0: the model predicts too little
                "error_share": g["sq_error"].sum() / self.total_se,
            }
        ).round(4)

    def big_target(self):
        """Is a big target poorly predicted?"""
        bins = pd.cut(
            self.df[TARGET],
            [-1, 0, 1, 2, 5, 10, 19, 20],
            labels=["0", "1", "2", "3-5", "6-10", "11-19", "20"],
        )
        return self.by_group(bins.rename("actual"))

    def dynamics(self):
        """Is a small dynamic poorly predicted? Dynamic = std of the last 3 months."""
        std = self.df["cnt_roll3_std"]
        bins = pd.cut(std, [-0.01, 0, 1, 3, 100], labels=["0", "0-1", "1-3", ">3"])
        bins = bins.cat.add_categories("no history").fillna("no history")
        return self.by_group(bins.rename("sales_std_last_3_months"))

    def history(self):
        """New items / pairs never sold before vs. known pairs."""
        kind = np.select(
            [self.df["item_is_new"] == 1, self.df["pair_months_since_sale"].isna()],
            ["new item", "item known, pair never sold"],
            "pair sold before",
        )
        return self.by_group(pd.Series(kind, index=self.df.index, name="history"))

    def influential(self):
        """Do a few rows make most of the error?"""
        se = self.df["sq_error"].sort_values(ascending=False)
        rows = []
        for share in [0.001, 0.01, 0.05]:
            n = max(1, int(len(se) * share))
            rest = se.iloc[n:]
            rows.append(
                {
                    "top_rows": f"{share:.1%} ({n:,})",
                    "error_share": se.iloc[:n].sum() / self.total_se,
                    "rmse_without_them": np.sqrt(rest.mean()),
                }
            )
        return pd.DataFrame(rows).round(4)

    def top_errors(self, n=20):
        cols = ["shop_id", "item_id", "category_group", TARGET, "pred", "error"]
        cols += ["cnt_lag_1", "cnt_lag_2", "cnt_lag_3", "item_age"]
        return self.df.nlargest(n, "sq_error")[cols].round(2)

    def report(self):
        overall = np.sqrt(self.df["sq_error"].mean())
        parts = [
            f"rows {len(self.df):,}, rmse {overall:.4f}, bias {self.df['error'].mean():+.4f}",
            "\n1. Is a big target poorly predicted? (by actual sales)",
            self.big_target().to_string(),
            "\n2. Is a small dynamic poorly predicted? (by std of the last 3 months)",
            self.dynamics().to_string(),
            "\n3. History of the pair",
            self.history().to_string(),
            "\n4. Do a few rows make most of the error?",
            self.influential().to_string(index=False),
            "\nby shop (top 10 by error share)",
            self.by_group("shop_id").nlargest(10, "error_share").to_string(),
            "\nby category group (top 10 by error share)",
            self.by_group("category_group").nlargest(10, "error_share").to_string(),
            "\n20 largest errors",
            self.top_errors().to_string(index=False),
        ]
        return "\n".join(parts)
