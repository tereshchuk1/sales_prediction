"""Features of month b must not look into the future.

1. Truncation: build features on data cut after month T and on the full data,
   features of months <= T must be identical (later months change nothing)
2. Month as test: build month T like the kaggle test (only shop-item pairs),
   its features must be identical to the full build
3. Holdout with all test pairs: same features and target as the full build for the
   pairs of the grid, 0 sales for the others

Runs on a few shops of the real data to stay fast, skipped without data/.
"""

from pathlib import Path

import pandas as pd
import pytest

from sales_prediction.cleaning import DATA_DIR, DataCleaner, RawData
from sales_prediction.features import BLOCK, KEYS, TARGET, FeatureBuilder

SHOPS = [2, 25, 31, 42, 55]  # small, big, online shop
CUT_MONTHS = [14, 24, 33]

pytestmark = pytest.mark.skipif(
    not Path(DATA_DIR, "sales_train.csv").exists(), reason="no raw data in data/"
)


@pytest.fixture(scope="module")
def data():
    raw = RawData(DATA_DIR).load()
    cleaner = DataCleaner()
    train = cleaner.clean_train(raw.train)
    test = cleaner.clean_test(raw.test, train)
    train = train[train["shop_id"].isin(SHOPS)].reset_index(drop=True)
    test = test[test["shop_id"].isin(SHOPS)].reset_index(drop=True)
    items = cleaner.prepare_items(raw.items, raw.categories)
    shops = cleaner.prepare_shops(raw.shops)
    return train, test, items, shops


@pytest.fixture(scope="module")
def full(data):
    return FeatureBuilder().build(*data)


def features_until(df, month):
    """Feature columns (everything except the target) of months <= month."""
    part = df[df[BLOCK] <= month].drop(columns=TARGET)
    return part.sort_values(KEYS).reset_index(drop=True)


@pytest.mark.parametrize("cut", CUT_MONTHS)
def test_future_months_do_not_change_features(data, full, cut):
    train, test, items, shops = data
    # pretend we live at the end of month `cut`: no later sales, no test month
    cut_df = FeatureBuilder().build(
        train[train[BLOCK] <= cut], test.iloc[:0], items, shops
    )
    assert cut_df[BLOCK].max() == cut
    pd.testing.assert_frame_equal(
        features_until(cut_df, cut), features_until(full, cut)
    )


@pytest.mark.parametrize("month", CUT_MONTHS)
def test_month_built_as_test_has_same_features(data, full, month):
    train, _, items, shops = data
    # `month` is given like the kaggle test: only the (shop, item) pairs,
    # no sales and no prices of this month
    pairs = full.loc[full[BLOCK] == month, KEYS]
    new = FeatureBuilder().build(train[train[BLOCK] < month], pairs, items, shops)

    assert new.loc[new[BLOCK] == month, TARGET].isna().all()
    pd.testing.assert_frame_equal(
        features_until(new, month), features_until(full, month)
    )


def test_holdout_has_all_test_pairs(data, full):
    _, test, _, _ = data
    holdout = FeatureBuilder().build_holdout(*data)
    pairs = ["shop_id", "item_id"]
    assert len(holdout) == len(test)
    assert not holdout.duplicated(pairs).any()

    in_grid = holdout.pop("in_grid")
    assert 0 < in_grid.sum() < len(holdout)
    assert (holdout.loc[~in_grid, TARGET] == 0).all()

    october = full[full[BLOCK] == 33].merge(test[pairs], on=pairs)
    pd.testing.assert_frame_equal(
        holdout[in_grid].sort_values(KEYS).reset_index(drop=True)[full.columns],
        october.sort_values(KEYS).reset_index(drop=True),
    )
