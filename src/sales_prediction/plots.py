"""Prediction vs actual plot for the holdout month."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.switch_backend("Agg")  # no window, only files

BLUE, BLUE_LIGHT, ORANGE = "#257de0", "#b6d5f8", "#f47230"
GRAY, TEXT, TEXT_2 = "#9c9c9c", "#191919", "#666666"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.grid(color="#efefef", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def plot_prediction_vs_actual(val, pred, path, title):
    """val - rows of the month with shop_id, item_id and the target, pred - predictions."""
    y = val["item_cnt_month"].to_numpy()
    df = pd.DataFrame({"shop_id": val["shop_id"].to_numpy(), "y": y, "pred": pred})
    rmse = np.sqrt(np.mean((y - pred) ** 2))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    fig.suptitle(
        f"{title}: RMSE {rmse:.4f}, {len(df):,} pairs",
        x=0.01,
        ha="left",
        fontsize=13,
        color=TEXT,
    )

    # 1. for every actual value: mean prediction and the middle 50% of predictions
    ax = axes[0]
    g = df.groupby("y")["pred"]
    stats = pd.DataFrame(
        {"mean": g.mean(), "q25": g.quantile(0.25), "q75": g.quantile(0.75)}
    )
    ax.fill_between(
        stats.index, stats["q25"], stats["q75"], color=BLUE_LIGHT, label="25-75%"
    )
    ax.plot(stats.index, stats["mean"], color=BLUE, lw=2, marker="o", ms=5)
    ax.plot([0, 20], [0, 20], color=GRAY, lw=1, ls="--", label="ideal")
    ax.set(xlabel="actual sales of the pair", ylabel="prediction", xlim=(0, 20))
    ax.set_ylim(0, 20)
    ax.legend(["middle 50% of predictions", "mean prediction", "ideal"], frameon=False)
    _style(ax, "Prediction by actual value")

    # 2. totals per shop: does the model get the size of every shop right
    ax = axes[1]
    shops = df.groupby("shop_id")[["y", "pred"]].sum()
    top = max(shops.max()) * 1.05
    ax.plot([0, top], [0, top], color=GRAY, lw=1, ls="--")
    ax.scatter(
        shops["y"], shops["pred"], s=40, color=BLUE, edgecolor="white", linewidth=1
    )
    ax.set(xlabel="actual total of the shop", ylabel="predicted total")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    _style(ax, "Totals per shop")

    # 3. distribution: share of pairs by value (predictions rounded)
    ax = axes[2]
    values = np.arange(0, 21)
    share_y = pd.Series(y).value_counts(normalize=True).reindex(values, fill_value=0)
    share_p = (
        pd.Series(np.rint(pred))
        .value_counts(normalize=True)
        .reindex(values, fill_value=0)
    )
    w = 0.4
    ax.bar(values - w / 2, share_y, w, color=BLUE, label="actual")
    ax.bar(values + w / 2, share_p, w, color=ORANGE, label="prediction (rounded)")
    ax.set_yscale("log")
    ax.set(xlabel="sales of the pair", ylabel="share of pairs (log)")
    ax.legend(frameon=False)
    _style(ax, "Distribution of values")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)
