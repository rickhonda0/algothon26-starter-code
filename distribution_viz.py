import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

from dist import get_distributions


def save_distribution_report(returns, output_dir, population=False):
    distributions, moments = get_distributions(
        returns=returns,
        population=population,
        hide_output=True,
    )

    moments.to_csv(output_dir / "moments.csv")
    plot_distribution_grid(returns, distributions, output_dir / "return_distributions.png")
    plot_moment_comparison(moments, output_dir / "moment_comparison.png")
    plot_moment_distance_heatmap(moments, output_dir / "moment_distance_heatmap.png")
    plot_qq_grid(returns, output_dir / "normal_qq_grid.png")

    return moments


def plot_distribution_grid(returns, distributions, path, columns=4):
    names = list(returns.columns)
    rows = math.ceil(len(names) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 4, rows * 2.6))
    axes = np.asarray(axes).reshape(-1)

    for ax, name in zip(axes, names):
        series = returns[name].dropna()
        ax.hist(series, bins=35, density=True, alpha=0.65, color="#4c78a8")

        xs = np.linspace(series.quantile(0.005), series.quantile(0.995), 200)
        ax.plot(xs, distributions[name].pdf(xs), color="#f58518", linewidth=1.6)
        ax.axvline(series.mean(), color="#222222", linewidth=0.8, alpha=0.8)
        ax.set_title(name, fontsize=9)
        ax.tick_params(axis="both", labelsize=7)

    _hide_unused_axes(axes, len(names))
    fig.suptitle("Return Distributions with Fitted Normal Curves", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.99), h_pad=1.4)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_moment_comparison(moments, path):
    fields = ["mean", "std", "skew", "kurtosis"]
    fig, axes = plt.subplots(len(fields), 1, figsize=(14, 10), sharex=True)

    x = np.arange(len(moments))
    for ax, field in zip(axes, fields):
        values = moments[field]
        colors = np.where(values >= 0, "#54a24b", "#e45756")
        if field == "std":
            colors = "#4c78a8"

        ax.bar(x, values, color=colors, width=0.78)
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_ylabel(field)
        ax.grid(axis="y", alpha=0.25)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(moments.index, rotation=90, fontsize=8)
    fig.suptitle("Moment Comparison Across Instruments", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_moment_distance_heatmap(moments, path):
    features = moments[["mean", "std", "skew", "kurtosis"]].copy()
    scaled = (features - features.mean()) / features.std(ddof=0)
    distances = _pairwise_euclidean(scaled.to_numpy())

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(distances, cmap="viridis")
    ax.set_title("Pairwise Distance Between Moment Profiles")
    ax.set_xticks(np.arange(len(moments)))
    ax.set_yticks(np.arange(len(moments)))
    ax.set_xticklabels(moments.index, rotation=90, fontsize=7)
    ax.set_yticklabels(moments.index, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_qq_grid(returns, path, columns=4):
    names = list(returns.columns)
    rows = math.ceil(len(names) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 4, rows * 2.8))
    axes = np.asarray(axes).reshape(-1)

    for ax, name in zip(axes, names):
        stats.probplot(returns[name].dropna(), dist="norm", plot=ax)
        ax.set_title(name, fontsize=9)
        ax.get_lines()[0].set_marker(".")
        ax.get_lines()[0].set_markersize(2.5)
        ax.get_lines()[1].set_color("#f58518")
        ax.tick_params(axis="both", labelsize=7)

    _hide_unused_axes(axes, len(names))
    fig.suptitle("Normal Q-Q Plots", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.99), h_pad=1.4)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _pairwise_euclidean(values):
    diff = values[:, None, :] - values[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def _hide_unused_axes(axes, used_count):
    for ax in axes[used_count:]:
        ax.axis("off")
