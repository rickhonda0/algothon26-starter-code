import scipy.stats as stats
import numpy as np
import pandas as pd
from data_extract import Data

data = Data()

def get_distribution(returns, population=True, name=None, hide_output=False):
    returns = pd.Series(returns).dropna()
    if returns.empty:
        raise ValueError("Cannot fit a distribution to an empty return series.")

    mean = np.mean(returns)
    std = np.std(returns, ddof=0 if population else 1)
    dist = stats.norm(loc=mean, scale=std)
    moments = {
        "name": name or getattr(returns, "name", None) or "series",
        "count": len(returns),
        "mean": mean,
        "std": std,
        "skew": stats.skew(returns),
        "kurtosis": stats.kurtosis(returns),
    }

    if not hide_output:
        print(format_moments(pd.DataFrame([moments]).set_index("name")))

    return dist, moments


def get_distributions(returns=None, population=True, hide_output=False):
    """every stock"""
    if returns is None:
        returns = data.get_returns()

    distributions = {}
    moments = []
    for name in returns.columns:
        dist, stats_ = get_distribution(
            returns[name],
            population=population,
            name=name,
            hide_output=True,
        )
        distributions[name] = dist
        moments.append(stats_)

    moments = pd.DataFrame(moments).set_index("name")
    if not hide_output:
        print(format_moments(moments))

    return distributions, moments


def format_moments(moments):
    return moments.to_string(
        float_format=lambda x: f"{x: .6f}",
        formatters={"count": lambda x: f"{int(x):d}"},
    )
