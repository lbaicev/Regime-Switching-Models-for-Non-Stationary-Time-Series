"""
Coverage, width, interval score and volatility tracking error of interval
forecasts, their comparison at equal coverage and a bootstrap over days

Every array is origins x stocks.
"""
import numpy as np

from utils.features import log_ratio


def coverage(lower, upper, realised):
    """Share of the realised returns inside their intervals"""
    return np.mean((realised >= lower) & (realised <= upper))


def interval_score(lower, upper, realised, level):
    """Mean Winkler score: the width, plus the distance of a missed return
    to the interval weighted by 2 / (1 - level)"""
    miss = np.maximum(lower - realised, 0.) + np.maximum(realised - upper, 0.)

    return np.mean(upper - lower + 2. / (1. - level) * miss)


def tracking_error(lower, upper, realised_vol):
    """Variance over the days of the log ratio of the realised volatility to
    the width, averaged over the stocks, which is zero for widths
    proportional to the volatility"""
    return np.mean(np.var(log_ratio(realised_vol, upper - lower), axis=0))


def width_reduction(lower, upper, base_lower, base_upper):
    """Relative reduction of the mean width of each stock against a
    baseline"""
    return 1. - (upper - lower).mean(0) / (base_upper - base_lower).mean(0)


def match_coverage(lower, upper, realised, level):
    """Intervals rescaled about their midpoints by the one factor that makes
    them cover exactly the level"""
    middle, half = (upper + lower) / 2., (upper - lower) / 2.
    factor = np.quantile(np.abs(realised - middle) / half, level)

    return middle - factor * half, middle + factor * half


def block_bootstrap(statistic, days, rng, block=10, draws=500, level=0.95):
    """Confidence interval of the statistics of the rows of the days, from
    resampled blocks of consecutive days"""
    starts = rng.integers(0, days - block + 1, (draws, -(-days // block)))
    rows = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :days]
    tail = (1. - level) / 2.

    return np.quantile([statistic(r) for r in rows], [tail, 1. - tail],
                       axis=0)
