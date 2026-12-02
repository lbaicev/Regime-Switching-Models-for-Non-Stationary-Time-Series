"""
Volatility estimators and conditioning features, the value of day t using the
prices through the close of day t only
"""
import numpy as np
import pandas as pd

from utils.panel import log_returns

EWMA_DECAY = 0.94
SLOW_DECAY = 0.99
WARM_UP = 22
WINDOWS = (1, 5, 22)
SLOW_WINDOWS = (60, 120)
SLOW_MIN_DAYS = 20
CLIP = 5.


def ewma_vol(returns, decay=EWMA_DECAY):
    """Exponentially weighted volatility of the daily returns (days x
    stocks), started from the first WARM_UP returns"""
    variance = np.full(returns.shape, np.nan)
    variance[WARM_UP] = np.mean(returns[1:WARM_UP + 1] ** 2, axis=0)
    for t in range(WARM_UP + 1, len(returns)):
        variance[t] = decay * variance[t - 1] + (1. - decay) * returns[t] ** 2

    return np.sqrt(variance)


def range_vol(panel):
    """Volatility of each day from its overnight return and the
    Garman-Klass estimator of its trading session"""
    open_, high, low, close = (np.log(panel[field].values)
                               for field in ('open', 'high', 'low', 'close'))
    variance = (0.5 * (high - low) ** 2
                - (2. * np.log(2.) - 1.) * (close - open_) ** 2)
    variance[1:] += (open_[1:] - close[:-1]) ** 2
    variance[0] = np.nan

    return np.sqrt(variance)


def scaled(values, vol):
    """Values of each day in units of the volatility known the day before"""
    ratio = np.full(values.shape, np.nan)
    ratio[1:] = values[1:] / vol[:-1]

    return ratio


def rolling_mean(values, window, min_periods=None):
    """Mean of the last window days, or of at least min_periods of them"""
    return pd.DataFrame(values).rolling(window, min_periods).mean().values


def log_ratio(numerator, denominator=1.):
    """Log of a ratio of positive quantities, bounded below"""
    return np.log(np.maximum(numerator / denominator, np.exp(-CLIP)))


def conditioning_features(panel):
    """Features (days x stocks x features) of each stock: its returns, its
    range-based volatility and volume, the averages over the stocks of the
    range-based volatility ratios, and its state over the last SLOW_WINDOWS
    days"""
    returns = log_returns(panel['close']).values
    vol = ewma_vol(returns)
    range_vols = range_vol(panel)
    variance = range_vols ** 2
    volume = panel['volume'].values
    scaled_return = scaled(returns, vol)
    range_ratios = [log_ratio(np.sqrt(rolling_mean(variance, w)), vol)
                    for w in WINDOWS]

    features = [scaled_return, np.minimum(scaled_return, 0.),
                np.log(vol / ewma_vol(returns, SLOW_DECAY))]
    features += [log_ratio(np.sqrt(rolling_mean(returns ** 2, w)), vol)
                 for w in WINDOWS[1:]]
    features += range_ratios
    features += [log_ratio(volume, rolling_mean(volume, WINDOWS[-1]))]
    features += [np.broadcast_to(ratio.mean(1, keepdims=True), vol.shape)
                 for ratio in range_ratios]

    # The range-based volatility against the volatility of the day before,
    # against the close-to-close one, and against the current volatility
    # relative to the other stocks
    level = log_ratio(scaled(range_vols, vol))
    slow = [rolling_mean(variance, w, SLOW_MIN_DAYS) for w in SLOW_WINDOWS]
    features += [rolling_mean(level, w, SLOW_MIN_DAYS) for w in SLOW_WINDOWS]
    features += [0.5 * np.log(v / rolling_mean(returns ** 2, w,
                                               SLOW_MIN_DAYS))
                 for v, w in zip(slow, SLOW_WINDOWS)]
    for ratio in (log_ratio(np.sqrt(v), vol) for v in slow):
        features.append(ratio - ratio.mean(1, keepdims=True))

    return np.clip(np.stack(features, axis=-1), -CLIP, CLIP)
