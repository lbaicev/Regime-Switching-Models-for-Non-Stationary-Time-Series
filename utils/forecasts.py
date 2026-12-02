"""
Interval forecasts: where they are kept, the returns they target and the
intervals of simulated paths

A forecast is indexed by its origin, the day whose close is the last price it
uses, and targets the log return over the horizon days after it.
"""
import os

import numpy as np
import pandas as pd

from utils.panel import ROOT

RESULTS_DIR = os.path.join(ROOT, 'results')
HORIZONS = (1, 5, 10)
LEVEL = 0.95
TAILS = ((1. - LEVEL) / 2., (1. + LEVEL) / 2.)
PATHS = 2000


def intervals_dir(split, horizon):
    """Folder of the intervals of a split and horizon"""
    return os.path.join(RESULTS_DIR, split, 'horizon_%d' % horizon)


def intervals_path(model, split, horizon):
    """File of the intervals of a model"""
    return os.path.join(intervals_dir(split, horizon), model + '.csv')


def regimes_path(split):
    """File of the regime probabilities of the Markov-switching model"""
    return os.path.join(RESULTS_DIR, split, 'regimes.npz')


def save_intervals(model, split, intervals, dates, tickers):
    """Files of the lower and upper bounds (2 x origins x stocks) of every
    horizon"""
    for horizon, bounds in intervals.items():
        path = intervals_path(model, split, horizon)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        frames = {name: pd.DataFrame(bound, dates, tickers)
                  for name, bound in zip(('lower', 'upper'), bounds)}
        pd.concat(frames, axis=1).to_csv(path, float_format='%.6g')
    print("Wrote the intervals of %s for the horizons %s"
          % (model, ', '.join(map(str, intervals))))


def load_intervals(model, split, horizon, days):
    """Lower and upper bounds (days x stocks) of a model from the given
    origins"""
    frame = pd.read_csv(intervals_path(model, split, horizon), header=[0, 1],
                        index_col=0, parse_dates=True)

    return [frame[name].loc[days].values for name in ('lower', 'upper')]


def path_intervals(paths, horizons=HORIZONS):
    """Central intervals (lower, upper) of the horizons, from simulated
    cumulative returns (..., paths, days)"""
    return {horizon: np.quantile(paths[..., horizon - 1], TAILS, axis=-1)
            for horizon in horizons}


def stack_intervals(chunks, axis):
    """Intervals of every horizon, joined along a new axis"""
    return {horizon: np.stack([chunk[horizon] for chunk in chunks], axis=axis)
            for horizon in chunks[0]}


def simulated_intervals(simulate, origins, vol, horizons=HORIZONS):
    """Intervals (2 x origins x stocks) of the horizons, simulate(t) giving
    the paths (stocks x paths x days) from the origin t in units of its
    volatility vol[t]"""
    chunks = [path_intervals(simulate(t).numpy() * vol[t][:, None, None],
                             horizons)
              for t in origins]

    return stack_intervals(chunks, axis=1)


def realised_returns(close, horizon):
    """Log returns over the horizon days after each day"""
    log_close = np.log(close)

    return log_close.shift(-horizon) - log_close
