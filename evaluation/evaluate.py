"""
Coverage, width, interval score and volatility tracking error of every model
of a split and horizon, and the reductions of its score, of its tracking
error and of its width at matched coverage against a baseline

Run from the repository root as python -m evaluation.evaluate
"""
import argparse
import os

import numpy as np
import pandas as pd

from evaluation.metrics import (block_bootstrap, coverage, interval_score,
                                match_coverage, tracking_error,
                                width_reduction)
from utils.features import range_vol
from utils.forecasts import (HORIZONS, LEVEL, intervals_dir, load_intervals,
                             realised_returns)
from utils.panel import SPLITS, evaluated_days, load_panel

parser = argparse.ArgumentParser(description='Interval forecast evaluation')
parser.add_argument('--split', choices=list(SPLITS), default='2022',
                    help='Evaluation year')
parser.add_argument('--horizon', type=int, choices=HORIZONS, default=1,
                    help='Days of the forecast return')
parser.add_argument('--baseline', default='garch',
                    help='Model the others are compared with')
args = parser.parse_args()

panel = load_panel(args.split)
close = panel['close']
days = evaluated_days(close.index, args.split, args.horizon)
target = realised_returns(close, args.horizon).loc[days].values
variance = pd.DataFrame(range_vol(panel) ** 2, close.index)
realised_vol = np.sqrt(variance.rolling(args.horizon).sum()
                       .shift(-args.horizon)).loc[days].values
folder = intervals_dir(args.split, args.horizon)
models = sorted(os.path.splitext(name)[0] for name in os.listdir(folder))
bounds = {model: load_intervals(model, args.split, args.horizon, days)
          for model in models}
base_score = interval_score(*bounds[args.baseline], target, LEVEL)


def reductions(model, rows):
    """Relative reductions over the rows of the tracking error of a model
    and of its mean width at matched coverage, against the baseline"""
    errors, matched = [], []
    for lower, upper in (bounds[model], bounds[args.baseline]):
        errors.append(tracking_error(lower[rows], upper[rows],
                                     realised_vol[rows]))
        matched += match_coverage(lower[rows], upper[rows], target[rows],
                                  LEVEL)

    return np.array([1. - errors[0] / errors[1],
                     np.mean(width_reduction(*matched))])


table = []
for model in models:
    lower, upper = bounds[model]
    score = interval_score(lower, upper, target, LEVEL)
    error, width = reductions(model, slice(None))
    low, high = block_bootstrap(lambda rows: reductions(model, rows),
                                len(days), np.random.default_rng(0),
                                block=max(10, 2 * args.horizon))
    table.append({
        'model': model,
        'coverage': coverage(lower, upper, target),
        'width': np.mean(upper - lower),
        'score': score,
        'tracking_error': tracking_error(lower, upper, realised_vol),
        'score_reduction': 1. - score / base_score,
        'error_reduction': error, 'error_low': low[0], 'error_high': high[0],
        'width_reduction': width, 'width_low': low[1], 'width_high': high[1]})

table = 100. * pd.DataFrame(table).set_index('model')
print("%s, %d-day horizon, %d stocks, %d days, times 100"
      % (args.split, args.horizon, target.shape[1], len(days)))
print(table.round(2).to_string())
table.to_csv(folder + '.csv', float_format='%.4f')
