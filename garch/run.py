"""
GARCH(1,1) interval forecasts of every stock, the baseline of the comparison

Run from the repository root as python -m garch.run
"""
import argparse

from joblib import Parallel, delayed

from garch.model import garch_intervals
from utils.forecasts import save_intervals, stack_intervals
from utils.panel import (SPLITS, forecast_origins, load_panel, log_returns,
                         split_days)

parser = argparse.ArgumentParser(description='GARCH interval forecasts')
parser.add_argument('--split', choices=list(SPLITS), default='2022',
                    help='Evaluation year, the years before it being fitted')
parser.add_argument('--refit_every', type=int, default=0,
                    help='Days of the evaluation window between two fits of '
                    'the parameters, 0 fitting them once')
args = parser.parse_args()

close = load_panel(args.split)['close']
returns = log_returns(close).values
first, _ = split_days(close.index, args.split)
origins = forecast_origins(close.index, args.split)

chunks = Parallel(n_jobs=-1)(
    delayed(garch_intervals)(returns[:, n], first, origins, args.refit_every,
                             n)
    for n in range(returns.shape[1]))

name = 'garch'
if args.refit_every:
    name += '_refit_%d' % args.refit_every
save_intervals(name, args.split, stack_intervals(chunks, axis=-1),
               close.index[origins], close.columns)
