"""
The evaluation tables of every year together: a model against the baseline
year by year, and every model averaged over the years

Run from the repository root as python -m evaluation.summary, after
evaluation.evaluate on every year
"""
import argparse
import os

import pandas as pd

from utils.forecasts import HORIZONS, RESULTS_DIR, intervals_dir
from utils.panel import SPLITS

parser = argparse.ArgumentParser(description='Evaluation over the years')
parser.add_argument('--horizon', type=int, choices=HORIZONS, default=1,
                    help='Days of the forecast return')
parser.add_argument('--model', default='neural_sde',
                    help='Model of the year by year table')
parser.add_argument('--baseline', default='garch',
                    help='Model it was compared with')
args = parser.parse_args()

tables = pd.concat({split: pd.read_csv(intervals_dir(split, args.horizon)
                                       + '.csv', index_col=0)
                    for split in SPLITS}, names=['year'])
bootstrap = [c for c in tables if c.endswith(('_low', '_high'))]
years = tables.xs(args.model, level='model').copy()
years.insert(0, 'baseline_coverage',
             tables.xs(args.baseline, level='model')['coverage'])
years.loc['mean'] = years.drop(columns=bootstrap).mean()
models = tables.drop(columns=bootstrap).groupby('model').mean()

print("%s against %s, %d-day horizon, times 100"
      % (args.model, args.baseline, args.horizon))
print(years.round(2).to_string())
print("Mean over the years")
print(models.round(2).to_string())
models.to_csv(os.path.join(RESULTS_DIR, 'horizon_%d.csv' % args.horizon),
              float_format='%.4f')
