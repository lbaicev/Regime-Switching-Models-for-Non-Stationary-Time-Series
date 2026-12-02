"""
Figures of a split: the intervals of a model and of the baseline for one
stock, the width reduction of every stock, both at matched coverage, and the
regime probability of the stock above the VIX

Run from the repository root as python -m evaluation.plots
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluation.metrics import match_coverage, width_reduction
from utils.forecasts import (HORIZONS, LEVEL, RESULTS_DIR, load_intervals,
                             realised_returns, regimes_path)
from utils.panel import SPLITS, evaluated_days, load_panel

TEXT_WIDTH = 6.5
BLUE, ORANGE = '#257de0', '#f47230'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 9,
    'text.color': INK, 'axes.labelcolor': MUTED, 'axes.edgecolor': GRID,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'axes.xmargin': 0.,
    'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42})

parser = argparse.ArgumentParser(description='Figures of the forecasts')
parser.add_argument('--split', choices=list(SPLITS), default='2022',
                    help='Evaluation year')
parser.add_argument('--horizon', type=int, choices=HORIZONS, default=1,
                    help='Days of the forecast return')
parser.add_argument('--model', default='neural_sde',
                    help='Model whose intervals are drawn')
parser.add_argument('--baseline', default='garch',
                    help='Model they are compared with')
parser.add_argument('--ticker', default='AAPL', help='Stock of the figures')
args = parser.parse_args()

panel = load_panel(args.split)
close = panel['close']
days = evaluated_days(close.index, args.split, args.horizon)
target = realised_returns(close, args.horizon).loc[days].values
stock = close.columns.get_loc(args.ticker)
bounds = {model: match_coverage(
              *load_intervals(model, args.split, args.horizon, days),
              target, LEVEL)
          for model in (args.model, args.baseline)}

folder = os.path.join(RESULTS_DIR, args.split, 'figures')
os.makedirs(folder, exist_ok=True)


def save(fig, name):
    """PDF and PNG files of a figure"""
    for extension in ('pdf', 'png'):
        fig.savefig(os.path.join(folder, '%s.%s' % (name, extension)),
                    dpi=200)
    plt.close(fig)


# Intervals of the stock
fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.8), layout='constrained')
ax.plot(days, 100. * target[:, stock], '.', color=MUTED, markersize=3,
        label='realised return')
for model, color in ((args.baseline, ORANGE), (args.model, BLUE)):
    for bound, label in zip(bounds[model], (model, None)):
        ax.plot(days, 100. * bound[:, stock], color=color, linewidth=1.2,
                label=label)
ax.set_title('%s, %d%% prediction intervals at matched coverage'
             % (args.ticker, 100. * LEVEL), loc='left')
ax.set_ylabel('%d-day log return (%%)' % args.horizon)
ax.legend(loc='upper right', ncol=3)
save(fig, 'intervals_%s' % args.ticker)

# Width reduction of every stock
reduction = 100. * width_reduction(*bounds[args.model], *bounds[args.baseline])
fig, ax = plt.subplots(figsize=(TEXT_WIDTH / 2., 2.6), layout='constrained')
ax.hist(reduction, bins=30, color=BLUE, edgecolor='white', linewidth=0.8)
ax.axvline(reduction.mean(), color=INK, linewidth=1.)
ax.annotate('mean %.1f%%' % reduction.mean(), (reduction.mean(), 1.),
            xycoords=('data', 'axes fraction'), xytext=(4, -2),
            textcoords='offset points', va='top')
ax.set_title('Width reduction against %s' % args.baseline, loc='left')
ax.set_xlabel('Reduction of the mean width of a stock (%)')
ax.set_ylabel('Stocks')
save(fig, 'width_reduction')

# Regime probability of the stock above the VIX
probs = np.load(regimes_path(args.split))['probs']
fig, axes = plt.subplots(2, 1, figsize=(TEXT_WIDTH, 3.4), sharex=True,
                         layout='constrained')
axes[0].plot(close.index, probs[:, stock, 1], color=BLUE, linewidth=1.)
axes[0].set_title('%s, probability of the turbulent regime on the next day'
                  % args.ticker, loc='left')
axes[1].plot(close.index, panel['market']['vix'], color=ORANGE, linewidth=1.)
axes[1].set_title('VIX', loc='left')
save(fig, 'regimes_%s' % args.ticker)
