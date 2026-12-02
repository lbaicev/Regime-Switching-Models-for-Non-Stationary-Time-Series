"""
Interval forecasts of the conditional neural SDE

One network is trained by maximum likelihood on every stock of the fit
window, with the regimes of the Markov-switching model, then simulated from
each forecast origin.

Run from the repository root as python -m neural_sde.run
"""
import argparse

import numpy as np
import torch

from neural_sde.model import RegimeSDE
from utils.features import (conditioning_features, ewma_vol, log_ratio,
                            range_vol)
from utils.forecasts import (HORIZONS, PATHS, regimes_path, save_intervals,
                             simulated_intervals)
from utils.panel import (SPLITS, forecast_origins, load_panel, log_returns,
                         split_days)

BATCH = 1024
LEARNING_RATE = 1e-3

parser = argparse.ArgumentParser(description='Neural SDE interval forecasts')
parser.add_argument('--split', choices=list(SPLITS), default='2022',
                    help='Evaluation year, the years before it being fitted')
parser.add_argument('--horizon', type=int, choices=HORIZONS, default=1,
                    help='Days of the forecast return, of the training '
                    'windows and of the simulated paths')
parser.add_argument('--hidden', type=int, default=32,
                    help='Width of the two hidden layers')
parser.add_argument('--epochs', type=int, default=10,
                    help='Passes over the fit window')
parser.add_argument('--seed', type=int, default=0, help='Random seed')
args = parser.parse_args()

torch.manual_seed(args.seed)
panel = load_panel(args.split)
close = panel['close']
returns = log_returns(close).values
vol = ewma_vol(returns)
range_vols = range_vol(panel)
days, stocks = returns.shape
first, _ = split_days(close.index, args.split)

regimes = np.load(regimes_path(args.split))
probs, transition = regimes['probs'], regimes['transition']
features = np.concatenate([conditioning_features(panel), probs[..., 1:]],
                          axis=-1)

# Returns and log range-based volatilities of the days after each origin, in
# units of its volatility
increments = np.full((days, stocks, args.horizon), np.nan)
ranges = np.full(increments.shape, np.nan)
for day in range(args.horizon):
    scale = vol[:days - 1 - day]
    increments[:len(scale), :, day] = returns[1 + day:] / scale
    ranges[:len(scale), :, day] = log_ratio(range_vols[1 + day:], scale)

# The fit window holds the origins whose whole target precedes the evaluation
train = (np.isfinite(features).all((1, 2))
         & (np.arange(days) < first - args.horizon))
features = ((features - features[train].mean((0, 1)))
            / features[train].std((0, 1)))


def tensors(rows, *arrays):
    """Rows of the arrays as tensors, one row per stock-day"""
    return [torch.tensor(a[rows], dtype=torch.float32).flatten(0, 1)
            for a in arrays]


data = tensors(train, features, probs, transition, increments, ranges)
model = RegimeSDE(features.shape[-1], probs.shape[-1], args.horizon,
                  args.hidden)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
for epoch in range(args.epochs):
    total = 0.
    for batch in torch.randperm(len(data[0])).split(BATCH):
        loss = -model.log_likelihood(*(a[batch] for a in data)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch)
    scheduler.step()
    print("Epoch %d, negative log-likelihood %.4f"
          % (epoch + 1, total / len(data[0])))

# A shorter horizon is simulated with more paths, at the same cost
paths = PATHS * max(HORIZONS) // args.horizon
generator = torch.Generator().manual_seed(args.seed)


def simulate(t):
    """Paths (stocks x paths x days) of the cumulative scaled return after
    the origin t"""
    return model.simulate(*tensors([t], features, probs, transition), paths,
                          generator)


origins = forecast_origins(close.index, args.split)
save_intervals('neural_sde', args.split,
               simulated_intervals(simulate, origins, vol, [args.horizon]),
               close.index[origins], close.columns)
