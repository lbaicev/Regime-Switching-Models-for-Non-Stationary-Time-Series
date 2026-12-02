"""
Regime probabilities and interval forecasts of the Markov-switching model

The model is sampled on the fit window of two series of each stock, its
return and the log of its range-based volatility, both in units of the
volatility known the day before. It is then filtered through the evaluation
window with each posterior draw, the regime probabilities being averaged over
the draws.

Run from the repository root as python -m regime_switching.run
"""
import argparse
import os

import numpy as np
import torch

from regime_switching.model import (forward_filter, gibbs, leave_probs,
                                    predict, transition_matrix)
from utils.features import (CLIP, WARM_UP, ewma_vol, log_ratio, range_vol,
                            scaled)
from utils.forecasts import (HORIZONS, PATHS, regimes_path, save_intervals,
                             simulated_intervals)
from utils.panel import (SPLITS, forecast_origins, load_panel, log_returns,
                         split_days)
from utils.sde import euler_maruyama

# Whether each covariate of the transition probabilities, the constant, the
# return and the VIX, is held at its value of the origin over a multi-day
# forecast. The return is unknown on the later days and set at its mean, a
# plug-in for the transition probability averaged over it
HELD = np.array([True, False, True])

parser = argparse.ArgumentParser(description='Markov-switching regimes')
parser.add_argument('--split', choices=list(SPLITS), default='2022',
                    help='Evaluation year, the years before it being fitted')
parser.add_argument('--sweeps', type=int, default=1000,
                    help='Sweeps of the sampler after the burn-in, one in '
                    'ten being kept')
parser.add_argument('--burn', type=int, default=1000,
                    help='Sweeps of the burn-in')
parser.add_argument('--seed', type=int, default=0, help='Random seed')
args = parser.parse_args()

panel = load_panel(args.split)
close = panel['close']
returns = log_returns(close).values
vol = ewma_vol(returns)
scaled_return = scaled(returns, vol)
y = np.stack([scaled_return, log_ratio(scaled(range_vol(panel), vol))],
             axis=-1)
first, _ = split_days(close.index, args.split)
start = WARM_UP + 1

# Covariates known on each day, standardised over the fit window
clipped = np.clip(scaled_return, -CLIP, CLIP)
log_vix = np.broadcast_to(np.log(panel['market'][['vix']].values),
                          clipped.shape)
x = [np.ones(clipped.shape)]
for values in (clipped, log_vix):
    fit = values[start:first]
    x.append((values - fit.mean()) / fit.std())
x = np.stack(x, axis=-1)

posterior = gibbs(y[start:first], x[start:first], args.sweeps, args.burn,
                  np.random.default_rng(args.seed))

# Probabilities of the turbulent regime on the day after each day, and of
# leaving each regime on the later days of a forecast
prob, leave_later = 0., 0.
for mu, sigma, beta in zip(*posterior.values()):
    leave = leave_probs(beta, x[start:])
    filtered = forward_filter(y[start:], leave, mu, sigma)
    prob += predict(filtered, leave) / len(posterior['mu'])
    leave_later += leave_probs(beta, x[start:] * HELD) / len(posterior['mu'])

probs = np.full(clipped.shape + (2,), np.nan)
transition = np.full(clipped.shape + (2, 2), np.nan)
probs[start:] = np.stack([1. - prob, prob], axis=-1)
transition[start:] = transition_matrix(leave_later)

os.makedirs(os.path.dirname(regimes_path(args.split)), exist_ok=True)
np.savez_compressed(regimes_path(args.split), probs=probs,
                    transition=transition)

# Intervals of the model alone, at the posterior mean of the return
# parameters of each regime
mu, sigma = (torch.tensor(posterior[k].mean(0)[..., 0],
                          dtype=torch.float32)[:, None]
             for k in ('mu', 'sigma'))
print("Regime volatilities %s, turbulent on %.0f%% of the fitted days"
      % (sigma.mean((0, 1)).numpy().round(2),
         100. * prob[:first - start].mean()))
generator = torch.Generator().manual_seed(args.seed)


def simulate(t):
    """Paths (stocks x paths x days) of the cumulative scaled return after
    the origin t"""
    return euler_maruyama(lambda day, state: (mu, sigma),
                          torch.tensor(probs[t], dtype=torch.float32),
                          torch.tensor(transition[t], dtype=torch.float32),
                          max(HORIZONS), PATHS, generator)


origins = forecast_origins(close.index, args.split)
save_intervals('markov_switching', args.split,
               simulated_intervals(simulate, origins, vol),
               close.index[origins], close.columns)
