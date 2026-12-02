"""
Checks of what would bias the results silently: a feature, regime probability
or baseline forecast that sees the future, and a likelihood or a simulator
that disagrees with the model
"""
import itertools

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from torch.distributions import Normal

from garch.model import garch_intervals
from neural_sde.model import RegimeSDE
from regime_switching.model import forward_filter, leave_probs, predict
from utils.features import conditioning_features
from utils.panel import FIELDS
from utils.sde import euler_maruyama

DAYS, STOCKS, CUT = 120, 3, 80


def random_panel(rng):
    """Random prices and volumes (days x stocks)"""
    index = pd.bdate_range('2020-01-01', periods=DAYS)
    close = np.exp(np.cumsum(0.02 * rng.standard_normal((DAYS, STOCKS)), 0))
    open_ = close * np.exp(0.005 * rng.standard_normal(close.shape))
    spread = np.exp(np.abs(0.01 * rng.standard_normal(close.shape)))
    values = {'open': open_, 'close': close,
              'high': np.maximum(open_, close) * spread,
              'low': np.minimum(open_, close) / spread,
              'volume': rng.uniform(1e5, 1e6, close.shape)}

    return {field: pd.DataFrame(values[field], index) for field in FIELDS}


def test_features_use_no_future_price():
    panel = random_panel(np.random.default_rng(0))
    changed = {name: frame.copy() for name, frame in panel.items()}
    for frame in changed.values():
        frame.iloc[CUT + 1:] *= 1.5 + np.arange(DAYS - CUT - 1)[:, None] % 2

    features = conditioning_features(panel)
    changed = conditioning_features(changed)
    assert np.isfinite(features[CUT]).all()
    assert np.array_equal(features[:CUT + 1], changed[:CUT + 1],
                          equal_nan=True)
    assert not np.array_equal(features[CUT + 1:], changed[CUT + 1:])


def test_regime_probabilities_use_no_future_series():
    rng = np.random.default_rng(0)
    y = rng.standard_normal((DAYS, STOCKS, 2))
    x = np.stack([np.ones(y.shape[:2]), rng.standard_normal(y.shape[:2])],
                 axis=-1)
    mu = np.zeros((STOCKS, 2, 2))
    sigma = np.tile([[0.7], [1.5]], (STOCKS, 1, 2))
    beta = np.tile([-2., 0.5], (STOCKS, 2, 1))

    def next_day_probs(y, x):
        leave = leave_probs(beta, x)
        return predict(forward_filter(y, leave, mu, sigma), leave)

    probs = next_day_probs(y, x)
    y[CUT + 1:] += 3.
    x[CUT + 1:, :, 1] += 1.
    changed = next_day_probs(y, x)
    assert np.array_equal(probs[:CUT + 1], changed[:CUT + 1])
    assert not np.array_equal(probs[CUT + 1:], changed[CUT + 1:])


def test_likelihood_sums_over_regime_paths():
    torch.manual_seed(0)
    batch, days, regimes = 4, 3, 2
    model = RegimeSDE(5, regimes, days, 32).double()
    features = torch.randn(batch, 5, dtype=torch.double)
    increments = torch.randn(batch, days, dtype=torch.double)
    ranges = torch.randn(batch, days, dtype=torch.double)
    start = torch.rand(batch, regimes, dtype=torch.double)
    start /= start.sum(-1, keepdim=True)
    transition = torch.rand(batch, regimes, regimes, dtype=torch.double)
    transition /= transition.sum(-1, keepdim=True)

    states = increments.cumsum(1) - increments
    density = []
    for day in range(days):
        drift, level = model(day, states[:, day], features)
        log_vol = ranges[:, day, None]
        density.append(
            (Normal(level.log(), model.vol_log_scale.exp()).log_prob(log_vol)
             + Normal(drift, (model.return_log_scale + log_vol).exp())
             .log_prob(increments[:, day, None])).exp())
    total = 0.
    for path in itertools.product(range(regimes), repeat=days):
        weight = start[:, path[0]] * density[0][:, path[0]]
        for day in range(1, days):
            weight = (weight * transition[:, path[day - 1], path[day]]
                      * density[day][:, path[day]])
        total = total + weight

    log_likelihood = model.log_likelihood(features, start, transition,
                                          increments, ranges)
    assert torch.allclose(log_likelihood, total.log())


def test_simulated_scale_matches_the_likelihood():
    torch.manual_seed(0)
    model = RegimeSDE(5, 2, 1, 32)
    with torch.no_grad():
        model.vol_log_scale.fill_(-1.)
        model.return_log_scale.fill_(0.5)
    features = torch.randn(3, 5)
    start = torch.tensor([[0.7, 0.3]]).expand(3, 2)
    paths = model.simulate(features, start, torch.eye(2).expand(3, 2, 2),
                           400000, torch.Generator().manual_seed(0))[..., 0]

    # Second moment of an increment whose volatility is lognormal
    with torch.no_grad():
        drift, level = model(0, torch.zeros(3), features)
        scale = (model.return_log_scale.exp() * level
                 * (model.vol_log_scale.exp() ** 2).exp())
    moment = (start * (drift ** 2 + scale ** 2)).sum(-1)
    assert torch.allclose((paths ** 2).mean(-1), moment, rtol=0.02)


def test_simulator_follows_the_regime_chain():
    generator = torch.Generator().manual_seed(0)
    start = torch.tensor([[0.7, 0.3]])
    transition = torch.tensor([[[0.9, 0.1], [0.4, 0.6]]])
    mu = torch.tensor([[[0.05, -0.1]]])
    sigma = torch.tensor([[[0.8, 2.]]])
    paths = euler_maruyama(lambda day, state: (mu, sigma), start, transition,
                           2, 400000, generator)[0].numpy()

    # The first day is a mixture of the two regimes
    for level in (0.025, 0.975):
        quantile = np.quantile(paths[:, 0], level)
        cdf = (start.numpy() * norm.cdf(quantile, mu.numpy(), sigma.numpy()))
        assert abs(cdf.sum() - level) < 2e-3

    # The second day draws its regime from the transition matrix
    probs = (start @ transition[0]).numpy()
    moment = (probs * (mu.numpy() ** 2 + sigma.numpy() ** 2)).sum()
    assert abs(np.mean(np.diff(paths, axis=1) ** 2) / moment - 1.) < 0.02


def test_garch_forecast_uses_no_future_return():
    rng = np.random.default_rng(0)
    returns, variance = np.empty(700), 1e-4
    for t in range(len(returns)):
        returns[t] = np.sqrt(variance) * rng.standard_normal()
        variance = 1e-5 + 0.15 * returns[t] ** 2 + 0.8 * variance
    first, origins, cut = 600, np.arange(560, 699), 650
    changed = returns.copy()
    changed[cut + 1:] *= 3.

    intervals = garch_intervals(returns, first, origins)
    changed = garch_intervals(changed, first, origins)
    known = origins <= cut
    for horizon in intervals:
        assert np.allclose(intervals[horizon][:, known],
                           changed[horizon][:, known])
        assert not np.allclose(intervals[horizon][:, ~known],
                               changed[horizon][:, ~known])
