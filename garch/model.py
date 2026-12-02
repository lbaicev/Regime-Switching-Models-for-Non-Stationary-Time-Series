"""
GARCH(1,1) interval forecasts of one stock, the parameters fitted on the
returns before a day and then frozen while the variance follows the returns
"""
import numpy as np
from arch import arch_model
from arch.univariate import Normal
from scipy.stats import norm

from utils.forecasts import HORIZONS, PATHS, TAILS, path_intervals

SCALE = 100.


def garch_forecast(returns, fit_end, start, stop, seed):
    """Intervals (2 x origins) of every horizon from the origins start to
    stop - 1, the parameters fitted on the returns of the days before
    fit_end"""
    model = arch_model(SCALE * returns[1:stop], p=1, q=1)
    model.distribution = Normal(seed=seed)
    result = model.fit(last_obs=fit_end - 1, disp='off')
    forecast = result.forecast(horizon=max(HORIZONS), start=start - 1,
                               method='simulation', simulations=PATHS)
    intervals = path_intervals(forecast.simulations.values.cumsum(-1))

    # The one-day interval is known in closed form
    intervals[1] = (forecast.mean.values[:, 0]
                    + norm.ppf(TAILS)[:, None]
                    * np.sqrt(forecast.variance.values[:, 0]))

    return {horizon: bound / SCALE for horizon, bound in intervals.items()}


def garch_intervals(returns, first, origins, refit_every=0, seed=0):
    """Intervals (2 x origins) of every horizon of one stock, the parameters
    fitted on the days before first, the first evaluation day, and refitted
    every refit_every days after it, never if 0"""
    stop = origins[-1] + 1
    step = refit_every or stop
    starts = [origins[0]] + list(range(first - 1 + step, stop, step))
    chunks = [garch_forecast(returns, max(start + 1, first), start, end, seed)
              for start, end in zip(starts, starts[1:] + [stop])]

    return {horizon: np.concatenate([c[horizon] for c in chunks], axis=1)
            for horizon in HORIZONS}
