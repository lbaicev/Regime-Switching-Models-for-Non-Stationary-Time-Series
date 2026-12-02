"""
Conditional neural SDE with regime-dependent drift and diffusion

The state X is the log return accumulated since the forecast origin, in units
of the volatility of the origin day. It follows

    dX = mu(tau, X, c, s) dtau + return_scale sigma(tau, X, c, s) exp(eta) dW

with tau the time since the origin, c the conditioning features of the origin
and s the regime, a Markov chain started from the regime probabilities of the
Markov-switching model and moved by its transition matrix. One network gives
the drift mu and the volatility level sigma of every regime. The volatility
of a day is sigma exp(eta), with eta ~ N(0, vol_scale^2) a daily shock, and
return_scale is the ratio of the diffusion to it. The SDE is discretised by
Euler-Maruyama with a daily step.

The path is observed through the range-based volatility v of each day and
through its daily increment:

    log v | s ~ N(log sigma, vol_scale^2)
    increment | v, s ~ N(mu, (return_scale v)^2)
"""
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus

from utils.features import CLIP
from utils.sde import euler_maruyama

MAX_DRIFT = 0.1


class RegimeSDE(nn.Module):
    """Drift and volatility network of every regime, with the likelihood and
    the simulator of the SDE"""

    def __init__(self, num_features, num_regimes, horizon, hidden):
        super().__init__()
        self.num_regimes, self.horizon = num_regimes, horizon
        self.max_state = CLIP * horizon ** 0.5
        self.net = nn.Sequential(
            nn.Linear(num_features + 2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * num_regimes))
        self.vol_log_scale = nn.Parameter(torch.zeros(()))
        self.return_log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, day, state, features):
        """Drift and volatility level (... x regimes) of every regime after
        a number of days, at the state (...) given the features"""
        # The state is bounded like the features, a simulated path leaving
        # the states the network is trained on
        state = state.clamp(-self.max_state, self.max_state)
        time = torch.full_like(state, day / self.horizon)
        inputs = torch.cat([time[..., None], state[..., None], features], -1)
        drift, scale = self.net(inputs).split(self.num_regimes, dim=-1)

        # The volatility increases with the regime
        log_vol = torch.cat([scale[..., :1], softplus(scale[..., 1:])],
                            dim=-1).cumsum(-1)

        return MAX_DRIFT * torch.tanh(drift), log_vol.exp()

    def log_likelihood(self, features, start_probs, transition, increments,
                       ranges):
        """Log-likelihood (batch) of the daily increments and log range-based
        volatilities (batch x days) of the discretised SDE, the regime path
        being integrated out by the forward algorithm"""
        state = torch.zeros_like(increments[:, 0])
        log_probs, total = start_probs.log(), 0.
        for day in range(increments.shape[1]):
            drift, level = self(day, state, features)
            log_vol = ranges[:, day, None]
            joint = (log_probs
                     + Normal(level.log(), self.vol_log_scale.exp())
                     .log_prob(log_vol)
                     + Normal(drift, (self.return_log_scale + log_vol).exp())
                     .log_prob(increments[:, day, None]))
            evidence = joint.logsumexp(-1)
            total = total + evidence
            log_probs = (joint[..., None] - evidence[:, None, None]
                         + transition.log()).logsumexp(1)
            state = state + increments[:, day]

        return total

    def simulate(self, features, start_probs, transition, paths, generator):
        """Simulated states (batch x paths x days) after each day"""
        def coefficients(day, state):
            # Every path starts from the same state
            state = state[:, :1] if day == 0 else state
            drift, level = self(
                day, state, features[:, None].expand(-1, state.shape[1], -1))
            return drift, self.return_log_scale.exp() * level

        return euler_maruyama(coefficients, start_probs, transition,
                              self.horizon, paths, generator,
                              self.vol_log_scale.exp())
