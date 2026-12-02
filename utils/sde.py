"""
Euler-Maruyama simulation of a regime-switching SDE with a daily step

The regime of the first day is drawn from start probabilities (batch x
regimes) and then follows transition matrices (batch x regimes x regimes).
The diffusion of each day is multiplied by a lognormal shock of log scale
vol_scale. The random numbers of a path are common to the batch, and each
path has a mirror image with the opposite Brownian increments, so that the
Monte Carlo error is the same symmetric one for every element of the batch.
"""
import torch


def sample_regimes(probs, uniform):
    """Regimes drawn from probabilities (..., regimes) with uniforms (...)"""
    return (uniform.unsqueeze(-1) > probs.cumsum(-1)[..., :-1]).sum(-1)


@torch.no_grad()
def euler_maruyama(coefficients, start_probs, transition, horizon, paths,
                   generator, vol_scale=0.):
    """States (batch x paths x days) after each day of paths started at
    zero, coefficients(day, state) giving the drift and the diffusion of
    every regime, broadcastable to (batch x paths x regimes)"""
    def draw(sampler):
        """A sample for half of the paths, repeated for their mirrors"""
        return sampler((1, paths // 2), generator=generator).repeat(1, 2)

    mirror = torch.cat([torch.ones(paths // 2), -torch.ones(paths // 2)])
    state = torch.zeros(len(start_probs), paths)
    regime = sample_regimes(start_probs.unsqueeze(1), draw(torch.rand))
    states = []
    for day in range(horizon):
        if day > 0:
            rows = regime.unsqueeze(-1).expand(-1, -1, transition.shape[-1])
            regime = sample_regimes(transition.gather(1, rows),
                                    draw(torch.rand))
        drift, diffusion = (
            torch.take_along_dim(c, regime.unsqueeze(-1), -1).squeeze(-1)
            for c in coefficients(day, state))
        shock = (vol_scale * draw(torch.randn)).exp()
        state = state + drift + diffusion * shock * mirror * draw(torch.randn)
        states.append(state)

    return torch.stack(states, dim=-1)
