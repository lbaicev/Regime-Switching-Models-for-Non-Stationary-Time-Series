"""
Two-regime Markov-switching model with time-varying transition probabilities,
estimated by Gibbs sampling for every stock at once

    y_t | s_t = k ~ N(mu_k, diag(sigma_k^2))
    P(s_{t+1} != k | s_t = k) = sigmoid(x_t' beta_k)

with y the two observed series of each stock (days x stocks x 2), its scaled
return and its log range-based volatility, s the regime, 0 calm and 1
turbulent, and x the covariates known on day t (days x stocks x covariates),
the first one constant. The priors, the same for both regimes, are mu_k ~
N(0, MEAN_SCALE^2), sigma_k^2 ~ InvGamma(VAR_SHAPE, VAR_SCALE), and for
beta_k a normal of mean INTERCEPT_MEAN and scale INTERCEPT_SCALE on the
intercept, and of mean 0 and scale SLOPE_SCALE on the slopes.

A regime path is a boolean array, true on the turbulent days, and a regime
probability is that of the turbulent regime.
"""
import numpy as np
from scipy.special import expit, log_expit

# Prior scales of the means of the two series
MEAN_SCALE = np.array([0.1, 1.])
VAR_SHAPE, VAR_SCALE = 2., 0.5
INTERCEPT_MEAN, INTERCEPT_SCALE, SLOPE_SCALE = -3., 1., 0.5
ACCEPTANCE = 0.3


def logits(beta, x):
    """Logits (days x stocks x 2) of leaving each regime after each day"""
    return np.einsum('nkd,tnd->tnk', beta, x, optimize=True)


def leave_probs(beta, x):
    """Probabilities (days x stocks x 2) of leaving each regime after each
    day"""
    return expit(logits(beta, x))


def predict(prob, leave):
    """Regime probability of the next day from that of a day"""
    return prob * (1. - leave[..., 1]) + (1. - prob) * leave[..., 0]


def transition_matrix(leave):
    """Transition matrices (..., 2, 2) of the leave probabilities"""
    stay = 1. - leave

    return np.stack([np.stack([stay[..., 0], leave[..., 0]], axis=-1),
                     np.stack([leave[..., 1], stay[..., 1]], axis=-1)],
                    axis=-2)


def forward_filter(y, leave, mu, sigma):
    """Regime probabilities (days x stocks) given the series through each
    day"""
    scaled = (y[:, :, None] - mu) / sigma
    log_density = (-0.5 * scaled ** 2 - np.log(sigma)).sum(-1)
    density = np.exp(log_density - log_density.max(-1, keepdims=True))
    calm, turbulent = density[..., 0], density[..., 1]
    filtered = np.empty(y.shape[:2])
    predicted = np.full(y.shape[1], 0.5)
    for t in range(len(y)):
        weight = predicted * turbulent[t]
        filtered[t] = weight / (weight + (1. - predicted) * calm[t])
        predicted = predict(filtered[t], leave[t])

    return filtered


def backward_sample(filtered, leave, rng):
    """A regime path (days x stocks) drawn given the series of every day"""
    prob, leave = filtered[:-1], leave[:-1]
    stayed, entered = prob * (1. - leave[..., 1]), (1. - prob) * leave[..., 0]
    left, remained = prob * leave[..., 1], (1. - prob) * (1. - leave[..., 0])
    before_turbulent = stayed / (stayed + entered)
    before_calm = left / (left + remained)

    uniform = rng.random(filtered.shape)
    regime = np.empty(filtered.shape, dtype=bool)
    regime[-1] = uniform[-1] < filtered[-1]
    for t in range(len(regime) - 2, -1, -1):
        regime[t] = uniform[t] < np.where(regime[t + 1], before_turbulent[t],
                                          before_calm[t])

    return regime


def sample_emissions(y, regime, sigma, rng):
    """Means and volatilities (stocks x 2 x 2) of the series in each regime
    given the path"""
    member = np.stack([~regime, regime], axis=-1)[..., None]
    count = np.broadcast_to(member.sum(0), sigma.shape)
    precision = MEAN_SCALE ** -2 + count / sigma ** 2
    mean = (y[:, :, None] * member).sum(0) / sigma ** 2 / precision
    mu = rng.normal(mean, precision ** -0.5)
    squares = ((y[:, :, None] - mu) ** 2 * member).sum(0)
    variance = ((VAR_SCALE + 0.5 * squares)
                / rng.gamma(VAR_SHAPE + 0.5 * count))

    return mu, np.sqrt(variance)


def transition_log_posterior(beta, x, regime):
    """Log posterior (stocks x 2) of the transition coefficients of each
    regime given the path, up to a constant"""
    logit = logits(beta, x[:-1])
    member = np.stack([~regime[:-1], regime[:-1]], axis=-1)
    left = (regime[1:] != regime[:-1])[..., None]
    log_likelihood = log_expit(np.where(left, logit, -logit))
    prior_mean = np.r_[INTERCEPT_MEAN, np.zeros(x.shape[-1] - 1)]
    prior_scale = np.r_[INTERCEPT_SCALE, np.full(x.shape[-1] - 1, SLOPE_SCALE)]
    log_prior = -0.5 * ((beta - prior_mean) / prior_scale) ** 2

    return (log_likelihood * member).sum(0) + log_prior.sum(-1)


def sample_transitions(beta, x, regime, step, rng):
    """Random-walk Metropolis update of the transition coefficients, and
    whether it was accepted for each stock and regime"""
    proposal = beta + step[..., None] * rng.standard_normal(beta.shape)
    log_ratio = (transition_log_posterior(proposal, x, regime)
                 - transition_log_posterior(beta, x, regime))
    accept = np.log(rng.random(log_ratio.shape)) < log_ratio

    return np.where(accept[..., None], proposal, beta), accept


def gibbs(y, x, sweeps, burn, rng, thin=10):
    """Posterior draws of mu, sigma (draws x stocks x 2 x 2) and beta (draws
    x stocks x 2 x covariates), one kept every thin of the sweeps that
    follow the burn-in"""
    stocks = y.shape[1]
    spread = y.std(0)[:, None]
    mu = y.mean(0)[:, None] + spread * np.array([[0., -0.5], [0., 0.5]])
    sigma = spread * np.array([[0.7], [1.5]])
    beta = np.zeros((stocks, 2, x.shape[-1]))
    beta[..., 0] = INTERCEPT_MEAN
    step = np.full((stocks, 2), 0.5)
    kept = {'mu': [], 'sigma': [], 'beta': []}

    for sweep in range(burn + sweeps):
        leave = leave_probs(beta, x)
        regime = backward_sample(forward_filter(y, leave, mu, sigma), leave,
                                 rng)
        mu, sigma = sample_emissions(y, regime, sigma, rng)
        beta, accept = sample_transitions(beta, x, regime, step, rng)

        # The regimes are labelled by increasing volatility of the returns
        swap = sigma[:, 0, 0] > sigma[:, 1, 0]
        for values in (mu, sigma, beta, step, accept):
            values[swap] = values[swap][:, ::-1]

        if sweep < burn:
            step *= np.exp((accept - ACCEPTANCE) / np.sqrt(sweep + 1.))
        elif (sweep - burn) % thin == 0:
            for name, values in zip(kept, (mu, sigma, beta)):
                kept[name].append(values.copy())

    return {name: np.stack(values) for name, values in kept.items()}
