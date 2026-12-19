from __future__ import annotations
import numpy as np
from cat_engine import CATSession


def text_prior_session(bank, mu: float, sigma: float, sigma_floor: float = 0.3, **settings) -> CATSession:
    return CATSession(bank, prior_mean=float(mu), prior_sd=float(max(sigma, sigma_floor)), **settings)


def discordance(theta_hat, se, mu, sigma):
    theta_hat, se, mu, sigma = map(lambda a: np.asarray(a, float), (theta_hat, se, mu, sigma))
    return (theta_hat - mu) / np.sqrt(se ** 2 + sigma ** 2)


def items_equivalent(sigma, prior_sd: float, mean_item_info: float):
    sigma = np.asarray(sigma, float)
    return np.maximum(1 / sigma ** 2 - 1 / prior_sd ** 2, 0) / mean_item_info
