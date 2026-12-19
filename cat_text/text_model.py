from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


class TextTraitModel:
    def __init__(self, encoder, alpha: float = 1.0, alpha_scale: float = 10.0, folds: int = 5, seed: int = 0):
        self.encoder, self.alpha, self.alpha_scale, self.folds, self.seed = encoder, alpha, alpha_scale, folds, seed

    def fit(self, texts, theta, texts_cal=None, theta_cal=None):
        texts = list(texts); y = np.asarray(theta, float)
        self.encoder.fit(texts)
        X = self.encoder.encode(texts)
        oof = np.zeros_like(y)
        for tr, te in KFold(self.folds, shuffle=True, random_state=self.seed).split(y):
            oof[te] = Ridge(alpha=self.alpha).fit(X[tr], y[tr]).predict(X[te])
        self.mean = Ridge(alpha=self.alpha).fit(X, y)
        self.y_mean = float(y.mean())
        lr = np.log((y - oof) ** 2 + 1e-4)
        self.scale = Ridge(alpha=self.alpha_scale).fit(X, lr)
        self.c = 1.0; self.q90 = self.q95 = None
        if texts_cal is not None:
            mu, sd = self._raw(list(texts_cal))
            r = np.asarray(theta_cal, float) - mu
            self.c = float(np.sqrt(np.mean(r ** 2 / sd ** 2)))
            z = np.abs(r) / (self.c * sd)
            n = len(z)
            self.q90 = float(np.quantile(z, min(1, np.ceil(0.90 * (n + 1)) / n)))
            self.q95 = float(np.quantile(z, min(1, np.ceil(0.95 * (n + 1)) / n)))
        return self

    def _raw(self, texts):
        X = self.encoder.encode(texts)
        mu = self.mean.predict(X)
        sd = np.sqrt(np.exp(self.scale.predict(X)))
        return mu, np.maximum(sd, 1e-3)

    def predict(self, texts):
        mu, sd = self._raw(list(texts))
        return mu, sd * self.c
