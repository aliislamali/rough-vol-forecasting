"""A small LSTM written from scratch in numpy (forward pass, backpropagation
through time, Adam, early stopping).

One layer, many-to-one: the network reads a window of past (standardised) log
realized variances x_{t-W+1}, ..., x_t and outputs forecasts for several
horizons from its last hidden state. Per step, with [x, h] the concatenation of
the input and the previous hidden state:

    i = sigmoid([x, h] W_i + b_i)     input gate
    f = sigmoid([x, h] W_f + b_f)     forget gate (bias initialised to 1)
    o = sigmoid([x, h] W_o + b_o)     output gate
    g = tanh([x, h] W_g + b_g)        candidate cell
    c' = f * c + i * g,   h' = o * tanh(c')

and the output is yhat = h_W V + a. The loss is the mean squared error over the
batch and the horizons. ``LSTM.loss_and_grads`` is checked against finite
differences in the tests.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # numerically stable form of 1/(1+e^-z)


class LSTM:
    def __init__(self, n_in: int = 1, n_hidden: int = 16, n_out: int = 1, seed: int = 0):
        rng = np.random.default_rng(seed)
        n = n_hidden
        scale = 1.0 / np.sqrt(n_in + n)
        self.p = {
            "W": rng.uniform(-scale, scale, (n_in + n, 4 * n)),
            "b": np.zeros(4 * n),
            "V": rng.uniform(-1 / np.sqrt(n), 1 / np.sqrt(n), (n, n_out)),
            "a": np.zeros(n_out),
        }
        self.p["b"][n : 2 * n] = 1.0  # forget-gate bias: remember by default
        self.n = n

    # ----- forward / backward -------------------------------------------------
    def forward(self, X):
        """X: (B, T, n_in). Returns predictions (B, n_out) and a cache for backward."""
        B, T, _ = X.shape
        n, W, b = self.n, self.p["W"], self.p["b"]
        h = np.zeros((B, n))
        c = np.zeros((B, n))
        cache = []
        for t in range(T):
            xh = np.concatenate([X[:, t, :], h], axis=1)
            z = xh @ W + b
            i, f, o = _sigmoid(z[:, :n]), _sigmoid(z[:, n : 2 * n]), _sigmoid(z[:, 2 * n : 3 * n])
            g = np.tanh(z[:, 3 * n :])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            h_new = o * tc
            cache.append((xh, i, f, o, g, c, tc))
            h, c = h_new, c_new
        return h @ self.p["V"] + self.p["a"], (cache, h)

    def loss_and_grads(self, X, Y, mask=None):
        """Mean squared error and its gradient w.r.t. every parameter."""
        pred, (cache, hT) = self.forward(X)
        if mask is None:
            mask = np.ones_like(Y)
        cnt = mask.sum()
        err = (pred - Y) * mask
        loss = float(np.sum(err**2) / cnt)
        dpred = 2.0 * err / cnt
        n, W = self.n, self.p["W"]
        grads = {k: np.zeros_like(v) for k, v in self.p.items()}
        grads["V"] = hT.T @ dpred
        grads["a"] = dpred.sum(0)
        dh = dpred @ self.p["V"].T
        dc = np.zeros_like(dh)
        for xh, i, f, o, g, c_prev, tc in reversed(cache):
            do = dh * tc
            dc = dc + dh * o * (1 - tc**2)
            di, df, dg = dc * g, dc * c_prev, dc * i
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - g**2)], axis=1)
            grads["W"] += xh.T @ dz
            grads["b"] += dz.sum(0)
            dxh = dz @ W.T
            dh = dxh[:, -n:]
            dc = dc * f
        return loss, grads

    def predict(self, X, batch: int = 1024):
        return np.concatenate([self.forward(X[i : i + batch])[0] for i in range(0, len(X), batch)])

    # ----- training -------------------------------------------------------------
    def fit(self, X, Y, X_val, Y_val, epochs=40, batch=64, lr=3e-3, patience=6, clip=5.0, seed=0):
        """Adam with gradient-norm clipping; keeps the parameters with the best
        validation loss (early stopping)."""
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(v) for k, v in self.p.items()}
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        best = (np.inf, {k: w.copy() for k, w in self.p.items()})
        bad = 0
        self.history = []
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                j = idx[s : s + batch]
                _, g = self.loss_and_grads(X[j], Y[j])
                norm = np.sqrt(sum(np.sum(gi**2) for gi in g.values()))
                if norm > clip:
                    g = {k: gi * (clip / norm) for k, gi in g.items()}
                step += 1
                for k in self.p:
                    m[k] = b1 * m[k] + (1 - b1) * g[k]
                    v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
                    mh, vh = m[k] / (1 - b1**step), v[k] / (1 - b2**step)
                    self.p[k] -= lr * mh / (np.sqrt(vh) + eps)
            val = float(np.mean((self.predict(X_val) - Y_val) ** 2))
            self.history.append(val)
            if val < best[0] - 1e-6:
                best, bad = (val, {k: w.copy() for k, w in self.p.items()}), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        self.p = best[1]
        return self
