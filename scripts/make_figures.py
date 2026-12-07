"""Make every figure in the README (run the experiment first for the last three).

    python scripts/make_figures.py --results results
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from roughvol.hurst import averaged_variogram_shape, hurst_corrected, hurst_naive, variogram, zeta  # noqa: E402
from roughvol.models import har_features, ols, training_rows  # noqa: E402
from roughvol.rough import rough_weights  # noqa: E402
from roughvol.simulate import VolModel, simulate_market  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KIND_NAMES = {"rough": "Rough, H = 0.1", "ou": "Markov log-OU (H = 0.5)", "two_factor": "Two-factor Markov"}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2.0,
})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_paths(out):
    """One year of spot volatility and daily RV-based volatility for each market."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, kind in zip(axes, ("rough", "ou", "two_factor")):
        mk = simulate_market(VolModel(kind=kind), n_days=252, seed=4)
        d = np.arange(252)
        ann = np.sqrt(252) * 100
        ax.plot(d, ann * np.exp(mk.spot_logvar / 2), color=BLUE, lw=1.3, label="true spot volatility (at the close)")
        ax.plot(d, ann * np.sqrt(mk.rv), "o", ms=2.6, color=ORANGE, label="realized volatility sqrt(RV), 5-min returns")
        ax.set_title(KIND_NAMES[kind], loc="left")
        ax.set_ylabel("annualised vol, %")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    axes[-1].set_xlabel("trading day")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out, "paths.png")


def fig_variogram(out):
    """Variograms of the same rough market measured four ways, and zeta_q."""
    mk = simulate_market(VolModel(kind="rough"), n_days=2500, seed=0)
    lags = np.arange(1, 31)
    series = [
        ("spot log variance (unobservable)", mk.spot_logvar, BLUE),
        ("log IV (daily average, unobservable)", np.log(mk.iv), AQUA),
        ("log RV, 5-min returns", np.log(mk.rv), ORANGE),
        ("log RV, 30-min returns", np.log(mk.rv_coarse[6]), RED),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3))
    for name, y, c in series:
        m = variogram(y, lags)
        H = hurst_naive(y, lags).H
        ax.loglog(lags, m, "o", ms=3.5, color=c, label=f"{name}: naive H = {H:.2f}")
        fit = hurst_corrected(y, lags) if "RV" in name else None
        if fit is not None:
            ax.loglog(lags, fit.nu**2 * averaged_variogram_shape(lags, fit.H) + 2 * fit.noise_var, color=c, lw=1.2,
                      label=f"   corrected fit: H = {fit.H:.2f}")
    ax.set_xlabel("lag D (days)")
    ax.set_ylabel("m(2, D) = mean (y_{t+D} - y_t)^2")
    ax.set_title("One rough market (true H = 0.1), four ways of measuring it", loc="left")
    ax.legend(fontsize=7.6, loc="lower right")
    qs = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    for kind, c in (("rough", BLUE), ("ou", GREEN), ("two_factor", VIOLET)):
        m2 = simulate_market(VolModel(kind=kind), n_days=2500, seed=1)
        z = zeta(m2.spot_logvar, qs, lags)
        bx.plot(qs, z, "o-", color=c, label=f"{KIND_NAMES[kind]}: zeta_q / q = {np.mean(z / qs):.2f}")
    bx.plot(qs, 0.1 * qs, ":", color=INK2, lw=1.2, label="q H for H = 0.1")
    bx.plot(qs, 0.5 * qs, "--", color=INK2, lw=1.2, label="q H for H = 0.5")
    bx.set_xlabel("moment q")
    bx.set_ylabel("scaling exponent zeta_q (spot, lags 1-30)")
    bx.set_title("Straight lines: monofractal scaling, even for Markov models", loc="left")
    bx.legend(fontsize=7.6)
    fig.tight_layout()
    save(fig, out, "variogram.png")


def fig_hurst_bias(S, out):
    est = S["estimation"]
    Hs = sorted(float(k.split("|")[1]) for k in est if k.startswith("rough|"))
    cols = [("naive_spot", "naive, true spot variance", BLUE, "o-"),
            ("naive_rv_5min", "naive, RV 5-min", ORANGE, "s-"),
            ("naive_rv_30min", "naive, RV 30-min", RED, "^-"),
            ("corrected_rv_5min", "corrected, RV 5-min", GREEN, "D-"),
            ("corrected_rv_30min", "corrected, RV 30-min", AQUA, "v-")]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot([0, 0.75], [0, 0.75], color=INK2, lw=1, ls=":", label="estimate = truth")
    for key, name, c, st in cols:
        m = np.array([est[f"rough|{H}"][key][0] for H in Hs])
        s = np.array([est[f"rough|{H}"][key][1] for H in Hs])
        ax.errorbar(Hs, m, yerr=s, fmt=st, color=c, ms=4, lw=1.4, capsize=2, label=name)
    ax.set_xlabel("true H")
    ax.set_ylabel("estimated H (mean +- sd over seeds)")
    ax.set_title("Hurst estimates from realized variance", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "hurst_bias.png")


def fig_kernels(S, out):
    """Weight each model puts on y_{t-k} for the 1-day forecast."""
    mk = simulate_market(VolModel(kind="rough"), n_days=2500, seed=1000)
    y = np.log(mk.rv)
    rows = training_rows(len(y), 2499, 1, 21)
    f = ols(har_features(y)[rows], y[rows + 1])
    k = np.arange(100)
    har = np.zeros(100)
    har[0] += f.coef[0]
    har[:5] += f.coef[1] / 5
    har[:22] += f.coef[2] / 22
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    kk = np.arange(1, 501)
    ax.step(k + 1, np.cumsum(har), where="post", color=ORANGE, label="log-HAR, fitted")
    coef = S.get("H_paths", {}).get("rough", {}).get("ridge_coef_example")
    if coef is not None:
        ax.plot(k + 1, np.cumsum(np.array(coef["1"])), color=INK2, lw=1.2, label="ridge on 100 lags, fitted")
    for H, col in ((0.1, BLUE), (0.3, AQUA), (0.45, VIOLET)):
        ax.plot(kk, np.cumsum(rough_weights(H, 1.0, 500)), color=col, label=f"rough kernel, H = {H}")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("k: number of most recent days")
    ax.set_ylabel("cumulative weight on the last k days of log RV")
    ax.set_title("HAR is a three-step approximation of a power-law kernel", loc="left")
    note = "the rest of the weight goes to the intercept (HAR, ridge)\nor to days beyond 500 (rough, renormalised)"
    ax.text(1.05, 0.04, note,
            fontsize=7.5, color=INK2)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    save(fig, out, "kernels.png")


def fig_forecast(S, out):
    kinds = [k for k in ("rough", "ou", "two_factor") if k in S["forecast"]]
    models = [m for m in ("HAR", "GARCH(1,1)", "Rough (naive H)", "Rough (corrected H)", "Rough (fitted H)",
                          "Rough (true H)", "Ridge (100 lags)", "LSTM")]
    cols = {1: BLUE, 5: ORANGE, 20: AQUA}
    fig, axes = plt.subplots(1, len(kinds), figsize=(12, 4.6), sharey=True)
    y = np.arange(len(models))
    for ax, kind in zip(np.atleast_1d(axes), kinds):
        d = S["forecast"][kind]
        for i, h in enumerate((1, 5, 20)):
            for yy, m in zip(y + (i - 1) * 0.27, models):
                if f"{m}|{h}" not in d:
                    if i == 1:
                        ax.text(1.01, yy, "not applicable (H = 1/2)", va="center", fontsize=7, color=INK2)
                    continue
                vv = d[f"{m}|{h}"]["ratio_qlike_iv"][0]
                ax.barh(yy, min(vv, 1.5) - 1, left=1, height=0.26, color=cols[h],
                        label=f"h = {h} days" if m == "HAR" else None)
                if vv > 1.5:
                    ax.text(1.49, yy, f"{vv:.1f}", va="center", ha="right", fontsize=6.5, color="white")
        ax.axvline(1, color=INK, lw=1)
        ax.set_yticks(y, models)
        ax.set_xlim(0.9, 1.5)
        ax.invert_yaxis()
        ax.set_title(KIND_NAMES[kind], loc="left")
        ax.set_xlabel("QLIKE vs true IV, relative to log-HAR")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, out, "forecast.png")


def fig_short_history(S, out):
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    style = {"rough": (BLUE, "o-"), "ou": (GREEN, "s-"), "two_factor": (VIOLET, "^-")}
    for kind, d in S["short_history"].items():
        Ws = sorted(int(w) for w in d)
        for m, ls in (("Rough (corrected H)", "-"), ("Rough (H = 0.1 prior)", "--")):
            v = [d[str(W)][m][0] for W in Ws]
            c, st = style[kind]
            ax.plot(Ws, v, st[:-1] + ls, color=c, ms=4, lw=1.5,
                    label=f"{KIND_NAMES[kind]}: {m.replace('Rough ', 'rough ')}")
    ax.axhline(1, color=INK, lw=1)
    ax.set_xscale("log")
    ax.set_xticks(Ws, [str(W) for W in Ws])
    ax.minorticks_off()
    ax.set_xlabel("days of history the models may use (W)")
    ax.set_ylabel("MSE of log RV, 1 day ahead, relative to log-HAR")
    ax.set_title("With little data, one parameter beats four", loc="left")
    ax.legend(fontsize=7.4)
    fig.tight_layout()
    save(fig, out, "short_history.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    out = os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    fig_paths(out)
    fig_variogram(out)
    path = os.path.join(a.results, "summary.json")
    if os.path.exists(path):
        with open(path) as fh:
            S = json.load(fh)
        fig_hurst_bias(S, out)
        fig_kernels(S, out)
        fig_forecast(S, out)
        fig_short_history(S, out)


if __name__ == "__main__":
    main()
