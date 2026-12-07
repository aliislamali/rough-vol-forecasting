"""Run the three studies over many simulated markets and write results/.

    python -m roughvol.experiment --seeds 20 --out results

1. Estimation: how well do Hurst estimators recover a known H, from the true
   spot variance, from RV on 5-minute returns and from RV on 30-minute returns?
2. Forecasting: walk-forward forecasts of RV 1, 5 and 20 days ahead with every
   model, on a rough market (H = 0.1) and two Markov (non-rough) controls.
3. Short history: the same forecasts when each model may only see the last W
   days of data, to measure the value of parsimony.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .evaluate import diebold_mariano, mse, qlike
from .forecast import HORIZONS, walk_forward
from .hurst import hurst_corrected, hurst_naive, zeta
from .models import har_features, ols
from .rough import rough_predict
from .simulate import VolModel, simulate_market

KINDS = ("rough", "ou", "two_factor")
H_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
QS = (0.5, 1.0, 1.5, 2.0, 3.0)
WINDOWS = (60, 125, 250, 500, 1000)
BASE = "log-HAR"


def _limit_threads():
    from threadpoolctl import threadpool_limits

    return threadpool_limits(1)


# ---------------------------------------------------------------- 1. estimation
def estimation_task(args):
    kind, H, seed, n_days = args
    with _limit_threads():
        mk = simulate_market(VolModel(kind=kind, H=H), n_days=n_days, seed=seed)
        series = {"spot": mk.spot_logvar, "rv_5min": np.log(mk.rv), "rv_30min": np.log(mk.rv_coarse[6])}
        out = {"kind": kind, "H": H, "seed": seed}
        for name, y in series.items():
            out[f"naive_{name}"] = hurst_naive(y).H
            if name != "spot":
                out[f"corrected_{name}"] = hurst_corrected(y).H
        out["zeta_rv_5min"] = zeta(np.log(mk.rv), QS).tolist()
        out["zeta_spot"] = zeta(mk.spot_logvar, QS).tolist()
    return out


# ---------------------------------------------------------------- 2. forecasting
def forecast_task(args):
    kind, seed, n_days, start, refit_every, lstm_every = args
    with _limit_threads():
        mk = simulate_market(VolModel(kind=kind), n_days=n_days, seed=seed)
        F, info = walk_forward(mk, start=start, refit_every=refit_every, lstm_every=lstm_every, seed=seed)
    n = len(mk.rv)
    res = {"kind": kind, "seed": seed, "H_naive": info["H_naive"], "H_corrected": info["H_corrected"],
           "H_fitted": {str(h): v for h, v in info["H_fitted"].items()}, "loss": {}}
    if seed % 1000 == 0:  # keep the learned ridge coefficients of the first seed for the figures
        res["ridge_coef"] = {str(h): c.tolist() for h, c in info["ridge_coef"].items()}
    for h in HORIZONS:
        t = np.arange(start, n - h)
        rv, iv = mk.rv[t + h], mk.iv[t + h]
        base = {"qlike_rv": qlike(rv, F[BASE][h][t]), "qlike_iv": qlike(iv, F[BASE][h][t]),
                "mse_rv": mse(rv, F[BASE][h][t]), "mse_iv": mse(iv, F[BASE][h][t])}
        for m in F:
            f = F[m][h][t]
            assert np.all(np.isfinite(f)) and np.all(f > 0), (m, h)
            L = {"qlike_rv": qlike(rv, f), "qlike_iv": qlike(iv, f), "mse_rv": mse(rv, f), "mse_iv": mse(iv, f)}
            row = {k: float(np.mean(v)) for k, v in L.items()}
            row.update({f"ratio_{k}": float(np.mean(v) / np.mean(base[k])) for k, v in L.items()})
            if m != BASE:
                row["dm_qlike_rv"] = diebold_mariano(L["qlike_rv"], base["qlike_rv"], h)[0]
                row["dm_qlike_iv"] = diebold_mariano(L["qlike_iv"], base["qlike_iv"], h)[0]
            res["loss"][f"{m}|{h}"] = row
    return res


# ---------------------------------------------------------------- 3. short history
def short_history_task(args):
    kind, seed, n_days, start, step = args
    with _limit_threads():
        mk = simulate_market(VolModel(kind=kind), n_days=n_days, seed=seed)
        y = np.log(mk.rv)
        n = len(y)
        h = 1
        out = {"kind": kind, "seed": seed}
        for W in [w for w in WINDOWS if w <= start]:
            err = {"log-HAR": [], "Rough (corrected H)": [], "Rough (H = 0.1 prior)": []}
            for T in range(start, n - h - step, step):
                yw = y[T - W + 1 : T + 1 + step + h]       # the model's whole world: W days of history
                Tw = W - 1                                 # index of day T inside yw
                te = np.arange(Tw, Tw + step)
                X = har_features(yw)
                rows = np.arange(21, Tw - h + 1)
                f = ols(X[rows], yw[rows + h])
                err["log-HAR"].append((f.predict(X[te]) - yw[te + h]) ** 2)
                Hc = float(np.clip(hurst_corrected(yw[: Tw + 1], lags=np.arange(1, min(30, W // 3) + 1)).H, 0.01, 0.49))
                for name, H in (("Rough (corrected H)", Hc), ("Rough (H = 0.1 prior)", 0.1)):
                    p = rough_predict(yw, H, h, n_lags=min(500, W))
                    err[name].append((p[te] - yw[te + h]) ** 2)
            out[W] = {k: float(np.mean(np.concatenate(v))) for k, v in err.items()}
    return out


# ---------------------------------------------------------------- summary
def _ms(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)), float(np.std(x))


def summarise(est, fc, sh):
    S = {"estimation": {}, "zeta": {}, "forecast": {}, "H_paths": {}, "short_history": {}, "ranking_agreement": {}}
    cols = ["naive_spot", "naive_rv_5min", "corrected_rv_5min", "naive_rv_30min", "corrected_rv_30min"]
    for kind in KINDS:
        Hs = H_GRID if kind == "rough" else (0.5,)
        for H in Hs:
            rows = [r for r in est if r["kind"] == kind and (kind != "rough" or r["H"] == H)]
            if rows:
                key = f"{kind}|{H}" if kind == "rough" else kind
                S["estimation"][key] = {c: _ms([r[c] for r in rows]) for c in cols}
        rows = [r for r in est if r["kind"] == kind and (kind != "rough" or r["H"] == 0.1)]
        if rows:
            S["zeta"][kind] = {"rv_5min": np.mean([r["zeta_rv_5min"] for r in rows], 0).tolist(),
                               "spot": np.mean([r["zeta_spot"] for r in rows], 0).tolist()}
    for kind in KINDS:
        rows = [r for r in fc if r["kind"] == kind]
        if not rows:
            continue
        S["H_paths"][kind] = {"naive": _ms([np.mean(r["H_naive"]) for r in rows]),
                              "corrected": _ms([np.mean(r["H_corrected"]) for r in rows])}
        for h in HORIZONS:
            S["H_paths"][kind][f"fitted_h{h}"] = _ms([np.mean(r["H_fitted"][str(h)]) for r in rows])
        coef = [r["ridge_coef"] for r in rows if "ridge_coef" in r]
        if coef:
            S["H_paths"][kind]["ridge_coef_example"] = coef[0]
        keys = rows[0]["loss"].keys()
        S["forecast"][kind] = {}
        agree, total = 0, 0
        for k in keys:
            vals = [r["loss"][k] for r in rows]
            d = {m: _ms([v[m] for v in vals]) for m in vals[0] if m.startswith("ratio_")}
            if "dm_qlike_rv" in vals[0]:
                d["dm_better"] = int(sum(v["dm_qlike_rv"] < -1.96 for v in vals))
                d["dm_worse"] = int(sum(v["dm_qlike_rv"] > 1.96 for v in vals))
            d["n"] = len(vals)
            S["forecast"][kind][k] = d
        # does ranking models by loss on noisy RV agree with ranking by loss on true IV?
        for r in rows:
            for h in HORIZONS:
                ms = [k for k in r["loss"] if k.endswith(f"|{h}")]
                for i in range(len(ms)):
                    for j in range(i + 1, len(ms)):
                        a, b = r["loss"][ms[i]], r["loss"][ms[j]]
                        for L in ("qlike", "mse"):
                            total += 1
                            agree += (a[f"{L}_rv"] < b[f"{L}_rv"]) == (a[f"{L}_iv"] < b[f"{L}_iv"])
        S["ranking_agreement"][kind] = agree / max(total, 1)
    for kind in KINDS:
        rows = [r for r in sh if r["kind"] == kind]
        if rows:
            S["short_history"][kind] = {
                str(W): {m: _ms([r[W][m] / r[W]["log-HAR"] for r in rows]) for m in rows[0][W]}
                for W in WINDOWS if W in rows[0]
            }
    return S


NAMES = {"rough": "Rough (H = 0.1)", "ou": "Markov log-OU (H = 0.5)", "two_factor": "Two-factor Markov"}


def to_markdown(S) -> str:
    L = ["# Results", ""]
    L += ["## 1. Hurst estimates (mean +- sd over seeds)", "",
          "| Market | true H | naive, spot | naive, RV 5-min | corrected, RV 5-min | naive, RV 30-min "
          "| corrected, RV 30-min |",
          "|---|---|---|---|---|---|---|"]
    for key, d in S["estimation"].items():
        kind, H = (key.split("|") + ["0.5"])[:2]
        cells = " | ".join(f"{d[c][0]:.3f} +- {d[c][1]:.3f}" for c in
                           ["naive_spot", "naive_rv_5min", "corrected_rv_5min", "naive_rv_30min", "corrected_rv_30min"])
        L.append(f"| {NAMES[kind]} | {float(H):.2f} | {cells} |")
    L += ["", "Scaling exponents zeta_q (slope of log m(q, D) on log D), q = " + ", ".join(map(str, QS)) + ":", ""]
    for kind, d in S["zeta"].items():
        L.append(f"- {NAMES[kind]}: spot " + ", ".join(f"{z:.3f}" for z in d["spot"])
                 + "; RV 5-min " + ", ".join(f"{z:.3f}" for z in d["rv_5min"]))
    L += ["", "## 2. Walk-forward forecasts", "",
          f"Loss ratio to {BASE} (below 1 = better), mean +- sd over seeds. 'DM +/-' = seeds where the model is "
          f"significantly better/worse than {BASE} at 5% (Diebold-Mariano on QLIKE vs RV).", ""]
    for kind, d in S["forecast"].items():
        hp = S["H_paths"][kind]
        L += [f"### {NAMES[kind]}", "",
              f"Estimated H in the walk-forward (average over refits): naive {hp['naive'][0]:.3f} +- {hp['naive'][1]:.3f}, "
              f"corrected {hp['corrected'][0]:.3f} +- {hp['corrected'][1]:.3f}; H that forecasts best: "
              + ", ".join(f"h = {h}: {hp[f'fitted_h{h}'][0]:.3f}" for h in HORIZONS) + ". "
              f"Ranking agreement RV vs IV: {100 * S['ranking_agreement'][kind]:.1f}% of model pairs.", "",
              "| h | Model | QLIKE vs RV | QLIKE vs IV | MSE vs RV | MSE vs IV | DM +/- |", "|---|---|---|---|---|---|---|"]
        for k, v in d.items():
            m, h = k.split("|")
            dm = f"{v['dm_better']}/{v['dm_worse']}" if "dm_better" in v else "base"
            L.append(f"| {h} | {m} | " + " | ".join(
                f"{v[c][0]:.3f} +- {v[c][1]:.3f}"
                for c in ["ratio_qlike_rv", "ratio_qlike_iv", "ratio_mse_rv", "ratio_mse_iv"])
                + f" | {dm} |")
        L.append("")
    L += ["## 3. Short history (h = 1, MSE of log RV relative to log-HAR on the same window)", "",
          "| Market | Model | " + " | ".join(f"W = {W}" for W in WINDOWS) + " |", "|---|---|" + "---|" * len(WINDOWS)]
    for kind, d in S["short_history"].items():
        for m in d[str(WINDOWS[0])]:
            L.append(f"| {NAMES[kind]} | {m} | " + " | ".join(
                f"{d[str(W)][m][0]:.3f} +- {d[str(W)][m][1]:.3f}" if str(W) in d else "-" for W in WINDOWS) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-days", type=int, default=2500)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--refit-every", type=int, default=50)
    ap.add_argument("--lstm-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    seeds = range(a.seeds)
    est_jobs = [("rough", H, s, a.n_days) for H in H_GRID for s in seeds]
    est_jobs += [(k, 0.1, s, a.n_days) for k in ("ou", "two_factor") for s in seeds]
    fc_jobs = [(k, 1000 + s, a.n_days, a.start, a.refit_every, a.lstm_every) for k in KINDS for s in seeds]
    sh_jobs = [(k, 2000 + s, a.n_days, a.start, 25) for k in KINDS for s in seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        fc_f = [ex.submit(forecast_task, j) for j in fc_jobs]     # slowest first
        est = list(ex.map(estimation_task, est_jobs))
        sh = list(ex.map(short_history_task, sh_jobs))
        fc = [f.result() for f in fc_f]
    S = summarise(est, fc, sh)
    S["config"] = vars(a)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(S, fh, indent=1)
    with open(os.path.join(a.out, "summary.md"), "w") as fh:
        fh.write(to_markdown(S))
    print(to_markdown(S))


if __name__ == "__main__":
    main()
