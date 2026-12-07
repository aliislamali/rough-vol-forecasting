# rough-vol-forecasting

[![CI](https://github.com/aliislamali/rough-vol-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/aliislamali/rough-vol-forecasting/actions/workflows/ci.yml)

**Is volatility rough, and does it help to forecast it that way?** This repository
builds the "rough volatility" story from first principles: fractional Brownian
motion and two exact samplers, the variogram estimator of the Hurst exponent `H`,
the two biases that hit it when you measure volatility with realized variance
(and a fit that removes them), and the rough forecasting formula of Gatheral,
Jaisson and Rosenbaum. The rough forecast is then run walk-forward against HAR,
GARCH, ridge regression on 100 lags and a small LSTM. Everything is written from
scratch in numpy/scipy and cross-checked against `arch`, `statsmodels`,
`scikit-learn` and exact Gaussian conditioning. It all runs on simulated markets
where the true volatility and the true `H` are known: one rough market (`H = 0.1`)
and two Markov markets that are *not* rough, as controls.

![One year of each simulated market](results/figures/paths.png)

## Headline results

20 simulated markets of each kind, 10 years of daily data each, built from
5-minute returns.

**Measuring roughness** (true `H = 0.1`; [section 5](#5-two-biases-noise-and-averaging)):

| Estimator, data | Estimated H (mean +- sd) |
|---|---|
| Log-log variogram slope, true spot variance (not observable) | 0.097 +- 0.010 |
| Same, log realized variance from 5-minute returns | **0.171** +- 0.015 |
| Same, log realized variance from 30-minute returns | 0.088 +- 0.011 |
| Corrected fit (averaging + noise), 5-minute RV | **0.096** +- 0.054 |

**Forecasting** (QLIKE loss against the true integrated variance, relative to log-HAR,
below 1 = better; [section 9](#9-results-who-forecasts-best)):

| Model | Rough market, h = 1 / 5 / 20 days | Markov log-OU market, h = 1 / 5 / 20 |
|---|---|---|
| HAR on RV levels | 1.033 / 1.035 / 1.033 | 1.106 / 1.138 / 1.056 |
| GARCH(1,1) (daily returns only) | 2.548 / 1.440 / 1.134 | 5.718 / 2.051 / 1.166 |
| Rough, H from the corrected fit | 1.002 / 0.996 / 1.005 | 1.070 / 1.049 / 1.186 |
| Rough, true H | 0.994 / 0.989 / 1.000 | not applicable |
| Ridge on 100 lags | 1.062 / 1.066 / 1.100 | 1.056 / 1.068 / 1.109 |
| LSTM (numpy, from scratch) | 1.064 / 1.088 / 1.103 | 1.118 / 1.198 / 1.201 |

What the numbers say:

1. **A naive `H` from realized variance is wrong, and can be right for the wrong
   reason.** Daily averaging makes volatility look smoother (0.171 instead of 0.10);
   measurement noise makes it look rougher. With 30-minute returns the two cancel
   and the naive estimate looks spot on (0.088). Fitting both effects explicitly
   gets 0.096 on average, at the price of a noisier estimate.
2. **"Looks rough" does not mean "is rough".** A two-factor Markov model, with no
   roughness at all, gives `H` between 0.04 and 0.18 with every estimator, and the
   same straight-line multi-moment scaling as true rough volatility.
3. **Knowing the truth buys about 1%.** On the rough market, the rough forecast
   with the true `H` beats log-HAR by 0.6% and 1.1% in QLIKE at 1 and 5 days and ties
   at 20 days; the difference is significant in at most 3 of 20 markets. HAR is already a three-step approximation of the rough kernel
   ([figure](#hars-hidden-kernel)). On the Markov market the rough forecast is 19%
   worse than log-HAR at 20 days because it ignores mean reversion.
4. **More flexible is worse here.** Ridge on 100 lags and the LSTM both lose 5-20%
   to log-HAR in every market: ten years of daily data is not much. GARCH, which sees
   only daily returns, loses by a factor of 2.5 at one day.
5. **The real advantage of the rough forecast is parsimony.** With only 60 days of
   history, its one parameter gives half the error of HAR's four
   ([section 10](#10-short-histories-the-value-of-one-parameter)), but it does just
   as well on the Markov markets, so this is not evidence of roughness either.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                                   # 95 tests, ~15 seconds
python -m roughvol.experiment --seeds 20    # ~15 minutes on 4 cores -> results/summary.{md,json}
python scripts/make_figures.py              # figures in results/figures
```

```python
import numpy as np
from roughvol import VolModel, simulate_market, hurst_naive, hurst_corrected, rough_predict

mk = simulate_market(VolModel(kind="rough", H=0.1), n_days=2500, seed=0)
y = np.log(mk.rv)                       # daily log realized variance
hurst_naive(y).H                        # ~0.17: biased
hurst_corrected(y).H                    # ~0.1
yhat = rough_predict(y, H=0.1, D=1)     # yhat[t] forecasts y[t+1] from y[0..t]
```

## Layout

```
src/roughvol/
  fbm.py         fGn autocovariance, Cholesky and Davies-Harte samplers, fBm
  simulate.py    rough (fractional OU), Markov log-OU and two-factor markets; IV, RV, returns
  hurst.py       variogram, naive log-log H, zeta_q, averaged-variogram shape, corrected fit
  rough.py       rough forecast kernel, daily weights, conditional variance constant c_H
  models.py      HAR features, OLS, ridge (SVD) with time-ordered validation
  garch.py       GARCH(1,1) QMLE, variance recursion, h-step forecasts
  lstm.py        LSTM with backpropagation through time, Adam, early stopping
  forecast.py    walk-forward engine for all models
  evaluate.py    QLIKE, MSE, Newey-West variance, Diebold-Mariano test
  experiment.py  the three studies -> results/summary.{json,md}
tests/           95 tests
scripts/make_figures.py
```

---

## 1. What we want to forecast, and what we can see

Write the log price as `dp_t = sigma_t dW_t`. The variance of tomorrow's return,
given the volatility path, is the **integrated variance** of the day,

    IV_t = int_{day t} sigma_s^2 ds.

`IV_t` is what option traders, risk managers and position-sizing rules care about.
It is not observable. What we can compute is the **realized variance**, the sum of
squared intraday returns: with `M` returns `r_{t,1}, ..., r_{t,M}`,

    RV_t = sum_i r_{t,i}^2.

If `r_{t,i} = sqrt(v_i dt) z_i` with `z_i` independent standard normals, then
`E[RV_t | IV_t] = IV_t` (each `E[r_i^2] = v_i dt`), so RV is unbiased. But it is
noisy: with constant intraday variance `RV_t / IV_t ~ chi^2_M / M`, whose variance is
`2/M`, and by the delta method `Var(log RV_t - log IV_t) ~ 2/M`. For 78 five-minute
returns that is a standard deviation of 16% on every daily number. The tests check
both facts on the simulated data.

Two things follow. Whatever we learn about `sigma` from RV is blurred by this noise.
And when we score forecasts against RV instead of IV, we need loss functions that
rank forecasts the same way with a noisy target ([section 8](#8-walk-forward-protocol-and-loss-functions)).

## 2. Fractional Brownian motion

Fractional Brownian motion `W^H` with Hurst exponent `0 < H < 1` is the Gaussian
process with `W^H_0 = 0`, mean zero and

    E[W^H_t W^H_s] = (|t|^{2H} + |s|^{2H} - |t - s|^{2H}) / 2.

Three properties matter here:

* **Stationary increments with power-law variance:** `E[(W^H_{t+D} - W^H_t)^2] = D^{2H}`.
  For `H = 1/2` that is `D`, ordinary Brownian motion.
* **Self-similarity:** `W^H_{ct}` has the same law as `c^H W^H_t`. Zooming in by a
  factor `c` shrinks moves by `c^H`. Small `H` means moves shrink slowly when you zoom
  in, so the path is jagged at every scale: *rough*.
* **Correlated increments:** unit-step increments (fractional Gaussian noise, fGn)
  have autocovariance `gamma(k) = (|k+1|^{2H} - 2|k|^{2H} + |k-1|^{2H}) / 2`, which is
  negative for `H < 1/2` (a rise tends to be followed by a fall) and decays like
  `H(2H-1) k^{2H-2}`.

**Simulation.** Two exact samplers in `fbm.py`:

* *Cholesky:* build the `n x n` Toeplitz covariance of fGn, factor `Sigma = L L^T`,
  return `L z`. Obviously correct, `O(n^3)`, used as the reference.
* *Davies-Harte:* embed the Toeplitz matrix in a `2n x 2n` circulant matrix (first row
  `gamma(0..n), gamma(n-1..1)`). Circulant matrices are diagonalised by the discrete
  Fourier transform, with eigenvalues `lambda = FFT(first row)`. If all `lambda >= 0`
  (true for fGn for every `H`), then `Y = FFT(sqrt(lambda / 2n) (z1 + i z2))` has
  `Re(Y)` with exactly the right covariance, in `O(n log n)`. The test builds the
  linear map from the normals to the output column by column and checks its covariance
  equals the Toeplitz matrix to `1e-12`. This is a proof by computation, not a Monte
  Carlo check.

## 3. Three simulated markets

Time is in trading days, each split into 78 five-minute steps. Log-volatility
`X_t = log sigma_t` follows one of three models, with similar long-run spread (a
standard deviation of about 0.4 in `log sigma`) and the same median level (1% a day,
16% a year):

* **Rough:** a fractional Ornstein-Uhlenbeck process, `dX = -alpha (X - m) dt + nu dW^H`,
  with `H = 0.1`, `nu = 0.3` per day^H and very slow mean reversion (`1/alpha` = 500 days).
  This is the RFSV model of Gatheral, Jaisson and Rosenbaum. On scales from days to
  months it behaves like `nu W^H`. Stationary variance `nu^2 Gamma(1+2H) / (2 alpha^{2H})`,
  checked in the tests.
* **Markov log-OU:** the same with Brownian motion (`H = 1/2`), half-life 23 days. Not rough.
* **Two-factor Markov:** the sum of a fast OU (half-life 1.4 days) and a slow OU (69 days).
  Each piece is an ordinary Markov process, but the mix of two time scales is the
  standard way to *mimic* roughness without it.

Spot variance `v = exp(2X)` drives 78 intraday returns a day, from which we compute
`IV_t`, `RV_t` (also from 30-minute returns), the daily return and the spot log
variance at the close. The figure at the top shows one year of each market. The rough
path is visibly more jagged, and RV scatters around the truth.

## 4. Measuring roughness: the variogram

If `y_t = log sigma_t^2` behaves like `nu_y W^H_t` (with `nu_y = 2 nu`), then for any
moment `q > 0`

    m(q, D) := E|y_{t+D} - y_t|^q = K_q nu_y^q D^{qH},     K_q = E|Z|^q, Z ~ N(0,1).

Take logs: `log m(q, D) = const + qH log D`, a straight line in `log D` with slope
`zeta_q = qH`. The estimator of Gatheral, Jaisson and Rosenbaum is just that:
compute the sample `m(q, D)` for lags `D = 1..30` days, regress `log m` on `log D`,
and divide the slope by `q`. Doing it for several `q` and checking that `zeta_q` is a
straight line through 0 ("monofractal scaling") is a consistency check of the model.
On clean fBm the tests recover `H` to within 0.02 for `H = 0.1, 0.3, 0.7`.

![Variograms of one rough market measured four ways, and zeta_q for each market](results/figures/variogram.png)

On the true spot variance (blue, left) the line is straight with slope `2H = 0.19`:
naive `H = 0.09`. But the spot variance is not observable. On the right, `zeta_q / q`
is constant in `q` for all three markets, including the two Markov ones: linear
scaling is necessary for fBm but not sufficient.

## 5. Two biases: noise and averaging

Realized variance differs from spot variance in two ways, and both act as an almost
constant vertical shift of the variogram at lags `D >= 1`.

**Noise shifts it up.** `y_t = log RV_t = log IV_t + e_t` with independent `e_t`. Then

    E(y_{t+D} - y_t)^2 = E(log IV_{t+D} - log IV_t)^2 + 2 Var(e)

for every `D >= 1`. A positive constant flattens the log-log line at small `D`, so the
naive slope is too small and volatility **looks rougher** than it is.

**Averaging shifts it down.** `IV_t` averages spot variance over a day, so `log IV`
is close to the daily average of `y` (exactly so to first order; the variograms agree
to 3 decimals in the simulation). For `Y = nu W^H` and its daily averages
`Ybar_t = int_0^1 Y_{t+s} ds`, expand the square and integrate the variogram:

    E(Ybar_{t+D} - Ybar_t)^2 = nu^2 g_H(D),
    g_H(D) = [(D+1)^{2H+2} - 2 D^{2H+2} + (D-1)^{2H+2} - 2] / ((2H+1)(2H+2)).

(Use `E(A - B)^2 = E∫∫(Y_a - Y_b)^2 - E∫∫(Y_a - Y_a')^2 / 2 - E∫∫(Y_b - Y_b')^2 / 2`,
where each double integral is over a unit square and `E(Y_a - Y_b)^2 = nu^2 |a - b|^{2H}`.)
For `H = 1/2` this is `D - 1/3`, the textbook result for averaged Brownian motion.
For large `D`, `g_H(D) = D^{2H} - 2/((2H+1)(2H+2)) + ...`: averaging removes the
within-day variation, a constant `0.76 nu^2` for `H = 0.1`. A negative constant
steepens the line, so volatility **looks smoother** than it is. The tests check
`g_H` against the closed forms and a Monte Carlo of averaged fBm.

**The corrected estimator** (`hurst_corrected`) fits the whole curve,

    m(2, D) = nu^2 g_H(D) + 2 s^2,      s^2 >= 0,

by least squares on the log scale (the same lag weighting as the naive fit), over
`(H, nu, s^2)` with several starting points. It recovers `H` from noisy daily averages
of fBm in the tests, and on the simulated markets:

![Estimated vs true H](results/figures/hurst_bias.png)

| Market, true H | naive, spot | naive, RV 5-min | corrected, RV 5-min | naive, RV 30-min | corrected, RV 30-min |
|---|---|---|---|---|---|
| Rough, 0.05 | 0.048 | 0.118 | 0.058 | 0.047 | 0.065 |
| Rough, 0.10 | 0.097 | 0.171 | 0.096 | 0.088 | 0.095 |
| Rough, 0.30 | 0.296 | 0.339 | 0.294 | 0.256 | 0.292 |
| Rough, 0.50 | 0.494 | 0.514 | 0.493 | 0.443 | 0.491 |
| Markov log-OU, 0.50 | 0.436 | 0.349 | 0.382 | 0.170 | 0.360 |
| Two-factor Markov, 0.50 | 0.176 | 0.176 | 0.039 | 0.093 | 0.047 |

(Means over 20 markets; standard deviations are in `results/summary.md`: about
0.015 for naive estimates and 0.05 for corrected ones.)

* With 5-minute RV the averaging bias wins: naive `H` is 0.07 too high at `H = 0.1`.
* With 30-minute RV (13 returns a day) the noise is larger, and at `H = 0.1` it happens
  to cancel the averaging bias almost exactly. A naive estimate of about 0.1 from
  coarse data is not evidence that the method works.
* The corrected fit is close to unbiased for every rough market, but its standard
  deviation is 2-4 times larger: separating a power law from a constant on 30 lags
  is hard. That is the usual bias-variance trade.

## 6. "Looks rough" is not "is rough"

The two Markov controls are the warning.

* On the **log-OU** market (true `H = 1/2`) every estimator is below 0.5, even on the
  true spot variance (0.44): mean reversion bends the variogram down at longer lags.
  With 30-minute RV the naive estimate is 0.17.
* On the **two-factor** market every estimator says rough: 0.18 naive, 0.04 corrected.
  The fast factor makes the variogram rise steeply over the first few days and then
  slowly (once the fast factor has forgotten its start, only the slow one keeps
  growing). That concave shape is exactly what a very rough, daily-averaged power law
  looks like. And the multi-moment scaling is as linear as for fBm (right panel of the
  variogram figure).

The scaling exponent of the variogram over a range of lags describes that range of
lags. It cannot tell a rough process from a superposition of smooth ones at different
speeds. This is the core of the published debate about whether volatility really is
rough (Rogers 2019; Fukasawa, Takabatake and Westphal 2019; Cont and Das 2022): the
estimates are real, but their interpretation depends on the model you hold.

## 7. The forecasting models

All forecasts are made at the close of day `t` for the realized variance of day
`t + h`, `h = 1, 5, 20`. Since `E[RV | IV] = IV`, the best forecast of `RV_{t+h}` is
`E[IV_{t+h} | data up to t]`.

### The rough forecast

For fBm the best prediction given the whole past is a weighted average of past values
(Nuzman and Poor 2000):

    E[W^H_{t+D} | F_t] = int_0^inf k_D(u) W^H_{t-u} du,
    k_D(u) = (cos(H pi) / pi) D^{H+1/2} / ((u + D) u^{H+1/2}).

The weights integrate to 1: substitute `u = D x` and use
`int_0^inf x^{a-1} / (1+x) dx = pi / sin(a pi)` with `a = 1/2 - H`. For `H = 1/2`,
`cos(pi/2) = 0` and all the weight collapses onto `u = 0`: tomorrow's best guess is
today, the random walk. For `H < 1/2` the weights decay like the power `u^{-(H + 3/2)}`,
so the forecast remembers the distant past. The prediction error has variance

    Var[W^H_{t+D} | F_t] = c_H D^{2H},    c_H = Gamma(3/2 - H) / (Gamma(H + 1/2) Gamma(2 - 2H)),

which is 1 for `H = 1/2`. Both formulas are checked in `test_rough.py` against
exact Gaussian conditioning: condition the next unit of time on 100 units of past
increments on a grid of 20 steps per unit (a 2,000-dimensional Toeplitz system), and
compare. The conditional variance matches `c_H` to within 1.5% and the weights to within 5%,
both converging as the grid is refined.

With daily data, day `t - k` covers the lag interval `[k, k+1)` before the close of
day `t`, so it gets the weight `int_k^{k+1} k_D(u) du` (16-point Gauss-Legendre; the
first cell has an integrable singularity at 0 that the substitution `u = s^{1/(1/2-H)}`
removes), truncated at 500 days and renormalised to sum to 1. The forecast of
`y_{t+h} = log RV_{t+h}` is `sum_k w_k y_{t-k}`.

**From log to level.** If `y_{t+h}` given the past is roughly normal with variance
`s^2`, then `E[exp(y_{t+h})] = exp(yhat + s^2/2)`. Gatheral et al. use
`s^2 = c_H nu_y^2 h^{2H}`. Here every log model uses the in-sample residual variance
instead, for one reason: `y = log IV + e` with `E[exp(e)] = 1` means
`E[y] = E[log IV] - Var(e)/2`, while the residual variance includes `Var(e)`, so the
two `Var(e)/2` terms cancel and `exp(yhat + s^2/2)` estimates `E[IV]`, as required.
The theoretical correction misses the noise term.

Four versions, which differ only in `H`: from the naive variogram, from the corrected
fit, the `H` that minimises in-sample forecast error on a grid (the forecaster's `H`),
and the true `H = 0.1` (rough market only).

### HAR's hidden kernel

HAR (Corsi 2009) regresses `y_{t+h}` on today's value, the mean of the last 5 days
and the mean of the last 22 days, by OLS. Spread back onto single days, that is a
three-step kernel. Fitted on rough data, it tracks the power law closely:

![Cumulative weight on the last k days](results/figures/kernels.png)

This is why HAR is so hard to beat on rough data: it already is a coarse version of
the rough forecast, with an intercept for mean reversion. Both versions are included:
HAR on RV levels (the original) and log-HAR (the base model in every comparison).

### The rest

* **GARCH(1,1)** by Gaussian quasi-maximum likelihood, `sigma^2_t = omega + alpha r^2_{t-1} + beta sigma^2_{t-1}`,
  with forecasts `s2 + (alpha + beta)^{h-1} (sigma^2_{t+1} - s2)`. It sees only daily
  returns, one squared return a day instead of 78. The log-likelihood matches `arch`
  to `1e-6` at the same parameters, the fitted parameters to `2e-3` and the
  forecasts to `1e-8`.
* **Ridge on 100 lags** of `y`, penalty chosen on the last quarter of the training data
  (time order kept, with a gap of `h` days so overlapping targets cannot leak). In
  principle it can learn any kernel; in practice its coefficients are noisy (grey line
  above). Matches `sklearn.linear_model.Ridge` to `1e-9`.
* **LSTM** written in numpy, with backpropagation through time, Adam and early stopping.
  The gradients are checked against finite differences. It reads the last 60 days, one
  network per horizon, averaged over 2 random initialisations. Three design choices were
  needed before it was competitive at all, and each one is a standard lesson:
  1. *Centre each window on its own mean.* Otherwise, when long memory takes the
     volatility level outside the training range, the tanh units saturate and the
     forecast is stuck (test MSE was almost twice HAR's). Linear models whose weights
     sum to about 1 follow the level for free.
  2. *Give it the window's level as a second input*, so it can still learn mean reversion.
  3. *One network per horizon.* With a shared head, early stopping is driven by the
     20-day target, which is mostly noise, and the 1-day forecast stops learning after one epoch.

## 8. Walk-forward protocol and loss functions

Every market has 2,500 days. The first forecast is made on day 1,000. Every 50 days
(500 for the LSTM) each model is refitted on all data up to that day, using only
training pairs whose target is already known (`t + h <= T`). The forecast made on day `t`
uses data up to day `t` only. `test_forecast.py` enforces this: it rewrites all data
after day `t0` and checks that no forecast made on or before `t0` changes, for every
model and horizon.

Two losses, both **robust** in the sense of Patton (2011): if the target is a noisy
but conditionally unbiased proxy (RV for IV), the expected loss is still minimised by
the true conditional variance, so ranking models by loss on RV gives the same ranking
as on IV:

    MSE   = (target - F)^2
    QLIKE = target / F - log(target / F) - 1

QLIKE is the Gaussian negative log-likelihood up to constants. It is scale-free, so a
calm day counts as much as a crisis day, and it punishes under-prediction more than
over-prediction. In the simulation both IV and RV are known, so this can be checked:
models ranked on RV agree with models ranked on IV for 97.5-98% of model pairs (all
three markets, both losses, all horizons).

**Diebold-Mariano test:** for the loss difference `d_t` between a model and log-HAR,
`DM = mean(d) / se(mean(d))`, with a Newey-West standard error using `h - 1` lags for
the overlap of `h`-day forecasts plus `floor(4 (n/100)^{2/9})` lags for serial
correlation. The test matches a `statsmodels` HAC regression on a constant to `1e-10`,
and rejects about 5% of the time under the null.

## 9. Results: who forecasts best

![QLIKE relative to log-HAR, all markets and horizons](results/figures/forecast.png)

QLIKE against the true IV, relative to log-HAR, mean over 20 markets. In brackets:
markets where the model is significantly better / worse than log-HAR (DM on QLIKE
against RV, 5%). Full tables, with MSE and losses against RV, are in
[`results/summary.md`](results/summary.md).

**Rough market (true `H = 0.1`)**

| Model | h = 1 | h = 5 | h = 20 |
|---|---|---|---|
| Random walk | 1.329 (0/20) | 1.482 (0/20) | 1.640 (0/20) |
| HAR | 1.033 (0/13) | 1.035 (1/13) | 1.033 (0/4) |
| GARCH(1,1) | 2.548 (0/20) | 1.440 (0/20) | 1.134 (0/11) |
| Rough, naive H | 1.020 (0/10) | 1.012 (0/4) | 1.021 (0/4) |
| Rough, corrected H | 1.002 (1/1) | 0.996 (1/2) | 1.005 (1/2) |
| Rough, fitted H | **0.991** (3/0) | **0.986** (2/0) | **0.994** (1/2) |
| Rough, true H | 0.994 (1/0) | 0.989 (2/0) | 1.000 (1/2) |
| Ridge, 100 lags | 1.062 (0/17) | 1.066 (0/15) | 1.100 (0/11) |
| LSTM | 1.064 (0/10) | 1.088 (0/14) | 1.103 (0/10) |

**Markov log-OU market (`H = 1/2`)**: log-HAR is the best model at every horizon.
The rough forecasts lose 2-7% at 1 and 5 days and 12-19% at 20 days: their weights
sum to 1, so they forecast "the recent average" and cannot pull a high volatility
back to its mean.

**Two-factor Markov market**: the rough forecast with the naive or fitted `H` ties
log-HAR (0.999-1.020); the rest is as above.

Reading the results:

* **The gain from roughness is small and mostly not significant.** Even with the
  true `H`, the rough forecast is at most 1.1% better than log-HAR, and at most 3 of
  20 markets pass a 5% test. That is in line with the published comparisons on real
  data, which find small gains over HAR.
* **The `H` that forecasts best is not the true one.** The grid search picks
  `H` = 0.061, 0.050 and 0.041 for `h` = 1, 5 and 20, below the true 0.1. A lower `H`
  spreads the weight further back, which averages out the RV measurement noise that
  the fBm formula knows nothing about. The forecaster's `H` and the statistician's `H`
  answer different questions.
* **A better `H` estimate does help the forecast**: corrected `H` (about 0.11) beats
  naive `H` (about 0.17) at every horizon.
* **Flexible models lose.** Ridge and LSTM have the information to learn the kernel
  and the mean reversion, but not the data: 1,000 to 2,500 noisy, overlapping training
  points. The structure built into HAR and the rough kernel is worth more than flexibility.
* **Intraday data is the biggest single win.** GARCH, which sees one squared return a
  day, is 2.5 to 5.7 times worse than log-HAR at one day. The gap closes at 20 days,
  where everything is close to the unconditional mean.

## 10. Short histories: the value of one parameter

Real situations often have little data: a newly listed asset, a regime change, a
model that must be re-estimated on recent data only. Here each forecast on day `T`
may use only the last `W` days (both for estimation and as the forecast's input), for
`W` from 60 days to 4 years. One-day-ahead MSE of log RV, relative to log-HAR on the
same window:

![Short-history study](results/figures/short_history.png)

| Market | Model | W = 60 | W = 125 | W = 250 | W = 1000 |
|---|---|---|---|---|---|
| Rough | Rough, corrected H | 0.544 | 0.934 | 0.996 | 1.004 |
| Rough | Rough, H = 0.1 fixed in advance | 0.520 | 0.902 | 0.974 | 0.994 |
| Markov log-OU | Rough, H = 0.1 fixed in advance | 0.373 | 0.917 | 1.018 | 1.049 |
| Two-factor | Rough, H = 0.1 fixed in advance | 0.451 | 0.904 | 0.983 | 1.009 |

With 60 days, HAR estimates 4 coefficients from fewer than 40 usable rows and overfits.
The rough forecast with `H` fixed in advance has nothing to estimate, and halves the
error. By 250 days the advantage is gone. The same happens on the Markov markets, so
this is a lesson about parsimony, not about roughness: a sensible fixed kernel beats an
estimated one when data is scarce. That the rough kernel with `H = 0.1` is such a
kernel for many assets at once is the practical argument for it.

## 11. Tests

95 tests, about 15 seconds:

| Area | What is checked |
|---|---|
| fBm | fGn covariance facts and asymptotics; circulant eigenvalues non-negative for `H` from 0.02 to 0.95 and `n` up to 100,000; Davies-Harte covariance exact to `1e-12`; agreement with Cholesky in distribution; self-similarity `Var(W^H_t) = t^{2H}` |
| Simulation | reproducibility; `E[RV] = E[IV] = E[r^2]`; `Var(log RV - log IV) ~ 2/M`; stationary variances of OU, two-factor and fractional OU |
| Hurst | naive estimator recovers `H` and `nu` on fBm; `zeta_q / q` constant; variogram by hand; `g_H` closed forms and Monte Carlo; corrected fit recovers `H` and the noise variance where the naive one is biased |
| Rough forecast | kernel integrates to 1; cell integrals vs `scipy.integrate.quad` to `1e-6`; weight properties and the `H -> 1/2` random-walk limit; `c_H(1/2) = 1`; conditional mean and variance vs exact Gaussian conditioning; causality |
| GARCH | log-likelihood, parameters and forecasts vs `arch`; recovery of true parameters; recursion by hand |
| Linear models | OLS vs `statsmodels`, ridge vs `scikit-learn`, HAR features, lag matrices, training rows end at `T - h` |
| LSTM | gradients vs finite differences (relative error < `1e-5`); learns an AR(1) to the optimal MSE |
| Evaluation | QLIKE properties; MSE and QLIKE minimised by the true variance under a `chi^2` proxy (Patton robustness); DM vs `statsmodels` HAC; DM size under the null |
| Walk-forward | every model gives finite positive forecasts; no forecast changes when the future is rewritten; the true-`H` model only exists for rough markets |

## 12. Limitations and next steps

* Synthetic data only. The simulation has no jumps, no leverage effect (returns and
  volatility are independent), no microstructure noise in prices, no overnight gap and
  no intraday seasonality, all of which matter for real RV.
* The rough market is the fBm-driven model itself, so the rough forecast is tested on
  its home ground and still gains only about 1%. Real data are not that kind.
* The corrected estimator assumes noise independent across days and `log IV` equal to
  the average of log spot variance. Both are approximations. Whittle-type estimators
  that model the noise in the spectral domain (Fukasawa et al.) are the next step.
* The rough forecast ignores mean reversion, which costs it at 20 days on the Markov
  market. A fractional OU predictor, or rough Heston, would fix that.
* Forecasts are of single-day RV `h` days ahead. Forecasting average RV over the next
  `h` days, which is what option pricing needs, would favour the long-memory models more.
* The LSTM is small and trained on one market at a time. Pooling many markets
  ("global" models) is how sequence models usually start to beat HAR.

## References

* J. Gatheral, T. Jaisson, M. Rosenbaum (2018), *Volatility is rough*, Quantitative Finance.
* C. Nuzman, H. V. Poor (2000), *Linear estimation of self-similar processes via Lamperti's transformation*, Journal of Applied Probability.
* B. Mandelbrot, J. Van Ness (1968), *Fractional Brownian motions, fractional noises and applications*.
* R. Davies, D. Harte (1987), *Tests for Hurst effect*, Biometrika.
* P. Cheridito, H. Kawaguchi, M. Maejima (2003), *Fractional Ornstein-Uhlenbeck processes*.
* F. Corsi (2009), *A simple approximate long-memory model of realized volatility*.
* T. Andersen, T. Bollerslev, F. Diebold, P. Labys (2003), *Modeling and forecasting realized volatility*.
* T. Bollerslev (1986), *Generalized autoregressive conditional heteroskedasticity*.
* A. Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*.
* F. Diebold, R. Mariano (1995), *Comparing predictive accuracy*.
* W. Newey, K. West (1987), *A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix*.
* S. Hochreiter, J. Schmidhuber (1997), *Long short-term memory*.
* L. C. G. Rogers (2019), *Things we think we know*.
* M. Fukasawa, T. Takabatake, R. Westphal (2019), *Is volatility rough?*
* R. Cont, P. Das (2022), *Rough volatility: fact or artefact?*

## Licence

MIT
