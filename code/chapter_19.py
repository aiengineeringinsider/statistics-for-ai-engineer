# Companion code, Statistics for AI Engineers, Chapter 19
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Simulate hourly traffic, decompose it, and test for unit roots
from data import *
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf

rng = np.random.default_rng(0)
hours = pd.date_range("2026-09-01", periods=24 * 7 * 8, freq="h")
t = np.arange(len(hours))
daily = 1 + 0.6 * np.sin(2 * np.pi * (hours.hour - 9) / 24)
weekly = np.where(hours.dayofweek >= 5, 0.7, 1.0)
level = 400 * (1 + 0.004 * t / 24)                     # about 0.4% growth per day
traffic = pd.Series(rng.poisson(level * daily * weekly), index=hours, name="requests")
dec = seasonal_decompose(traffic, model="multiplicative", period=24 * 7)
print(f"trend: first week {dec.trend.dropna().iloc[:168].mean():.0f}   last week {dec.trend.dropna().iloc[-168:].mean():.0f}")
print("seasonal factor every 3 hours (Monday):", dec.seasonal.iloc[:24].round(2).to_numpy()[::3])

walk = pd.Series(np.cumsum(rng.normal(0, 5, len(hours))) + 2_000, index=hours)   # e.g. drifting p50 latency
for name, series in [("traffic (trend + seasonality)", traffic), ("random walk", walk),
                     ("random walk, differenced", walk.diff().dropna())]:
    stat, p = adfuller(series, maxlag=48)[:2]
    print(f"ADF {name:30s} statistic {stat:7.2f}   p = {p:.3f}")

# ---- Plot: decomposition of hourly traffic
fig, axes = plt.subplots(3, 1, figsize=(6.6, 4.6))
axes[0].plot(traffic.index, traffic, lw=0.4, color="#1F4FA8"); axes[0].set_ylabel("requests")
axes[1].plot(dec.trend.index, dec.trend, color="#C8102E"); axes[1].set_ylabel("trend")
axes[2].plot(dec.seasonal.index[:24 * 14], dec.seasonal[:24 * 14], color="#2E9B3E"); axes[2].set_ylabel("seasonal")
for ax in axes:
    ax.tick_params(axis="x", labelsize=7)
savefig("ch19_decomp")

# ---- ACF and PACF of an AR(1) process and of the traffic residuals
phi = 0.7
ar = np.zeros(5_000)
for i in range(1, ar.size):
    ar[i] = phi * ar[i - 1] + rng.normal()
print("AR(1) ACF  lags 1-4:", acf(ar, nlags=4)[1:].round(3), "  theory:", (phi ** np.arange(1, 5)).round(3))
print("AR(1) PACF lags 1-4:", pacf(ar, nlags=4)[1:].round(3))

# ---- Naive vs true standard error of a mean under autocorrelation
means = []
for _ in range(2_000):
    x = np.zeros(500)
    for i in range(1, 500):
        x[i] = phi * x[i - 1] + rng.normal()
    means.append(x.mean())
naive_se = np.std(ar[:500], ddof=1) / np.sqrt(500)
print(f"naive SE {naive_se:.3f}   true SE (simulated) {np.std(means):.3f}   "
      f"effective n {500 * (1 - phi) / (1 + phi):.0f} of 500")

# ---- Random k-fold vs time-ordered backtest for a next-hour forecaster
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import HistGradientBoostingRegressor

feat = pd.DataFrame({"lag1": traffic.shift(1), "lag24": traffic.shift(24), "lag168": traffic.shift(168),
                     "hour": hours.hour, "dow": hours.dayofweek, "y": traffic}).dropna()
Xf, yf = feat.drop(columns="y"), feat["y"]
model = HistGradientBoostingRegressor(max_iter=200, random_state=0)
for name, cv in [("random 5-fold", KFold(5, shuffle=True, random_state=0)),
                 ("time-ordered 5-split", TimeSeriesSplit(5))]:
    mae = -cross_val_score(model, Xf, yf, cv=cv, scoring="neg_mean_absolute_error")
    print(f"{name:21s} MAE per fold {mae.round(1)}   mean {mae.mean():.1f}")

# ---- Which monitors catch which drift?
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def discriminative(n, shift=0.0, concept=1.0, seed=0):     # P(X) then P(Y | X)
    r = np.random.default_rng(seed)
    x = r.normal(shift, 1, (n, 2))
    logit = -0.5 + concept * 1.5 * x[:, 0] + 0.8 * x[:, 1]
    return x, (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

def generative(n, prior, seed=0):                          # P(Y) then P(X | Y): label shift
    r = np.random.default_rng(seed)
    y = (r.random(n) < prior).astype(int)
    return r.normal(0, 1, (n, 2)) + y[:, None] * np.array([1.5, 0.8]), y

X0, y0 = discriminative(20_000, seed=1)
G0, g0 = generative(20_000, prior=0.3, seed=1)
clf_d, clf_g = LogisticRegression().fit(X0, y0), LogisticRegression().fit(G0, g0)
cases = {"no drift": (clf_d, X0, discriminative(5_000, seed=3)),
         "covariate drift": (clf_d, X0, discriminative(5_000, shift=0.5, seed=3)),
         "concept drift": (clf_d, X0, discriminative(5_000, concept=-0.3, seed=3)),
         "label drift": (clf_g, G0, generative(5_000, prior=0.6, seed=3))}
for name, (clf, Xref, (X1, y1)) in cases.items():
    s_ref, s1 = clf.predict_proba(Xref)[:, 1], clf.predict_proba(X1)[:, 1]
    print(f"{name:15s} KS x0 p {stats.ks_2samp(Xref[:, 0], X1[:, 0]).pvalue:6.3f}   "
          f"KS score p {stats.ks_2samp(s_ref, s1).pvalue:6.3f}   AUC {roc_auc_score(y1, s1):.3f}   "
          f"mean predicted {s1.mean():.3f} vs actual rate {y1.mean():.3f}")

# ---- PSI, KS, and Wasserstein as prompt length drifts
from scipy.stats import wasserstein_distance

def psi(ref, cur, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref); c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return np.sum((c - r) * np.log(c / r))

df = inference_log()
ref = df["prompt_tokens"].to_numpy().astype(float)
rng = np.random.default_rng(4)
for label, factor, n in [("same distribution, n=2,000", 1.00, 2_000),
                         ("3% longer, n=2,000", 1.03, 2_000),
                         ("3% longer, n=500,000", 1.03, 500_000),
                         ("30% longer, n=2,000", 1.30, 2_000)]:
    cur = rng.choice(ref, n) * factor
    print(f"{label:28s} PSI {psi(ref, cur):.3f}   KS p = {stats.ks_2samp(ref, cur).pvalue:.1e}   "
          f"Wasserstein {wasserstein_distance(ref, cur):6.1f} tokens")

# ---- Shewhart limits vs CUSUM on a small sustained increase in error rate
rng = np.random.default_rng(5)
days, n_day, p_base = 60, 5_000, 0.020
p_true = np.where(np.arange(days) >= 40, 0.0225, p_base)      # +12.5% from day 40
p_hat = rng.binomial(n_day, p_true) / n_day
sigma = np.sqrt(p_base * (1 - p_base) / n_day)
shewhart = np.where(np.abs(p_hat - p_base) > 3 * sigma)[0]
k, h = 0.5 * sigma, 5 * sigma                                  # CUSUM allowance and threshold
c, cusum_alarm = 0.0, None
for d in range(days):
    c = max(0.0, c + (p_hat[d] - p_base - k))
    if c > h and cusum_alarm is None:
        cusum_alarm = d
print(f"3-sigma limits [{p_base - 3 * sigma:.4f}, {p_base + 3 * sigma:.4f}]")
print(f"Shewhart alarms on days: {shewhart.tolist()}")
print(f"CUSUM first alarm on day {cusum_alarm}   (shift starts on day 40)")

# ---- Plot: p-chart and CUSUM for the error rate
fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.0), sharex=True)
axes[0].plot(np.arange(days), p_hat, marker="o", ms=3, color="#1F4FA8", lw=1)
for lim in [p_base - 3 * sigma, p_base + 3 * sigma]:
    axes[0].axhline(lim, color="#C8102E", ls="--", lw=1)
axes[0].axhline(p_base, color="#55607A", lw=1); axes[0].set_ylabel("daily error rate")
c_path, c_ = [], 0.0
for d_ in range(days):
    c_ = max(0.0, c_ + (p_hat[d_] - p_base - k)); c_path.append(c_)
axes[1].plot(np.arange(days), c_path, color="#2E9B3E", lw=1.5); axes[1].axhline(h, color="#C8102E", ls="--", lw=1)
axes[1].set_ylabel("CUSUM"); axes[1].set_xlabel("day")
for ax in axes:
    ax.axvline(39.5, color="#F2A900", lw=1)
savefig("ch19_cusum")
