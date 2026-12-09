# Companion code, Statistics for AI Engineers, Chapter 4
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- PMF, PDF, and CDF with scipy.stats
from data import *
from scipy import stats

retries = stats.binom(n=3, p=0.1)          # retries among 3 attempts
print("PMF of retries:", np.round(retries.pmf([0, 1, 2, 3]), 4))
print("P(at most 1 retry) =", round(retries.cdf(1), 4))

lat = stats.lognorm(s=0.6, scale=2000)     # latency model, median 2,000 ms
print(f"density at 2000 ms  {lat.pdf(2000):.6f}  (per ms, not a probability)")
print(f"P(latency <= 3000)  {lat.cdf(3000):.4f}")
print(f"P(1000 < X <= 3000) {lat.cdf(3000) - lat.cdf(1000):.4f}")
print(f"p99 (inverse CDF)   {lat.ppf(0.99):.0f} ms")

# ---- Empirical CDF of observed latency
df = inference_log()
x = np.sort(df["latency_ms"].to_numpy())
ecdf = lambda t: np.searchsorted(x, t, side="right") / x.size
for t in [1_000, 2_000, 5_000, 10_000]:
    print(f"P(latency <= {t:>6,} ms) = {ecdf(t):.3f}")

# ---- Linearity of expectation: expected fixed points of a shuffle
rng = np.random.default_rng(0)
for n in [5, 50, 5_000]:
    matches = [np.sum(rng.permutation(n) == np.arange(n)) for _ in range(20_000)]
    print(f"n = {n:5d}   mean matches {np.mean(matches):.3f}")

# ---- Expected cost per request by linearity
e_cost = df.groupby("model")["cost_usd"].mean()
share = df["model"].value_counts(normalize=True)
for m in e_cost.index:
    print(f"{m:6s} E[cost | model] x P(model) = {e_cost[m]:.6f} x {share[m]:.3f} = {e_cost[m] * share[m]:.6f}")
print(f"sum over models  {(e_cost * share).sum():.6f}")
print(f"overall mean     {df['cost_usd'].mean():.6f}")

# ---- Variance of a sum: independent vs correlated stages
rng = np.random.default_rng(1)
n = 200_000
retrieval = rng.normal(300, 50, n)
gen_indep = rng.normal(1500, 200, n)
gen_corr = 1500 + 200 * (0.8 * (retrieval - 300) / 50 + 0.6 * rng.standard_normal(n))
for name, gen in [("independent", gen_indep), ("correlated ", gen_corr)]:
    total = retrieval + gen
    print(f"{name}  Var(R)+Var(G) {retrieval.var() + gen.var():9.0f}   "
          f"Var(R+G) {total.var():9.0f}   2Cov {2 * np.cov(retrieval, gen)[0, 1]:8.0f}")

# ---- Sampling a multivariate normal via Cholesky
mu = np.array([7.0, 5.0])                   # mean of (log latency, log output tokens)
cov = np.array([[0.50, 0.30],
                [0.30, 0.40]])
L = np.linalg.cholesky(cov)
z = np.random.default_rng(2).standard_normal((100_000, 2))
x = mu + z @ L.T
print("Cholesky factor L:\n", L.round(4))
print("sample mean      ", x.mean(axis=0).round(3))
print("sample covariance\n", np.cov(x, rowvar=False).round(3))
print("correlation      ", np.corrcoef(x, rowvar=False)[0, 1].round(3))

# ---- Plot: running mean of thumbs-up converges
up = df["thumbs_up"].to_numpy()
running = np.cumsum(up) / np.arange(1, up.size + 1)
fig, ax = plt.subplots()
ax.plot(np.arange(1, up.size + 1), running, color="#1F4FA8", lw=1)
ax.axhline(up.mean(), color="#C8102E", lw=1, ls="--", label=f"full-log rate {up.mean():.3f}")
ax.set_xscale("log"); ax.set_xlabel("requests seen (log scale)")
ax.set_ylabel("running thumbs-up rate"); ax.legend(frameon=False)
savefig("ch04_lln")
for n in [10, 100, 1_000, 10_000]:
    print(f"after {n:6,} requests  running rate {running[n - 1]:.3f}")

# ---- Reparameterization gradient vs score-function gradient
rng = np.random.default_rng(3)
mu_, sigma_ = 1.0, 0.5
h, dh = (lambda x: x ** 2), (lambda x: 2 * x)    # E[x^2] = mu^2 + sigma^2, d/dmu = 2 mu
eps = rng.standard_normal((200, 1_000))           # 200 repeats of a 1,000-sample estimate
x = mu_ + sigma_ * eps
reparam = dh(x).mean(axis=1)
score = (h(x) * (x - mu_) / sigma_ ** 2).mean(axis=1)
print(f"true gradient        {2 * mu_:.3f}")
print(f"reparameterization   mean {reparam.mean():.3f}   std {reparam.std():.4f}")
print(f"score function       mean {score.mean():.3f}   std {score.std():.4f}")
