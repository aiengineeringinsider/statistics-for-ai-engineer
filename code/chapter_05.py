# Companion code, Statistics for AI Engineers, Chapter 5
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Binomial: how noisy is accuracy on a 200-item eval?
from data import *
from scipy import stats

acc = 0.80
for n in [50, 200, 1_000]:
    b = stats.binom(n, acc)
    lo, hi = b.ppf(0.025) / n, b.ppf(0.975) / n
    print(f"n = {n:5d}  sd of accuracy {np.sqrt(acc * (1 - acc) / n):.3f}   "
          f"95% of runs land in [{lo:.3f}, {hi:.3f}]")

# ---- Requests per hour: is it Poisson?
df = inference_log()
per_hour = df.set_index("ts").resample("1h").size()
print(f"hours {per_hour.size}   mean {per_hour.mean():.2f}   variance {per_hour.var():.2f}")
print(f"dispersion index (var/mean) {per_hour.var() / per_hour.mean():.2f}")
lam = per_hour.mean()
print(f"P(more than 45 requests in an hour) under Poisson: {stats.poisson(lam).sf(45):.4f}")
print(f"observed share of such hours:                      {(per_hour > 45).mean():.4f}")

# ---- Output tokens: Poisson vs negative binomial
ot = df.loc[df["model"] == "small", "output_tokens"].to_numpy()
m, v = ot.mean(), ot.var()
print(f"mean {m:.1f}   variance {v:.1f}   dispersion index {v / m:.1f}")
r_hat = m ** 2 / (v - m)                          # method of moments
p_hat = r_hat / (r_hat + m)
pois, nb = stats.poisson(m), stats.nbinom(r_hat, p_hat)
print(f"negative binomial fit: r = {r_hat:.2f}, p = {p_hat:.4f}")
for q in [0.5, 0.9, 0.99]:
    print(f"q{int(q * 100):<2d} observed {np.quantile(ot, q):6.0f}   "
          f"Poisson {pois.ppf(q):6.0f}   neg. binomial {nb.ppf(q):6.0f}")

# ---- Sampling tokens: categorical draws and multinomial counts
vocab = np.array(["the", "a", "model", "token", "<eos>"])
logits = np.array([2.0, 1.5, 1.0, 0.5, 0.0])
probs = np.exp(logits) / np.exp(logits).sum()
rng = np.random.default_rng(0)
print("softmax probs  ", probs.round(3))
print("10 categorical draws:", " ".join(rng.choice(vocab, 10, p=probs)))
counts = rng.multinomial(1_000, probs)
print("multinomial counts over 1,000 draws:", {str(w): int(c) for w, c in zip(vocab, counts)})
print("geometric: mean regenerations at p=0.4 =", stats.geom(0.4).mean())

# ---- Inter-arrival times are exponential
gaps = df["ts"].diff().dt.total_seconds().dropna().to_numpy()
rate = 1 / gaps.mean()
print(f"mean gap {gaps.mean():.1f} s   std {gaps.std():.1f} s   (exponential: mean = std)")
ex = stats.expon(scale=gaps.mean())
print(f"P(gap > 5 min)            model {ex.sf(300):.4f}   observed {(gaps > 300).mean():.4f}")
print(f"P(gap > 10 min | > 5 min) model {ex.sf(600) / ex.sf(300):.4f}   "
      f"observed {(gaps > 600).sum() / (gaps > 300).sum():.4f}")

# ---- Shape facts for the continuous family
dists = {
    "normal(0,1)": stats.norm(0, 1),
    "lognormal(s=0.6)": stats.lognorm(0.6),
    "gamma(k=2)": stats.gamma(2),
    "beta(2,8)": stats.beta(2, 8),
    "laplace(0,1)": stats.laplace(0, 1),
}
print(f"{'distribution':18s}{'mean':>8s}{'sd':>8s}{'skew':>8s}{'ex.kurt':>9s}")
for name, d in dists.items():
    mean, var, skew, kurt = d.stats(moments="mvsk")
    print(f"{name:18s}{float(mean):8.3f}{np.sqrt(float(var)):8.3f}{float(skew):8.2f}{float(kurt):9.2f}")
print(f"P(|X| > 3): normal {2 * stats.norm.sf(3):.4f}   "
      f"laplace scaled to sd 1 {2 * stats.laplace(scale=1 / np.sqrt(2)).sf(3):.4f}")

# ---- Critical values: why small samples need t
print("two-sided 95% critical value")
print(f"  normal              {stats.norm.ppf(0.975):.3f}")
for dof in [2, 5, 10, 30, 100]:
    print(f"  t, df = {dof:<3d}         {stats.t.ppf(0.975, dof):.3f}")
print(f"chi-square(10) 95th pct {stats.chi2.ppf(0.95, 10):.2f}")
print(f"F(3, 100) 95th pct      {stats.f.ppf(0.95, 3, 100):.3f}")

# ---- Dirichlet: same mean, different concentration
rng = np.random.default_rng(4)
for alpha in [[0.2, 0.2, 0.2], [1, 1, 1], [20, 20, 20]]:
    draws = rng.dirichlet(alpha, 5_000)
    print(f"alpha {str(alpha):14s} mean {draws.mean(axis=0).round(3)}   "
          f"avg max share {draws.max(axis=1).mean():.3f}")
print("three draws at alpha 0.2:\n", rng.dirichlet([0.2] * 3, 3).round(3))

# ---- Fitting candidate distributions to latency
lat = df.loc[df["retried"] == 0, "latency_ms"].to_numpy()
candidates = {"normal": (stats.norm, {}), "exponential": (stats.expon, {"floc": 0}),
              "gamma": (stats.gamma, {"floc": 0}), "weibull": (stats.weibull_min, {"floc": 0}),
              "log-normal": (stats.lognorm, {"floc": 0})}
rows = []
for name, (dist, fixed) in candidates.items():
    params = dist.fit(lat, **fixed)
    loglik = dist.logpdf(lat, *params).sum()
    k = len(params) - len(fixed)
    ks = stats.kstest(lat, dist.cdf, args=params).statistic
    rows.append({"distribution": name, "params": k, "AIC": 2 * k - 2 * loglik, "KS": ks})
fits = pd.DataFrame(rows).set_index("distribution").sort_values("AIC")
fits["AIC"] = fits["AIC"].round(0)
print(fits.round(4))

# ---- Plot: log-normal and gamma fits on latency
s, loc, scale = stats.lognorm.fit(lat, floc=0)
k_, loc_g, theta = stats.gamma.fit(lat, floc=0)
grid = np.linspace(1, 15_000, 400)
fig, ax = plt.subplots()
ax.hist(lat[lat < 15_000], bins=90, density=True, color="#1F4FA8", alpha=0.35, label="data")
ax.plot(grid, stats.lognorm.pdf(grid, s, loc, scale), color="#C8102E", lw=1.6, label="log-normal")
ax.plot(grid, stats.gamma.pdf(grid, k_, loc_g, theta), color="#2E9B3E", lw=1.6, ls="--", label="gamma")
ax.set_xlabel("latency (ms), non-retried requests"); ax.set_ylabel("density"); ax.legend(frameon=False)
savefig("ch05_fits")
