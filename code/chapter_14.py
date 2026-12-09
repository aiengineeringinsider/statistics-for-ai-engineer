# Companion code, Statistics for AI Engineers, Chapter 14
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Monte Carlo for a five-step agent with retries
from data import *
from scipy import stats

rng = np.random.default_rng(0)
N = 200_000
medians = np.array([400, 900, 600, 900, 3_000])      # ms: plan, retrieve, tool, rerank, generate
sigma, p_fail = 0.5, 0.03
step = rng.lognormal(np.log(medians), sigma, (N, 5))
retry = rng.random((N, 5)) < p_fail
retry_time = rng.lognormal(np.log(medians), sigma, (N, 5))
total = (step + retry * (retry_time + 1_000)).sum(axis=1)   # retry adds backoff of 1 s
budget = 20_000
p_over = np.mean(total > budget)
print(f"p50 {np.percentile(total, 50):7.0f} ms   p95 {np.percentile(total, 95):7.0f} ms   "
      f"p99 {np.percentile(total, 99):7.0f} ms")
print(f"P(total > 20 s) = {p_over:.5f}   Monte Carlo SE {np.sqrt(p_over * (1 - p_over) / N):.5f}")
print(f"P(at least one retry) = {np.mean(retry.any(axis=1)):.4f}   exact {1 - 0.97 ** 5:.4f}")

# ---- Bootstrap intervals for the median and p99 from 500 requests
df = inference_log()
pop = df["latency_ms"].to_numpy()
sample = rng.choice(pop, 500, replace=False)
for name, fn in [("median", np.median), ("p99", lambda a, axis=-1: np.percentile(a, 99, axis=axis))]:
    for method in ["percentile", "BCa"]:
        res = stats.bootstrap((sample,), fn, n_resamples=5_000, method=method, random_state=1)
        lo, hi = res.confidence_interval
        print(f"{name:6s} {method:10s} estimate {fn(sample):8.0f}   95% CI [{lo:8.0f}, {hi:8.0f}]")
    print(f"{name:6s} population value {fn(pop):8.0f}")

# ---- Coverage check: percentile vs BCa for the median and p90
cover = {("median", "percentile"): 0, ("median", "BCa"): 0, ("p90", "percentile"): 0, ("p90", "BCa"): 0}
truth = {"median": np.median(pop), "p90": np.percentile(pop, 90)}
fns = {"median": np.median, "p90": lambda a, axis=-1: np.percentile(a, 90, axis=axis)}
reps = 200
for r in range(reps):
    s_ = rng.choice(pop, 200, replace=False)
    for (name, method) in cover:
        lo, hi = stats.bootstrap((s_,), fns[name], n_resamples=1_000, method=method,
                                 random_state=r).confidence_interval
        cover[(name, method)] += lo <= truth[name] <= hi
for k, v in cover.items():
    print(f"{k[0]:6s} {k[1]:10s} coverage {v / reps:.3f}   (target 0.95)")

# ---- Row bootstrap vs cluster bootstrap with correlated users
user_effect = pd.Series(rng.normal(0, 1.0, df["user_id"].max() + 1))
p_user = 1 / (1 + np.exp(-(-0.45 + user_effect[df["user_id"]].to_numpy())))
up = (rng.random(len(df)) < p_user).astype(int)
users = df["user_id"].to_numpy()
by_user = pd.DataFrame({"u": users, "up": up}).groupby("u")["up"].agg(["sum", "count"])

row_means, cluster_means = [], []
for _ in range(2_000):
    i = rng.integers(0, len(up), len(up))
    row_means.append(up[i].mean())
    g = by_user.iloc[rng.integers(0, len(by_user), len(by_user))]
    cluster_means.append(g["sum"].sum() / g["count"].sum())
print(f"rate {up.mean():.4f}   row-bootstrap SE {np.std(row_means):.4f}   "
      f"cluster-bootstrap SE {np.std(cluster_means):.4f}")

# ---- Permutation test for a difference in median latency
small = df[df["model"] == "small"]
a = small.loc[small["region"] == "apac", "latency_ms"].to_numpy()
b = small.loc[small["region"] == "us", "latency_ms"].to_numpy()
obs = np.median(a) - np.median(b)
pooled = np.r_[a, b]
null = np.empty(10_000)
for i in range(null.size):
    perm = rng.permutation(pooled)
    null[i] = np.median(perm[:a.size]) - np.median(perm[a.size:])
p_perm = (np.sum(np.abs(null) >= abs(obs)) + 1) / (null.size + 1)
print(f"observed median difference {obs:.1f} ms   permutation p = {p_perm:.4f}")
res = stats.permutation_test((a, b), lambda x, y, axis: np.median(x, axis=axis) - np.median(y, axis=axis),
                             n_resamples=10_000, random_state=0, vectorized=True)
print(f"scipy permutation_test p = {res.pvalue:.4f}")

# ---- Plot: KDE of log latency at three bandwidths
x = np.log(df["latency_ms"].to_numpy())
grid = np.linspace(x.min(), x.max(), 400)
fig, ax = plt.subplots()
ax.hist(x, bins=120, density=True, color="#55607A", alpha=0.25)
for bw, color, label in [(0.02, "#F2A900", "h too small"), ("scott", "#1F4FA8", "Scott's rule"),
                         (0.8, "#C8102E", "h too large")]:
    kde = stats.gaussian_kde(x, bw_method=bw if isinstance(bw, str) else bw / x.std(ddof=1))
    ax.plot(grid, kde(grid), color=color, lw=1.4, label=f"{label} (h = {kde.factor * x.std(ddof=1):.3f})")
ax.set_xlabel("log latency"); ax.set_ylabel("density"); ax.legend(frameon=False)
savefig("ch14_kde")

kde = stats.gaussian_kde(x)
for ms in [1_000, 6_000, 40_000]:
    print(f"density of log latency at {ms:6,} ms: {kde(np.log(ms))[0]:.4f}")
