# Companion code, Statistics for AI Engineers, Chapter 1
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Load the inference log
from data import *

df = inference_log()
print(df.shape)
print(df.dtypes.to_string())

# ---- Mean, median, mode, and trimmed mean of latency
from scipy import stats

lat = df["latency_ms"]
print(f"mean          {lat.mean():9.1f} ms")
print(f"median        {lat.median():9.1f} ms")
print(f"trimmed 5%    {stats.trim_mean(lat, 0.05):9.1f} ms")
print(f"mode (tokens) {df['output_tokens'].mode().iloc[0]:9d}")

# ---- Mean of means vs weighted mean
by_region = df.groupby("region")["latency_ms"].agg(["mean", "size"])
print(by_region)
naive = by_region["mean"].mean()
weighted = np.average(by_region["mean"], weights=by_region["size"])
print(f"\nmean of regional means {naive:8.1f} ms")
print(f"traffic-weighted mean  {weighted:8.1f} ms")
print(f"overall mean           {lat.mean():8.1f} ms")

# ---- Range, variance, standard deviation, MAD, and CV
print(f"range         {lat.max() - lat.min():10.1f} ms")
print(f"var  ddof=1   {lat.var():10.0f} ms^2")
print(f"var  ddof=0   {np.var(lat):10.0f} ms^2")
print(f"std           {lat.std():10.1f} ms")
print(f"MAD           {stats.median_abs_deviation(lat):10.1f} ms")
print(f"MAD (scaled)  {stats.median_abs_deviation(lat, scale='normal'):10.1f} ms")
print(f"CV            {lat.std() / lat.mean():10.2f}")

# ---- Coefficient of variation by model
cv = df.groupby("model")[["latency_ms", "cost_usd"]].agg(lambda s: s.std() / s.mean())
print(cv.round(2))

# ---- Percentiles, IQR, and the five-number summary
q = lat.quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
print(q.rename(lambda p: f"p{int(p * 100)}").round(1).to_string())
iqr = q[0.75] - q[0.25]
print(f"IQR {iqr:.1f} ms")
five = [lat.min(), q[0.25], q[0.5], q[0.75], lat.max()]
print("five-number summary:", np.round(five, 1))

# ---- Percentile methods disagree on small samples
small = lat.sample(20, random_state=1).to_numpy()
for method in ["linear", "lower", "higher", "nearest", "median_unbiased"]:
    print(f"{method:16s} p90 = {np.percentile(small, 90, method=method):8.1f}")

# ---- Plot: latency distribution with mean and median
fig, ax = plt.subplots()
ax.hist(lat[lat < 15_000], bins=80, color="#1F4FA8", alpha=0.8)
for v, c, name in [(lat.median(), "#2E9B3E", "median"), (lat.mean(), "#C8102E", "mean"),
                   (lat.quantile(0.99), "#F2A900", "p99 (off chart)")]:
    ax.axvline(min(v, 14_900), color=c, lw=1.6, label=f"{name} = {v:,.0f} ms")
ax.set_xlabel("latency (ms), requests under 15 s shown"); ax.set_ylabel("requests")
ax.legend(frameon=False)
savefig("ch01_latency_hist")

# ---- Skewness and kurtosis, raw and log scale
for name, x in [("latency", lat), ("log latency", np.log(lat)),
                ("no retries", lat[df["retried"] == 0])]:
    print(f"{name:12s} skew {stats.skew(x):6.2f}   excess kurtosis {stats.kurtosis(x):7.2f}")

# ---- Frequency tables for a categorical and a numeric column
print(df["model"].value_counts(normalize=True).round(3).to_string())
bins = [0, 1_000, 2_000, 5_000, 10_000, np.inf]
labels = ["<1s", "1-2s", "2-5s", "5-10s", ">10s"]
freq = pd.cut(lat, bins=bins, labels=labels).value_counts(sort=False)
print(pd.DataFrame({"count": freq, "share": (freq / len(lat)).round(3),
                    "cum_share": (freq.cumsum() / len(lat)).round(3)}))

# ---- Averaging per-shard p99 vs the true fleet p99
shuffled = df.sample(frac=1, random_state=0)
shards = [g for _, g in shuffled.groupby(np.arange(len(df)) % 8)]
shard_p99 = [s["latency_ms"].quantile(0.99) for s in shards]
print("per-shard p99:", np.round(shard_p99, 0))
print(f"mean of shard p99s {np.mean(shard_p99):9.1f} ms")
print(f"true fleet p99     {lat.quantile(0.99):9.1f} ms")
print(f"P(at least one of 20 calls > p99) = {1 - 0.99 ** 20:.3f}")
