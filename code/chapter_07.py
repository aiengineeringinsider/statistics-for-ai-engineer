# Companion code, Statistics for AI Engineers, Chapter 7
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Point estimate and t interval for mean latency from a sample of 200
from data import *
from scipy import stats

df = inference_log()
sample = df["latency_ms"].sample(200, random_state=4)
mean, se = sample.mean(), sample.std(ddof=1) / np.sqrt(len(sample))
lo, hi = stats.t.interval(0.95, df=len(sample) - 1, loc=mean, scale=se)
print(f"point estimate   {mean:8.1f} ms")
print(f"standard error   {se:8.1f} ms")
print(f"95% t interval   [{lo:.1f}, {hi:.1f}]")
print(f"population mean  {df['latency_ms'].mean():8.1f} ms")

# ---- Coverage of Wald vs Wilson intervals for a proportion
from statsmodels.stats.proportion import proportion_confint

rng = np.random.default_rng(0)
print(f"{'true p':>7s}{'n':>6s}{'Wald':>8s}{'Wilson':>8s}")
for p_true, n in [(0.4, 200), (0.05, 50), (0.02, 100), (0.95, 40)]:
    k = rng.binomial(n, p_true, size=20_000)
    cover = {}
    for method in ["normal", "wilson"]:
        lo, hi = proportion_confint(k, n, alpha=0.05, method=method)
        cover[method] = np.mean((lo <= p_true) & (p_true <= hi))
    print(f"{p_true:7.2f}{n:6d}{cover['normal']:8.3f}{cover['wilson']:8.3f}")

# ---- Under the null, p-values are uniform
rng = np.random.default_rng(1)
pvals = np.array([stats.ttest_ind(rng.normal(0, 1, 50), rng.normal(0, 1, 50)).pvalue
                  for _ in range(10_000)])
print("share of p-values in each tenth:", np.histogram(pvals, bins=10, range=(0, 1))[0] / 10_000)
print(f"P(p < 0.05) under H0 = {np.mean(pvals < 0.05):.4f}")

# ---- Power for detecting a 2-point thumbs-up lift
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

effect = proportion_effectsize(0.42, 0.40)          # Cohen's h for 40% -> 42%
analysis = NormalIndPower()
for n in [1_000, 5_000, 10_000, 20_000]:
    print(f"n per arm {n:6,}   power {analysis.power(effect, nobs1=n, alpha=0.05):.3f}")
n80 = analysis.solve_power(effect, power=0.8, alpha=0.05)
print(f"n per arm for 80% power: {int(np.ceil(n80)):,}")

rng = np.random.default_rng(2)
from statsmodels.stats.proportion import proportions_ztest
hits = 0
for _ in range(2_000):
    a, b = rng.binomial(9_500, 0.40), rng.binomial(9_500, 0.42)
    hits += proportions_ztest([b, a], [9_500, 9_500])[1] < 0.05
print(f"simulated power at 9,500 per arm: {hits / 2_000:.3f}")

# ---- Same tiny effect, two sample sizes: EU vs US latency on the small model
def compare(log):
    small = log[log["model"] == "small"]
    eu = np.log(small.loc[small["region"] == "eu", "latency_ms"])
    us = np.log(small.loc[small["region"] == "us", "latency_ms"])
    t, p = stats.ttest_ind(eu, us, equal_var=False)
    d = (eu.mean() - us.mean()) / np.sqrt((eu.var() + us.var()) / 2)
    return len(eu) + len(us), np.exp(eu.median()) - np.exp(us.median()), p, d

for name, log in [("10k-row log ", df), ("200k-row log", inference_log(n=200_000, seed=11))]:
    n, diff, p, d = compare(log)
    print(f"{name}  n {n:7,}   median diff {diff:+6.1f} ms   p = {p:.1e}   Cohen's d = {d:.3f}")

# ---- 20 metrics, 4 real effects: no correction, Bonferroni, Holm, BH
from statsmodels.stats.multitest import multipletests

rng = np.random.default_rng(3)
m, real = 20, 4
results = {k: {"false": 0, "true": 0} for k in ["none", "bonferroni", "holm", "fdr_bh"]}
runs = 1_000
for _ in range(runs):
    shift = np.r_[np.full(real, 0.35), np.zeros(m - real)]
    a = rng.normal(0, 1, (m, 100))
    b = rng.normal(shift[:, None], 1, (m, 100))
    p = stats.ttest_ind(a, b, axis=1).pvalue
    for method in results:
        reject = p < 0.05 if method == "none" else multipletests(p, 0.05, method=method)[0]
        results[method]["true"] += reject[:real].sum()
        results[method]["false"] += reject[real:].sum()
for method, r in results.items():
    print(f"{method:11s} real effects found {r['true'] / (runs * real):.3f}   "
          f"false positives per run {r['false'] / runs:.3f}")

# ---- Peeking: checking an A/A test every 500 users
rng = np.random.default_rng(4)
false_pos_peek, false_pos_fixed = 0, 0
runs = 2_000
for _ in range(runs):
    a = rng.binomial(1, 0.40, 10_000)
    b = rng.binomial(1, 0.40, 10_000)                 # no real difference
    stopped = False
    for n in range(500, 10_001, 500):
        p = proportions_ztest([a[:n].sum(), b[:n].sum()], [n, n])[1]
        if p < 0.05:
            stopped = True
            break
    false_pos_peek += stopped
    false_pos_fixed += proportions_ztest([a.sum(), b.sum()], [10_000, 10_000])[1] < 0.05
print(f"false positive rate, single test at the end   {false_pos_fixed / runs:.3f}")
print(f"false positive rate, peeking 20 times         {false_pos_peek / runs:.3f}")
