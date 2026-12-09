# Companion code, Statistics for AI Engineers, Chapter 8
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Two-proportion z-test: thumbs-up by model
from data import *
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep

df = inference_log()
g = df.groupby("model")["thumbs_up"].agg(["sum", "count"])
z, p = proportions_ztest(g["sum"], g["count"])
lo, hi = confint_proportions_2indep(g.loc["large", "sum"], g.loc["large", "count"],
                                    g.loc["small", "sum"], g.loc["small", "count"])
print(g)
print(f"z = {z:.2f}, p = {p:.1e}")
print(f"difference large - small: {g['sum']['large'] / g['count']['large'] - g['sum']['small'] / g['count']['small']:+.3f}"
      f"   95% CI [{lo:+.3f}, {hi:+.3f}]")

# ---- One-sample t-test: is mean prompt length 400 tokens, as the spec assumes?
sample = df["prompt_tokens"].sample(80, random_state=0)
t, p = stats.ttest_1samp(sample, popmean=400)
print(f"sample mean {sample.mean():.1f}   t = {t:.2f}   p = {p:.4f}")

# ---- Paired vs unpaired: two prompts scored on the same 60 items
rng = np.random.default_rng(7)
difficulty = rng.normal(0, 1.0, 60)                   # shared item difficulty
score_a = 6.0 + difficulty + rng.normal(0, 0.4, 60)
score_b = 6.2 + difficulty + rng.normal(0, 0.4, 60)   # true improvement 0.2
print(f"mean A {score_a.mean():.3f}   mean B {score_b.mean():.3f}")
print(f"Welch (ignores pairing)  p = {stats.ttest_ind(score_b, score_a, equal_var=False).pvalue:.4f}")
print(f"paired t-test            p = {stats.ttest_rel(score_b, score_a).pvalue:.4f}")
print(f"sd of scores {score_a.std(ddof=1):.3f}   sd of differences {(score_b - score_a).std(ddof=1):.3f}")

# ---- Chi-square: goodness of fit and independence
observed = df["region"].value_counts().reindex(["us", "eu", "apac"])
expected = np.array([0.50, 0.30, 0.20]) * len(df)
chi2, p = stats.chisquare(observed, expected)
print("region mix vs planned 50/30/20:")
print(f"  observed {observed.tolist()}   expected {expected.astype(int).tolist()}")
print(f"  chi2 = {chi2:.2f}, p = {p:.3f}")

table = pd.crosstab(df["model"], df["region"])
chi2, p, dof, exp = stats.chi2_contingency(table)
print(f"model vs region independence: chi2 = {chi2:.2f}, dof = {dof}, p = {p:.3f}")

# ---- Fisher's exact test on a small red-team result
#               jailbroken  held
red_team = [[2, 38],         # new safety prompt
            [9, 31]]         # old safety prompt
odds, p = stats.fisher_exact(red_team)
print(f"jailbreak rate new {2 / 40:.3f}   old {9 / 40:.3f}")
print(f"Fisher exact p = {p:.4f}   odds ratio = {odds:.3f}")
chi2, p_chi, _, exp = stats.chi2_contingency(red_team)
print(f"chi-square p = {p_chi:.4f}   smallest expected count = {exp.min():.1f}")

# ---- One-way ANOVA and Tukey HSD: log latency by region (small model)
from statsmodels.stats.multicomp import pairwise_tukeyhsd

small = df[df["model"] == "small"].assign(log_lat=lambda d: np.log(d["latency_ms"]))
groups = [g["log_lat"].to_numpy() for _, g in small.groupby("region")]
F, p = stats.f_oneway(*groups)
print(f"one-way ANOVA: F = {F:.2f}, p = {p:.4f}")
print(pairwise_tukeyhsd(small["log_lat"], small["region"]).summary())

# ---- Two-way ANOVA with interaction: model x region
import statsmodels.api as sm
import statsmodels.formula.api as smf

d = df.assign(log_lat=np.log(df["latency_ms"]))
fit = smf.ols("log_lat ~ C(model) * C(region)", data=d).fit()
print(sm.stats.anova_lm(fit, typ=2).round(4))

# ---- Shapiro-Wilk and Levene
rng_ = np.random.default_rng(1)
lat_s = df.loc[df["model"] == "small", "latency_ms"].to_numpy()
for n in [30, 300, 3_000]:
    x = rng_.choice(lat_s, n, replace=False)
    print(f"n = {n:5d}  Shapiro p raw {stats.shapiro(x).pvalue:.1e}   "
          f"log {stats.shapiro(np.log(x)).pvalue:.1e}")
lat_l = df.loc[df["model"] == "large", "latency_ms"]
W, p = stats.levene(np.log(lat_s), np.log(lat_l))
print(f"Levene log latency small vs large: W = {W:.2f}, p = {p:.1e}")

# ---- Rank-based and distribution tests
apac = small.loc[small["region"] == "apac", "latency_ms"]
us = small.loc[small["region"] == "us", "latency_ms"]
print(f"Mann-Whitney APAC vs US (raw)   p = {stats.mannwhitneyu(apac, us).pvalue:.4f}")
print(f"Welch t APAC vs US (raw)        p = {stats.ttest_ind(apac, us, equal_var=False).pvalue:.4f}")
print(f"Wilcoxon paired prompts B vs A  p = {stats.wilcoxon(score_b, score_a).pvalue:.4f}")
print(f"Kruskal-Wallis regions (raw)    p = {stats.kruskal(*[g['latency_ms'] for _, g in small.groupby('region')]).pvalue:.4f}")

week1 = df.loc[df["ts"] < "2026-11-08", "latency_ms"]
week2 = df.loc[df["ts"] >= "2026-11-08", "latency_ms"]
print(f"KS week 1 vs week 2             p = {stats.ks_2samp(week1, week2).pvalue:.4f}")
print(f"KS week 1 vs week 2 x 1.10      p = {stats.ks_2samp(week1, week2 * 1.10).pvalue:.4f}")
