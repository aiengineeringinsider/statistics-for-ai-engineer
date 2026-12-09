# Companion code, Statistics for AI Engineers, Chapter 9
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Pearson vs Spearman vs Kendall, with and without the retry tail
from data import *
from scipy import stats

df = inference_log()
small = df[df["model"] == "small"]
for name, d in [("all small-model rows", small), ("retries removed", small[small["retried"] == 0])]:
    x, y = d["output_tokens"], d["latency_ms"]
    print(f"{name:22s} cov {np.cov(x, y)[0, 1]:10.0f}   Pearson {stats.pearsonr(x, y)[0]:.3f}   "
          f"Spearman {stats.spearmanr(x, y)[0]:.3f}   Kendall {stats.kendalltau(x, y)[0]:.3f}")

# ---- Point-biserial, Cramer's V, and partial correlation
r_pb, p_pb = stats.pointbiserialr(df["thumbs_up"], np.log(df["latency_ms"]))
print(f"point-biserial thumbs_up vs log latency  r = {r_pb:.3f}")

def cramers_v(a, b):
    table = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))

print(f"Cramer's V model vs region     {cramers_v(df['model'], df['region']):.3f}")
print(f"Cramer's V model vs thumbs_up  {cramers_v(df['model'], df['thumbs_up']):.3f}")

def partial_corr(d, x, y, z):
    zs = np.column_stack([np.ones(len(d)), d[z]])
    rx = d[x] - zs @ np.linalg.lstsq(zs, d[x], rcond=None)[0]
    ry = d[y] - zs @ np.linalg.lstsq(zs, d[y], rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]

d = df.assign(log_lat=np.log(df["latency_ms"]), log_out=np.log(df["output_tokens"]))
print(f"corr(thumbs_up, log_out)                    {d['thumbs_up'].corr(d['log_out']):.3f}")
print(f"partial corr(thumbs_up, log_out | log_lat)  {partial_corr(d, 'thumbs_up', 'log_out', 'log_lat'):.3f}")

# ---- Simple regression: latency on output tokens
import statsmodels.formula.api as smf

clean = df[df["retried"] == 0].assign(log_lat=lambda d: np.log(d["latency_ms"]),
                                      log_out=lambda d: np.log(d["output_tokens"]))
simple = smf.ols("latency_ms ~ output_tokens", data=clean[clean["model"] == "small"]).fit()
print(simple.summary().tables[1])
print(f"R-squared {simple.rsquared:.3f}")

# ---- Multiple regression on the log scale
multi = smf.ols("log_lat ~ log_out + C(model) + C(region, Treatment('us'))", data=clean).fit()
print(multi.summary().tables[1])
print(f"R-squared {multi.rsquared:.3f}   adjusted {multi.rsquared_adj:.3f}")

# ---- Polynomial terms: does latency curve with output length?
d_small = clean[clean["model"] == "small"]
for formula in ["latency_ms ~ output_tokens",
                "latency_ms ~ output_tokens + I(output_tokens**2)",
                "latency_ms ~ output_tokens + I(output_tokens**2) + I(output_tokens**3)"]:
    fit = smf.ols(formula, data=d_small).fit()
    print(f"terms {len(fit.params) - 1}   adj R2 {fit.rsquared_adj:.4f}   AIC {fit.aic:10.1f}")

# ---- R-squared rises with junk features; adjusted R-squared does not
rng = np.random.default_rng(0)
base = d_small.sample(300, random_state=0).reset_index(drop=True)
for k in [0, 5, 20, 50]:
    X = base[["output_tokens"]].assign(**{f"noise{i}": rng.normal(size=len(base)) for i in range(k)})
    fit = smf.ols("latency_ms ~ " + " + ".join(X.columns), data=X.assign(latency_ms=base["latency_ms"])).fit()
    print(f"junk features {k:3d}   R2 {fit.rsquared:.4f}   adjusted R2 {fit.rsquared_adj:.4f}")

# ---- Plot: residuals vs fitted, raw scale and log scale
raw = smf.ols("latency_ms ~ output_tokens + C(model)", data=clean).fit()
logm = smf.ols("log_lat ~ log_out + C(model)", data=clean).fit()
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
for ax, fit, title in [(axes[0], raw, "raw latency"), (axes[1], logm, "log latency")]:
    ax.scatter(fit.fittedvalues, fit.resid, s=2, alpha=0.3, color="#1F4FA8")
    ax.axhline(0, color="#C8102E", lw=1)
    ax.set_title(title, fontsize=9); ax.set_xlabel("fitted")
axes[0].set_ylabel("residual")
savefig("ch09_resid")

# ---- Breusch-Pagan, Durbin-Watson, and Cook's distance
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson

for name, fit in [("raw", raw), ("log", logm)]:
    bp = het_breuschpagan(fit.resid, fit.model.exog)
    print(f"{name}: Breusch-Pagan LM = {bp[0]:8.1f}  p = {bp[1]:.1e}   Durbin-Watson = {durbin_watson(fit.resid):.3f}")

full = smf.ols("log_lat ~ log_out + C(model)", data=df.assign(
    log_lat=np.log(df["latency_ms"]), log_out=np.log(df["output_tokens"]))).fit()
cooks = full.get_influence().cooks_distance[0]
top = np.argsort(cooks)[-20:]
print(f"20 most influential rows: {df['retried'].iloc[top].sum()} are retries")
print(f"robust SEs (HC3) vs classic for output_tokens: "
      f"{raw.get_robustcov_results('HC3').bse[-1]:.3f} vs {raw.bse.iloc[-1]:.3f} (raw model)")

# ---- VIF: cost is almost a function of tokens and model
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

X = sm.add_constant(clean.assign(is_large=(clean["model"] == "large").astype(int))
                    [["output_tokens", "prompt_tokens", "cost_usd", "is_large"]])
vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])],
                index=X.columns[1:])
print(vif.round(2).to_string())
with_cost = smf.ols("latency_ms ~ output_tokens + cost_usd + C(model)", data=clean).fit()
print(f"\noutput_tokens coefficient  without cost {raw.params['output_tokens']:.2f} "
      f"(se {raw.bse['output_tokens']:.2f})   with cost {with_cost.params['output_tokens']:.2f} "
      f"(se {with_cost.bse['output_tokens']:.2f})")

# ---- Logistic regression: what drives a thumbs-up?
logit = smf.logit("thumbs_up ~ log_lat + C(model) + C(region, Treatment('us'))",
                  data=df.assign(log_lat=np.log(df["latency_ms"]))).fit(disp=0)
table = pd.DataFrame({"coef": logit.params, "odds_ratio": np.exp(logit.params),
                      "p": logit.pvalues}).round(4)
print(table)

# ---- Poisson vs negative binomial GLM for output tokens
glm_p = smf.glm("output_tokens ~ C(model)", data=df, family=sm.families.Poisson()).fit()
glm_nb = smf.glm("output_tokens ~ C(model)", data=df,
                 family=sm.families.NegativeBinomial(alpha=0.33)).fit()
for name, fit in [("Poisson", glm_p), ("neg. binomial", glm_nb)]:
    rr = np.exp(fit.params["C(model)[T.small]"])
    lo, hi = np.exp(fit.conf_int().loc["C(model)[T.small]"])
    print(f"{name:14s} rate ratio small/large {rr:.3f}  95% CI [{lo:.3f}, {hi:.3f}]   "
          f"Pearson chi2/df {fit.pearson_chi2 / fit.df_resid:7.2f}")
