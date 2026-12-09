# Companion code, Statistics for AI Engineers, Chapter 2
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Profile every column
from data import *
from scipy import stats

df = inference_log()

def profile(frame):
    rows = []
    for c in frame.columns:
        s = frame[c]
        rows.append({"column": c, "dtype": str(s.dtype), "missing": s.isna().mean(),
                     "distinct": s.nunique(),
                     "min": f"{s.min():g}" if s.dtype != object else "",
                     "max": f"{s.max():g}" if s.dtype != object else ""})
    return pd.DataFrame(rows).set_index("column")

print(profile(df.drop(columns="ts")))

# ---- Bivariate: metrics by model
summary = df.groupby("model").agg(
    requests=("latency_ms", "size"),
    p50_latency=("latency_ms", "median"),
    p99_latency=("latency_ms", lambda s: s.quantile(0.99)),
    mean_out_tokens=("output_tokens", "mean"),
    thumbs_up=("thumbs_up", "mean"))
print(summary.T.round(3))

# ---- Multivariate: thumbs-up by model within latency bands
band = pd.qcut(df["latency_ms"], 4, labels=["fast", "medium", "slow", "slowest"])
print(df.pivot_table(index=band, columns="model", values="thumbs_up",
                     aggfunc="mean", observed=True).round(3))

# ---- Plot: Q-Q plots of latency, raw and log
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
for ax, x, title in [(axes[0], df["latency_ms"], "latency vs normal"),
                     (axes[1], np.log(df["latency_ms"]), "log latency vs normal")]:
    (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm")
    ax.scatter(osm, osr, s=2, color="#1F4FA8")
    ax.plot(osm, slope * osm + intercept, color="#C8102E", lw=1.2)
    ax.set_title(f"{title} (r = {r:.3f})", fontsize=9)
    ax.set_xlabel("normal quantiles")
savefig("ch02_qq")

# ---- Spearman correlation matrix
cols = ["prompt_tokens", "output_tokens", "latency_ms", "cost_usd", "thumbs_up", "rating"]
print(df[cols].corr(method="spearman").round(2))

# ---- Cross tabulation of model by region
print(pd.crosstab(df["model"], df["region"], normalize="index").round(3))

# ---- Three outlier rules on raw latency
lat = df["latency_ms"]
truth = df["retried"] == 1

def iqr_flags(x, k=1.5):
    q1, q3 = x.quantile([0.25, 0.75])
    return (x < q1 - k * (q3 - q1)) | (x > q3 + k * (q3 - q1))

rules = {
    "IQR": iqr_flags(lat),
    "z-score": ((lat - lat.mean()) / lat.std()).abs() > 3,
    "robust z": ((lat - lat.median()) / stats.median_abs_deviation(lat, scale="normal")).abs() > 3.5,
}
for name, flag in rules.items():
    print(f"{name:9s} flagged {flag.sum():5d}  true retries caught {(flag & truth).sum():3d}/{truth.sum()}")

# ---- Outlier rule on log latency, per model
flag = np.log(lat).groupby(df["model"]).transform(lambda x: iqr_flags(x, k=1.5))
print(f"log + per-model IQR flagged {flag.sum()}  "
      f"true retries caught {(flag & truth).sum()}/{truth.sum()}")
precision = (flag & truth).sum() / flag.sum()
print(f"precision {precision:.2f}")

# ---- Does missingness depend on observed columns?
miss = df["rating"].isna()
print("missing share by model:")
print(miss.groupby(df["model"]).mean().round(3).to_string())
table = pd.crosstab(df["model"], miss)
chi2, p, dof, _ = stats.chi2_contingency(table)
print(f"chi-square test model vs missing: chi2 = {chi2:.1f}, p = {p:.1e}")
print("\nmedian latency when rating missing vs present:")
print(lat.groupby(miss).median().rename({False: "present", True: "missing"}).to_string())

# ---- Mean imputation shrinks variance and correlation
r = df["rating"]
imputed = r.fillna(r.mean())
print(f"variance observed {r.var():.3f}   after mean imputation {imputed.var():.3f}")
print(f"corr(rating, output_tokens) observed {r.corr(df['output_tokens']):.3f}   "
      f"imputed {imputed.corr(df['output_tokens']):.3f}")
by_group = r.fillna(r.groupby(df["model"]).transform("mean"))
print(f"group-mean imputation variance {by_group.var():.3f}")
print(f"mean rating: complete cases {r.mean():.3f}   group-imputed {by_group.mean():.3f}")

# ---- Scan for features that predict the target too well
from sklearn.metrics import roc_auc_score

target = df["thumbs_up"]
for col in ["output_tokens", "latency_ms", "cost_usd", "prompt_tokens", "rating"]:
    x = df[col]
    ok = x.notna()
    auc = roc_auc_score(target[ok], x[ok])
    print(f"{col:14s} single-feature AUC {max(auc, 1 - auc):.3f}")
