# Companion code, Statistics for AI Engineers, Chapter 23
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Case 2: decompose a metric drop into mix and within-segment effects
from data import *
from scipy import stats
rng = np.random.default_rng(23)
segments = ["chat", "writing", "coding"]
before_share = np.array([0.55, 0.30, 0.15]); after_share = np.array([0.40, 0.25, 0.35])
before_rate = np.array([0.46, 0.40, 0.28]); after_rate = np.array([0.47, 0.41, 0.29])   # better in every segment
n_week = 60_000
def week(share, rate):
    seg = rng.choice(3, n_week, p=share)
    return pd.DataFrame({"segment": np.array(segments)[seg], "up": rng.random(n_week) < rate[seg]})
b, a = week(before_share, before_rate), week(after_share, after_rate)
print(f"overall: before {b['up'].mean():.4f}   after {a['up'].mean():.4f}")
tab = pd.DataFrame({"share_before": b["segment"].value_counts(normalize=True),
                    "share_after": a["segment"].value_counts(normalize=True),
                    "rate_before": b.groupby("segment")["up"].mean(),
                    "rate_after": a.groupby("segment")["up"].mean()}).loc[segments]
print(tab.round(4))
mix_effect = ((tab["share_after"] - tab["share_before"]) * tab["rate_before"]).sum()
rate_effect = (tab["share_after"] * (tab["rate_after"] - tab["rate_before"])).sum()
print(f"change {a['up'].mean() - b['up'].mean():+.4f} = mix effect {mix_effect:+.4f} + within-segment effect {rate_effect:+.4f}")

# ---- Case 5: find where the tail lives
rng = np.random.default_rng(5)
n = 60_000
replica = rng.integers(0, 12, n)
out_tokens = rng.negative_binomial(3, 3 / (3 + 200), n) + 1
lat = (90 + 9 * out_tokens) * rng.lognormal(0, 0.25, n)
bad = replica == 7                                         # one replica with a degraded GPU
lat = np.where(bad & (rng.random(n) < 0.25), lat * 3.0, lat)
d = pd.DataFrame({"replica": replica, "lat": lat, "long": out_tokens > 400})
print(f"overall p50 {np.percentile(lat, 50):.0f} ms   p99 {np.percentile(lat, 99):.0f} ms")
per_rep = d.groupby("replica")["lat"].quantile(0.99)
print("p99 by replica (ms):", per_rep.round(0).astype(int).to_dict())
share = (d.loc[d["lat"] > np.percentile(lat, 99), "replica"] == 7).mean()
print(f"share of requests above fleet p99 served by replica 7: {share:.2f}   (its traffic share {bad.mean():.2f})")
print(f"fleet p99 without replica 7: {np.percentile(lat[~bad], 99):.0f} ms")

# ---- Case 7: precision at production prevalence
recall, test_prev = 0.90, 0.50
fpr = recall * test_prev * (1 - 0.90) / (0.90 * (1 - test_prev))     # from 90% precision on the test set
print(f"implied false positive rate {fpr:.3f}")
for prev in [0.50, 0.05, 0.02, 0.01]:
    prec = recall * prev / (recall * prev + fpr * (1 - prev))
    print(f"prevalence {prev:.2f}   precision {prec:.3f}")

# ---- Case 9: repeated cross-validation, naive vs corrected resampled t-test
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

Xb, yb = load_breast_cancer(return_X_y=True)
yb = 1 - yb                                              # 1 = malignant
print(f"{len(yb)} patients, {Xb.shape[1]} features, malignant share {yb.mean():.3f}")
logit_m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5_000))
boost_m = HistGradientBoostingClassifier(random_state=0)
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=0)
auc_l, auc_b = [], []
for tr, te in cv.split(Xb, yb):
    auc_l.append(roc_auc_score(yb[te], logit_m.fit(Xb[tr], yb[tr]).predict_proba(Xb[te])[:, 1]))
    auc_b.append(roc_auc_score(yb[te], boost_m.fit(Xb[tr], yb[tr]).predict_proba(Xb[te])[:, 1]))
d = np.array(auc_b) - np.array(auc_l)
naive_p = stats.ttest_1samp(d, 0).pvalue
n_test, n_train = len(yb) / 10, len(yb) * 9 / 10
t_corr = d.mean() / np.sqrt(d.var(ddof=1) * (1 / d.size + n_test / n_train))   # Nadeau-Bengio
corr_p = 2 * stats.t.sf(abs(t_corr), d.size - 1)
print(f"mean AUC  logistic {np.mean(auc_l):.4f}   boosting {np.mean(auc_b):.4f}   difference {d.mean():+.4f}")
print(f"paired t-test on 50 folds        p = {naive_p:.4f}")
print(f"corrected resampled t-test       p = {corr_p:.4f}")

# ---- Case 9: calibration and a high-recall operating point
skf = StratifiedKFold(10, shuffle=True, random_state=1)
oof = {name: cross_val_predict(m, Xb, yb, cv=skf, method="predict_proba")[:, 1]
       for name, m in [("logistic", logit_m), ("boosting", boost_m)]}
for name, p_ in oof.items():
    print(f"{name:8s} out-of-fold Brier {brier_score_loss(yb, p_):.4f}")
p_ = oof["logistic"]
thr = np.sort(p_[yb == 1])[int(np.floor(0.02 * yb.sum()))]       # keep at least 98% recall
flag = p_ >= thr
rng_c = np.random.default_rng(9); spec_boot = []
for _ in range(2_000):
    i = rng_c.integers(0, len(yb), len(yb))
    spec_boot.append(np.mean(~flag[i][yb[i] == 0]))
print(f"threshold {thr:.3f}: recall {flag[yb == 1].mean():.3f}   specificity {np.mean(~flag[yb == 0]):.3f}   "
      f"95% bootstrap CI for specificity [{np.percentile(spec_boot, 2.5):.3f}, {np.percentile(spec_boot, 97.5):.3f}]")
print(f"benign samples sent to review: {np.sum(flag & (yb == 0))} of {np.sum(yb == 0)}")

# ---- Case 10: random k-fold vs a time-ordered backtest
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings("ignore")

co2 = sm.datasets.co2.load_pandas().data["co2"].resample("W").mean().interpolate()
yc = co2.to_numpy(); tc = np.arange(len(yc))
def design(t):
    w = 2 * np.pi * t / 52.18
    return np.column_stack([np.ones_like(t), t, t ** 2, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])

kfold_mae = []
for tr, te in KFold(5, shuffle=True, random_state=0).split(tc):
    beta = np.linalg.lstsq(design(tc[tr]), yc[tr], rcond=None)[0]
    kfold_mae.append(np.mean(np.abs(yc[te] - design(tc[te]) @ beta)))

H = 52
origins = list(range(len(yc) - 10 * H, len(yc) - H + 1, H))     # ten one-year backtests
mae = {"seasonal naive": [], "trend + seasonal regression": [], "Holt-Winters": []}
resid_hw = []
for o in origins:
    tr, te = slice(0, o), slice(o, o + H)
    mae["seasonal naive"].append(np.mean(np.abs(yc[te] - yc[o - H:o])))
    beta = np.linalg.lstsq(design(tc[tr]), yc[tr], rcond=None)[0]
    mae["trend + seasonal regression"].append(np.mean(np.abs(yc[te] - design(tc[te]) @ beta)))
    fc = ExponentialSmoothing(yc[tr], trend="add", seasonal="add", seasonal_periods=52).fit().forecast(H)
    mae["Holt-Winters"].append(np.mean(np.abs(yc[te] - fc)))
    resid_hw.append(yc[te] - fc)
print(f"{len(yc)} weeks, {co2.index[0]:%Y-%m} to {co2.index[-1]:%Y-%m}")
print(f"regression, random 5-fold CV         MAE {np.mean(kfold_mae):.3f} ppm")
for name, v in mae.items():
    print(f"{name:28s} backtest MAE {np.mean(v):.3f} ppm   (worst year {np.max(v):.3f})")

# ---- Case 10: an honest interval from backtest residuals
early, late = np.concatenate(resid_hw[:5]), np.concatenate(resid_hw[5:])
q = np.quantile(np.abs(early), 0.9)
print(f"90% interval half-width from the first five backtest years: +/-{q:.2f} ppm")
print(f"coverage on the last five backtest years: {np.mean(np.abs(late) <= q):.3f}")
