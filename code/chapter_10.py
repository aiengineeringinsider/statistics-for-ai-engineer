# Companion code, Statistics for AI Engineers, Chapter 10
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Three scalers on latency with a retry tail
from data import *
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer

df = inference_log()
lat = df[["latency_ms"]].to_numpy()
bulk = (df["retried"] == 0).to_numpy()
for scaler in [StandardScaler(), MinMaxScaler(), RobustScaler()]:
    z = scaler.fit_transform(lat).ravel()
    lo, hi = np.percentile(z[bulk], [5, 95])
    print(f"{type(scaler).__name__:15s} 5-95% of normal requests span [{lo:6.3f}, {hi:6.3f}]   "
          f"max {z.max():7.2f}")

# ---- Log, Box-Cox, and Yeo-Johnson on skewed features
for col in ["latency_ms", "output_tokens", "cost_usd"]:
    x = df[[col]].to_numpy()
    bc = PowerTransformer(method="box-cox").fit(x)
    yj = PowerTransformer(method="yeo-johnson").fit(x)
    print(f"{col:14s} skew raw {stats.skew(x.ravel()):6.2f}   log {stats.skew(np.log(x.ravel())):6.2f}   "
          f"box-cox {stats.skew(bc.transform(x).ravel()):6.2f} (lambda {bc.lambdas_[0]:5.2f})   "
          f"yeo-johnson {stats.skew(yj.transform(x).ravel()):6.2f}")

# ---- Target encoding leakage on user_id
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import roc_auc_score

train, test = train_test_split(df, test_size=0.3, random_state=0)
y_tr, y_te = train["thumbs_up"], test["thumbs_up"]
prior = y_tr.mean()

# naive: encode each user with its mean thumbs-up over ALL training rows (including the row itself)
naive_map = train.groupby("user_id")["thumbs_up"].mean()
enc_tr_naive = train["user_id"].map(naive_map)

# out-of-fold: each training row is encoded from the other folds only, with smoothing
def smoothed_means(frame, k=10):
    g = frame.groupby("user_id")["thumbs_up"].agg(["sum", "count"])
    return (g["sum"] + k * prior) / (g["count"] + k)

enc_tr_oof = pd.Series(index=train.index, dtype=float)
for fit_idx, enc_idx in KFold(5, shuffle=True, random_state=0).split(train):
    m = smoothed_means(train.iloc[fit_idx])
    enc_tr_oof.iloc[enc_idx] = train["user_id"].iloc[enc_idx].map(m).fillna(prior).to_numpy()
enc_te = test["user_id"].map(smoothed_means(train)).fillna(prior)

print(f"naive target encoding   train AUC {roc_auc_score(y_tr, enc_tr_naive):.3f}   "
      f"test AUC {roc_auc_score(y_te, test['user_id'].map(naive_map).fillna(prior)):.3f}")
print(f"out-of-fold + smoothing train AUC {roc_auc_score(y_tr, enc_tr_oof):.3f}   "
      f"test AUC {roc_auc_score(y_te, enc_te):.3f}")

# ---- Build a feature matrix with known noise columns
rng = np.random.default_rng(0)
X = pd.DataFrame({
    "log_latency": np.log(df["latency_ms"]),
    "log_output": np.log(df["output_tokens"]),
    "log_prompt": np.log(df["prompt_tokens"]),
    "is_small": (df["model"] == "small").astype(int),
    "region_apac": (df["region"] == "apac").astype(int),
    "region_eu": (df["region"] == "eu").astype(int),
    "retried": df["retried"],
    "constant": 1.0,
    **{f"noise_{i}": rng.normal(size=len(df)) for i in range(5)},
})
y = df["thumbs_up"]
print(X.shape)

# ---- Variance threshold, ANOVA F, chi-square, and mutual information
from sklearn.feature_selection import VarianceThreshold, f_classif, chi2, mutual_info_classif

vt = VarianceThreshold(threshold=1e-3).fit(X)
print("dropped by variance threshold:", list(X.columns[~vt.get_support()]))
Xv = X.loc[:, vt.get_support()]
F, pF = f_classif(Xv, y)
mi = mutual_info_classif(Xv, y, random_state=0)
nonneg = Xv.columns[(Xv >= 0).all()]
chi, pchi = chi2(Xv[nonneg], y)
scores = pd.DataFrame({"F": F, "p_F": pF, "MI": mi}, index=Xv.columns)
scores.loc[nonneg, "chi2"] = chi
print(scores.sort_values("F", ascending=False).to_string(float_format=lambda v: f"{v:.4f}"))

# ---- Where the F-test fails and mutual information does not
rng = np.random.default_rng(1)
x = rng.normal(size=5_000)
y_nl = (np.abs(x) > 1).astype(int)                  # depends on |x|, not on the sign of x
print(f"F-test p = {f_classif(x.reshape(-1, 1), y_nl)[1][0]:.3f}   "
      f"MI = {mutual_info_classif(x.reshape(-1, 1), y_nl, random_state=0)[0]:.3f}")

# ---- PCA on correlated size features
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

size = pd.DataFrame({"log_output": np.log(df["output_tokens"]),
                     "log_latency": np.log(df["latency_ms"]),
                     "log_cost": np.log(df["cost_usd"]),
                     "log_prompt": np.log(df["prompt_tokens"])})
pipe = make_pipeline(StandardScaler(), PCA()).fit(size)
pca = pipe.named_steps["pca"]
print("explained variance ratio:", pca.explained_variance_ratio_.round(3))
print(pd.DataFrame(pca.components_[:2], columns=size.columns, index=["PC1", "PC2"]).round(3))

# ---- LDA: one direction that separates the two models
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score

feats = size[["log_output", "log_latency", "log_prompt"]]
target = df["model"]
lda = LinearDiscriminantAnalysis()
acc = cross_val_score(lda, feats, target, cv=5).mean()
lda.fit(feats, target)
print(f"LDA 5-fold accuracy predicting model: {acc:.3f}   (majority class {target.value_counts(normalize=True).max():.3f})")
print("discriminant coefficients:", {c: round(float(v), 3) for c, v in zip(feats.columns, lda.coef_[0])})
