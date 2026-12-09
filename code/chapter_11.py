# Companion code, Statistics for AI Engineers, Chapter 11
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Train a logistic regression and a gradient-boosted model
from data import *
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn import metrics

df = inference_log()
X = pd.DataFrame({"log_latency": np.log(df["latency_ms"]), "log_output": np.log(df["output_tokens"]),
                  "log_prompt": np.log(df["prompt_tokens"]), "is_small": (df["model"] == "small").astype(int),
                  "apac": (df["region"] == "apac").astype(int), "eu": (df["region"] == "eu").astype(int)})
y = df["thumbs_up"].to_numpy()
tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, y, groups=df["user_id"]))
models = {"logistic": LogisticRegression(max_iter=1_000),
          "boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)}
scores = {}
for name, m in models.items():
    m.fit(X.iloc[tr], y[tr])
    scores[name] = m.predict_proba(X.iloc[te])[:, 1]
y_te = y[te]
print(f"train {len(tr):,} rows   test {len(te):,} rows   test positive rate {y_te.mean():.3f}")

# ---- Confusion matrix and threshold metrics at t = 0.5
for name, s in scores.items():
    pred = (s >= 0.5).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y_te, pred).ravel()
    print(f"{name:9s} TP {tp:4d} FP {fp:4d} FN {fn:4d} TN {tn:4d}   "
          f"acc {metrics.accuracy_score(y_te, pred):.3f}  prec {metrics.precision_score(y_te, pred):.3f}  "
          f"rec {metrics.recall_score(y_te, pred):.3f}  F1 {metrics.f1_score(y_te, pred):.3f}  "
          f"F2 {metrics.fbeta_score(y_te, pred, beta=2):.3f}")
print(f"always predict 0: accuracy {1 - y_te.mean():.3f}")

# ---- Make positives rare: ROC-AUC holds, PR-AUC collapses
rng = np.random.default_rng(0)
s = scores["boosting"]
pos, neg = np.where(y_te == 1)[0], np.where(y_te == 0)[0]
for rate in [y_te.mean(), 0.10, 0.02]:
    k = int(rate / (1 - rate) * len(neg)) if rate < y_te.mean() else len(pos)
    idx = np.r_[rng.choice(pos, min(k, len(pos)), replace=False), neg]
    print(f"positive rate {y_te[idx].mean():.3f}   ROC-AUC {metrics.roc_auc_score(y_te[idx], s[idx]):.3f}   "
          f"PR-AUC {metrics.average_precision_score(y_te[idx], s[idx]):.3f}")

# ---- Log loss and Brier vs a constant baseline
prior = y[tr].mean()
rows = {"constant (base rate)": np.full(len(y_te), prior), **scores}
for name, p in rows.items():
    print(f"{name:21s} log loss {metrics.log_loss(y_te, p):.4f}   Brier {metrics.brier_score_loss(y_te, p):.4f}   "
          f"ROC-AUC {metrics.roc_auc_score(y_te, p) if p.std() > 0 else 0.5:.3f}")

# ---- Predicting latency: mean vs median predictions, and a p90 predictor
from sklearn.linear_model import LinearRegression
lat = df["latency_ms"].to_numpy()
Z = np.column_stack([np.log(df["output_tokens"]), (df["model"] == "small")])
lin = LinearRegression().fit(Z[tr], np.log(lat[tr]))
log_pred = lin.predict(Z[te])
resid = np.log(lat[tr]) - lin.predict(Z[tr])
preds = {"median (exp of log fit)": np.exp(log_pred),
         "mean (smearing)": np.exp(log_pred) * np.exp(resid).mean(),
         "p90 (log fit + q90 resid)": np.exp(log_pred + np.quantile(resid, 0.9))}
for name, p in preds.items():
    print(f"{name:26s} MAE {metrics.mean_absolute_error(lat[te], p):7.0f}   "
          f"RMSE {metrics.root_mean_squared_error(lat[te], p):7.0f}   "
          f"MAPE {metrics.mean_absolute_percentage_error(lat[te], p):.3f}   "
          f"pinball@0.9 {metrics.mean_pinball_loss(lat[te], p, alpha=0.9):6.0f}   "
          f"share below {np.mean(lat[te] <= p):.3f}")

# ---- Ranking metrics for two retrievers
rng = np.random.default_rng(1)
n_q, n_docs = 300, 40
rel = rng.choice([0, 1, 2, 3], size=(n_q, n_docs), p=[0.75, 0.15, 0.07, 0.03])
retrievers = {"bm25-like": rel + rng.normal(0, 1.6, rel.shape),
              "dense": rel + rng.normal(0, 1.1, rel.shape)}

def ranking_metrics(rel, score, k=10):
    order = np.argsort(-score, axis=1)
    r = np.take_along_axis(rel, order, axis=1)
    binary = r > 0
    p_at_k = binary[:, :k].mean()
    first = np.argmax(binary, axis=1)
    mrr = np.mean(np.where(binary.any(axis=1), 1 / (first + 1), 0))
    prec_at = np.cumsum(binary, axis=1) / np.arange(1, r.shape[1] + 1)
    ap = (prec_at * binary).sum(axis=1) / np.maximum(binary.sum(axis=1), 1)
    ndcg = metrics.ndcg_score(rel, score, k=k)
    return p_at_k, mrr, ap.mean(), ndcg

for name, s_ in retrievers.items():
    p, mrr, map_, ndcg = ranking_metrics(rel, s_)
    print(f"{name:10s} P@10 {p:.3f}   MRR {mrr:.3f}   MAP {map_:.3f}   NDCG@10 {ndcg:.3f}")

# ---- Grouped 5-fold CV and a bootstrap interval for test AUC
from sklearn.model_selection import GroupKFold, cross_val_score
cv_auc = cross_val_score(models["boosting"], X, y, groups=df["user_id"],
                         cv=GroupKFold(5), scoring="roc_auc")
print("fold AUCs:", cv_auc.round(3), f"  mean {cv_auc.mean():.3f}  sd {cv_auc.std(ddof=1):.3f}")

rng = np.random.default_rng(2)
boot = []
for _ in range(1_000):
    i = rng.integers(0, len(y_te), len(y_te))
    boot.append(metrics.roc_auc_score(y_te[i], scores["boosting"][i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"test AUC {metrics.roc_auc_score(y_te, scores['boosting']):.3f}   bootstrap 95% CI [{lo:.3f}, {hi:.3f}]")

# ---- McNemar, paired bootstrap, and 5x2cv t-test: boosting vs logistic
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

correct = {k: ((v >= 0.5) == y_te) for k, v in scores.items()}
table = pd.crosstab(correct["logistic"], correct["boosting"],
                    rownames=["logistic correct"], colnames=["boosting correct"])
print(table)
print(f"McNemar p = {mcnemar(table.values, exact=False, correction=True).pvalue:.3f}")

diffs = []
for _ in range(1_000):
    i = rng.integers(0, len(y_te), len(y_te))
    diffs.append(metrics.roc_auc_score(y_te[i], scores["boosting"][i])
                 - metrics.roc_auc_score(y_te[i], scores["logistic"][i]))
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"AUC difference boosting - logistic {np.mean(diffs):+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]")

def five_by_two_cv(m1, m2, X, y, seed=0):
    d, var = [], []
    for r in range(5):
        skf = StratifiedKFold(2, shuffle=True, random_state=seed + r)
        fold_d = []
        for a, b in skf.split(X, y):
            s1 = clone(m1).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
            s2 = clone(m2).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
            fold_d.append(metrics.roc_auc_score(y[b], s1) - metrics.roc_auc_score(y[b], s2))
        d.append(fold_d[0])
        var.append(np.var(fold_d, ddof=0) * 2)
    t = d[0] / np.sqrt(np.mean(var))
    return t, 2 * stats.t.sf(abs(t), df=5)

t, p = five_by_two_cv(models["boosting"], models["logistic"], X, y)
print(f"5x2cv t = {t:.2f}, p = {p:.3f}")

# ---- Choosing the threshold that minimizes expected cost
val_idx, test_idx = np.array_split(rng.permutation(len(y_te)), 2)
s = scores["boosting"]
cost_fn, cost_fp = 5, 1
grid = np.linspace(0.05, 0.95, 91)

def cost(idx, t):
    pred = s[idx] >= t
    return (cost_fn * np.sum(~pred & (y_te[idx] == 1)) + cost_fp * np.sum(pred & (y_te[idx] == 0))) / len(idx)

best = grid[np.argmin([cost(val_idx, t) for t in grid])]
print(f"best threshold on validation {best:.2f}   (cost-ratio rule 1/(1+5) = {1 / 6:.3f})")
for t in [0.5, best]:
    print(f"threshold {t:.2f}   expected cost per conversation on held-out half {cost(test_idx, t):.3f}")
