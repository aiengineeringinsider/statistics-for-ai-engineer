# Companion code, Statistics for AI Engineers, Chapter 16
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Ensemble disagreement grows outside the training range
from data import *
from scipy import stats
from sklearn.neural_network import MLPRegressor

df = inference_log()
d = df[(df["model"] == "small") & (df["retried"] == 0) & df["output_tokens"].between(50, 600)]
X_tr = (d[["output_tokens"]].to_numpy() / 1_000.0)
y_tr = np.log(d["latency_ms"].to_numpy())
members = [MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=2_000, random_state=s).fit(X_tr, y_tr)
           for s in range(5)]
resid_sd = np.std(y_tr - np.mean([m.predict(X_tr) for m in members], axis=0))
for tokens in [100, 400, 600, 900, 1_500]:
    preds = np.array([m.predict([[tokens / 1_000.0]])[0] for m in members])
    print(f"{tokens:5d} tokens  ensemble mean {np.exp(preds.mean()):7.0f} ms   "
          f"member spread (sd, log) {preds.std():.3f}   noise sd (log) {resid_sd:.3f}")

# ---- Three classifiers and their expected calibration error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

X = pd.DataFrame({"log_latency": np.log(df["latency_ms"]), "log_output": np.log(df["output_tokens"]),
                  "is_small": (df["model"] == "small").astype(int)})
y = df["thumbs_up"].to_numpy()
gss = GroupShuffleSplit(1, test_size=0.4, random_state=0)
tr, rest = next(gss.split(X, y, groups=df["user_id"]))
cal, te = rest[: len(rest) // 2], rest[len(rest) // 2:]          # calibration and test halves
models = {"logistic": LogisticRegression(max_iter=1_000),
          "boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0),
          "balanced logistic": LogisticRegression(class_weight="balanced", max_iter=1_000)}
probs = {name: m.fit(X.iloc[tr], y[tr]).predict_proba(X)[:, 1] for name, m in models.items()}

def ece(y_true, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return sum(np.mean(idx == b) * abs(y_true[idx == b].mean() - p[idx == b].mean())
               for b in range(bins) if np.any(idx == b))

for name, p in probs.items():
    print(f"{name:18s} ECE {ece(y[te], p[te]):.4f}   Brier {brier_score_loss(y[te], p[te]):.4f}   "
          f"AUC {roc_auc_score(y[te], p[te]):.3f}   mean prediction {p[te].mean():.3f} vs rate {y[te].mean():.3f}")

# ---- Plot: reliability diagram
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.plot([0, 1], [0, 1], color="#55607A", lw=1, ls="--", label="perfect calibration")
for name, p in probs.items():
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p[te], edges) - 1, 0, 9)
    pts = [(p[te][idx == b].mean(), y[te][idx == b].mean()) for b in range(10) if np.sum(idx == b) >= 20]
    ax.plot(*zip(*pts), marker="o", lw=1.3, label=name)
ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed thumbs-up rate")
ax.legend(frameon=False, fontsize=7)
savefig("ch16_reliability")

# ---- Platt, isotonic, and temperature scaling on the miscalibrated model
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize_scalar

p_raw = probs["balanced logistic"]
logit = np.log(p_raw / (1 - p_raw))
platt = LogisticRegression().fit(logit[cal].reshape(-1, 1), y[cal])
iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw[cal], y[cal])
nll = lambda T: -np.mean(y[cal] * np.log(1 / (1 + np.exp(-logit[cal] / T)))
                         + (1 - y[cal]) * np.log(1 - 1 / (1 + np.exp(-logit[cal] / T))))
T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
fixed = {"raw": p_raw[te],
         "Platt": platt.predict_proba(logit[te].reshape(-1, 1))[:, 1],
         "isotonic": iso.predict(p_raw[te]),
         f"temperature (T = {T:.2f})": 1 / (1 + np.exp(-logit[te] / T))}
for name, p in fixed.items():
    print(f"{name:22s} ECE {ece(y[te], p):.4f}   Brier {brier_score_loss(y[te], p):.4f}   "
          f"AUC {roc_auc_score(y[te], p):.3f}")

# ---- Ensemble spread flags out-of-range inputs
grid_tokens = np.array([100, 300, 500, 700, 1_000, 1_400])
spread = np.array([np.std([m.predict([[t / 1_000.0]])[0] for m in members]) for t in grid_tokens])
threshold = np.quantile([np.std([m.predict([[t]])[0] for m in members])
                         for t in X_tr[::50, 0]], 0.99)
for t, s in zip(grid_tokens, spread):
    print(f"{t:5d} tokens  spread {s:.3f}   {'ABSTAIN' if s > threshold else 'answer'}")
print(f"threshold (99th pct of in-range spread) {threshold:.3f}")

# ---- Split conformal 90 percent intervals for log latency
from sklearn.linear_model import LinearRegression
Z = np.column_stack([np.log(df["output_tokens"]), (df["model"] == "small").astype(int)])
ylog = np.log(df["latency_ms"].to_numpy())
reg = LinearRegression().fit(Z[tr], ylog[tr])
alpha = 0.10
scores_cal = np.abs(ylog[cal] - reg.predict(Z[cal]))
n_cal = len(cal)
q_hat = np.quantile(scores_cal, np.ceil((n_cal + 1) * (1 - alpha)) / n_cal, method="higher")
pred_te = reg.predict(Z[te])
inside = np.abs(ylog[te] - pred_te) <= q_hat
print(f"q_hat {q_hat:.3f} (log scale)   interval multiplies/divides latency by {np.exp(q_hat):.2f}")
print(f"overall test coverage {inside.mean():.3f}   (target {1 - alpha:.2f})")
for g in ["small", "large"]:
    m = df["model"].to_numpy()[te] == g
    print(f"  coverage for {g:5s} model {inside[m].mean():.3f}")

# ---- Mondrian conformal: one quantile per model
model_arr = df["model"].to_numpy()
for g in ["small", "large"]:
    c = cal[model_arr[cal] == g]; t = te[model_arr[te] == g]
    s = np.abs(ylog[c] - reg.predict(Z[c]))
    q = np.quantile(s, np.ceil((len(c) + 1) * (1 - alpha)) / len(c), method="higher")
    cov = np.mean(np.abs(ylog[t] - reg.predict(Z[t])) <= q)
    print(f"{g:5s} model  q_hat {q:.3f}   test coverage {cov:.3f}")

# ---- Confidence interval for the mean vs prediction interval for one request
import statsmodels.formula.api as smf
fit = smf.ols("log_lat ~ log_out + C(model)",
              data=pd.DataFrame({"log_lat": ylog[tr], "log_out": Z[tr, 0],
                                 "model": df["model"].to_numpy()[tr]})).fit()
new = pd.DataFrame({"log_out": [np.log(200)], "model": ["small"]})
sf = fit.get_prediction(new).summary_frame(alpha=0.05)
print(f"prediction (median latency) {np.exp(sf['mean'].iloc[0]):6.0f} ms")
print(f"95% CI for the mean         [{np.exp(sf['mean_ci_lower'].iloc[0]):6.0f}, {np.exp(sf['mean_ci_upper'].iloc[0]):6.0f}] ms")
print(f"95% prediction interval     [{np.exp(sf['obs_ci_lower'].iloc[0]):6.0f}, {np.exp(sf['obs_ci_upper'].iloc[0]):6.0f}] ms")
