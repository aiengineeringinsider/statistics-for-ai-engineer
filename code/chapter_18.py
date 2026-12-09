# Companion code, Statistics for AI Engineers, Chapter 18
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Naive comparison vs the true effect
from data import *
from scipy import stats
import statsmodels.formula.api as smf

s = streaming_study()
true_ate = (s["y1"] - s["y0"]).mean()
naive = s.loc[s["streaming"] == 1, "thumbs_up"].mean() - s.loc[s["streaming"] == 0, "thumbs_up"].mean()
print(f"true ATE        {true_ate:+.4f}")
print(f"naive difference {naive:+.4f}")
print(s.groupby("streaming")[["tenure", "mobile"]].mean().round(3))

# ---- Collider bias: filtering on a common effect
rng = np.random.default_rng(0)
n = 50_000
answer_quality = rng.normal(0, 1, n)
latency = rng.normal(0, 1, n)                          # independent of quality by construction
featured = (answer_quality - latency + rng.normal(0, 0.5, n)) > 1.0   # shown in a showcase if good and fast
print(f"corr(quality, latency), all answers      {np.corrcoef(answer_quality, latency)[0, 1]:+.3f}")
print(f"corr(quality, latency), featured answers {np.corrcoef(answer_quality[featured], latency[featured])[0, 1]:+.3f}")

# ---- Regression to the mean: the "fixed" worst prompts
rng = np.random.default_rng(1)
true_quality = rng.normal(0.70, 0.05, 200)                  # 200 prompts, true pass rates
week1 = rng.binomial(50, true_quality) / 50                 # 50 eval items each week
week2 = rng.binomial(50, true_quality) / 50                 # no change at all
worst = np.argsort(week1)[:20]
print(f"worst 20 prompts: week 1 mean {week1[worst].mean():.3f}   week 2 mean {week2[worst].mean():.3f}   "
      f"(true mean {true_quality[worst].mean():.3f})")
print(f"all prompts:      week 1 mean {week1.mean():.3f}   week 2 mean {week2.mean():.3f}")

# ---- Regression adjustment, IPW, and propensity matching
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

X = s[["tenure", "mobile"]].to_numpy()
t = s["streaming"].to_numpy(); y = s["thumbs_up"].to_numpy()
ps = LogisticRegression().fit(X, t).predict_proba(X)[:, 1]

out = smf.logit("thumbs_up ~ streaming * mobile + tenure", data=s).fit(disp=0)
ra = (out.predict(s.assign(streaming=1)) - out.predict(s.assign(streaming=0))).mean()

w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
ipw = (np.sum(w * t * y) / np.sum(w * t)) - (np.sum(w * (1 - t) * y) / np.sum(w * (1 - t)))

logit_ps = np.log(ps / (1 - ps)).reshape(-1, 1)
nn = NearestNeighbors(n_neighbors=1).fit(logit_ps[t == 0])
_, idx = nn.kneighbors(logit_ps[t == 1])
att_match = (y[t == 1] - y[t == 0][idx.ravel()]).mean()
true_att = (s["y1"] - s["y0"])[t == 1].mean()

print(f"true ATE {true_ate:+.4f}   true ATT {true_att:+.4f}   naive {naive:+.4f}")
print(f"regression adjustment (ATE) {ra:+.4f}")
print(f"inverse propensity weighting (ATE) {ipw:+.4f}")
print(f"propensity matching (ATT) {att_match:+.4f}")

# ---- Overlap and balance diagnostics
print(f"propensity range: treated [{ps[t == 1].min():.3f}, {ps[t == 1].max():.3f}]   "
      f"control [{ps[t == 0].min():.3f}, {ps[t == 0].max():.3f}]")
print(f"max IPW weight {w.max():.1f}   share of weight in top 1% of units "
      f"{np.sort(w)[-len(w) // 100:].sum() / w.sum():.3f}")
def smd(x, t, w=None):
    w = np.ones_like(x) if w is None else w
    m1, m0 = np.average(x[t == 1], weights=w[t == 1]), np.average(x[t == 0], weights=w[t == 0])
    v1 = np.average((x[t == 1] - m1) ** 2, weights=w[t == 1])
    v0 = np.average((x[t == 0] - m0) ** 2, weights=w[t == 0])
    return (m1 - m0) / np.sqrt((v1 + v0) / 2)
for j, name in enumerate(["tenure", "mobile"]):
    print(f"SMD {name:6s} before {smd(X[:, j], t):+.3f}   after IPW {smd(X[:, j], t, w):+.3f}")

# ---- Plot: propensity score overlap
fig, ax = plt.subplots()
bins = np.linspace(0, 1, 41)
ax.hist(ps[t == 0], bins=bins, alpha=0.6, color="#55607A", label="no streaming", density=True)
ax.hist(ps[t == 1], bins=bins, alpha=0.6, color="#1F4FA8", label="streaming", density=True)
ax.set_xlabel("estimated propensity to use streaming"); ax.set_ylabel("density"); ax.legend(frameon=False)
savefig("ch18_overlap")

# ---- Difference-in-differences for a staged rollout
rng = np.random.default_rng(2)
rows = []
for region, base in [("eu", 0.62), ("us", 0.58), ("apac", 0.60)]:
    for day in range(1, 29):
        trend = 0.0015 * day                               # shared upward trend
        effect = 0.02 if (region == "eu" and day >= 15) else 0.0
        n_day = 20_000
        rate = rng.binomial(n_day, base + trend + effect) / n_day
        rows.append({"region": region, "day": day, "sat": rate,
                     "treated": int(region == "eu"), "post": int(day >= 15)})
panel = pd.DataFrame(rows)
eu = panel[panel["treated"] == 1]
before_after = eu.loc[eu["post"] == 1, "sat"].mean() - eu.loc[eu["post"] == 0, "sat"].mean()
g = panel.groupby(["treated", "post"])["sat"].mean()
did = (g[1, 1] - g[1, 0]) - (g[0, 1] - g[0, 0])
reg = smf.ols("sat ~ treated * post + C(day)", data=panel).fit(cov_type="cluster",
                                                               cov_kwds={"groups": panel["region"]})
print(f"naive before/after in EU {before_after:+.4f}   (truth +0.0200)")
print(f"difference-in-differences {did:+.4f}")
print(f"regression DiD coefficient {reg.params['treated:post']:+.4f}")
pre = panel[panel["post"] == 0]
pre_trend = smf.ols("sat ~ day * treated", data=pre).fit()
print(f"pre-period trend difference (EU minus others) {pre_trend.params['day:treated']:+.5f} per day   "
      f"p = {pre_trend.pvalues['day:treated']:.2f}")

# ---- Plot: daily satisfaction, EU vs other regions
fig, ax = plt.subplots()
daily = panel.groupby(["treated", "day"])["sat"].mean().unstack(0)
ax.plot(daily.index, daily[1], marker="o", ms=3, color="#1F4FA8", lw=1.2, label="EU (reranker from day 15)")
ax.plot(daily.index, daily[0], marker="o", ms=3, color="#55607A", lw=1.2, label="US and APAC (no change)")
ax.axvline(14.5, color="#C8102E", ls="--", lw=1)
ax.set_xlabel("day"); ax.set_ylabel("satisfaction rate"); ax.legend(frameon=False)
savefig("ch18_did")

# ---- T-learner uplift on a randomized experiment
from sklearn.ensemble import HistGradientBoostingClassifier
r = streaming_study(n=40_000, seed=5)
rng = np.random.default_rng(5)
r["streaming"] = (rng.random(len(r)) < 0.5).astype(int)           # randomized this time
r["thumbs_up"] = np.where(r["streaming"] == 1, r["y1"], r["y0"])
train_ = r.sample(frac=0.5, random_state=0); test_ = r.drop(train_.index)
feats = ["tenure", "mobile"]
def t_learner(make_model):
    m1 = make_model().fit(train_.loc[train_["streaming"] == 1, feats], train_.loc[train_["streaming"] == 1, "thumbs_up"])
    m0 = make_model().fit(train_.loc[train_["streaming"] == 0, feats], train_.loc[train_["streaming"] == 0, "thumbs_up"])
    return lambda d: m1.predict_proba(d[feats])[:, 1] - m0.predict_proba(d[feats])[:, 1]

boost_uplift = t_learner(lambda: HistGradientBoostingClassifier(max_iter=150, random_state=0))
logit_uplift = t_learner(lambda: LogisticRegression())
test_ = test_.assign(true_effect=test_["y1"] - test_["y0"])
for name, f in [("boosting", boost_uplift), ("logistic", logit_uplift)]:
    test_["uplift"] = f(test_)
    test_["group"] = pd.qcut(test_["uplift"].rank(method="first"), 5, labels=False)
    by_q = test_.groupby("group").apply(lambda d: pd.Series({
        "predicted": d["uplift"].mean(), "true": d["true_effect"].mean(),
        "observed": d.loc[d["streaming"] == 1, "thumbs_up"].mean()
                    - d.loc[d["streaming"] == 0, "thumbs_up"].mean()}), include_groups=False)
    print(f"{name} T-learner, test users in quintiles of predicted uplift:")
    print(by_q.round(3).T.to_string())
