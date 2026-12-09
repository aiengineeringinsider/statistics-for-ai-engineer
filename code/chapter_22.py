# Companion code, Statistics for AI Engineers, Chapter 22
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Welford's algorithm with a parallel merge
from data import *
from scipy import stats

class RunningStats:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0
    def push(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
    def merge(self, other):
        out = RunningStats()
        out.n = self.n + other.n
        delta = other.mean - self.mean
        out.mean = self.mean + delta * other.n / out.n
        out.m2 = self.m2 + other.m2 + delta ** 2 * self.n * other.n / out.n
        return out
    @property
    def var(self):
        return self.m2 / (self.n - 1) if self.n > 1 else float("nan")

rng = np.random.default_rng(0)
x = 1e9 + rng.normal(0, 1, 100_000)               # large offset, unit variance
a, b = RunningStats(), RunningStats()
for v in x[:60_000]: a.push(v)
for v in x[60_000:]: b.push(v)
merged = a.merge(b)
naive = (np.sum(x ** 2) - np.sum(x) ** 2 / x.size) / (x.size - 1)
print(f"numpy two-pass variance  {np.var(x, ddof=1):.6f}")
print(f"Welford merged variance  {merged.var:.6f}")
print(f"naive one-pass formula   {naive:.6f}")

# ---- Welch's t-test from the definition
def welch_ttest(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))   # Welch-Satterthwaite
    p = 2 * stats.t.sf(abs(t), df)
    return t, df, p

a_ = rng.normal(10.0, 2.0, 40); b_ = rng.normal(11.0, 4.0, 60)
mine = welch_ttest(a_, b_)
ref = stats.ttest_ind(a_, b_, equal_var=False)
print(f"from scratch  t = {mine[0]:.4f}   df = {mine[1]:.2f}   p = {mine[2]:.5f}")
print(f"scipy         t = {ref.statistic:.4f}   df = {ref.df:.2f}   p = {ref.pvalue:.5f}")

# ---- Bootstrap percentile interval, vectorized
def bootstrap_ci(x, stat=np.median, n_boot=10_000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    idx = r.integers(0, x.size, (n_boot, x.size))
    boots = stat(x[idx], axis=1)
    return np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])

lat = inference_log()["latency_ms"].sample(400, random_state=1).to_numpy()
print("from scratch:", bootstrap_ci(lat).round(1))
ref = stats.bootstrap((lat,), np.median, n_resamples=10_000, method="percentile", random_state=0)
print("scipy:       ", np.round(ref.confidence_interval, 1))

# ---- AUC from average ranks, with ties
from sklearn.metrics import roc_auc_score

def auc_rank(y, score):
    y, score = np.asarray(y), np.asarray(score, float)
    ranks = stats.rankdata(score)                    # average ranks handle ties
    n_pos, n_neg = y.sum(), (1 - y).sum()
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2
    return u / (n_pos * n_neg)

y_ = rng.integers(0, 2, 5_000)
s_ = np.round(y_ * 0.4 + rng.normal(0, 1, 5_000), 1)   # rounding creates many ties
print(f"from scratch {auc_rank(y_, s_):.6f}   sklearn {roc_auc_score(y_, s_):.6f}")

# ---- Benjamini-Hochberg step-up procedure
from statsmodels.stats.multitest import multipletests

def benjamini_hochberg(pvals, q=0.05):
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    thresholds = q * np.arange(1, m + 1) / m
    below = p[order] <= thresholds
    reject = np.zeros(m, bool)
    if below.any():
        k = np.max(np.where(below)[0])               # largest rank that passes
        reject[order[: k + 1]] = True
    return reject

pv = np.r_[rng.uniform(0, 0.01, 8), rng.uniform(0, 1, 42)]
mine = benjamini_hochberg(pv)
ref = multipletests(pv, alpha=0.05, method="fdr_bh")[0]
print(f"rejections from scratch {mine.sum()}   statsmodels {ref.sum()}   identical {np.array_equal(mine, ref)}")

# ---- Ordinary least squares from the normal equations
import statsmodels.api as sm

def ols(X, y):
    X = np.column_stack([np.ones(len(X)), X])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * XtX_inv))
    return beta, se

Xo = rng.normal(size=(500, 3)); yo = 1.0 + Xo @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 1, 500)
beta, se = ols(Xo, yo)
ref = sm.OLS(yo, sm.add_constant(Xo)).fit()
print("coef from scratch", beta.round(4), "  statsmodels", ref.params.round(4))
print("SE   from scratch", se.round(4), "  statsmodels", ref.bse.round(4))

# ---- Logistic regression by Newton's method, with standard errors
def logistic_newton(X, y, iters=25, tol=1e-10):
    X = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X.shape[1])
    for i in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        grad = X.T @ (y - p)
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return beta, se, i + 1

Xl = rng.normal(size=(2_000, 2))
yl = (rng.random(2_000) < 1 / (1 + np.exp(-(-0.5 + 1.2 * Xl[:, 0] - 0.7 * Xl[:, 1])))).astype(int)
beta, se, it = logistic_newton(Xl, yl)
ref = sm.Logit(yl, sm.add_constant(Xl)).fit(disp=0)
print(f"converged in {it} iterations")
print("coef from scratch", beta.round(4), "  statsmodels", ref.params.round(4))
print("SE   from scratch", se.round(4), "  statsmodels", ref.bse.round(4))
