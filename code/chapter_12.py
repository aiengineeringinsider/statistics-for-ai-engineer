# Companion code, Statistics for AI Engineers, Chapter 12
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- The best constant under each loss matches a likelihood
from data import *
from scipy import stats, optimize

df = inference_log()
lat = np.log(df.loc[df["model"] == "small", "latency_ms"].to_numpy())
fits = {
    "MSE": optimize.minimize_scalar(lambda c: np.mean((lat - c) ** 2)).x,
    "MAE": optimize.minimize_scalar(lambda c: np.mean(np.abs(lat - c))).x,
    "Gaussian NLL": optimize.minimize_scalar(lambda c: -stats.norm.logpdf(lat, c, lat.std()).sum()).x,
    "Laplace NLL": optimize.minimize_scalar(lambda c: -stats.laplace.logpdf(lat, c, 1.0).sum()).x,
}
for k, v in fits.items():
    print(f"{k:13s} best constant {v:.4f}")
print(f"sample mean   {lat.mean():.4f}   sample median {np.median(lat):.4f}")

# ---- Plot: bias squared and variance vs polynomial degree
rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * np.pi * x)
x_test = np.linspace(0.05, 0.95, 50)
sigma, n_train, reps = 0.3, 30, 400
rows = []
for degree in range(1, 11):
    preds = np.empty((reps, x_test.size))
    for r in range(reps):
        x = rng.uniform(0, 1, n_train)
        y_ = f(x) + rng.normal(0, sigma, n_train)
        coef = np.polyfit(x, y_, degree)
        preds[r] = np.polyval(coef, x_test)
    bias2 = np.mean((preds.mean(axis=0) - f(x_test)) ** 2)
    var = np.mean(preds.var(axis=0))
    rows.append((degree, bias2, var, bias2 + var + sigma ** 2))
bv = pd.DataFrame(rows, columns=["degree", "bias2", "variance", "expected_mse"]).set_index("degree")
print(bv.loc[[1, 2, 3, 5, 7, 10]].to_string(float_format=lambda v: f"{v:.4f}"))

fig, ax = plt.subplots()
ax.plot(bv.index, bv["bias2"], marker="o", label="bias$^2$")
ax.plot(bv.index, bv["variance"], marker="o", label="variance")
ax.plot(bv.index, bv["expected_mse"], marker="o", label="expected test MSE")
ax.set_yscale("log"); ax.set_xlabel("polynomial degree"); ax.legend(frameon=False)
savefig("ch12_bias_variance")

# ---- Ridge equals MAP with a Gaussian prior
from sklearn.linear_model import Ridge, Lasso, LassoCV, RidgeCV
rng = np.random.default_rng(1)
n, p = 80, 10
Xr = rng.normal(size=(n, p))
beta_true = np.r_[3.0, -2.0, 1.5, np.zeros(p - 3)]
yr = Xr @ beta_true + rng.normal(0, 1.0, n)
sigma2, tau2 = 1.0, 0.5
lam = sigma2 / tau2
map_closed = np.linalg.solve(Xr.T @ Xr + lam * np.eye(p), Xr.T @ yr)
ridge = Ridge(alpha=lam, fit_intercept=False).fit(Xr, yr)
print("MAP closed form:", map_closed[:4].round(4))
print("sklearn Ridge:  ", ridge.coef_[:4].round(4))

# ---- Lasso zeroes noise coefficients; ridge shrinks them
ols = np.linalg.lstsq(Xr, yr, rcond=None)[0]
lasso = LassoCV(cv=5, random_state=0).fit(Xr, yr)
ridge_cv = RidgeCV(alphas=np.logspace(-2, 3, 50)).fit(Xr, yr)
coef = pd.DataFrame({"true": beta_true, "ols": ols, "ridge": ridge_cv.coef_, "lasso": lasso.coef_},
                    index=[f"b{j}" for j in range(p)])
print(coef.round(3))
print(f"lasso alpha {lasso.alpha_:.4f}   ridge alpha {ridge_cv.alpha_:.3f}   "
      f"lasso zero coefficients {np.sum(lasso.coef_ == 0)}")
strong = Lasso(alpha=0.3).fit(Xr, yr)
print(f"lasso alpha 0.3: coefficients {strong.coef_.round(2)}   zeros {np.sum(strong.coef_ == 0)}")

# ---- Temperature changes entropy; top-p adapts the candidate set
def softmax(z, T=1.0):
    e = np.exp((z - z.max()) / T)
    return e / e.sum()

def entropy_bits(p):
    p = p[p > 0]
    return -(p * np.log2(p)).sum()

rng = np.random.default_rng(2)
confident = np.r_[12.0, rng.normal(0, 1, 999)]      # one clear winner
uncertain = rng.normal(0, 1, 1000)                   # many plausible tokens
for T in [0.5, 1.0, 1.5]:
    pc, pu = softmax(confident, T), softmax(uncertain, T)
    print(f"T = {T:3.1f}  top-token prob (confident) {pc.max():.3f}   "
          f"entropy confident {entropy_bits(pc):5.2f} bits   uncertain {entropy_bits(pu):5.2f} bits")

def nucleus_size(p, top_p=0.9):
    return int(np.searchsorted(np.cumsum(np.sort(p)[::-1]), top_p) + 1)

for name, z in [("confident", confident), ("uncertain", uncertain)]:
    print(f"{name:9s} top-p 0.9 keeps {nucleus_size(softmax(z)):4d} tokens   top-k 40 always keeps 40")
