# Companion code, Statistics for AI Engineers, Chapter 13
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- MLE, MAP, and posterior for a thumbs-up rate
from data import *
from scipy import stats

k, n = 7, 20
a0, b0 = 8, 12                                   # prior Beta(8, 12)
post = stats.beta(a0 + k, b0 + n - k)
print(f"MLE                  {k / n:.3f}")
print(f"MAP (posterior mode) {(a0 + k - 1) / (a0 + b0 + n - 2):.3f}")
print(f"posterior mean       {post.mean():.3f}")
print(f"95% credible interval [{post.ppf(0.025):.3f}, {post.ppf(0.975):.3f}]")
for n_big in [200, 2_000]:
    k_big = int(0.35 * n_big)
    pb = stats.beta(a0 + k_big, b0 + n_big - k_big)
    print(f"n = {n_big:5d}, same 35% rate: posterior mean {pb.mean():.3f}   MLE {k_big / n_big:.3f}")

# ---- Bayesian A/B: P(B better than A) by posterior sampling
rng = np.random.default_rng(0)
a_succ, a_n = 410, 1_000
b_succ, b_n = 438, 1_000
pa = rng.beta(1 + a_succ, 1 + a_n - a_succ, 200_000)
pb = rng.beta(1 + b_succ, 1 + b_n - b_succ, 200_000)
lift = pb - pa
print(f"P(B > A)               {np.mean(lift > 0):.3f}")
print(f"expected lift          {lift.mean():+.4f}")
print(f"95% credible interval  [{np.percentile(lift, 2.5):+.4f}, {np.percentile(lift, 97.5):+.4f}]")
print(f"expected loss if we ship B {np.mean(np.maximum(pa - pb, 0)):.5f}")
from statsmodels.stats.proportion import proportions_ztest
print(f"frequentist two-sided p {proportions_ztest([b_succ, a_succ], [b_n, a_n])[1]:.3f}")

# ---- Credible vs confidence interval for 3 failures in 50
from statsmodels.stats.proportion import proportion_confint
k, n = 3, 50
jeffreys = stats.beta(0.5 + k, 0.5 + n - k)
print(f"Jeffreys-prior credible interval [{jeffreys.ppf(0.025):.4f}, {jeffreys.ppf(0.975):.4f}]")
print(f"Wilson confidence interval       [{proportion_confint(k, n, method='wilson')[0]:.4f}, "
      f"{proportion_confint(k, n, method='wilson')[1]:.4f}]")
print(f"Clopper-Pearson (exact)          [{proportion_confint(k, n, method='beta')[0]:.4f}, "
      f"{proportion_confint(k, n, method='beta')[1]:.4f}]")

# ---- Stationary distribution of an agent's state machine
states = ["plan", "tool_call", "reflect", "answer"]
P = np.array([[0.10, 0.70, 0.10, 0.10],
              [0.05, 0.40, 0.45, 0.10],
              [0.30, 0.30, 0.05, 0.35],
              [1.00, 0.00, 0.00, 0.00]])          # after answering, the next task starts with planning
evals, evecs = np.linalg.eig(P.T)
pi = np.real(evecs[:, np.argmin(np.abs(evals - 1))]); pi /= pi.sum()
print("stationary distribution:", {s_: round(float(v), 3) for s_, v in zip(states, pi)})
rng = np.random.default_rng(1)
s, visits = 0, np.zeros(4)
for _ in range(200_000):
    s = rng.choice(4, p=P[s]); visits[s] += 1
print("simulated time share:   ", {s_: round(float(v), 3) for s_, v in zip(states, visits / visits.sum())})
print(f"mean steps per task (1 / pi_answer) {1 / pi[3]:.2f}")

# ---- Metropolis-Hastings for log-normal latency parameters
df = inference_log()
x = np.log(df.loc[df["model"] == "small", "latency_ms"].sample(30, random_state=3).to_numpy())

def log_post(mu, log_sigma):
    sigma = np.exp(log_sigma)
    return (stats.norm.logpdf(x, mu, sigma).sum()
            + stats.norm.logpdf(mu, 7.5, 1.0)              # prior on mu
            + stats.norm.logpdf(log_sigma, np.log(0.6), 0.5))  # prior on log sigma

def metropolis(n_iter, start, step=(0.2, 0.2), seed=0):
    r = np.random.default_rng(seed)
    cur = np.array(start, float); lp = log_post(*cur)
    chain, accepted = np.empty((n_iter, 2)), 0
    for i in range(n_iter):
        prop = cur + r.normal(0, step)
        lp_prop = log_post(*prop)
        if np.log(r.random()) < lp_prop - lp:
            cur, lp = prop, lp_prop; accepted += 1
        chain[i] = cur
    return chain, accepted / n_iter

chains = [metropolis(6_000, start, seed=i) for i, start in
          enumerate([(6.0, -1.0), (9.0, 0.5), (7.5, -0.5), (7.0, 0.0)])]
draws = np.array([c[1_000:] for c, _ in chains])           # drop burn-in
print("acceptance rates:", [round(a, 2) for _, a in chains])

def r_hat(d):
    m, n_ = d.shape
    W = d.var(axis=1, ddof=1).mean(); B = n_ * d.mean(axis=1).var(ddof=1)
    return np.sqrt(((n_ - 1) / n_ * W + B / n_) / W)

for j, name in enumerate(["mu", "sigma"]):
    v = draws[:, :, j] if j == 0 else np.exp(draws[:, :, j])
    print(f"{name:5s} posterior mean {v.mean():.3f}   95% CrI [{np.percentile(v, 2.5):.3f}, "
          f"{np.percentile(v, 97.5):.3f}]   R-hat {r_hat(v):.3f}")
median_ms = np.exp(draws[:, :, 0]).ravel()
print(f"posterior median latency {np.median(median_ms):.0f} ms   95% CrI "
      f"[{np.percentile(median_ms, 2.5):.0f}, {np.percentile(median_ms, 97.5):.0f}]")

# ---- Variational inference with reparameterization gradients
k, n = 7, 20
def grad_log_joint(t):                       # t = log-odds; prior Beta(8,12) mapped to log-odds
    p = 1 / (1 + np.exp(-t))
    return (k + a0) - (n + a0 + b0) * p      # derivative of log-likelihood + log-prior (with Jacobian)

rng = np.random.default_rng(4)
m, log_s, lr = 0.0, 0.0, 0.02
for step in range(3_000):
    eps = rng.standard_normal(64)
    t = m + np.exp(log_s) * eps
    g = grad_log_joint(t)
    m += lr * g.mean()
    log_s += lr * ((g * eps * np.exp(log_s)).mean() + 1)    # +1 from the entropy of q
q_samples = 1 / (1 + np.exp(-(m + np.exp(log_s) * rng.standard_normal(200_000))))
exact = stats.beta(a0 + k, b0 + n - k)
print(f"VI      mean {q_samples.mean():.4f}   sd {q_samples.std():.4f}   "
      f"95% [{np.percentile(q_samples, 2.5):.3f}, {np.percentile(q_samples, 97.5):.3f}]")
print(f"exact   mean {exact.mean():.4f}   sd {exact.std():.4f}   "
      f"95% [{exact.ppf(0.025):.3f}, {exact.ppf(0.975):.3f}]")

# ---- GMM with EM separates the two models without labels; Naive Bayes with labels
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score

feats = np.column_stack([np.log(df["latency_ms"]), np.log(df["output_tokens"])])
truth = (df["model"] == "large").to_numpy()
gmm = GaussianMixture(n_components=2, random_state=0).fit(feats)
comp = gmm.predict(feats)
large_comp = np.argmax([truth[comp == c].mean() for c in range(2)])
print(f"GMM weights {gmm.weights_.round(3)}   (true share large {truth.mean():.3f})")
print(f"agreement of GMM components with true model labels {np.mean((comp == large_comp) == truth):.3f}")
nb_acc = cross_val_score(GaussianNB(), feats, truth, cv=5).mean()
print(f"Gaussian Naive Bayes 5-fold accuracy (with labels) {nb_acc:.3f}")
