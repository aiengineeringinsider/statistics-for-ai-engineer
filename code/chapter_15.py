# Companion code, Statistics for AI Engineers, Chapter 15
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Entropy, cross-entropy, and KL for next-token distributions
from data import *
from scipy import stats
from scipy.spatial.distance import jensenshannon

def H(p, base=2):
    p = np.asarray(p, float); p = p[p > 0]
    return -(p * np.log(p)).sum() / np.log(base)

def cross_entropy(p, q, base=2):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return -(p[m] * np.log(q[m])).sum() / np.log(base)

def kl(p, q, base=2):
    return cross_entropy(p, q, base) - H(p, base)

p_true = np.array([0.60, 0.25, 0.10, 0.05])
q_good = np.array([0.55, 0.28, 0.12, 0.05])
q_bad = np.array([0.25, 0.25, 0.25, 0.25])
print(f"H(p)                {H(p_true):.4f} bits   (uniform max {np.log2(4):.1f})")
for name, q in [("close model", q_good), ("uniform model", q_bad)]:
    print(f"{name:14s} H(p,q) {cross_entropy(p_true, q):.4f}   KL(p||q) {kl(p_true, q):.4f}   "
          f"scipy {stats.entropy(p_true, q, base=2):.4f}")

# ---- Forward vs reverse KL when fitting one Gaussian to two peaks
from scipy import optimize
grid = np.linspace(-8, 8, 4_001); dx = grid[1] - grid[0]
p = 0.5 * stats.norm.pdf(grid, -2.5, 0.7) + 0.5 * stats.norm.pdf(grid, 2.5, 0.7)

def kl_cont(a, b):
    m = (a > 1e-300) & (b > 1e-300)
    return np.sum(a[m] * np.log(a[m] / b[m])) * dx + np.sum(a[(a > 1e-300) & (b <= 1e-300)]) * 1e6

def fit(direction):
    def obj(params):
        q = stats.norm.pdf(grid, params[0], np.exp(params[1]))
        return kl_cont(p, q) if direction == "forward" else kl_cont(q, p)
    return optimize.minimize(obj, x0=[0.8, 0.0], method="Nelder-Mead").x

for direction in ["forward", "reverse"]:
    mu, log_s = fit(direction)
    print(f"{direction:7s} KL fit: mean {mu:+.3f}   sd {np.exp(log_s):.3f}")

# ---- Jensen-Shannon distance between latency histograms
df = inference_log()
edges = np.quantile(np.log(df["latency_ms"]), np.linspace(0, 1, 21))
def hist(x):
    h = np.histogram(np.log(x), bins=edges)[0] + 1e-9
    return h / h.sum()

week1 = df.loc[df["ts"] < "2026-11-08", "latency_ms"]
week2 = df.loc[df["ts"] >= "2026-11-08", "latency_ms"]
small = df.loc[df["model"] == "small", "latency_ms"]
large = df.loc[df["model"] == "large", "latency_ms"]
print(f"week 1 vs week 2        JS distance {jensenshannon(hist(week1), hist(week2), base=2):.4f}")
print(f"week 1 vs week 2 x 1.3  JS distance {jensenshannon(hist(week1), hist(week2 * 1.3), base=2):.4f}")
print(f"small vs large model    JS distance {jensenshannon(hist(small), hist(large), base=2):.4f}")
print(f"KL(small||large) {stats.entropy(hist(small), hist(large), base=2):.3f}   "
      f"KL(large||small) {stats.entropy(hist(large), hist(small), base=2):.3f}")

# ---- Information gain of candidate splits for thumbs-up
y = df["thumbs_up"].to_numpy()

def info_gain(y, mask):
    n = len(y)
    h_children = sum(m.sum() / n * H(np.bincount(y[m], minlength=2) / m.sum()) for m in [mask, ~mask])
    return H(np.bincount(y) / n) - h_children

print(f"H(thumbs_up) = {H(np.bincount(y) / len(y)):.4f} bits")
print(f"split on model == small        IG {info_gain(y, (df['model'] == 'small').to_numpy()):.4f}")
print(f"split on region == apac        IG {info_gain(y, (df['region'] == 'apac').to_numpy()):.4f}")
lat = df["latency_ms"].to_numpy()
cands = np.quantile(lat, np.linspace(0.05, 0.95, 91))
gains = [info_gain(y, lat <= t) for t in cands]
best = cands[int(np.argmax(gains))]
print(f"best latency threshold {best:,.0f} ms   IG {max(gains):.4f}")

# ---- Perplexity of unigram and bigram models vs the true entropy rate
rng = np.random.default_rng(0)
V = 50
T = rng.dirichlet(np.full(V, 0.1), size=V)          # true next-token probabilities, sparse rows
def generate(n, start=0):
    out = np.empty(n, int); s = start
    for i in range(n):
        s = rng.choice(V, p=T[s]); out[i] = s
    return out
train, test = generate(50_000), generate(10_000)

evals_, evecs_ = np.linalg.eig(T.T)
pi = np.real(evecs_[:, np.argmin(np.abs(evals_ - 1))]); pi /= pi.sum()
true_rate = -(pi[:, None] * T * np.log(np.where(T > 0, T, 1))).sum()

uni = (np.bincount(train, minlength=V) + 1) / (len(train) + V)
pairs = np.zeros((V, V)); np.add.at(pairs, (train[:-1], train[1:]), 1)
def bigram(k):
    return (pairs + k) / (pairs + k).sum(axis=1, keepdims=True)

def ppl(logprob):
    return np.exp(-np.mean(logprob))

print(f"uniform guess          PPL {V:8.2f}")
print(f"unigram model          PPL {ppl(np.log(uni[test[1:]])):8.2f}")
for k in [1.0, 0.01]:
    print(f"bigram, add-{k:<4} smoothing PPL {ppl(np.log(bigram(k)[test[:-1], test[1:]])):8.2f}")
print(f"true entropy-rate floor PPL {np.exp(true_rate):7.2f}")
