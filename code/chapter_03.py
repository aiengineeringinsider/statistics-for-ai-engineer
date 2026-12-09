# Companion code, Statistics for AI Engineers, Chapter 3
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Addition rule on the inference log
from data import *

df = inference_log()
A = df["model"] == "large"
B = df["region"] == "apac"
p = lambda e: e.mean()
print(f"P(large)            {p(A):.4f}")
print(f"P(apac)             {p(B):.4f}")
print(f"P(large and apac)   {p(A & B):.4f}")
print(f"P(large or apac)    {p(A | B):.4f}")
print(f"addition rule       {p(A) + p(B) - p(A & B):.4f}")

# ---- At least one failure in a multi-step agent
for steps in [1, 5, 10, 20, 50]:
    print(f"{steps:3d} steps  P(all succeed) {0.95 ** steps:.3f}   "
          f"P(at least one failure) {1 - 0.95 ** steps:.3f}")

# ---- Joint, marginal, and conditional tables
joint = pd.crosstab(df["model"], df["thumbs_up"], normalize="all")
print("joint P(model, thumbs_up):")
print(joint.round(4))
print("\nmarginal P(model):")
print(joint.sum(axis=1).round(4).to_string())
print("\nconditional P(thumbs_up | model):")
print((joint.div(joint.sum(axis=1), axis=0)).round(4))

# ---- Conditioning in both directions
print(f"P(thumbs_up | large) = {df.loc[A, 'thumbs_up'].mean():.4f}")
print(f"P(large | thumbs_up) = {A[df['thumbs_up'] == 1].mean():.4f}")

# ---- Checking independence on the log
pairs = {
    "large, apac": (df["model"] == "large", df["region"] == "apac"),
    "large, thumbs_up": (df["model"] == "large", df["thumbs_up"] == 1),
    "large, small": (df["model"] == "large", df["model"] == "small"),
}
for name, (a, b) in pairs.items():
    print(f"{name:18s} P(A and B) {p(a & b):.4f}   P(A)P(B) {p(a) * p(b):.4f}")

# ---- Bayes: precision of a prompt-injection detector
prevalence, tpr, fpr = 0.005, 0.95, 0.02
p_flag = tpr * prevalence + fpr * (1 - prevalence)        # total probability
precision = tpr * prevalence / p_flag                     # Bayes
print(f"P(flag)          {p_flag:.4f}")
print(f"P(attack | flag) {precision:.4f}")

rng = np.random.default_rng(0)
n = 1_000_000
attack = rng.random(n) < prevalence
flag = np.where(attack, rng.random(n) < tpr, rng.random(n) < fpr)
print(f"simulated        {attack[flag].mean():.4f}  from {flag.sum():,} flags")

# ---- Counting orderings, subsets, and pairwise comparisons
import math
print("orderings of 5 few-shot examples      ", math.perm(5))
print("ordered picks of 3 from 10 examples   ", math.perm(10, 3))
print("subsets of 3 from 10 examples         ", math.comb(10, 3))
print("pairwise comparisons among 12 models  ", math.comb(12, 2))

# ---- Birthday bound: exact, approximation, and simulation
def p_collision(n, N):
    return 1 - np.prod(1 - np.arange(n) / N)

print(f"23 people, 365 days      exact {p_collision(23, 365):.4f}   "
      f"approx {1 - math.exp(-23 * 22 / (2 * 365)):.4f}")
rng = np.random.default_rng(1)
sims = [len(set(rng.integers(0, 365, 23))) < 23 for _ in range(20_000)]
print(f"23 people, simulated     {np.mean(sims):.4f}")
for bits, n in [(32, 10_000), (32, 100_000), (64, 100_000_000)]:
    approx = 1 - math.exp(-n * (n - 1) / (2 * 2 ** bits))
    print(f"{n:>11,} ids in {bits}-bit space  P(collision) {approx:.4f}")

# ---- Precision vs prevalence for a fixed detector
for prev in [0.5, 0.1, 0.01, 0.005, 0.001]:
    ppv = tpr * prev / (tpr * prev + fpr * (1 - prev))
    print(f"prevalence {prev:6.3f}   precision {ppv:.3f}   "
          f"false alarms per true alarm {(1 - ppv) / ppv:6.1f}")
