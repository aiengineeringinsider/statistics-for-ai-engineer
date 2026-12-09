# Companion code, Statistics for AI Engineers, Chapter 24
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Verify the numeric answers in this section
from data import *
rng = np.random.default_rng(24)

# Salary puzzle: smallest possible mean of 100 non-negative salaries with median 100k
x = np.r_[np.zeros(49), np.full(51, 100_000.0)]
print(f"median {np.median(x):,.0f}   smallest possible mean {x.mean():,.0f}")

# Re-roll game
first = rng.integers(1, 7, 1_000_000); second = rng.integers(1, 7, 1_000_000)
print(f"re-roll game payoff {np.where(first >= 4, first, second).mean():.3f}   (4.25)")

# HHT vs HTT
def race():
    seq = ""
    while True:
        seq += "H" if rng.random() < 0.5 else "T"
        if seq.endswith("HHT"):
            return 1
        if seq.endswith("HTT"):
            return 0
print(f"P(HHT before HTT) {np.mean([race() for _ in range(100_000)]):.4f}")

# P(2X > Y) for uniforms with mean 0 and sd 1
a = np.sqrt(3)
X, Y = rng.uniform(-a, a, 1_000_000), rng.uniform(-a, a, 1_000_000)
print(f"P(2X > Y) {np.mean(2 * X > Y):.4f}")

# Estimating d from U[0, d], N = 10
d, N = 7.0, 10
s = rng.uniform(0, d, (100_000, N))
for name, est in [("max", s.max(axis=1)), ("(N+1)/N * max", (N + 1) / N * s.max(axis=1)),
                  ("2 * mean", 2 * s.mean(axis=1))]:
    print(f"{name:14s} mean {est.mean():.3f}   sd {est.std():.3f}   (true d = {d})")

# Dice prime and defect probability
sums = np.add.outer(np.arange(1, 7), np.arange(1, 7)).ravel()
print(f"P(prime sum) {np.isin(sums, [2, 3, 5, 7, 11]).mean():.4f}   (5/12 = {5 / 12:.4f})")
print(f"P(at least one defective in 10) {1 - 0.95 ** 10:.4f}")
