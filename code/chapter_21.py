# Companion code, Statistics for AI Engineers, Chapter 21
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Simulation check: waiting times and expectations
from data import *
from math import comb, e, log
rng = np.random.default_rng(0)
N = 200_000

def wait_all_faces():
    seen, k = set(), 0
    while len(seen) < 6:
        seen.add(rng.integers(1, 7)); k += 1
    return k

def wait_pattern(pat):
    last, k = "", 0
    while not last.endswith(pat):
        last = (last + ("H" if rng.random() < 0.5 else "T"))[-2:]; k += 1
    return k

checks = {
    "first six (6)": np.mean(rng.geometric(1 / 6, N)),
    "all faces (14.7)": np.mean([wait_all_faces() for _ in range(20_000)]),
    "HH (6)": np.mean([wait_pattern("HH") for _ in range(20_000)]),
    "HT (4)": np.mean([wait_pattern("HT") for _ in range(20_000)]),
    "max of two dice (4.472)": np.mean(np.maximum(rng.integers(1, 7, N), rng.integers(1, 7, N))),
    "records, n = 100 (5.187)": np.mean([np.sum(np.maximum.accumulate(p) == p)
                                         for p in (rng.permutation(100) for _ in range(20_000))]),
    "runs, n = 20 (10.5)": np.mean(1 + np.sum(np.diff(rng.integers(0, 2, (N, 20)), axis=1) != 0, axis=1)),
}
for k, v in checks.items():
    print(f"{k:26s} simulated {v:.3f}")

# ---- Simulation check: geometry puzzles
x, y = rng.random(N), rng.random(N)
u = np.sort(rng.random((N, 2)), axis=1)
pieces = np.column_stack([u[:, 0], u[:, 1] - u[:, 0], 1 - u[:, 1]])
angles = np.sort(rng.random((N, 3)), axis=1)
gaps = np.column_stack([np.diff(angles, axis=1), 1 - angles[:, 2] + angles[:, 0]])
ants = rng.integers(0, 2, (N, 3))
checks = {
    "E|X - Y| (0.333)": np.mean(np.abs(x - y)),
    "E min of 5 (0.1667)": np.mean(rng.random((N, 5)).min(axis=1)),
    "P(X + Y < 1) (0.5)": np.mean(x + y < 1),
    "P(XY < 1/2) (0.8466)": np.mean(x * y < 0.5),
    "stick triangle (0.25)": np.mean(pieces.max(axis=1) < 0.5),
    "semicircle (0.75)": np.mean(gaps.max(axis=1) >= 0.5),
    "ants (0.25)": np.mean((ants.sum(axis=1) == 0) | (ants.sum(axis=1) == 3)),
}
for k, v in checks.items():
    print(f"{k:22s} simulated {v:.4f}")

# ---- Simulation check: Bayes and paradoxes
car = rng.integers(0, 3, N); pick = np.zeros(N, int)
print(f"Monty Hall, switch wins (0.667)        {np.mean(car != pick):.4f}")
two_headed = rng.random(N) < 0.5
flips = np.where(two_headed[:, None], 1, rng.integers(0, 2, (N, 3)))
seen = flips.sum(axis=1) == 3
print(f"two-headed given HHH (0.889)          {np.mean(two_headed[seen]):.4f}")

def plane(n=100):
    free = list(range(n)); free.remove(rng.integers(0, n))   # passenger 0 sits randomly
    taken = set(range(n)) - set(free)
    for pas in range(1, n - 1):
        if pas in taken:
            s = free[rng.integers(0, len(free))]
            free.remove(s); taken.add(s)
        else:
            free.remove(pas); taken.add(pas)
    return free[0] == n - 1
print(f"last passenger gets own seat (0.5)     {np.mean([plane() for _ in range(20_000)]):.4f}")
k_ = rng.poisson(2, N)
print(f"Poisson P(0) (0.1353)  P(>=3) (0.3233)  {np.mean(k_ == 0):.4f}  {np.mean(k_ >= 3):.4f}")

def secretary(n=50):
    ranks = rng.permutation(n); cut = int(round(n / e)); best_seen = ranks[:cut].max()
    later = ranks[cut:]; better = later[later > best_seen]
    return better.size > 0 and better[0] == n - 1
print(f"secretary, n = 50 (about 0.37)        {np.mean([secretary() for _ in range(20_000)]):.4f}")

def ruin(start=3, target=10):
    w = start
    while 0 < w < target:
        w += 1 if rng.random() < 0.5 else -1
    return w == target
print(f"gambler's ruin, reach $10 from $3 (0.3) {np.mean([ruin() for _ in range(100_000)]):.4f}")

# ---- Simulation check: sampling puzzles
def rand5():
    return int(rng.integers(1, 6))
def rand7():
    calls = 0
    while True:
        a, b = rand5(), rand5(); calls += 2
        v = 5 * (a - 1) + (b - 1)
        if v < 21:
            return 1 + v % 7, calls
draws = [rand7() for _ in range(70_000)]
vals = np.array([d[0] for d in draws]); calls = np.array([d[1] for d in draws])
print("rand7 frequencies:", np.round(np.bincount(vals)[1:] / vals.size, 4), f"  mean calls {calls.mean():.3f} (2.381)")

p_b = 0.8
def fair_flip():
    n = 0
    while True:
        a, b = rng.random() < p_b, rng.random() < p_b; n += 2
        if a != b:
            return int(a), n
ff = [fair_flip() for _ in range(50_000)]
print(f"von Neumann heads share {np.mean([f[0] for f in ff]):.4f}   mean flips {np.mean([f[1] for f in ff]):.2f} "
      f"(theory {1 / (p_b * (1 - p_b)):.2f})")
n = 1_000
print(f"distinct fraction in a bootstrap sample (0.632) {np.mean([np.unique(rng.integers(0, n, n)).size / n for _ in range(2_000)]):.4f}")
def first_collision(N_):
    seen, k = set(), 0
    while True:
        h = int(rng.integers(0, N_)); k += 1
        if h in seen:
            return k
        seen.add(h)
print(f"16-bit hashes: median draws to first collision (about 302) "
      f"{np.median([first_collision(2 ** 16) for _ in range(5_000)]):.0f}")
