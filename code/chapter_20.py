# Companion code, Statistics for AI Engineers, Chapter 20
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Item-response simulator for eval experiments
from data import *
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import mcnemar

sig = lambda z: 1 / (1 + np.exp(-z))
rng = np.random.default_rng(0)
n_items, n_templates = 500, 50
template = np.repeat(np.arange(n_templates), n_items // n_templates)
difficulty = rng.normal(0, 1.0, n_templates)[template] + rng.normal(0, 0.8, n_items)

def run(ability, items=slice(None), seed=None):
    r = np.random.default_rng(seed)
    p = sig(ability - difficulty[items])
    return (r.random(p.shape) < p).astype(int)

print(f"{n_items} items in {n_templates} templates")
print(f"expected accuracy  model A (ability 1.0) {sig(1.0 - difficulty).mean():.3f}   "
      f"model B (ability 1.15) {sig(1.15 - difficulty).mean():.3f}")

# ---- Items needed for a target margin, and power for a 2-point difference
for half_width in [0.05, 0.02, 0.01]:
    n_req = int(np.ceil(1.96 ** 2 * 0.7 * 0.3 / half_width ** 2))
    print(f"accuracy near 70% within +/-{half_width:.2f}: {n_req:6,} items")

def power(n, paired, reps=1_000, seed=1):
    r = np.random.default_rng(seed); hits = 0
    for _ in range(reps):
        d = r.normal(0, 1.3, n)
        pa, pb = sig(1.0 - d), sig(1.15 - d)
        u = r.random(n)
        a = (u < pa).astype(int)
        b = (u < pb).astype(int) if paired else (r.random(n) < pb).astype(int)
        if paired:
            table = [[np.sum((a == 1) & (b == 1)), np.sum((a == 1) & (b == 0))],
                     [np.sum((a == 0) & (b == 1)), np.sum((a == 0) & (b == 0))]]
            p = mcnemar(table, exact=False).pvalue
        else:
            p = stats.chi2_contingency([[a.sum(), n - a.sum()], [b.sum(), n - b.sum()]])[1]
        hits += p < 0.05
    return hits / reps

for n in [500, 1_000, 2_000]:
    print(f"n = {n:5,}  power to detect A vs B: unpaired {power(n, False):.2f}   paired {power(n, True):.2f}")

# ---- Paired delta with McNemar, item bootstrap, and template bootstrap
a = run(1.0, seed=10); b = run(1.15, seed=11)
for name, x in [("A", a), ("B", b)]:
    lo, hi = proportion_confint(x.sum(), x.size, method="wilson")
    print(f"model {name} accuracy {x.mean():.3f}   Wilson 95% [{lo:.3f}, {hi:.3f}]")
table = pd.crosstab(a, b).to_numpy()
print(f"McNemar p = {mcnemar(table, exact=False).pvalue:.4f}   discordant items: A only {table[1, 0]}, B only {table[0, 1]}")

r = np.random.default_rng(12); item_d, tmpl_d = [], []
for _ in range(2_000):
    i = r.integers(0, n_items, n_items)
    item_d.append(b[i].mean() - a[i].mean())
    ts = r.integers(0, n_templates, n_templates)
    idx = np.concatenate([np.where(template == t)[0] for t in ts])
    tmpl_d.append(b[idx].mean() - a[idx].mean())
print(f"delta {b.mean() - a.mean():+.3f}   item bootstrap 95% CI "
      f"[{np.percentile(item_d, 2.5):+.3f}, {np.percentile(item_d, 97.5):+.3f}]")
print(f"           template bootstrap 95% CI [{np.percentile(tmpl_d, 2.5):+.3f}, {np.percentile(tmpl_d, 97.5):+.3f}]")
r2 = np.random.default_rng(13); single = []
for _ in range(2_000):
    ts = r2.integers(0, n_templates, n_templates)
    idx = np.concatenate([np.where(template == t)[0] for t in ts])
    single.append(a[idx].mean())
item_se = np.sqrt(a.mean() * (1 - a.mean()) / n_items)
print(f"SE of model A accuracy: binomial {item_se:.4f}   template bootstrap {np.std(single):.4f}")

# ---- Run-to-run variance, prompt variance, and averaging samples per item
runs = np.array([run(1.0, seed=100 + s).mean() for s in range(300)])
print(f"300 runs at T > 0: mean {runs.mean():.3f}   sd {runs.std(ddof=1):.4f}   range [{runs.min():.3f}, {runs.max():.3f}]")
p_item = sig(1.0 - difficulty)
print(f"sampling-only sd predicted from per-item rates: {np.sqrt(np.sum(p_item * (1 - p_item))) / n_items:.4f}")

for k in [1, 4, 16]:
    reps_k = [np.mean([run(1.0, seed=10_000 + 50 * s + j) for j in range(k)]) for s in range(300)]
    print(f"average of {k:2d} samples per item: run-to-run sd {np.std(reps_k, ddof=1):.4f}")

prompt_shift = np.random.default_rng(7).normal(0, 0.25, 5)    # 5 prompt wordings
scores = [sig(1.0 + s - difficulty).mean() for s in prompt_shift]
print("expected accuracy under 5 prompt wordings:", np.round(scores, 3))

# ---- Unbiased vs plug-in pass@k against the truth
from math import comb
def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)

r = np.random.default_rng(3)
p_true = r.beta(0.5, 2.0, 2_000)                      # per-problem pass rates, many hard problems
n = 20
c = r.binomial(n, p_true)
for k in [1, 5, 10]:
    truth = np.mean(1 - (1 - p_true) ** k)
    unbiased = np.mean([pass_at_k(n, ci, k) for ci in c])
    plugin = np.mean(1 - (1 - c / n) ** k)
    print(f"pass@{k:<2d} truth {truth:.4f}   unbiased {unbiased:.4f}   plug-in {plugin:.4f}")

# ---- Plot: bias of the plug-in pass@k estimator
ks = np.arange(1, 21)
truth_k = [np.mean(1 - (1 - p_true) ** k) for k in ks]
unb_k = [np.mean([pass_at_k(n, ci, k) for ci in c]) for k in ks]
plug_k = [np.mean(1 - (1 - c / n) ** k) for k in ks]
fig, ax = plt.subplots()
ax.plot(ks, truth_k, color="#55607A", lw=3, alpha=0.5, label="truth")
ax.plot(ks, unb_k, color="#1F4FA8", lw=1.5, ls="--", label="unbiased estimator")
ax.plot(ks, plug_k, color="#C8102E", lw=1.5, label="plug-in 1 - (1 - c/n)^k")
ax.set_xlabel("k (with n = 20 samples per problem)"); ax.set_ylabel("pass@k"); ax.legend(frameon=False)
savefig("ch20_passk")

# ---- Judge vs human agreement, and position bias measured by swapping order
r = np.random.default_rng(4)
n_pairs = 600
quality_gap = r.normal(0, 1, n_pairs)                         # true advantage of answer X over Y
human = (quality_gap + r.normal(0, 0.5, n_pairs) > 0).astype(int)          # 1 = X better
def judge(gap, x_first, bias=0.6, noise=0.9, seed=0):
    rr = np.random.default_rng(seed)
    first_bonus = np.where(x_first, bias, -bias)              # favours whichever is shown first
    return (gap + first_bonus + rr.normal(0, noise, gap.size) > 0).astype(int)

j_xy = judge(quality_gap, x_first=True, seed=5)
j_yx = judge(quality_gap, x_first=False, seed=6)

def cohen_kappa(a, b):
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))
    return (po - pe) / (1 - pe)

print(f"agreement with humans, X shown first {np.mean(j_xy == human):.3f}   kappa {cohen_kappa(j_xy, human):.3f}")
print(f"agreement with humans, Y shown first {np.mean(j_yx == human):.3f}   kappa {cohen_kappa(j_yx, human):.3f}")
print(f"judge picks the first-shown answer: {np.mean(np.r_[j_xy == 1, j_yx == 0]):.3f} of verdicts")
print(f"verdict flips when order is swapped: {np.mean(j_xy != j_yx):.3f} of pairs")
consistent = j_xy == j_yx
print(f"agreement with humans on order-consistent pairs {np.mean(j_xy[consistent] == human[consistent]):.3f} "
      f"({consistent.mean():.0%} of pairs)")

# ---- Length bias: judge scores track length beyond true quality
r = np.random.default_rng(8)
n_ans = 1_000
true_q = r.normal(0, 1, n_ans)
length = np.exp(r.normal(5.5, 0.5, n_ans))
judge_score = 5 + 1.0 * true_q + 0.6 * np.log(length / 250) + r.normal(0, 0.7, n_ans)
human_score = 5 + 1.0 * true_q + r.normal(0, 0.7, n_ans)
import statsmodels.api as sm
for name, yv in [("judge", judge_score), ("human", human_score)]:
    fit = sm.OLS(yv, sm.add_constant(np.column_stack([human_score if name == "judge" else true_q,
                                                      np.log(length)]))).fit()
    print(f"{name:5s} score ~ {'human score' if name == 'judge' else 'true quality':12s} + log length: "
          f"length coef {fit.params[2]:+.3f}  (p = {fit.pvalues[2]:.1e})")

# ---- Bradley-Terry by logistic regression vs online Elo
from sklearn.linear_model import LogisticRegression
r = np.random.default_rng(9)
names = ["m1", "m2", "m3", "m4", "m5", "m6"]
strength = np.array([0.0, 0.15, 0.30, 0.35, 0.60, 0.90])
n_b = 3_000
i_, j_ = r.integers(0, 6, n_b), r.integers(0, 6, n_b)
keep = i_ != j_; i_, j_ = i_[keep], j_[keep]
win = (r.random(i_.size) < sig(strength[i_] - strength[j_])).astype(int)

def bradley_terry(i_, j_, win):
    Xb = np.zeros((i_.size, 6)); Xb[np.arange(i_.size), i_] = 1; Xb[np.arange(i_.size), j_] = -1
    coef = LogisticRegression(fit_intercept=False, C=1e6).fit(Xb, win).coef_[0]
    return coef - coef[0]                                       # anchor m1 at 0

bt = bradley_terry(i_, j_, win)
boot = []
for _ in range(300):
    s_ = r.integers(0, i_.size, i_.size)
    boot.append(bradley_terry(i_[s_], j_[s_], win[s_]))
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

def elo(order, K=32):
    R = np.full(6, 1000.0)
    for t in order:
        a_, b_ = i_[t], j_[t]
        expect = 1 / (1 + 10 ** ((R[b_] - R[a_]) / 400))
        R[a_] += K * (win[t] - expect); R[b_] -= K * (win[t] - expect)
    return R

elo_fwd = elo(np.arange(i_.size)); elo_shuf = elo(r.permutation(i_.size))
table = pd.DataFrame({"true": strength, "BT": bt.round(3), "BT_lo": lo.round(3), "BT_hi": hi.round(3),
                      "Elo": elo_fwd.round(0), "Elo_shuffled": elo_shuf.round(0)}, index=names)
print(table)

# ---- Plot: Bradley-Terry strengths with bootstrap intervals
fig, ax = plt.subplots(figsize=(5.6, 3.0))
yv = np.arange(len(names))
ax.errorbar(bt, yv, xerr=[bt - lo, hi - bt], fmt="o", color="#1F4FA8", capsize=3, label="Bradley-Terry, 95% bootstrap")
ax.scatter(strength, yv, marker="x", color="#C8102E", zorder=3, label="true strength")
ax.set_yticks(yv); ax.set_yticklabels(names); ax.set_xlabel("strength (logit scale, m1 = 0)")
ax.legend(frameon=False, fontsize=7, loc="lower right")
savefig("ch20_bt")

# ---- N-gram overlap flags contaminated items; flagged items score higher
r = np.random.default_rng(10)
vocab = 5_000
items = [r.integers(0, vocab, 40) for _ in range(n_items)]
leaked = r.choice(n_items, 60, replace=False)
corpus = [r.integers(0, vocab, 200) for _ in range(3_000)]
corpus += [np.r_[r.integers(0, vocab, 30), items[k][5:30], r.integers(0, vocab, 30)] for k in leaked]

def ngrams(seq, n=13):
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}

corpus_grams = set().union(*(ngrams(doc) for doc in corpus))
flagged = np.array([len(ngrams(it) & corpus_grams) > 0 for it in items])
is_leaked = np.isin(np.arange(n_items), leaked)
print(f"flagged {flagged.sum()} items; true leaked {is_leaked.sum()}; flagged and leaked {np.sum(flagged & is_leaked)}")

ability_eff = 1.0 + 2.5 * is_leaked                              # memorized items are easy
score = (r.random(n_items) < sig(ability_eff - difficulty)).astype(int)
print(f"accuracy flagged {score[flagged].mean():.3f}   clean {score[~flagged].mean():.3f}   "
      f"Fisher p = {stats.fisher_exact(pd.crosstab(flagged, score).to_numpy())[1]:.1e}")
print(f"reported score {score.mean():.3f}   clean-only score {score[~flagged].mean():.3f}")
