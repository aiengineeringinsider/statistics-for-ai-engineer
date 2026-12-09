# Companion code, Statistics for AI Engineers, Chapter 6
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Precision of four sampling designs for mean latency
from data import *
from scipy import stats

df = inference_log()
pop_mean = df["latency_ms"].mean()
rng = np.random.default_rng(0)
n, reps = 500, 2_000

def srs():
    return df["latency_ms"].sample(n, random_state=rng.integers(1e9)).mean()

def stratified():
    parts = [g["latency_ms"].sample(round(n * len(g) / len(df)), random_state=rng.integers(1e9))
             for _, g in df.groupby("model")]
    return np.average([p.mean() for p in parts], weights=[len(p) for p in parts])

def systematic():
    k = len(df) // n
    return df["latency_ms"].iloc[rng.integers(k)::k].mean()

users = df["user_id"].unique()
def cluster():
    chosen = rng.choice(users, size=75, replace=False)     # about 500 requests
    return df.loc[df["user_id"].isin(chosen), "latency_ms"].mean()

for name, f in [("simple random", srs), ("stratified", stratified),
                ("systematic", systematic), ("cluster (users)", cluster)]:
    est = np.array([f() for _ in range(reps)])
    print(f"{name:16s} bias {est.mean() - pop_mean:7.1f}   standard error {est.std():6.1f}")

# ---- Selection bias: who leaves a rating?
rated = df["rating"].notna()
share_all = df["model"].value_counts(normalize=True)
share_rated = df.loc[rated, "model"].value_counts(normalize=True)
weights = df.loc[rated, "model"].map(share_all / share_rated)   # reweight to population mix
print(f"share large model      all {share_all['large']:.3f}   rated {share_rated['large']:.3f}")
for col in ["latency_ms", "thumbs_up"]:
    print(f"{col:10s} all {df[col].mean():9.3f}   rated {df.loc[rated, col].mean():9.3f}   "
          f"rated, reweighted {np.average(df.loc[rated, col], weights=weights):9.3f}")

# ---- CLT: means of skewed latency become normal
lat = df["latency_ms"].to_numpy()
rng = np.random.default_rng(1)
means = {}
for n_ in [5, 30, 300]:
    m = rng.choice(lat, size=(20_000, n_)).mean(axis=1)
    means[n_] = m
    print(f"n = {n_:4d}   SE observed {m.std():7.1f}   sigma/sqrt(n) {lat.std() / np.sqrt(n_):7.1f}   "
          f"skew of means {stats.skew(m):5.2f}")

fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4))
for ax, (n_, m) in zip(axes, means.items()):
    ax.hist(m, bins=60, color="#1F4FA8", alpha=0.8)
    ax.set_title(f"means of n = {n_}", fontsize=9); ax.set_yticks([])
    ax.locator_params(axis="x", nbins=4)
savefig("ch06_clt")

# ---- Sample sizes for a mean and a proportion
z = stats.norm.ppf(0.975)
sigma = df["latency_ms"].std()
for E in [500, 200, 100]:
    print(f"mean latency within +/-{E:4d} ms   n = {int(np.ceil((z * sigma / E) ** 2)):6,}")
p = 0.4
for E in [0.05, 0.02, 0.01]:
    print(f"thumbs-up rate within +/-{E:.2f}   n = {int(np.ceil(z ** 2 * p * (1 - p) / E ** 2)):6,}")

# ---- Random vs grouped vs time-based splits
from sklearn.model_selection import train_test_split, GroupShuffleSplit

train, test = train_test_split(df, test_size=0.2, random_state=0, stratify=df["model"])
shared = np.intersect1d(train["user_id"], test["user_id"]).size
print(f"random split   test users also in train: {shared / test['user_id'].nunique():.1%}")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr_idx, te_idx = next(gss.split(df, groups=df["user_id"]))
shared = np.intersect1d(df.iloc[tr_idx]["user_id"], df.iloc[te_idx]["user_id"]).size
print(f"grouped split  test users also in train: {shared}")

cut = df["ts"].quantile(0.8)
print(f"time split     train ends {df.loc[df['ts'] <= cut, 'ts'].max():%Y-%m-%d %H:%M:%S}, "
      f"test starts {df.loc[df['ts'] > cut, 'ts'].min():%Y-%m-%d %H:%M:%S}")
print("model mix train/test (stratified random):",
      train["model"].value_counts(normalize=True).round(3).tolist(),
      test["model"].value_counts(normalize=True).round(3).tolist())

# ---- Class weights on a problem with 2 percent positives
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score

X, y = make_classification(n_samples=20_000, n_features=10, n_informative=4,
                           weights=[0.98], class_sep=0.8, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
for cw in [None, "balanced"]:
    clf = LogisticRegression(class_weight=cw, max_iter=1_000).fit(Xtr, ytr)
    pred, score = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]
    print(f"class_weight={str(cw):9s} recall {recall_score(yte, pred):.3f}   "
          f"precision {precision_score(yte, pred, zero_division=0):.3f}   AUC {roc_auc_score(yte, score):.3f}")

# ---- Importance sampling for a tail probability
p_dist = stats.lognorm(s=0.6, scale=2_000)          # latency model
threshold = 20_000
truth = p_dist.sf(threshold)
rng = np.random.default_rng(2)
naive, weighted = [], []
q_dist = stats.lognorm(s=0.6, scale=20_000)         # proposal centred on the tail
for _ in range(500):
    x = p_dist.rvs(2_000, random_state=rng)
    naive.append((x > threshold).mean())
    y_ = q_dist.rvs(2_000, random_state=rng)
    weighted.append(np.mean((y_ > threshold) * p_dist.pdf(y_) / q_dist.pdf(y_)))
print(f"true P(latency > 20 s)  {truth:.2e}")
print(f"plain Monte Carlo       mean {np.mean(naive):.2e}   sd {np.std(naive):.2e}")
print(f"importance sampling     mean {np.mean(weighted):.2e}   sd {np.std(weighted):.2e}")

# ---- Reservoir sampling and a uniformity check
def reservoir(stream, k, rng):
    sample = []
    for i, item in enumerate(stream):
        if i < k:
            sample.append(item)
        else:
            j = rng.integers(0, i + 1)
            if j < k:
                sample[j] = item
    return sample

rng = np.random.default_rng(3)
hits = np.zeros(100)
for _ in range(20_000):
    for item in reservoir(range(100), 10, rng):
        hits[item] += 1
print(f"inclusion rate: min {hits.min() / 20_000:.3f}   max {hits.max() / 20_000:.3f}   target {10 / 100:.3f}")

# ---- Unigram^0.75 flattens the negative-sampling distribution
freq = np.array([5_000, 1_000, 200, 50, 10], dtype=float)
p_raw = freq / freq.sum()
p_075 = freq ** 0.75 / (freq ** 0.75).sum()
print("raw frequency share ", p_raw.round(4))
print("unigram^0.75 share  ", p_075.round(4))
