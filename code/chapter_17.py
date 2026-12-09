# Companion code, Statistics for AI Engineers, Chapter 17
from data import *  # noqa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
def savefig(name):
    os.makedirs('../figures', exist_ok=True)
    plt.tight_layout(); plt.savefig(f'../figures/{name}.pdf'); plt.close('all')

# ---- Deterministic, salted hash assignment
from data import *
from scipy import stats
import hashlib

def assign(user_id, experiment, arms=("control", "treatment"), weights=(0.5, 0.5)):
    h = int(hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()[:15], 16) / 16 ** 15
    return arms[int(np.searchsorted(np.cumsum(weights), h, side="right"))]

users = np.arange(100_000)
arm = np.array([assign(u, "sys_prompt_v2") for u in users])
other = np.array([assign(u, "reranker_v3") for u in users])
print(pd.Series(arm).value_counts().to_string())
print("same arm in both experiments:", f"{np.mean((arm == 'treatment') == (other == 'treatment')):.3f}",
      "(0.5 means independent)")

# ---- MDE and duration for a thumbs-up experiment
p0, daily_users = 0.40, 6_000            # baseline rate, eligible users per day (both arms)
z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
for days in [3, 7, 14, 28]:
    n = daily_users * days / 2
    mde = z * np.sqrt(2 * p0 * (1 - p0) / n)
    print(f"{days:3d} days  n per arm {int(n):7,}   MDE {mde:.4f} absolute   {mde / p0:6.1%} relative")

# ---- Plot: minimum detectable effect vs test duration
d = np.arange(2, 43)
mde_curve = z * np.sqrt(2 * p0 * (1 - p0) / (daily_users * d / 2))
fig, ax = plt.subplots()
ax.plot(d, 100 * mde_curve, color="#1F4FA8", lw=1.8)
for target, color in [(1.0, "#C8102E"), (2.0, "#2E9B3E")]:
    ax.axhline(target, color=color, ls="--", lw=1, label=f"{target:.0f}-point effect")
ax.set_xlabel("test duration (days)"); ax.set_ylabel("MDE (percentage points)")
ax.legend(frameon=False)
savefig("ch17_mde")

# ---- SRM check
for observed in [(50_120, 49_880), (50_780, 49_220)]:
    chi2, p = stats.chisquare(observed, f_exp=[sum(observed) / 2] * 2)
    print(f"control {observed[0]:,}  treatment {observed[1]:,}   chi2 = {chi2:6.2f}   p = {p:.2e}   "
          f"{'SRM: stop and debug' if p < 0.001 else 'ok'}")

# ---- A/A tests with the wrong and the right unit of analysis
rng = np.random.default_rng(0)
n_users, reqs = 2_000, 10
fp_naive, fp_user = 0, 0
for _ in range(1_000):
    u_effect = rng.normal(0, 1.0, n_users)
    arm_ = rng.random(n_users) < 0.5
    p_req = 1 / (1 + np.exp(-(-0.4 + u_effect)))
    clicks = rng.binomial(reqs, p_req)                     # per-user successes over 10 requests
    # naive: treat every request as independent
    a, b = clicks[arm_].sum(), clicks[~arm_].sum()
    na, nb = arm_.sum() * reqs, (~arm_).sum() * reqs
    pp = (a + b) / (na + nb)
    zn = (a / na - b / nb) / np.sqrt(pp * (1 - pp) * (1 / na + 1 / nb))
    fp_naive += abs(zn) > 1.96
    # right: one observation per user (the randomization unit)
    fp_user += stats.ttest_ind(clicks[arm_] / reqs, clicks[~arm_] / reqs).pvalue < 0.05
print(f"A/A false positive rate, request-level z-test {fp_naive / 1_000:.3f}")
print(f"A/A false positive rate, user-level t-test    {fp_user / 1_000:.3f}")

# ---- Five looks: naive vs Pocock boundary
looks = 5
pocock_z = 2.413                                   # Pocock constant for 5 looks, alpha 0.05
rng = np.random.default_rng(1)
fp = {"naive (1.96 each look)": 0, "Pocock (2.413 each look)": 0, "single final test": 0}
for _ in range(5_000):
    a = rng.binomial(1, 0.4, 10_000); b = rng.binomial(1, 0.4, 10_000)
    zs = []
    for k in range(1, looks + 1):
        n = 2_000 * k
        pa, pb = a[:n].mean(), b[:n].mean(); pp = (pa + pb) / 2
        zs.append((pa - pb) / np.sqrt(pp * (1 - pp) * 2 / n))
    zs = np.abs(zs)
    fp["naive (1.96 each look)"] += (zs > 1.96).any()
    fp["Pocock (2.413 each look)"] += (zs > pocock_z).any()
    fp["single final test"] += zs[-1] > 1.96
for k, v in fp.items():
    print(f"{k:25s} false positive rate {v / 5_000:.3f}")

# ---- CUPED on a simulated engagement experiment
rng = np.random.default_rng(2)
n = 20_000
baseline = rng.gamma(2.0, 5.0, n)                            # pre-period sessions per user
treat = rng.random(n) < 0.5
y_ = baseline * rng.lognormal(0, 0.3, n) + rng.normal(0, 2, n) + 0.4 * treat   # true lift 0.4
theta = np.cov(y_, baseline)[0, 1] / baseline.var(ddof=1)
y_cuped = y_ - theta * (baseline - baseline.mean())
for name, v in [("raw", y_), ("CUPED", y_cuped)]:
    diff = v[treat].mean() - v[~treat].mean()
    se = np.sqrt(v[treat].var(ddof=1) / treat.sum() + v[~treat].var(ddof=1) / (~treat).sum())
    print(f"{name:6s} lift {diff:+.3f}   SE {se:.3f}   95% CI [{diff - 1.96 * se:+.3f}, {diff + 1.96 * se:+.3f}]")
rho = np.corrcoef(y_, baseline)[0, 1]
print(f"corr(pre, post) {rho:.3f}   predicted variance factor 1 - rho^2 = {1 - rho ** 2:.3f}")

# ---- A decaying novelty effect
rng = np.random.default_rng(3)
days = np.arange(1, 22)
true_lift = 0.010 + 0.030 * np.exp(-(days - 1) / 3)        # 1 point long-run, 4 points on day 1
daily_n = 4_000
est = []
for d, lift in zip(days, true_lift):
    c = rng.binomial(daily_n, 0.40); t = rng.binomial(daily_n, 0.40 + lift)
    est.append((t - c) / daily_n)
est = np.array(est)
print(f"first-week average lift {est[:7].mean():+.4f}   third-week average lift {est[14:].mean():+.4f}")
print(f"full-period average     {est.mean():+.4f}   long-run truth +0.0100")

# ---- Plot: daily lift with a novelty effect
fig, ax = plt.subplots()
ax.plot(days, 100 * est, marker="o", ms=3, color="#1F4FA8", lw=1, label="daily estimate")
ax.plot(days, 100 * true_lift, color="#C8102E", lw=1.6, label="true lift")
ax.axhline(1.0, color="#55607A", ls="--", lw=1, label="long-run effect")
ax.axvspan(1, 7, color="#F2A900", alpha=0.12, label="first week")
ax.set_xlabel("day of exposure"); ax.set_ylabel("lift (percentage points)"); ax.legend(frameon=False)
savefig("ch17_novelty")

# ---- Delta method vs naive vs bootstrap for errors per request
rng = np.random.default_rng(4)
n_u = 5_000
reqs_u = rng.poisson(rng.gamma(2, 10, n_u)) + 1                    # requests per user
err_rate_u = rng.beta(1, 60, n_u)                                  # users differ in error rate
errs_u = rng.binomial(reqs_u, err_rate_u)
ratio = errs_u.sum() / reqs_u.sum()
mx, my = reqs_u.mean(), errs_u.mean()
var_delta = (errs_u.var(ddof=1) - 2 * my / mx * np.cov(errs_u, reqs_u)[0, 1]
             + (my / mx) ** 2 * reqs_u.var(ddof=1)) / (n_u * mx ** 2)
naive_se = np.sqrt(ratio * (1 - ratio) / reqs_u.sum())
boot = [errs_u[i].sum() / reqs_u[i].sum() for i in (rng.integers(0, n_u, n_u) for _ in range(2_000))]
print(f"errors per request {ratio:.5f}")
print(f"naive SE (requests independent) {naive_se:.6f}")
print(f"delta-method SE                 {np.sqrt(var_delta):.6f}")
print(f"user-level bootstrap SE         {np.std(boot):.6f}")

# ---- Regret: fixed three-way split vs Thompson sampling
true_rates = np.array([0.40, 0.42, 0.45])
T_users = 30_000
def run(policy, seed):
    r = np.random.default_rng(seed)
    s, f = np.zeros(3), np.zeros(3)
    reward = 0
    for t in range(T_users):
        arm_t = t % 3 if policy == "fixed split" else int(np.argmax(r.beta(1 + s, 1 + f)))
        win = r.random() < true_rates[arm_t]
        s[arm_t] += win; f[arm_t] += 1 - win; reward += win
    return T_users * true_rates.max() - reward, (s + f) / T_users
for policy in ["fixed split", "thompson"]:
    regrets, shares = zip(*[run(policy, seed) for seed in range(5)])
    print(f"{policy:12s} mean regret {np.mean(regrets):7.1f} thumbs-up   "
          f"traffic share per arm {np.mean(shares, axis=0).round(3)}")

# ---- Plot: traffic share per arm under Thompson sampling
r = np.random.default_rng(42)
s_, f_ = np.zeros(3), np.zeros(3)
choices = np.empty(T_users, int)
for t_ in range(T_users):
    k_ = int(np.argmax(r.beta(1 + s_, 1 + f_)))
    w_ = r.random() < true_rates[k_]
    s_[k_] += w_; f_[k_] += 1 - w_; choices[t_] = k_
window = 1_000
fig, ax = plt.subplots()
for k_, color in zip(range(3), ["#55607A", "#F2A900", "#2E9B3E"]):
    share = np.convolve(choices == k_, np.ones(window) / window, mode="valid")
    ax.plot(np.arange(share.size) + window, share, color=color, lw=1.5, label=f"arm {k_} (rate {true_rates[k_]:.2f})")
ax.set_xlabel("users"); ax.set_ylabel(f"share of last {window:,} users"); ax.legend(frameon=False)
savefig("ch17_thompson")
