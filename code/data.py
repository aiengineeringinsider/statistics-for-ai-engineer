"""Shared datasets for Statistics for AI Engineers (AI Engineering Insider).

Every chapter loads its data from here, so numbers stay consistent across the
book. All generators are seeded: rerunning the code reproduces every printed
output exactly.
"""
import numpy as np
import pandas as pd

pd.set_option("display.width", 78)
pd.set_option("display.max_columns", 12)
pd.set_option("display.precision", 3)
np.set_printoptions(precision=4, suppress=True, linewidth=78)


def inference_log(n: int = 10_000, seed: int = 7) -> pd.DataFrame:
    """Synthetic request log for an LLM inference service.

    One row per request. Two models (small, large), three regions, token
    counts, end-to-end latency with a heavy tail from retries, cost, a
    thumbs-up signal, and a 1-5 rating that is missing more often for the
    small model (missing at random given `model`).
    """
    rng = np.random.default_rng(seed)
    model = rng.choice(["small", "large"], n, p=[0.7, 0.3])
    region = rng.choice(["us", "eu", "apac"], n, p=[0.5, 0.3, 0.2])
    user_id = rng.integers(0, 1500, n)
    is_large = model == "large"

    prompt_tokens = np.round(rng.lognormal(6.0, 0.6, n)).astype(int)
    mean_out = np.where(is_large, 320, 180)
    output_tokens = rng.negative_binomial(3, 3 / (3 + mean_out)) + 1

    ttft = np.where(is_large, 180, 90)            # time to first token, ms
    per_token = np.where(is_large, 22, 9)          # decode time per token, ms
    region_ms = pd.Series(region).map({"us": 0, "eu": 25, "apac": 70}).to_numpy()
    latency = (ttft + per_token * output_tokens + region_ms) * rng.lognormal(0, 0.25, n)
    retried = rng.random(n) < 0.015                # 1.5% of requests retry once
    latency = latency + retried * rng.uniform(5_000, 30_000, n)
    latency_ms = np.round(latency, 1)

    cost_usd = (prompt_tokens * np.where(is_large, 3e-6, 0.5e-6)
                + output_tokens * np.where(is_large, 15e-6, 2e-6)).round(6)

    logit = -0.3 + 0.8 * is_large - 0.9 * (np.log(latency_ms) - 7.3)
    thumbs_up = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    rating = np.where(thumbs_up == 1, rng.choice([4, 5], n, p=[0.45, 0.55]),
                      rng.choice([1, 2, 3], n, p=[0.3, 0.4, 0.3])).astype(float)
    p_missing = np.where(is_large, 0.15, 0.35)
    rating[rng.random(n) < p_missing] = np.nan

    start = pd.Timestamp("2026-11-01")
    ts = (start + pd.to_timedelta(np.sort(rng.uniform(0, 14 * 86_400, n)), unit="s")).round("s")

    return pd.DataFrame({
        "ts": ts, "user_id": user_id, "model": model, "region": region,
        "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
        "latency_ms": latency_ms, "retried": retried.astype(int),
        "cost_usd": cost_usd, "thumbs_up": thumbs_up, "rating": rating,
    })


def streaming_study(n: int = 20_000, seed: int = 21) -> pd.DataFrame:
    """Observational data: did turning on streaming responses raise thumbs-up?

    Users self-select into streaming. Power users (high `tenure`) and desktop
    users opt in more often, and they also give more thumbs-up, so a naive
    comparison is confounded. Both potential outcomes are stored (`y0`, `y1`),
    so the true average treatment effect is known exactly.
    """
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(2.0, 1.0, n)                      # months active, a power-user signal
    mobile = (rng.random(n) < 0.45).astype(int)
    p_treat = 1 / (1 + np.exp(-(-1.6 + 0.9 * tenure - 0.8 * mobile)))
    streaming = (rng.random(n) < p_treat).astype(int)
    base = -0.9 + 0.45 * tenure - 0.35 * mobile
    effect = 0.25 + 0.15 * mobile                        # streaming helps more on mobile
    u = rng.random(n)
    y0 = (u < 1 / (1 + np.exp(-base))).astype(int)
    y1 = (u < 1 / (1 + np.exp(-(base + effect)))).astype(int)
    thumbs = np.where(streaming == 1, y1, y0)
    return pd.DataFrame({"tenure": tenure, "mobile": mobile, "streaming": streaming,
                         "thumbs_up": thumbs, "y0": y0, "y1": y1})
