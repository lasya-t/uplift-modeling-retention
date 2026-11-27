"""A randomised retention campaign: half of at-risk-looking subscribers got a 3-month 30% discount offer.

Each subscriber is one of four hidden types, and the type decides how the offer changes their chance of
staying 90 days:
  persuadable  - leaves without the offer, stays with it
  sure thing   - stays either way
  lost cause   - leaves either way (already ported out in their head)
  sleeping dog - stays without the offer; the call reminds them their contract is up and they shop around
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STAY = {  # P(stay 90 days | control), P(stay | offer)
    "persuadable": (0.35, 0.80),
    "sure_thing": (0.92, 0.94),
    "lost_cause": (0.10, 0.13),
    "sleeping_dog": (0.85, 0.55),
}


def make_campaign(n: int = 40_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 72, n),
        "monthly_bill": np.round(rng.normal(70, 20, n).clip(20, 160), 2),
        "support_calls_90d": rng.poisson(1.0, n),
        "usage_drop_pct": np.round(rng.beta(2, 5, n) * 100, 1),
        "contract_ends_in_months": rng.integers(0, 24, n),
        "competitor_coverage": rng.random(n).round(3),
        "autopay": rng.random(n) < 0.55,
    })
    # the hidden type depends on the features, in different ways for different types
    s_pers = 1.2 * (df.support_calls_90d >= 2) + 0.03 * df.usage_drop_pct - 0.02 * df.tenure_months
    s_lost = 2.5 * df.competitor_coverage + 0.05 * df.usage_drop_pct - 1.5 * df.autopay - 2.5
    s_dog = 1.8 * (df.contract_ends_in_months <= 2) + 0.02 * df.tenure_months - 0.6 * (df.support_calls_90d >= 2) - 0.8
    s_sure = np.full(n, 0.8)
    scores = np.column_stack([s_pers, s_sure, s_lost, s_dog]) + rng.gumbel(0, 1, (n, 4))
    df["true_type"] = np.array(list(STAY))[scores.argmax(axis=1)]
    df["treated"] = rng.random(n) < 0.5
    p_ctrl = df.true_type.map(lambda t: STAY[t][0]).to_numpy()
    p_trt = df.true_type.map(lambda t: STAY[t][1]).to_numpy()
    df["true_uplift"] = p_trt - p_ctrl
    df["retained"] = rng.random(n) < np.where(df.treated, p_trt, p_ctrl)
    return df


FEATURES = ["tenure_months", "monthly_bill", "support_calls_90d", "usage_drop_pct", "contract_ends_in_months",
            "competitor_coverage", "autopay"]
