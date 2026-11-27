"""Score targeting strategies with what an experiment can measure (Qini) and with the hidden truth."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklift.metrics import qini_auc_score, uplift_at_k

OFFER_COST = 63.0     # 30% off a ~$70 bill for 3 months
SAVED_VALUE = 420.0   # margin from a subscriber kept for another year


def evaluate(test: pd.DataFrame, score: np.ndarray, budget: float = 0.3) -> dict:
    y, t = test.retained.astype(int).to_numpy(), test.treated.astype(int).to_numpy()
    k = int(len(test) * budget)
    top = np.argsort(-score)[:k]
    chosen = test.iloc[top]
    true_extra = chosen.true_uplift.sum()  # extra subscribers kept by offering to the chosen 30%
    return {
        "qini_auc": round(qini_auc_score(y, score, t), 4),
        "measured_uplift_top30%": round(uplift_at_k(y, score, t, strategy="overall", k=budget), 4),
        "true_uplift_top30%": round(chosen.true_uplift.mean(), 4),
        "extra_kept_per_1000_offers": round(1000 * true_extra / k, 1),
        "sleeping_dogs_in_target_%": round(100 * (chosen.true_type == "sleeping_dog").mean(), 1),
        "lost_causes_in_target_%": round(100 * (chosen.true_type == "lost_cause").mean(), 1),
        "profit_per_1000_offers": round(1000 * (true_extra * SAVED_VALUE - k * OFFER_COST) / k),
    }


def oracle(test: pd.DataFrame) -> np.ndarray:
    return test.true_uplift.to_numpy() + np.random.default_rng(0).normal(0, 1e-6, len(test))


def profit_by_budget(test: pd.DataFrame, score: np.ndarray, budgets=(0.05, 0.1, 0.2, 0.3, 0.5, 1.0)) -> dict:
    """Total campaign profit (per 10,000 subscribers) if the top `budget` share gets the offer."""
    order = np.argsort(-score)
    out = {}
    for b in budgets:
        k = int(len(test) * b)
        chosen = test.iloc[order[:k]]
        out[f"{int(b * 100)}%"] = round(10_000 / len(test) * (chosen.true_uplift.sum() * SAVED_VALUE - k * OFFER_COST))
    return out
