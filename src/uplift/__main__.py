"""python -m uplift"""
import warnings

import numpy as np
import pandas as pd

from uplift.data import make_campaign
from uplift.evaluate import OFFER_COST, SAVED_VALUE, evaluate, oracle, profit_by_budget
from uplift.models import MODELS

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)


def main() -> None:
    df = make_campaign()
    rng = np.random.default_rng(1)
    in_train = rng.random(len(df)) < 0.6
    train, test = df[in_train], df[~in_train]
    print(f"subscribers={len(df)} (offer randomised 50/50); test={len(test)}")
    print("hidden types:", df.true_type.value_counts(normalize=True).round(3).to_dict())
    print(f"offer cost ${OFFER_COST:.0f}, value of a saved subscriber ${SAVED_VALUE:.0f} "
          f"-> break-even uplift {OFFER_COST / SAVED_VALUE:.2f}; average true uplift {df.true_uplift.mean():.3f}")
    scores = {"random": rng.random(len(test)), **{k: f(train, test) for k, f in MODELS.items()},
              "oracle (true uplift)": oracle(test)}
    print("\n== offer to the top 30%")
    print(pd.DataFrame([{"strategy": k, **evaluate(test, s)} for k, s in scores.items()]).to_string(index=False))
    print("\n== campaign profit per 10,000 subscribers by share offered")
    print(pd.DataFrame([{"strategy": k, **profit_by_budget(test, s)} for k, s in scores.items()]).to_string(index=False))


if __name__ == "__main__":
    main()
