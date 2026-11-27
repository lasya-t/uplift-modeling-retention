import warnings

import numpy as np
import pytest

from uplift.data import STAY, make_campaign
from uplift.evaluate import evaluate, oracle, profit_by_budget
from uplift.models import churn_risk, t_learner

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def split():
    d = make_campaign(20_000, seed=3)
    m = np.random.default_rng(0).random(len(d)) < 0.6
    return d[m], d[~m]


def test_assignment_is_balanced_and_types_have_the_planted_effects():
    d = make_campaign(20_000, seed=4)
    assert 0.48 < d.treated.mean() < 0.52
    for t, (c, o) in STAY.items():
        g = d[d.true_type == t]
        assert abs(g[g.treated].retained.mean() - g[~g.treated].retained.mean() - (o - c)) < 0.06, t


def test_oracle_sets_the_ceiling(split):
    _, te = split
    o = evaluate(te, oracle(te))
    assert o["sleeping_dogs_in_target_%"] == 0 and o["profit_per_1000_offers"] > 0


def test_uplift_beats_churn_risk(split):
    tr, te = split
    up, risk = evaluate(te, t_learner(tr, te)), evaluate(te, churn_risk(tr, te))
    assert up["extra_kept_per_1000_offers"] > risk["extra_kept_per_1000_offers"]
    assert up["lost_causes_in_target_%"] < risk["lost_causes_in_target_%"]


def test_offering_to_everyone_loses_money(split):
    _, te = split
    assert profit_by_budget(te, oracle(te))["100%"] < 0


def test_measured_uplift_tracks_the_truth(split):
    tr, te = split
    r = evaluate(te, t_learner(tr, te))
    assert abs(r["measured_uplift_top30%"] - r["true_uplift_top30%"]) < 0.05
