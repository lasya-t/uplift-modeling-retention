"""Ways to pick who gets the offer. Each returns a score: higher = offer them first."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklift.models import ClassTransformation, SoloModel, TwoModels

from uplift.data import FEATURES


def _gbm():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)


def churn_risk(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What most teams do: predict who will leave (on the untreated group) and target the riskiest."""
    ctrl = train[~train.treated]
    m = _gbm().fit(ctrl[FEATURES], ~ctrl.retained)
    return m.predict_proba(test[FEATURES])[:, 1]


def s_learner(train, test) -> np.ndarray:
    m = SoloModel(_gbm()).fit(train[FEATURES], train.retained, train.treated.astype(int))
    return m.predict(test[FEATURES])


def t_learner(train, test) -> np.ndarray:
    m = TwoModels(_gbm(), _gbm(), method="vanilla").fit(train[FEATURES], train.retained, train.treated.astype(int))
    return m.predict(test[FEATURES])


def class_transformation(train, test) -> np.ndarray:
    """Flip the label for the control group: z = 1 if (offer and stayed) or (no offer and left)."""
    m = ClassTransformation(_gbm()).fit(train[FEATURES], train.retained, train.treated.astype(int))
    return m.predict(test[FEATURES])


MODELS = {"churn risk (target likely leavers)": churn_risk, "S-learner": s_learner, "T-learner": t_learner,
          "class transformation": class_transformation}
