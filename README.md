# uplift-modeling-retention

Who should get a retention offer? The usual answer is to target the people most likely to leave. This repo
shows why that's the wrong question, using a **randomised** retention campaign and uplift models from
scikit-uplift. The data has four planted customer types, so every strategy can be scored against the true
effect of the offer as well as against what an experiment can measure.

## Data

40,000 subscribers, half randomly offered 30% off for three months. Each has a hidden type that sets their
chance of staying 90 days:

| Type | Share | Stay without the offer | Stay with it | Effect of the offer |
|---|---|---|---|---|
| persuadable | 29% | 35% | 80% | **+45 pts** |
| sure thing | 37% | 92% | 94% | +2 |
| lost cause | 14% | 10% | 13% | +3 |
| sleeping dog | 20% | 85% | 55% | **−30**: the call reminds them their contract is ending |

The type depends on the features (support calls, usage drop, tenure, contract end, competitor coverage,
autopay) plus noise, so no model can identify it perfectly.

**Economics.** The offer costs $63 and a saved subscriber is worth $420, so an offer only pays if it raises
that person's chance of staying by more than 15 points. The average effect is 8.2 points: **offering to
everyone loses money.**

## Results (`PYTHONPATH=src python -m uplift`, 60/40 split, offer to the top 30%)

| Strategy | Qini AUC | Uplift measured in the experiment | True uplift | Extra kept per 1,000 offers | Lost causes in the target | Profit per 1,000 offers |
|---|---|---|---|---|---|---|
| random | 0.004 | 0.074 | 0.087 | 87 | 13.9% | −$26,445 |
| churn risk (target likely leavers) | 0.048 | 0.173 | 0.177 | 177 | **24.7%** | $11,191 |
| S-learner | 0.064 | 0.200 | 0.201 | 201 | 11.9% | $21,432 |
| T-learner | 0.063 | 0.204 | 0.205 | 205 | 12.8% | $23,215 |
| class transformation | 0.063 | 0.201 | 0.206 | 206 | 13.3% | **$23,631** |
| *oracle (true uplift)* | *0.156* | *0.435* | *0.444* | *444* | *1.5%* | *$123,338* |

**Campaign profit per 10,000 subscribers, by share offered**

| Strategy | 5% | 10% | 20% | 30% | 50% | 100% |
|---|---|---|---|---|---|---|
| churn risk | **−6,220** | −430 | 22,047 | 33,568 | 4,565 | −280,467 |
| T-learner | 28,092 | 50,210 | **70,169** | 69,636 | 26,506 | −280,467 |
| class transformation | 24,275 | 47,235 | **72,511** | 70,882 | 31,128 | −280,467 |

- **"Most likely to leave" isn't "most likely to be saved".** The riskiest 5–10% are mostly lost causes, so
  the churn-risk list *loses* money there. Uplift models start with persuadables and earn about twice the
  profit at their best campaign size.
- **The three uplift methods are about equally good here.** S-learner, T-learner and class transformation
  are within 3% of each other on extra saves (201–206 per 1,000 offers), and within 10% on profit. The choice of method matters less than switching from predicting risk to
  predicting the effect of the offer.
- **Campaign size is a model output.** Profit peaks at offering 20–30% of the base and turns negative well
  before 100%.
- **The experiment can grade the models without knowing the truth.** The uplift measured in the randomised
  test (treated vs control within the top 30%) tracks the true uplift within 0.006 for each of the four models (0.013 for random targeting, 0.009 for the
  oracle). That's
  why the campaign has to be randomised: without a control group, uplift can't be measured at all.
- **There's a lot of room left.** The best model gets 206 extra saves per 1,000 offers, against the
  oracle's 444. Customer types are only partly predictable from these features, which is typical.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m uplift
pytest -q
```
