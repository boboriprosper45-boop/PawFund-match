"""PawFund Match model training.

Synthetic data with a documented generating process (no live PetFinder.my
data is scraped or queried, per competition rules). Trains three logistic
models exported as coefficients for zero-cost in-browser inference:
  1. urgency      P(animal still waiting after 90 days)
  2. propensity   P(donor donates after viewing an animal)
  3. ask uplift   expected donation by ask amount -> optimal ask
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

rng = np.random.default_rng(42)
N = 60000

# ---- Animal features -------------------------------------------------------
species_dog = rng.binomial(1, 0.55, N)
age_months = rng.gamma(2.0, 14, N).clip(1, 180)
senior = (age_months > 96).astype(float)
special_needs = rng.binomial(1, 0.12, N)
photo_quality = rng.beta(2.2, 1.8, N)          # 0..1 profile photo score
story_length = rng.gamma(2.5, 60, N).clip(0, 600)  # words
shelter_capacity = rng.beta(2, 2, N)           # how full the shelter is
days_waiting = rng.gamma(1.6, 45, N).clip(0, 720)
fee = rng.gamma(2, 25, N).clip(0, 300)         # adoption fee USD

# Urgency: still waiting after 90 more days
z = (-0.4 + 0.9 * senior + 1.1 * special_needs - 1.6 * photo_quality
     - 0.002 * story_length + 0.8 * shelter_capacity
     + 0.004 * days_waiting + 0.003 * fee - 0.25 * species_dog)
urgency_y = rng.binomial(1, 1 / (1 + np.exp(-z)))

animal_X = np.column_stack([species_dog, age_months / 12, senior, special_needs,
                            photo_quality, story_length / 100, shelter_capacity,
                            days_waiting / 30, fee / 50])
animal_feats = ["species_dog", "age_years", "senior", "special_needs",
                "photo_quality", "story_100w", "shelter_capacity",
                "days_waiting_30", "fee_50"]

# ---- Donor-animal interactions ---------------------------------------------
match_score = rng.beta(2, 2, N)                # preference match 0..1
swipes_session = rng.poisson(9, N).clip(0, 40)
streak = rng.poisson(2.5, N).clip(0, 15)
sponsor_match = rng.binomial(1, 0.4, N)        # sponsor doubles donations
urgency_true = 1 / (1 + np.exp(-z))
ask = rng.choice([3, 5, 10, 15, 25, 50], N)

z2 = (-2.6 + 2.4 * match_score + 0.05 * swipes_session + 0.12 * streak
      + 0.55 * sponsor_match + 1.1 * urgency_true
      - 0.055 * ask + 0.9 * photo_quality)
donate_y = rng.binomial(1, 1 / (1 + np.exp(-z2)))
# Donation amount when donating: around ask, scaled by match
amount = np.where(donate_y == 1,
                  np.maximum(1, (4 + 1.9*np.sqrt(ask)) * rng.lognormal(0, 0.45, N)), 0)

donor_X = np.column_stack([match_score, swipes_session, streak, sponsor_match,
                           urgency_true, ask, photo_quality])
donor_feats = ["match_score", "swipes_session", "streak", "sponsor_match",
               "urgency", "ask_usd", "photo_quality"]


def fit_report(X, y, names):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=7)
    m = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    base = np.full_like(p, ytr.mean(), dtype=float)
    return m, {
        "auc": round(float(roc_auc_score(yte, p)), 4),
        "brier": round(float(brier_score_loss(yte, p)), 4),
        "logloss": round(float(log_loss(yte, p)), 4),
        "baseline_auc": 0.5,
        "baseline_brier": round(float(brier_score_loss(yte, base)), 4),
        "positive_rate": round(float(y.mean()), 4),
    }


urgency_model, urgency_metrics = fit_report(animal_X, urgency_y, animal_feats)
prop_model, prop_metrics = fit_report(donor_X, donate_y, donor_feats)

# Optimal ask: expected value = P(donate|ask) * E[amount|donate,ask]
# E[amount] ~ (4 + 1.9*sqrt(ask)) * 1.107 (lognormal mean factor)
def optimal_ask(profile):
    best, best_ev = None, -1
    for a in [3, 5, 10, 15, 25, 50]:
        x = np.array([[profile["match_score"], profile["swipes_session"],
                       profile["streak"], profile["sponsor_match"],
                       profile["urgency"], a, profile["photo_quality"]]])
        p = float(prop_model.predict_proba(x)[0, 1])
        ev = p * (4 + 1.9 * a ** 0.5) * 1.107
        if ev > best_ev:
            best, best_ev = a, ev
    return best, round(best_ev, 2)

demo_profile = {"match_score": 0.8, "swipes_session": 10, "streak": 3,
                "sponsor_match": 1, "urgency": 0.7, "photo_quality": 0.8}
print("demo optimal ask:", optimal_ask(demo_profile))

model = {
    "urgency": {"features": animal_feats,
                "coef": urgency_model.coef_[0].round(5).tolist(),
                "intercept": round(float(urgency_model.intercept_[0]), 5),
                "metrics": urgency_metrics},
    "propensity": {"features": donor_feats,
                   "coef": prop_model.coef_[0].round(5).tolist(),
                   "intercept": round(float(prop_model.intercept_[0]), 5),
                   "metrics": prop_metrics},
    "ask_grid": [3, 5, 10, 15, 25, 50],
    "amount_factor": 1.107,
    "training_rows": N,
    "data_note": "Synthetic data, documented generating process; no live PetFinder.my data used.",
}
with open("model.json", "w") as f:
    json.dump(model, f, indent=2)
print(json.dumps({"urgency": urgency_metrics, "propensity": prop_metrics}, indent=2))
