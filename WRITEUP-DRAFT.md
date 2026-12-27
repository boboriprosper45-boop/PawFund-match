# PawFund Match (Kaggle Writeup draft, <=1,500 words)

## Problem
Shelters are full of overlooked animals — seniors, special-needs pets, shy
cats — while donor attention flows to the cutest photos. A generic
"Donate Now" button neither surfaces urgent cases nor asks each donor for
the amount they are actually likely to give.

## Product
PawFund Match is a 60-second swipe game. Donors swipe rescue profiles;
sponsors match engagement (each match unlocks sponsor funds), so free
participation raises money. A simulated checkout shows the full path:
donor pays by card/e-wallet, platform settles to the verified shelter
account, donor receives receipt + impact update.

## ML (real work, not bolted on)
1. Urgency model predicts P(animal still waiting in 90 days) from age,
   special needs, photo quality, story length, shelter capacity, days
   waiting and fee. The feed promotes high-urgency animals.
2. Donation propensity model scores each donor-animal pair from match,
   session swipes, streak, sponsor match, urgency, ask and photo quality.
3. Ask optimizer chooses the amount maximising expected value
   P(donate|ask) x E[amount|ask] per pair.

Validation: 60,000 synthetic records, documented generating process,
75/25 split. Urgency AUC 0.665 (Brier 0.207 vs 0.225 baseline);
propensity AUC 0.751 (Brier 0.196 vs 0.239). No live PetFinder.my data
was scraped or queried. Limitation: synthetic data validates the pipeline,
not real effect sizes; retrain on starter/partner data next.

## Who pays / how money reaches rescuers
Donors pay voluntarily; sponsors fund engagement matches and gift doubling.
Production settlement via platform payment rail to verified shelter/rescuer
accounts with receipts. Purely digital; no merchandise or logistics.

## Cost vs funds raised
Static hosting + in-browser inference: ~$0.00-0.05 per 1,000 active users.
At 4% conversion, $12 average gift doubled by sponsors: ~$960 raised per
1,000 active users per campaign month, before payment processing (~2.9%).

## Abuse safeguards
Verified shelter accounts, sponsor-match caps per user/device, rate limits,
donation receipts, and propensity features that exclude protected traits.
