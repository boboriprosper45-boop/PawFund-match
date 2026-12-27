# PawFund Match — PetFinder.my AI Fur Good

A 60-second swipe game that matches donors to rescue animals, with ML doing
three real jobs: predicting rescue urgency, scoring donor-animal donation
propensity, and optimizing the donation ask amount per person. Sponsors
match engagement, so even free swipes raise money for shelters.

- Live demo: static `index.html` (model runs in-browser, ~$0 inference)
- Model: `model/train.py` -> `model/model.json` (logistic coefficients)
- Notebook: `notebook/pawfund-match.ipynb`
- Data: synthetic, documented generating process. No live PetFinder.my
  website/app/API was scraped or queried.
- Demo animals fictional; donations simulated.

## Run
Open `index.html`, or serve the folder with any static host.

## Cost per 1,000 active users
Static hosting + client-side inference: ~$0.00-0.05. Payment processing
(production) ~2.9% + $0.30 per donation, borne by the transaction.
Expected funds: at 4% donor conversion and $12 average gift (doubled by
sponsor match), ~$960 per 1,000 active users per campaign month.

## License
MIT
