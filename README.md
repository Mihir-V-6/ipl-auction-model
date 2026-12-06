# IPL Auction Predictor

Predicts, for each player in an IPL auction, **whether he will be sold** and, **if sold, at what price**. Trained on past auctions and player statistics, validated on the IPL 2026 auction, and tested live on the **IPL 2027 auction (16 December 2026)** with predictions published before the auction.

## Approach

Two-stage model, the same structure as an actuarial frequency–severity model:

1. **Sold or unsold:** probability the player is bought (logistic regression baseline, then gradient boosting).
2. **Price if sold:** final price in INR crore, modelled on log(price) (linear/Gamma GLM baseline, then gradient boosting).

Expected value = P(sold) × predicted price. SHAP values explain each prediction.

## Data

| Role | Auctions | Player stats used |
| --- | --- | --- |
| Training | IPL 2021–2025 | All T20 matches before each auction's date |
| Validation | IPL 2026 | Before Dec 2025 |
| Live test | IPL 2027 | Before Dec 2026 |

- Ball-by-ball data: [Cricsheet](https://cricsheet.org) (IPL, other T20 leagues, T20 internationals, domestic T20)
- Auction results: public datasets checked against ESPNcricinfo and CricTracker lists

**Scope:** players on the final auction list with enough recent T20 data (at least ~15 professional T20 matches in the 3 years before the auction). Players with too little data, mostly uncapped Indian players, are out of scope.

## Metrics

- Sold/unsold: PR-AUC (headline), ROC-AUC, Brier score, calibration plot
- Price: median absolute error in crore (headline), RMSE on log(price), share within ±50%, Spearman rank correlation
- Baselines to beat: overall sold rate, base price only, price = base price, median price by role

## Project structure

```
data/raw/         downloaded source files (not in git)
data/interim/     cleaned and joined tables (not in git)
data/processed/   model-ready feature tables (not in git)
notebooks/        exploration and analysis
src/ingest/       download and parse scripts
src/features/     feature engineering
src/models/       training, evaluation, prediction
reports/          figures and results write-ups
```

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Status

- [x] Project brief
- [ ] Data collection (Cricsheet + auction results 2021–2026)
- [ ] Feature engineering
- [ ] Baseline models + 2026 validation
- [ ] 2027 predictions frozen (git tag `predictions-2027`)
- [ ] 2027 results write-up
