# IPL Auction Predictor

Predicts, for each player in an IPL auction, **the probability that he will be sold**. The model is trained on past auctions and point-in-time T20 statistics, validated on the IPL 2026 auction, and tested live on the **IPL 2027 auction (16 December 2026)**. The 2027 predictions were committed and tagged before the auction.

**2027 predictions:** [`reports/predictions_2027.md`](reports/predictions_2027.md) (frozen under git tag `predictions-2027`)

## Results so far

Hold-out test on the 2026 auction (trained on 2023–2025; 156 players, 27% sold):

| Model | PR-AUC | ROC-AUC | Brier |
| --- | --: | --: | --: |
| Sold rate (no model) | 0.269 | 0.500 | 0.206 |
| Base price only | 0.466 | 0.694 | 0.204 |
| **Blend (published model)** | **0.553** | **0.725** | **0.168** |

For 2027, 114 players are in scope and the model expects **38.0** of them to be sold. Full validation: [`reports/validation_2026.md`](reports/validation_2026.md).

## Approach

- **Target:** sold = 1 if bought in any round; anyone on the final list who is not bought (including never called) = 0.
- **Scope:** every capped player on the final list, plus every uncapped Indian with at least one IPL match in the 5 years before the auction.
- **Point-in-time features:** for each auction, only T20 matches played strictly before the auction date. Career, 3-year and 1-year batting, bowling and fielding stats, recency of last IPL and T20 match, base price, mega or mini auction, and earlier auction history.
- **Models:** logistic regression (21 features) and LightGBM (all features). The published probability is the average of the two, chosen on the 2026 hold-out.
- **Explanations:** SHAP values per player; the strongest drivers are how recently a player last played IPL and how many IPL matches he played in the last 3 years.

Price prediction (sold → price, like an actuarial frequency–severity model) is planned as phase 2, after the 2027 auction.

## Data

| Role | Auctions | Player stats used |
| --- | --- | --- |
| Training | IPL 2023–2025 | T20 matches before each auction's date |
| Validation | IPL 2026 | Before the 2026 auction |
| Live test | IPL 2027 | Before 16 Dec 2026 (data to 6 Dec 2026) |

- Ball-by-ball data: [Cricsheet](https://cricsheet.org) (IPL, BBL, CPL, PSL, SA20, Syed Mushtaq Ali Trophy, T20 internationals)
- Auction lists and results: official lists and public results, checked by hand. Player names are matched to Cricsheet automatically, with about 70 hand fixes in `data/manual/name_overrides.csv`.

## Pipeline

Run from the repo root, in order:

```powershell
python -m src.ingest.parse_cricsheet      # data/interim/player_match.parquet, matches.parquet
python -m src.features.player_stats       # data/processed/player_stats_asof.parquet
python -m src.ingest.build_auction_table  # data/manual/auction_results.csv (uses match_names)
python -m src.models.train                # 2026 validation, figures, SHAP
python -m src.models.predict_2027         # 2027 scope and predictions
```

## Project structure

```
data/raw/         Cricsheet downloads (not in git)
data/interim/     parsed player-match tables (not in git)
data/processed/   point-in-time stats and predictions (not in git)
data/manual/      auction lists, results, name overrides (in git)
src/ingest/       parsing, name matching, auction table
src/features/     point-in-time player statistics
src/models/       features, training, validation, 2027 scoring
reports/          validation and prediction write-ups, figures
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Status

- [x] Project brief
- [x] Data collection (Cricsheet + auction results 2023–2026)
- [x] Feature engineering (point-in-time stats)
- [x] Models + 2026 validation
- [x] 2027 predictions frozen (git tag `predictions-2027`)
- [ ] 2027 results write-up (after 16 Dec 2026)
- [ ] Phase 2: sale price model
