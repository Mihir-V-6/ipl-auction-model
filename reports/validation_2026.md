# Validation on the 2026 auction

Trained on the 2023-2025 auctions (635 players), tested on 2026 (156 players, 27% sold).

## Hold-out 2026

|                 |   PR-AUC |   ROC-AUC |   Brier |
|:----------------|---------:|----------:|--------:|
| sold rate       |    0.269 |     0.5   |   0.206 |
| base price only |    0.466 |     0.694 |   0.204 |
| logistic        |    0.546 |     0.717 |   0.172 |
| lightgbm        |    0.489 |     0.701 |   0.188 |
| blend           |    0.553 |     0.725 |   0.168 |

## By group (ROC-AUC within group)

| group           |   n |   sold |   logistic ROC-AUC |   lightgbm ROC-AUC |   blend ROC-AUC |
|:----------------|----:|-------:|-------------------:|-------------------:|----------------:|
| capped_indian   |  16 |      9 |              0.698 |              0.524 |           0.635 |
| capped_overseas |  96 |     28 |              0.729 |              0.754 |           0.751 |
| uncapped_indian |  44 |      5 |              0.697 |              0.559 |           0.677 |

## Leave-one-auction-out, PR-AUC

| model           |   2023 |   2024 |   2025 |   2026 |   mean |
|:----------------|-------:|-------:|-------:|-------:|-------:|
| base price only |  0.469 |  0.51  |  0.636 |  0.466 |  0.52  |
| blend           |  0.486 |  0.563 |  0.732 |  0.553 |  0.584 |
| lightgbm        |  0.419 |  0.507 |  0.648 |  0.489 |  0.516 |
| logistic        |  0.568 |  0.59  |  0.776 |  0.546 |  0.62  |
| sold rate       |  0.289 |  0.307 |  0.426 |  0.269 |  0.323 |

## Leave-one-auction-out, Brier score (lower is better)

| model           |   2023 |   2024 |   2025 |   2026 |   mean |
|:----------------|-------:|-------:|-------:|-------:|-------:|
| base price only |  0.181 |  0.187 |  0.219 |  0.204 |  0.198 |
| blend           |  0.189 |  0.191 |  0.204 |  0.168 |  0.188 |
| lightgbm        |  0.239 |  0.225 |  0.253 |  0.188 |  0.226 |
| logistic        |  0.17  |  0.182 |  0.181 |  0.172 |  0.176 |
| sold rate       |  0.21  |  0.215 |  0.264 |  0.206 |  0.224 |

## Top LightGBM features by mean |SHAP| (2026)

|                          |   mean |SHAP| |
|:-------------------------|--------------:|
| days_since_last_ipl      |         0.503 |
| ipl_3y_matches           |         0.444 |
| days_since_last_t20      |         0.307 |
| career_t20_matches       |         0.29  |
| prev_listed              |         0.282 |
| t20_3y_catches_per_match |         0.276 |
| ipl_3y_catches_per_match |         0.258 |
| t20_3y_bat_avg           |         0.201 |
| career_ipl_matches       |         0.161 |
| t20_1y_bat_boundary_pct  |         0.157 |
| ipl_3y_bat_avg           |         0.152 |
| t20_3y_bat_boundary_pct  |         0.143 |

Figures: `figures/calibration_2026.png`, `figures/shap_2026.png`.