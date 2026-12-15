# IPL 2027 auction: frozen predictions

These predictions were published before the IPL 2027 auction (16 December 2026, Goa) and frozen in git under the tag `predictions-2027`. They will be graded against the real results after the auction. Nothing in this file or in `predictions_2027.csv` will be changed after the tag.

## What is predicted

For each player in scope, the probability that he is **sold** (bought in any round). A player on the list who is not bought, including one who is never called, counts as unsold. Sale price is not predicted here; that is phase 2.

## Who is in scope

The official list of 3 December 2026 has 282 players. The same rule used in training picks **114** of them:

- every **capped** player (76: 12 Indian, 64 overseas), and
- every **uncapped Indian** with at least one IPL match in the 5 years before the auction (38).

Uncapped overseas players, and uncapped Indians with no recent IPL match, are left out because there is too little T20 data to say anything useful about them.

## Method in brief

- **Data:** Cricsheet ball-by-ball data for IPL, BBL, CPL, PSL, SA20, Syed Mushtaq Ali Trophy and T20 internationals, up to 6 December 2026. For each auction, only matches played strictly before that auction's date are used, so no future information leaks in.
- **Labels:** 791 player-auction rows from the 2023–2026 auctions.
- **Features:** career, 3-year and 1-year T20 and IPL stats (batting, bowling, fielding), how recently the player last played IPL and any T20, base price, mega or mini auction, and whether he was listed or sold at earlier auctions.
- **Models:** logistic regression on 21 compact features, and LightGBM with default settings on all features. The published probability is the **average of the two** (the blend). The blend was chosen on the 2026 hold-out before any 2027 results existed. For these predictions both models were retrained on all four auctions, 2023–2026.

## How well it did on 2026

Trained on 2023–2025, tested on the 2026 auction (156 players, 27% sold):

| Model | PR-AUC | ROC-AUC | Brier |
|:--|--:|--:|--:|
| Sold rate (no model) | 0.269 | 0.500 | 0.206 |
| Base price only | 0.466 | 0.694 | 0.204 |
| Logistic | 0.546 | 0.717 | 0.172 |
| LightGBM | 0.489 | 0.701 | 0.188 |
| **Blend** | **0.553** | **0.725** | **0.168** |

The blend beat both baselines on all three metrics. Across leave-one-auction-out runs the logistic model alone had the higher mean PR-AUC (0.620 vs 0.584), so the margin between the two is small. Full details: [`validation_2026.md`](validation_2026.md).

Calibration on 2026 was reasonable in the middle of the range and over-confident at the top:

| Predicted band | Players | Mean predicted | Actually sold |
|:--|--:|--:|--:|
| 0.0–0.2 | 89 | 0.08 | 0.13 |
| 0.2–0.4 | 32 | 0.28 | 0.31 |
| 0.4–0.6 | 21 | 0.49 | 0.52 |
| 0.6–0.8 | 9 | 0.68 | 0.67 |
| 0.8–1.0 | 5 | 0.88 | 0.60 |

By group it was biased in two directions:

| Group (2026) | Players | Mean predicted | Actually sold |
|:--|--:|--:|--:|
| Capped Indian | 16 | 0.41 | 0.56 |
| Capped overseas | 96 | 0.22 | 0.29 |
| Uncapped Indian | 44 | 0.23 | 0.11 |

These biases were **not** corrected for 2027. The model is published as it was validated.

## 2027 predictions at a glance

- **Expected number of sales: 38.0** of 114 (sum of the probabilities).
- **28 players** have a probability of 0.5 or more and are called "sold". This is fewer than 38 because many players sit between 0.2 and 0.5.

| Group | Players | Mean P(sold) | Expected sales |
|:--|--:|--:|--:|
| Capped Indian | 12 | 0.61 | 7.3 |
| Capped overseas | 64 | 0.18 | 11.7 |
| Uncapped Indian | 38 | 0.50 | 18.9 |

The model expects far more uncapped Indian sales (mean 0.50) than happened in 2026 (0.11 of that group were sold). It does so because this year's uncapped group has more recent IPL players. If the 2026 pattern repeats, this is where the biggest miss will be.

## Known blind spots

1. **Reputation and fame.** The model only sees T20 stats. Big names who have played little recent T20 come out low; Ben Stokes is at 0.10.
2. **Players benched in IPL 2026.** How recently a player last played IPL is the strongest feature, so squad players who did not get games are marked down. Examples: Wanindu Hasaranga 0.22, Rachin Ravindra 0.40.
3. **Afghanistan.** Afghanistan's T20 internationals are missing from the data extract, so international features for Afghan players (Ghazanfar, Farooqi, Nabi, Mujeeb) are zero. Arab Gul has no Cricsheet record at all.
4. **Team needs and purses.** Not in the model. Teams buy to fill gaps, and a mini auction with small purses can leave good players unsold.
5. **Over-confidence at the top.** In 2026 the five players above 0.8 sold 60% of the time, not 88%.

## How these will be graded

After the auction the same 114 players get their real sold/unsold result, and the published `p_sold` column is scored with:

- **PR-AUC** (headline), ROC-AUC and Brier score,
- the same two baselines (overall sold rate, base price only),
- a calibration table by band and by group, like the ones above,
- the expected count (38.0) against the actual number sold.

## Full table

Ranked by P(sold). The same numbers, with each model's probability and the top reasons per player, are in [`predictions_2027.csv`](predictions_2027.csv).

| # | Player | Country | Role | Base (lakh) | P(sold) | Call |
|---:|:--|:--|:--|---:|---:|:--|
| 1 | Avesh Khan | India | Bowler | 200 | 0.98 | sold |
| 2 | Deepak Chahar | India | Bowler | 200 | 0.93 | sold |
| 3 | Nitish Rana | India | Batter | 50 | 0.91 | sold |
| 4 | Abishek Porel | India | Wicketkeeper | 40 | 0.90 | sold |
| 5 | Nehal Wadhera | India | All-rounder | 30 | 0.88 | sold |
| 6 | Yudhvir Singh | India | All-rounder | 30 | 0.88 | sold |
| 7 | Tushar Deshpande | India | Bowler | 100 | 0.86 | sold |
| 8 | Shimron Hetmyer | West Indies | Batter | 200 | 0.85 | sold |
| 9 | Tejasvi Dahiya | India | Wicketkeeper | 30 | 0.79 | sold |
| 10 | Ishant Sharma | India | Bowler | 50 | 0.78 | sold |
| 11 | Yash Dhull | India | Batter | 30 | 0.78 | sold |
| 12 | Sahil Parakh | India | Batter | 30 | 0.77 | sold |
| 13 | Umesh Yadav | India | Bowler | 100 | 0.77 | sold |
| 14 | Krish Bhagat | India | All-rounder | 30 | 0.75 | sold |
| 15 | Deepak Hooda | India | All-rounder | 75 | 0.73 | sold |
| 16 | Himmat Singh | India | Batter | 30 | 0.71 | sold |
| 17 | Mahipal Lomror | India | Batter | 40 | 0.71 | sold |
| 18 | Jaydev Unadkat | India | Bowler | 100 | 0.69 | sold |
| 19 | Shahrukh Khan | India | Batter | 30 | 0.68 | sold |
| 20 | Ravi Singh | India | Wicketkeeper | 30 | 0.68 | sold |
| 21 | Kunal Singh Rathore | India | Wicketkeeper | 30 | 0.65 | sold |
| 22 | Trent Boult | New Zealand | Bowler | 200 | 0.65 | sold |
| 23 | Rahul Tripathi | India | Wicketkeeper | 75 | 0.64 | sold |
| 24 | Prashant Veer | India | All-rounder | 30 | 0.59 | sold |
| 25 | Anmolpreet Singh | India | Batter | 30 | 0.56 | sold |
| 26 | Michael Bracewell | New Zealand | All-rounder | 200 | 0.52 | sold |
| 27 | Spencer Johnson | Australia | Bowler | 200 | 0.52 | sold |
| 28 | Atharva Taide | India | Batter | 30 | 0.51 | sold |
| 29 | Matheesha Pathirana | Sri Lanka | Bowler | 200 | 0.50 | unsold |
| 30 | Danish Malewar | India | Batter | 30 | 0.47 | unsold |
| 31 | Lalit Yadav | India | Bowler | 30 | 0.46 | unsold |
| 32 | Kumar Kartikeya | India | Bowler | 30 | 0.45 | unsold |
| 33 | Allah Mohammad Ghazanfar | Afghanistan | Bowler | 150 | 0.43 | unsold |
| 34 | Aman Khan | India | All-rounder | 30 | 0.42 | unsold |
| 35 | Blair Tickner | New Zealand | Bowler | 100 | 0.41 | unsold |
| 36 | Mayank Markande | India | Bowler | 30 | 0.41 | unsold |
| 37 | Rachin Ravindra | New Zealand | All-rounder | 200 | 0.40 | unsold |
| 38 | Karun Nair | India | Batter | 75 | 0.40 | unsold |
| 39 | Vignesh Puthur | India | Bowler | 30 | 0.39 | unsold |
| 40 | James Coles | England | All-rounder | 75 | 0.39 | unsold |
| 41 | Shivam Mavi | India | Bowler | 75 | 0.38 | unsold |
| 42 | Akash Deep | India | Bowler | 100 | 0.37 | unsold |
| 43 | Vidwath Kaverappa | India | Bowler | 30 | 0.37 | unsold |
| 44 | Adam Milne | New Zealand | Bowler | 200 | 0.37 | unsold |
| 45 | Umran Malik | India | Bowler | 75 | 0.36 | unsold |
| 46 | Anrich Nortje | South Africa | Bowler | 200 | 0.35 | unsold |
| 47 | Daryl Mitchell | New Zealand | Batter | 200 | 0.35 | unsold |
| 48 | Abhinav Manohar | India | Batter | 30 | 0.35 | unsold |
| 49 | Mayank Rawat | India | All-rounder | 30 | 0.34 | unsold |
| 50 | Sanvir Singh | India | All-rounder | 30 | 0.34 | unsold |
| 51 | Chetan Sakariya | India | Bowler | 30 | 0.34 | unsold |
| 52 | Fazalhaq Farooqi | Afghanistan | Bowler | 200 | 0.34 | unsold |
| 53 | Simarjeet Singh | India | Bowler | 30 | 0.33 | unsold |
| 54 | Praveen Dubey | India | All-rounder | 30 | 0.31 | unsold |
| 55 | Robin Minz | India | Wicketkeeper | 30 | 0.29 | unsold |
| 56 | Gerald Coetzee | South Africa | Bowler | 200 | 0.29 | unsold |
| 57 | Shamar Springer | West Indies | All-rounder | 75 | 0.27 | unsold |
| 58 | Kuldip Yadav | India | Bowler | 30 | 0.26 | unsold |
| 59 | Nikhil Chaudhary | Australia | All-rounder | 100 | 0.25 | unsold |
| 60 | Kuldeep Sen | India | Bowler | 75 | 0.24 | unsold |
| 61 | Duan Jansen | South Africa | All-rounder | 100 | 0.23 | unsold |
| 62 | Bevon Jacobs | New Zealand | Batter | 200 | 0.22 | unsold |
| 63 | Jake Fraser-McGurk | Australia | Batter | 200 | 0.22 | unsold |
| 64 | Wanindu Hasaranga | Sri Lanka | All-rounder | 200 | 0.22 | unsold |
| 65 | Manan Vohra | India | Batter | 30 | 0.21 | unsold |
| 66 | Hrithik Shokeen | India | All-rounder | 30 | 0.20 | unsold |
| 67 | KM Asif | India | Bowler | 30 | 0.19 | unsold |
| 68 | Sonny Baker | England | Bowler | 200 | 0.18 | unsold |
| 69 | Shamar Joseph | West Indies | Bowler | 75 | 0.18 | unsold |
| 70 | Nathan Smith | New Zealand | All-rounder | 100 | 0.15 | unsold |
| 71 | Matthew Fisher | New Zealand | Bowler | 100 | 0.14 | unsold |
| 72 | Mahli Beardman | Australia | Bowler | 200 | 0.14 | unsold |
| 73 | Will O'Rourke | New Zealand | Bowler | 200 | 0.14 | unsold |
| 74 | Mohammad Nabi | Afghanistan | All-rounder | 100 | 0.14 | unsold |
| 75 | Dushmantha Chameera | Sri Lanka | Bowler | 100 | 0.13 | unsold |
| 76 | Mujeeb Ur Rahman | Afghanistan | Bowler | 200 | 0.13 | unsold |
| 77 | Zak Foulkes | New Zealand | All-rounder | 100 | 0.13 | unsold |
| 78 | Reece Topley | England | Bowler | 75 | 0.13 | unsold |
| 79 | Maheesh Theekshana | Sri Lanka | Bowler | 100 | 0.12 | unsold |
| 80 | Ottneil Baartman | South Africa | Bowler | 100 | 0.11 | unsold |
| 81 | Pathum Nissanka | Sri Lanka | Batter | 75 | 0.11 | unsold |
| 82 | Jayden Seales | West Indies | Bowler | 150 | 0.11 | unsold |
| 83 | Nqobani Mokoena | South Africa | All-rounder | 75 | 0.11 | unsold |
| 84 | Mohit Rathee | India | Bowler | 30 | 0.11 | unsold |
| 85 | Sineth Jayawardena | Sri Lanka | Batter | 75 | 0.10 | unsold |
| 86 | Connor Esterhuizen | South Africa | Wicketkeeper | 75 | 0.10 | unsold |
| 87 | Kwena Maphaka | South Africa | Bowler | 75 | 0.10 | unsold |
| 88 | Swapnil Singh | India | All-rounder | 30 | 0.10 | unsold |
| 89 | Ben Stokes | England | All-rounder | 200 | 0.10 | unsold |
| 90 | Shai Hope | West Indies | Wicketkeeper | 200 | 0.10 | unsold |
| 91 | Eathan Bosch | South Africa | All-rounder | 75 | 0.09 | unsold |
| 92 | Matthew Forde | West Indies | All-rounder | 125 | 0.09 | unsold |
| 93 | Dian Forrester | South Africa | All-rounder | 75 | 0.09 | unsold |
| 94 | Dan Lawrence | England | All-rounder | 200 | 0.08 | unsold |
| 95 | Riley Meredith | Australia | Bowler | 150 | 0.08 | unsold |
| 96 | Jason Smith | South Africa | All-rounder | 75 | 0.08 | unsold |
| 97 | Tanush Kotian | India | All-rounder | 30 | 0.07 | unsold |
| 98 | Billy Stanlake | Australia | Bowler | 125 | 0.07 | unsold |
| 99 | Keemo Paul | West Indies | All-rounder | 150 | 0.07 | unsold |
| 100 | Dilshan Madushanka | Sri Lanka | Bowler | 75 | 0.06 | unsold |
| 101 | Tom Curran | England | All-rounder | 200 | 0.06 | unsold |
| 102 | Wiaan Mulder | South Africa | All-rounder | 200 | 0.05 | unsold |
| 103 | David Wiese | South Africa | All-rounder | 150 | 0.05 | unsold |
| 104 | Kusal Mendis | Sri Lanka | Wicketkeeper | 100 | 0.05 | unsold |
| 105 | Daniel Sams | Australia | All-rounder | 150 | 0.05 | unsold |
| 106 | Dunith Wellalage | Sri Lanka | All-rounder | 100 | 0.05 | unsold |
| 107 | Chris Green | Australia | All-rounder | 75 | 0.04 | unsold |
| 108 | Blessing Muzarabani | Zimbabwe | Bowler | 75 | 0.04 | unsold |
| 109 | Arab Gul | Afghanistan | Bowler | 75 | 0.04 | unsold |
| 110 | Richard Gleeson | England | Bowler | 150 | 0.04 | unsold |
| 111 | Matthew Potts | England | Bowler | 75 | 0.03 | unsold |
| 112 | Lizaad Williams | South Africa | Bowler | 75 | 0.03 | unsold |
| 113 | Roston Chase | West Indies | All-rounder | 75 | 0.03 | unsold |
| 114 | Will Sutherland | Australia | All-rounder | 75 | 0.01 | unsold |

## Reproduce

```powershell
.venv\Scripts\Activate.ps1
python -m src.models.train          # 2026 validation -> reports/validation_2026.md
python -m src.models.predict_2027   # 2027 scope and predictions -> reports/predictions_2027.csv
```
