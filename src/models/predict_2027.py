"""Score the IPL 2027 auction list (16 Dec 2026, Goa).

Scope, same rule as training: every capped player, plus every uncapped Indian
with at least one IPL match in the 5 years before the auction date.

Models are retrained on all four labelled auctions (2023-2026); the published
probability is the blend (mean of logistic and LightGBM), the model chosen on
the 2026 hold-out.

Inputs:  data/manual/registered_2027.csv (official list of 3 Dec 2026, 282 players)
Outputs: data/manual/auction_2027_scope.csv     in-scope players + Cricsheet IDs
         data/manual/name_match_report_2027.csv how every 2027 name matched
         reports/predictions_2027.csv           the frozen predictions

Run from the repo root:
    python -m src.models.predict_2027
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.player_stats import AUCTIONS
from src.ingest.match_names import NameMatcher
from src.models.features import LOGIT_FEATURES, MANUAL, build_features, lgbm_features
from src.models.train import make_lgbm, make_logit

REPO = Path(__file__).resolve().parents[2]
INTERIM = REPO / "data" / "interim"
REPORTS = REPO / "reports"
SEASON = 2027
IPL_YEARS = 5


def build_scope() -> pd.DataFrame:
    pm = pd.read_parquet(INTERIM / "player_match.parquet")
    pm = pm[pm["player_id"].notna()]
    date = pd.Timestamp(AUCTIONS[SEASON])
    past = pm[pm["date"] < date]

    reg = pd.read_csv(MANUAL / f"registered_{SEASON}.csv")
    reg["overseas"] = (reg["country"] != "India").astype(int)
    reg = reg[(reg["capped"] == 1) | (reg["overseas"] == 0)].copy()   # drop uncapped overseas

    t20i_ids = set(past.loc[past["tier"] == "international", "player_id"])
    ipl_past = past[past["tier"] == "ipl"]
    capped_m = NameMatcher(past[["player_id", "player_name"]])
    uncapped_m = NameMatcher(ipl_past.loc[~ipl_past["player_id"].isin(t20i_ids), ["player_id", "player_name"]])
    res = [(capped_m if c else uncapped_m).match(n) for n, c in zip(reg["name"], reg["capped"])]
    reg["cricsheet_id"] = [r[0] for r in res]
    reg["match_how"] = [r[1] for r in res]

    window = ipl_past[ipl_past["date"] >= date - pd.DateOffset(years=IPL_YEARS)]
    reg["ipl_matches_5y"] = reg["cricsheet_id"].map(window.groupby("player_id").size()).fillna(0).astype(int)
    names = past.groupby("player_id")["player_name"].first()
    reg["cricsheet_name"] = reg["cricsheet_id"].map(names)
    reg["in_scope"] = (reg["capped"] == 1) | (reg["ipl_matches_5y"] > 0)
    reg.insert(0, "auction_season", SEASON)
    reg.to_csv(MANUAL / f"name_match_report_{SEASON}.csv", index=False)

    scope = reg[reg["in_scope"]].drop(columns=["in_scope"])
    scope.to_csv(MANUAL / f"auction_{SEASON}_scope.csv", index=False)
    print(f"2027 list: {len(reg)} capped + uncapped Indian; in scope {len(scope)} "
          f"(capped {int(scope['capped'].sum())}, uncapped Indian with IPL in 5y {int((scope['capped'] == 0).sum())})")
    miss = scope[(scope["capped"] == 1) & scope["cricsheet_id"].isna()]
    print(f"capped with no Cricsheet ID: {len(miss)} {miss['name'].tolist()}")
    return scope


def main():
    hist = pd.read_csv(MANUAL / "auction_results.csv")
    scope = build_scope()

    train = build_features(hist)
    test = build_features(scope.assign(sold=np.nan), history=pd.concat([hist, scope.assign(sold=0)]))
    # history above only feeds prev_listed/prev_sold for earlier seasons; 2027 rows are never used as history.

    feats = lgbm_features(train)
    y = train["sold"]
    p_log = make_logit().fit(train[LOGIT_FEATURES], y).predict_proba(test[LOGIT_FEATURES])[:, 1]
    lgbm = make_lgbm().fit(train[feats], y)
    p_gbm = lgbm.predict_proba(test[feats])[:, 1]

    # SHAP: top three reasons per player (LightGBM)
    reasons = [""] * len(test)
    try:
        import shap
        sv = shap.TreeExplainer(lgbm).shap_values(test[feats])
        sv = sv[1] if isinstance(sv, list) else sv
        reasons = []
        for row in sv:
            top = np.argsort(-np.abs(row))[:3]
            reasons.append("; ".join(f"{feats[i]} {'+' if row[i] > 0 else '-'}" for i in top))
    except ImportError:
        pass

    out = test[["name", "country", "capped", "overseas", "base_lakh", "cricsheet_id",
                "ipl_matches_5y", "career_t20_matches", "t20_1y_matches", "days_since_last_ipl",
                "prev_listed", "prev_sold"]].copy()
    out.insert(0, "role", scope["role"].values)
    out["p_logistic"] = p_log.round(3)
    out["p_lightgbm"] = p_gbm.round(3)
    out["p_sold"] = ((p_log + p_gbm) / 2).round(3)
    out["predicted"] = np.where(out["p_sold"] >= 0.5, "sold", "unsold")
    out["top_reasons"] = reasons
    out = out.sort_values("p_sold", ascending=False).reset_index(drop=True)
    out.index += 1
    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / f"predictions_{SEASON}.csv", index_label="rank")

    print(f"\nexpected sales among in-scope players: {out['p_sold'].sum():.1f} "
          f"(training sold rate {y.mean():.2f}; this list {out['p_sold'].mean():.2f})")
    print(out.groupby(["capped", "overseas"])["p_sold"].agg(["size", "mean", "sum"]).round(2))
    print(f"wrote {REPORTS / f'predictions_{SEASON}.csv'}")


if __name__ == "__main__":
    main()
