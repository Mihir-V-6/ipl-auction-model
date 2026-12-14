"""Model-ready feature table: auction rows joined to point-in-time stats.

Used by both training (2023-2026) and scoring (2027), so the two can never
drift apart.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PROCESSED = REPO / "data" / "processed"
MANUAL = REPO / "data" / "manual"

MEGA_AUCTIONS = {2025}

# Compact, readable set for the logistic baseline.
LOGIT_FEATURES = [
    "capped", "overseas", "is_mega", "log_base", "base_top",
    "prev_listed", "prev_sold",
    "log_career_t20", "log_career_ipl", "log_days_since_t20", "has_recent_ipl",
    "t20_3y_matches", "t20_1y_matches", "ipl_3y_matches", "intl_3y_matches",
    "t20_3y_bat_runs_per_match", "t20_3y_bat_sr", "t20_3y_wkts_per_match", "t20_3y_bowl_econ",
    "ipl_3y_bat_runs_per_match", "ipl_3y_wkts_per_match",
]


def add_history(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """prev_listed / prev_sold: was the player in an earlier auction in our table, and bought?"""
    h = history[history["cricsheet_id"].notna()][["auction_season", "cricsheet_id", "sold"]]
    listed, sold = [], []
    for s, pid in zip(df["auction_season"], df["cricsheet_id"]):
        past = h[(h["auction_season"] < s) & (h["cricsheet_id"] == pid)]
        listed.append(len(past))
        sold.append(int(past["sold"].sum()))
    df["prev_listed"] = listed
    df["prev_sold"] = sold
    return df


def build_features(auction: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """auction: rows with auction_season, name, cricsheet_id, overseas, capped, base_lakh."""
    stats = pd.read_parquet(PROCESSED / "player_stats_asof.parquet")
    stats = stats.drop(columns=["auction_date", "first_t20_date", "player_name"])
    df = auction.merge(stats, left_on=["auction_season", "cricsheet_id"],
                       right_on=["auction_season", "player_id"], how="left").drop(columns="player_id")

    df["is_mega"] = df["auction_season"].isin(MEGA_AUCTIONS).astype(int)
    base = df["base_lakh"].fillna(df.groupby("capped")["base_lakh"].transform("median"))
    df["log_base"] = np.log(base)
    df["base_top"] = (base >= 200).astype(int)
    df["has_stats"] = df["career_t20_matches"].notna().astype(int)
    count_cols = [c for c in df.columns if c.endswith(("_matches", "_inns", "_runs", "_wkts", "_overs", "stumpings"))]
    df[count_cols] = df[count_cols].fillna(0)
    df["log_career_t20"] = np.log1p(df["career_t20_matches"])
    df["log_career_ipl"] = np.log1p(df["career_ipl_matches"])
    df["log_days_since_t20"] = np.log1p(df["days_since_last_t20"].fillna(3000))
    df["has_recent_ipl"] = (df["days_since_last_ipl"].fillna(9999) < 400).astype(int)
    df = add_history(df, history if history is not None else auction)
    return df


def lgbm_features(df: pd.DataFrame) -> list[str]:
    drop = {"auction_season", "name", "cricsheet_id", "country", "team", "price_lakh", "sold",
            "base_lakh", "ipl_matches_5y"}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
