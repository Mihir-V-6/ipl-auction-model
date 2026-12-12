"""Point-in-time player stats for each auction.

For each auction, only matches played strictly BEFORE the auction date are
used, so the model never sees the future. Output, one row per
(auction_season, player_id):
  data/processed/player_stats_asof.parquet

Run from the repo root (after src.ingest.parse_cricsheet):
    python -m src.features.player_stats
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
INTERIM = REPO / "data" / "interim"
PROCESSED = REPO / "data" / "processed"

# Season the auction is for -> auction date (first day). Check against your
# auction results table; 2025 was the two-day mega auction in Jeddah.
AUCTIONS = {
    2023: "2022-12-23",  # Kochi
    2024: "2023-12-19",  # Dubai
    2025: "2024-11-24",  # Jeddah (mega)
    2026: "2025-12-16",  # Abu Dhabi
    2027: "2026-12-16",  # Goa (live test)
}

# (name, days back, tier filter or None for all T20)
WINDOWS = [
    ("t20_3y", 3 * 365, None),
    ("t20_1y", 365, None),
    ("ipl_3y", 3 * 365, "ipl"),
    ("intl_3y", 3 * 365, "international"),
]

SUM_COLS = [
    "batted", "bat_runs", "bat_balls", "bat_dots", "bat_4s", "bat_6s", "dismissed",
    "bat_runs_pp", "bat_balls_pp", "bat_runs_death", "bat_balls_death",
    "bowled", "bowl_balls", "bowl_runs", "bowl_wkts", "bowl_dots", "bowl_4s", "bowl_6s",
    "bowl_balls_pp", "bowl_runs_pp", "bowl_balls_death", "bowl_runs_death",
    "catches", "stumpings", "run_outs", "won",
]


def _ratio(num, den, scale=1.0, min_den=1):
    num, den = np.asarray(num, float), np.asarray(den, float)
    out = np.full_like(num, np.nan)
    ok = den >= min_den
    out[ok] = num[ok] / den[ok] * scale
    return out


def aggregate(pm: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Sum a slice of player_match rows into per-player rate stats."""
    for c in SUM_COLS:
        if c not in pm:
            pm[c] = 0
    g = pm.groupby("player_id")
    s = g[SUM_COLS].sum()
    s["matches"] = g.size()
    out = pd.DataFrame(index=s.index)
    out["matches"] = s["matches"]
    out["bat_inns"] = s["batted"]
    out["bat_runs"] = s["bat_runs"]
    out["bat_avg"] = _ratio(s["bat_runs"], s["dismissed"])
    out["bat_sr"] = _ratio(s["bat_runs"], s["bat_balls"], 100, min_den=30)
    out["bat_boundary_pct"] = _ratio(s["bat_4s"] + s["bat_6s"], s["bat_balls"], 100, min_den=30)
    out["bat_dot_pct"] = _ratio(s["bat_dots"], s["bat_balls"], 100, min_den=30)
    out["bat_runs_per_match"] = _ratio(s["bat_runs"], s["matches"])
    out["bat_sr_pp"] = _ratio(s["bat_runs_pp"], s["bat_balls_pp"], 100, min_den=30)
    out["bat_sr_death"] = _ratio(s["bat_runs_death"], s["bat_balls_death"], 100, min_den=30)
    out["bowl_inns"] = s["bowled"]
    out["bowl_overs"] = s["bowl_balls"] / 6
    out["bowl_wkts"] = s["bowl_wkts"]
    out["bowl_econ"] = _ratio(s["bowl_runs"], s["bowl_balls"], 6, min_den=60)
    out["bowl_sr"] = _ratio(s["bowl_balls"], s["bowl_wkts"])
    out["bowl_dot_pct"] = _ratio(s["bowl_dots"], s["bowl_balls"], 100, min_den=60)
    out["bowl_econ_pp"] = _ratio(s["bowl_runs_pp"], s["bowl_balls_pp"], 6, min_den=36)
    out["bowl_econ_death"] = _ratio(s["bowl_runs_death"], s["bowl_balls_death"], 6, min_den=36)
    out["wkts_per_match"] = _ratio(s["bowl_wkts"], s["matches"])
    out["catches_per_match"] = _ratio(s["catches"], s["matches"])
    out["stumpings"] = s["stumpings"]
    out["win_pct"] = _ratio(s["won"], s["matches"], 100)
    return out.add_prefix(prefix + "_")


def stats_as_of(pm: pd.DataFrame, cutoff: str | pd.Timestamp) -> pd.DataFrame:
    """All feature windows for every player with any T20 before `cutoff`."""
    cutoff = pd.Timestamp(cutoff)
    past = pm[pm["date"] < cutoff]
    parts = []
    for name, days, tier in WINDOWS:
        sl = past[past["date"] >= cutoff - pd.Timedelta(days=days)]
        if tier:
            sl = sl[sl["tier"] == tier]
        parts.append(aggregate(sl.copy(), name))

    g = past.groupby("player_id")
    extra = pd.DataFrame({
        "career_t20_matches": g.size(),
        "career_ipl_matches": past[past["tier"] == "ipl"].groupby("player_id").size(),
        "days_since_last_t20": (cutoff - g["date"].max()).dt.days,
        "days_since_last_ipl": (cutoff - past[past["tier"] == "ipl"].groupby("player_id")["date"].max()).dt.days,
        "first_t20_date": g["date"].min(),
        "n_competitions_3y": past[past["date"] >= cutoff - pd.Timedelta(days=3 * 365)]
            .groupby("player_id")["competition"].nunique(),
        "player_name": g["player_name"].agg(lambda x: x.mode().iat[0]),
    })
    out = extra.join(parts, how="left")
    count_like = [c for c in out.columns if c.endswith(("_matches", "_inns", "_runs", "_wkts", "_overs", "stumpings"))]
    out[count_like] = out[count_like].fillna(0)
    return out


def main():
    pm = pd.read_parquet(INTERIM / "player_match.parquet")
    pm = pm[pm["player_id"].notna()]
    frames = []
    for season, date in AUCTIONS.items():
        snap = stats_as_of(pm, date)
        snap.insert(0, "auction_date", pd.Timestamp(date))
        snap.insert(0, "auction_season", season)
        frames.append(snap.reset_index())
        print(f"{season}: {len(snap):,} players with T20 data before {date}")
    out = pd.concat(frames, ignore_index=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PROCESSED / "player_stats_asof.parquet", index=False)
    print(f"wrote {len(out):,} rows, {out.shape[1]} columns")


if __name__ == "__main__":
    main()
