"""Parse Cricsheet JSON into one row per player per match.

Reads every match file under data/raw/<COMPETITION>/ and writes:
  data/interim/player_match.parquet   one row per (match, player)
  data/interim/matches.parquet        one row per match

The player-match table is the base for all point-in-time features: cut it at
any date, then aggregate (see src/features/player_stats.py).

Run from the repo root:
    python -m src.ingest.parse_cricsheet
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **_):
        return x

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
INTERIM = REPO / "data" / "interim"

# Folder name -> competition tier. Tiers become features later.
COMPETITIONS = {
    "IPL": "ipl",
    "T20I": "international",
    "BBL": "overseas_league",
    "CPL": "overseas_league",
    "PSL": "overseas_league",
    "SA20": "overseas_league",
    "SMAT": "indian_domestic",
}

# Dismissals credited to the bowler.
BOWLER_WICKETS = {"bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"}

# Phases by 0-based over number (20-over game).
def phase(over: int) -> str:
    if over <= 5:
        return "pp"
    if over >= 15:
        return "death"
    return "mid"


def new_stats() -> dict:
    return defaultdict(int)


def parse_match(path: Path, competition: str) -> tuple[dict, list[dict]] | None:
    with path.open(encoding="utf-8") as f:
        d = json.load(f)
    info = d["info"]

    if info.get("gender", "male") != "male":
        return None
    if info.get("match_type") not in ("T20", "IT20"):
        return None

    match_id = path.stem
    date = info["dates"][0]
    registry = info.get("registry", {}).get("people", {})
    teams = info.get("teams", [])
    players_by_team = info.get("players", {})

    match_row = {
        "match_id": match_id,
        "date": date,
        "competition": competition,
        "tier": COMPETITIONS[competition],
        "season": str(info.get("season", "")),
        "event": info.get("event", {}).get("name"),
        "team1": teams[0] if teams else None,
        "team2": teams[1] if len(teams) > 1 else None,
        "venue": info.get("venue"),
        "winner": info.get("outcome", {}).get("winner"),
        "balls_per_over": info.get("balls_per_over", 6),
    }

    # Stats keyed by player name (names are unique within a match).
    stats: dict[str, dict] = defaultdict(new_stats)
    team_of: dict[str, str] = {}
    for team, names in players_by_team.items():
        for n in names:
            team_of[n] = team
            stats[n]  # register every player in the XI, even if they did nothing

    for inn in d.get("innings", []):
        if inn.get("super_over"):
            continue
        bat_team = inn.get("team")
        for over in inn.get("overs", []):
            ph = phase(over["over"])
            for dl in over.get("deliveries", []):
                batter, bowler = dl["batter"], dl["bowler"]
                runs = dl["runs"]
                extras = dl.get("extras", {})
                wide = "wides" in extras
                noball = "noballs" in extras
                legal = not (wide or noball)

                # --- batting
                b = stats[batter]
                b["batted"] = 1
                b["bat_runs"] += runs["batter"]
                if not wide:
                    b["bat_balls"] += 1
                    b[f"bat_balls_{ph}"] += 1
                    b[f"bat_runs_{ph}"] += runs["batter"]
                    if runs["batter"] == 0:
                        b["bat_dots"] += 1
                if runs["batter"] == 4 and not runs.get("non_boundary"):
                    b["bat_4s"] += 1
                if runs["batter"] == 6:
                    b["bat_6s"] += 1
                stats[dl["non_striker"]]["batted"] = 1

                # --- bowling
                w = stats[bowler]
                conceded = runs["batter"] + extras.get("wides", 0) + extras.get("noballs", 0)
                w["bowled"] = 1
                w["bowl_runs"] += conceded
                w[f"bowl_runs_{ph}"] += conceded
                if legal:
                    w["bowl_balls"] += 1
                    w[f"bowl_balls_{ph}"] += 1
                    if conceded == 0:
                        w["bowl_dots"] += 1
                if runs["batter"] == 4 and not runs.get("non_boundary"):
                    w["bowl_4s"] += 1
                if runs["batter"] == 6:
                    w["bowl_6s"] += 1
                w["bowl_wides"] += extras.get("wides", 0)
                w["bowl_noballs"] += extras.get("noballs", 0)

                # --- wickets and fielding
                for wk in dl.get("wickets", []):
                    kind = wk["kind"]
                    out = wk["player_out"]
                    if kind not in ("retired hurt", "retired not out"):
                        stats[out]["dismissed"] = 1
                        stats[out]["dismissal"] = kind
                    if kind in BOWLER_WICKETS:
                        w["bowl_wkts"] += 1
                        w[f"bowl_wkts_{ph}"] += 1
                    fielders = [f.get("name") for f in wk.get("fielders", []) if f.get("name")]
                    if kind == "caught and bowled":
                        stats[bowler]["catches"] += 1
                    elif kind == "caught":
                        for fn in fielders:
                            stats[fn]["catches"] += 1
                    elif kind == "stumped":
                        for fn in fielders:
                            stats[fn]["stumpings"] += 1
                    elif kind == "run out":
                        for fn in fielders:
                            stats[fn]["run_outs"] += 1

                if bat_team and batter not in team_of:
                    team_of[batter] = bat_team

    rows = []
    for name, s in stats.items():
        team = team_of.get(name)
        if team is None:  # substitute fielder not in either XI
            continue
        opp = next((t for t in teams if t != team), None)
        row = {
            "match_id": match_id,
            "date": date,
            "competition": competition,
            "tier": COMPETITIONS[competition],
            "player_id": registry.get(name),
            "player_name": name,
            "team": team,
            "opponent": opp,
            "won": int(match_row["winner"] == team),
        }
        dismissal = s.pop("dismissal", None)
        row.update(s)
        row["dismissal"] = dismissal
        rows.append(row)
    return match_row, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=INTERIM)
    ap.add_argument("--since", default="2018-01-01",
                    help="skip matches before this date (keeps files small)")
    args = ap.parse_args(argv)

    match_rows, player_rows, skipped, errors = [], [], 0, []
    for folder in COMPETITIONS:
        files = sorted((args.raw / folder).glob("*.json"))
        if not files:
            print(f"  ! no files in {args.raw / folder}")
            continue
        for p in tqdm(files, desc=f"{folder:5s}", unit="match"):
            try:
                res = parse_match(p, folder)
            except Exception as e:  # keep going, report at the end
                errors.append((p.name, repr(e)))
                continue
            if res is None or res[0]["date"] < args.since:
                skipped += 1
                continue
            match_rows.append(res[0])
            player_rows.extend(res[1])

    for name, err in errors[:10]:
        print(f"  ! {name}: {err}")
    if not match_rows:
        raise SystemExit(f"No matches parsed ({len(errors)} errors). Check --raw path.")

    matches = pd.DataFrame(match_rows)
    pm = pd.DataFrame(player_rows)

    # Counts are 0 where a player did nothing in that column.
    meta = {"match_id", "date", "competition", "tier", "player_id", "player_name",
            "team", "opponent", "dismissal"}
    count_cols = [c for c in pm.columns if c not in meta]
    pm[count_cols] = pm[count_cols].fillna(0).astype("int32")
    for df in (matches, pm):
        df["date"] = pd.to_datetime(df["date"])

    args.out.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(args.out / "matches.parquet", index=False)
    pm.to_parquet(args.out / "player_match.parquet", index=False)

    print(f"\nmatches kept: {len(matches):,}   skipped: {skipped:,}   errors: {len(errors)}")
    print(matches.groupby("competition")["date"].agg(["count", "min", "max"]).to_string())
    print(f"player-match rows: {len(pm):,}   players: {pm['player_id'].nunique():,}")
    missing = pm["player_id"].isna().sum()
    if missing:
        print(f"  ! {missing} rows have no Cricsheet ID (check registry)")


if __name__ == "__main__":
    main()
