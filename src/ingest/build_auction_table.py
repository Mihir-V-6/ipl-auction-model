"""Build the auction results table for 2023-2026 (the model's training labels).

Scope, per auction:
  * every CAPPED player on the final auction list, plus
  * every UNCAPPED INDIAN player on the list who played at least one IPL match
    in the 5 years before that auction's date (checked against Cricsheet).
Uncapped Indians with no recent IPL games are left out: they have too little
comparable data. Uncapped overseas players are left out (very few, little data).

Label: sold = 1 if bought at the auction in any round, else 0. A player who
was never called counts as not sold: the model answers "will he be picked?".

Inputs (hand-collected, data/manual/, committed to git):
  registered_capped_<season>.csv        capped players on the final list
  registered_uncapped_ind_<season>.csv  uncapped Indians on the final list
  sold_<season>.csv                     every buy (2025: sold_2025_capped.csv
                                        and sold_2025_uncapped.csv)
  name_overrides.csv                    hand-checked name -> Cricsheet ID fixes
Needs data/interim/player_match.parquet (run src.ingest.parse_cricsheet first).

Output:
  data/manual/auction_results.csv       one row per (season, in-scope player)
  data/manual/name_match_report.csv     how every name was matched, for review

Run from the repo root:
    python -m src.ingest.build_auction_table
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.features.player_stats import AUCTIONS
from src.ingest.match_names import NameMatcher, norm

REPO = Path(__file__).resolve().parents[2]
MANUAL = REPO / "data" / "manual"
INTERIM = REPO / "data" / "interim"
SEASONS = [2023, 2024, 2025, 2026]
IPL_YEARS = 5

# Spellings that differ between auction sources -> one key.
ALIASES = {
    "mujeeb rahman": "mujeeb ur rahman",
    "mohammad waqar salamkheil": "waqar salamkheil",
    "lungisani ngidi": "lungi ngidi",
    "william orourke": "will orourke",
    "william sutherland": "will sutherland",
    "steven smith": "steve smith",
    "cam green": "cameron green",
    "kylie jamieson": "kyle jamieson",
    "josh little": "joshua little",
    "mohammad shami": "mohammed shami",
    "mohammad siraj": "mohammed siraj",
    "syed khaleel ahmed": "khaleel ahmed",
    "ravichandaran ashwin": "ravichandran ashwin",
    "r sai kishore": "sai kishore",
    "shahbaz ahamad": "shahbaz ahmed",
    "mayank agarawal": "mayank agarwal",
    "rasikh dar": "rasikh salam",
    "mohd arshad khan": "arshad khan",
    "praveen dubey": "pravin dubey",
    "aman rao": "aman rao perala",
    "tejasvi dahiya": "tejasvi singh",
    "mohammed izhar": "mohammad izhar",
    "auqib nabi dar": "auqib dar",
    "abdul basith": "pa abdul",
}

# Uncapped OVERSEAS buys: out of scope.
UNCAPPED_OVERSEAS = {"david wiese", "donovan ferreira", "duan jansen", "tom kohler cadmore",
                     "nandre burger", "jack edwards", "bevan john jacobs"}

# Countries for capped 2025 buys that the registered list missed.
COUNTRY_FIX = {
    "sam curran": "England", "faf du plessis": "South Africa", "donovan ferreira": "South Africa",
    "glenn phillips": "New Zealand", "marco jansen": "South Africa", "jofra archer": "England",
}


def key(name: str) -> str:
    k = norm(name)
    return ALIASES.get(k, k)


def load_sold(season: int) -> pd.DataFrame:
    if season == 2025:
        sold = pd.concat([pd.read_csv(MANUAL / "sold_2025_capped.csv").assign(capped=1),
                          pd.read_csv(MANUAL / "sold_2025_uncapped.csv").assign(capped=0)])
    else:
        sold = pd.read_csv(MANUAL / f"sold_{season}.csv")
    sold["k"] = sold["name"].map(key)
    return sold.drop_duplicates("k")


def build(season: int, pm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    date = pd.Timestamp(AUCTIONS[season])
    past = pm[pm["date"] < date]
    sold = load_sold(season)

    # --- registered players
    cap = pd.read_csv(MANUAL / f"registered_capped_{season}.csv").assign(capped=1)
    unc = pd.read_csv(MANUAL / f"registered_uncapped_ind_{season}.csv").assign(capped=0, country="India")
    reg = pd.concat([cap, unc], ignore_index=True)
    reg["k"] = reg["name"].map(key)
    reg = reg.drop_duplicates("k")

    # Buys missing from the registered lists.
    missing = sold[~sold["k"].isin(reg["k"])]
    if season == 2025:
        add = missing.assign(country=missing["k"].map(COUNTRY_FIX).fillna("India"))
        reg = pd.concat([reg, add[["name", "k", "country", "base_lakh", "capped"]]], ignore_index=True)
        print(f"  {season}: added {len(add)} buys missing from the registered lists: {add['name'].tolist()}")
    elif len(missing):
        # Indian buys missing from the uncapped list: add them as uncapped Indians.
        ind = missing[~missing["k"].isin(UNCAPPED_OVERSEAS)]
        reg = pd.concat([reg, ind.assign(country="India", capped=0, base_lakh=None)[
            ["name", "k", "country", "base_lakh", "capped"]]], ignore_index=True)
        print(f"  {season}: added {len(ind)} uncapped Indian buys missing from the list: {ind['name'].tolist()}")

    # --- Cricsheet IDs
    # Capped: anyone with T20 data before the auction.
    # Uncapped Indians: IPL players before the auction with no T20I yet (an
    # uncapped player can't have one), which stops "S Yadav" style mix-ups.
    t20i_ids = set(past.loc[past["tier"] == "international", "player_id"])
    ipl_past = past[past["tier"] == "ipl"]
    capped_m = NameMatcher(past[["player_id", "player_name"]])
    uncapped_m = NameMatcher(ipl_past.loc[~ipl_past["player_id"].isin(t20i_ids), ["player_id", "player_name"]])

    res = [(capped_m if c else uncapped_m).match(n) for n, c in zip(reg["name"], reg["capped"])]
    reg["cricsheet_id"] = [r[0] for r in res]
    reg["match_how"] = [r[1] for r in res]

    window = ipl_past[ipl_past["date"] >= date - pd.DateOffset(years=IPL_YEARS)]
    reg["ipl_matches_5y"] = reg["cricsheet_id"].map(window.groupby("player_id").size()).fillna(0).astype(int)
    reg["in_scope"] = (reg["capped"] == 1) | (reg["ipl_matches_5y"] > 0)

    # --- label
    out = reg.merge(sold[["k", "team", "price_lakh"]], on="k", how="left")
    out["sold"] = out["team"].notna().astype(int)
    out.insert(0, "auction_season", season)
    out["overseas"] = (out["country"] != "India").astype(int)

    report = out[["auction_season", "name", "capped", "cricsheet_id", "match_how", "ipl_matches_5y",
                  "in_scope", "sold"]]
    cols = ["auction_season", "name", "cricsheet_id", "country", "overseas", "capped", "base_lakh",
            "ipl_matches_5y", "sold", "team", "price_lakh"]
    return out.loc[out["in_scope"], cols], report


def main():
    pm = pd.read_parquet(INTERIM / "player_match.parquet")
    pm = pm[pm["player_id"].notna()]
    tables, reports = zip(*(build(s, pm) for s in SEASONS))
    df = pd.concat(tables, ignore_index=True)
    rep = pd.concat(reports, ignore_index=True)
    df.to_csv(MANUAL / "auction_results.csv", index=False)
    rep.to_csv(MANUAL / "name_match_report.csv", index=False)

    df["group"] = df["capped"].map({1: "capped", 0: "uncapped"}) + "_" + \
        df["overseas"].map({1: "overseas", 0: "indian"})
    summary = df.pivot_table(index="auction_season", columns="group", values="sold",
                             aggfunc=["size", "mean"]).round(2)
    print(summary.to_string())
    unc = rep[rep["capped"] == 0]
    print(f"\nuncapped Indians listed: {len(unc)}, in scope (IPL in last {IPL_YEARS}y): "
          f"{int(unc['in_scope'].sum())}")
    cap_missing = rep[(rep["capped"] == 1) & rep["cricsheet_id"].isna()]
    print(f"capped players with no Cricsheet ID: {len(cap_missing)} (see name_match_report.csv)")
    print(f"wrote {len(df)} rows -> {MANUAL / 'auction_results.csv'}")


if __name__ == "__main__":
    main()
