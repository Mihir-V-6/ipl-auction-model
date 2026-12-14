"""Match auction-list names (e.g. "Jos Buttler") to Cricsheet IDs (e.g. "JC Buttler").

Cricsheet names are either full names ("Shashank Singh"), initials + surname
("A Manohar", "RA Bawa"), or occasionally reversed ("Vijaykumar Vyshak").

Order of attempts for each auction name:
  1. data/manual/name_overrides.csv (hand-checked, always wins)
  2. exact match on the normalised name
  3. same surname + compatible first names/initials, unique in the pool
  4. reversed name (surname given as first word)
Anything still ambiguous or unmatched is reported, never guessed.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OVERRIDES = REPO / "data" / "manual" / "name_overrides.csv"


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"\(\d+\)", "", s)                      # "Arshad Khan (2)"
    s = s.lower().replace(".", " ").replace("'", "").replace("-", " ")
    return re.sub(r"\s+", " ", s).strip()


class NameMatcher:
    def __init__(self, pool: pd.DataFrame):
        """pool: columns player_id, player_name (Cricsheet), one row per id."""
        p = pool.drop_duplicates("player_id").copy()
        p["n"] = p["player_name"].map(norm)
        p["toks"] = p["n"].str.split()
        self.pool = p
        self.by_norm = p.groupby("n")["player_id"].apply(list).to_dict()
        self.overrides = {}
        if OVERRIDES.exists():
            o = pd.read_csv(OVERRIDES, dtype=str).fillna("")
            for r in o.itertuples():
                self.overrides[norm(r.name)] = r.cricsheet_id or None


    def match(self, name: str) -> tuple[str | None, str]:
        n = norm(name)
        if n in self.overrides:
            pid = self.overrides[n]
            return pid, "override" if pid else "override_none"
        if n in self.by_norm and len(self.by_norm[n]) == 1:
            return self.by_norm[n][0], "exact"
        toks = n.split()
        if len(toks) < 2:
            return None, "none"
        surname, given = toks[-1], toks[:-1]

        cands = []
        for r in self.pool.itertuples():
            t = r.toks
            if not t or t[-1] != surname:
                continue
            cs_given = t[:-1]
            # Cricsheet given part: initials like "jc" / "ra" or full words.
            raw = r.player_name.split()[:-1]
            if not raw:                                                 # one-word Cricsheet name
                ok = False
            elif all(x.isupper() and len(x) <= 4 for x in raw):        # initials
                # First initial must match the first given name; any further
                # initials are usually middle names the auction list omits.
                ok = "".join(raw).lower()[0] == given[0][0]
            else:                                                       # words
                ok = any(w in given for w in cs_given) or cs_given == []
            if ok:
                cands.append(r.player_id)
        cands = list(dict.fromkeys(cands))
        if len(cands) == 1:
            return cands[0], "fuzzy"
        if len(cands) > 1:
            return None, f"ambiguous:{len(cands)}"

        # Reversed: "Vyshak Vijaykumar" -> Cricsheet "Vijaykumar Vyshak"
        rev = " ".join([toks[-1]] + toks[:-1])
        if rev in self.by_norm and len(self.by_norm[rev]) == 1:
            return self.by_norm[rev][0], "reversed"
        return None, "none"

    def candidates(self, name: str) -> list[str]:
        """Possible Cricsheet names sharing the surname, for manual review."""
        surname = norm(name).split()[-1]
        return self.pool[self.pool["toks"].str[-1] == surname]["player_name"].tolist()
