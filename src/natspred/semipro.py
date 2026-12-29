"""Match semi-pro rosters to USAU player ids by name and place.

Covers the UFA (men's/open) and the women's leagues, the PUL and WUL. None has USAU ids. A match
needs the same surname, an equivalent first name, and a USAU team within MAX_KM of the semi-pro
team in the same or a neighbouring year.
"""

import json
import re
import unicodedata

import pandas as pd

from .config import RAW
from .fetch import read
from .geo import distance_km

MAX_KM = 700
CITY_STATE = {
    "Indianapolis": "IN", "Colorado": "CO", "LA": "CA", "Vegas": "NV", "DC": "DC",
    "Jacksonville": "FL", "Tampa Bay": "FL", "Seattle": "WA", "Connecticut": "CT",
    "Columbus": "OH", "Rochester": "NY", "New York": "NY", "Charlotte": "NC",
    "San Francisco": "CA", "Carolina": "NC", "Raleigh": "NC", "Boston": "MA",
    "San Diego": "CA", "New Jersey": "NJ", "Houston": "TX", "Atlanta": "GA", "Dallas": "TX",
    "Salt Lake": "UT", "Detroit": "MI", "Nashville": "TN", "Ottawa": "ON",
    "Philadelphia": "PA", "Madison": "WI", "Rhode Island": "RI", "Cincinnati": "OH",
    "Vancouver": "BC", "Montreal": "QC", "Toronto": "ON", "Austin": "TX", "Oakland": "CA",
    "San Jose": "CA", "Oregon": "OR", "Portland": "OR", "Pittsburgh": "PA", "Chicago": "IL",
    "Minnesota": "MN",
}  # fmt: skip
PUL_STATE = {
    "ATL": "GA", "ATX": "TX", "COL": "OH", "DC": "DC", "IND": "IN", "LA": "CA", "MIN": "MN",
    "MKE": "WI", "NSH": "TN", "NY": "NY", "PHL": "PA", "POR": "ME", "RAL": "NC",
}  # fmt: skip
WUL_STATE = {
    "AZ": "AZ", "BAY": "CA", "CO": "CO", "LA": "CA", "OR": "OR", "SD": "CA", "SEA": "WA",
    "UT": "UT",
}  # fmt: skip
FORMAL = {
    "mike": "michael", "bob": "robert", "rob": "robert", "bobby": "robert", "bill": "william",
    "will": "william", "billy": "william", "jim": "james", "jimmy": "james", "jamie": "james",
    "jack": "john", "johnny": "john", "jon": "jonathan", "tony": "anthony", "dick": "richard",
    "rick": "richard", "rich": "richard", "ted": "edward", "ned": "edward", "drew": "andrew",
    "andy": "andrew", "tom": "thomas", "tommy": "thomas", "jeff": "jeffrey", "geoff": "geoffrey",
    "steve": "stephen", "steven": "stephen", "kenny": "kenneth", "hank": "henry",
    "charlie": "charles", "chuck": "charles", "joe": "joseph", "joey": "joseph",
    "jake": "jacob", "zach": "zachary", "zack": "zachary", "zac": "zachary", "kate": "katherine",
    "dave": "david", "matt": "matthew", "ben": "benjamin", "sam": "samuel", "dan": "daniel",
    "danny": "daniel", "nick": "nicholas", "alex": "alexander", "chris": "christopher",
    "greg": "gregory", "tim": "timothy", "josh": "joshua", "pat": "patrick", "max": "maxwell",
    "nate": "nathan", "nathaniel": "nathan", "gus": "august", "pete": "peter", "eli": "elijah",
    "alexandra": "alexander", "abby": "abigail", "abbie": "abigail", "liz": "elizabeth",
    "becky": "rebecca", "becca": "rebecca", "katie": "katherine", "steph": "stephanie",
    "jess": "jessica", "jenny": "jennifer", "jen": "jennifer", "maggie": "margaret",
}  # fmt: skip


def name_key(full):
    s = unicodedata.normalize("NFKD", full or "").encode("ascii", "ignore").decode().lower()
    parts = [re.sub(r"[^a-z]", "", p) for p in s.split()]
    parts = [p for p in parts if p and p not in ("jr", "sr", "ii", "iii")]
    if len(parts) < 2:
        return None
    return FORMAL.get(parts[0], parts[0]), parts[-1]


def ufa_players():
    """One row per UFA player-season: name key, state(s) of the team."""
    rows = []
    for f in sorted((RAW / "ufa").glob("players_*.gz")):
        y = int(f.name[8:12])
        teams = json.loads(read(RAW / "ufa" / f"teams_{y}.gz"))["data"]
        state = {t["teamID"]: CITY_STATE.get(t["city"]) for t in teams}
        for p in json.loads(read(f))["data"]:
            key = name_key(f"{p['firstName']} {p['lastName']}")
            for t in p["teams"]:
                if key and t["year"] == y and state.get(t["teamID"]):
                    rows.append((key, y, state[t["teamID"]]))
    return pd.DataFrame(rows, columns=["key", "season", "state"])


def women_players():
    """One row per PUL or WUL player-season. Only seasons with both leagues count: with one
    alone, every team in the other half of the country would look short of semi-pros."""
    base, rows = RAW / "women", []
    years = {k: {int(f.name[4:8]) for f in base.glob(f"{k}_2*.gz")} for k in ("pul", "wul")}
    for y in sorted(years["pul"] & years["wul"]):
        pul = json.loads(read(base / f"pul_{y}.gz"))["data"]["rows"]
        wul = json.loads(read(base / f"wul_{y}.gz"))["players"]["rows"]
        players = [(p["name"], PUL_STATE.get(p["teamAbbrev"]), p["teamAbbrev"]) for p in pul]
        players += [(p[1], WUL_STATE.get(p[3]), p[3]) for p in wul]
        if lost := sorted({t for _, state, t in players if not state}):
            raise SystemExit(f"semi-pro teams without a state in semipro.py: {lost}")
        rows += [(k, y, state) for name, state, _ in players if (k := name_key(name))]
    return pd.DataFrame(rows, columns=["key", "season", "state"])


def match(ufa, rosters, info, exclude="Women"):
    """-> DataFrame player, season for USAU players found on a semi-pro roster. `exclude`:
    the USAU division whose players cannot be in this league."""
    r = rosters.merge(info[["team", "state", "year", "group"]], on="team")
    r = r[r.group != exclude].assign(year=lambda d: d.year.astype(int), key=r.name.map(name_key))
    places = {}
    for x in r.dropna(subset=["key"]).itertuples():
        for y in (x.year - 1, x.year, x.year + 1):
            places.setdefault((x.key, y), set()).add((x.player, x.state))
    out = set()
    for u in ufa.itertuples():
        near = {}
        for player, state in places.get((u.key, u.season), ()):
            d = distance_km(state, u.state)
            if d is not None and d <= MAX_KM:
                near[player] = min(d, near.get(player, d))
        if near:  # closest namesake only, so one UFA player never counts twice
            out.add((min(sorted(near), key=near.get), u.season))
    return pd.DataFrame(sorted(out), columns=["player", "season"])
