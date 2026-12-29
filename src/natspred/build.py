"""Raw UltiRZR events -> tidy tables in data/processed.

games.parquet      one row per completed game, all in-scope divisions
nationals.parquet  one row per team at each Nationals: seed, finish
events.parquet     name, city, state, dates
"""

import json
import os
import re
import zlib
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from . import semipro
from .config import MANUAL, PROCESSED, RAW, season_of, team_uid
from .fetch import read
from .geo import state_code

GROUPS = {
    ("college", "men"): "college_men",
    ("college", "women"): "college_women",
    ("club", "men"): "club_men",
    ("club", "women"): "club_women",
    ("club", "mixed"): "club_mixed",
}
FAKE_ID = 10**10
SEED = re.compile(r"\s*\((\d+)\)\s*$")
NOT_D1 = re.compile(
    r"d-?\s?(iii|3)\b|division (iii|3)|youth|u-?\d\d|masters|4s\b|beach|"
    r"high school|\bhs\b|developmental|\bdev\b",
    re.IGNORECASE,
)


def division_of(group_name):
    parts = [p.strip().lower() for p in group_name.split(" - ")]
    if len(parts) < 2:
        return None
    who = re.sub(r"'s?$", "", parts[1].split()[0]) if parts[1] else ""  # "Men's" before 2016
    return GROUPS.get((parts[0], who))


def split_seed(name):
    m = SEED.search(name or "")
    return SEED.sub("", name or "").strip(), int(m[1]) if m else None


def _score(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def walk_games(group):
    """Yield (stage label, bracket name, game)."""
    for rnd in group.get("EventRounds") or []:
        for p in rnd.get("Pools") or []:
            for g in p.get("Games") or []:
                yield "pool", p.get("Name"), g
        for c in rnd.get("Clusters") or []:
            for g in c.get("Games") or []:
                yield "crossover", c.get("Name"), g
        for b in rnd.get("Brackets") or []:
            for s in b.get("Stage") or b.get("Stages") or []:
                for g in s.get("Games") or []:
                    yield s.get("StageName") or "bracket", b.get("BracketName"), g


def is_nationals(event, division):
    name, kind = event["EventName"], event.get("EventTypeName") or ""
    if NOT_D1.search(name) or re.search(
        r"region|section|conference|state|open|invite", name, re.IGNORECASE
    ):
        return False
    month = int(event["StartDate"][5:7])
    # 2021 college Nationals moved to December.
    in_window = month in ((5, 6, 12) if division.startswith("college") else (9, 10, 11))
    named = re.search(
        r"national championship|college championships|club championships|"
        r"nationals",
        name,
        re.IGNORECASE,
    )
    return bool(in_window and (named or kind == "National Championship Tournament"))


def real_id(i):
    """USAU ids have five digits so far. A few events (college Nationals 2021 and 2022) carry
    blank or random nine-digit ids instead; treat both as missing."""
    return i if i and i < 10**6 else 0


def norm_name(name):
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


ALIASES = {("college_women", 2021, "carletoncollege"): "carletoncollegesyzygy"}


def reattach(g):
    """A Nationals entry whose id has no earlier games takes the id of the busiest team with
    the same name (or alias) that season."""
    pre, nat = g[~g.nationals], g[g.nationals]
    n = pd.concat([pre.team, pre.opp]).value_counts()
    best = {}
    for t, name in (("team", "team_name"), ("opp", "opp_name")):
        for d, s, i, nm in zip(pre.division, pre.season, pre[t], pre[name]):
            k = (d, s, norm_name(nm))
            if k not in best or n[i] > n[best[k]]:
                best[k] = i
    swap = {}
    for t, name in (("team", "team_name"), ("opp", "opp_name")):
        for d, s, i, nm in zip(nat.division, nat.season, nat[t], nat[name]):
            if n.get(i, 0) < 4:
                k = (d, s, norm_name(nm))
                swap[i] = best.get((d, s, ALIASES.get(k, k[2])), i)
    for t in ("team", "opp"):
        g[t] = [swap.get(i, i) for i in g[t]]


def merge_fall(g):
    """College fall games are filed under last season's team id. Move them to the id the same
    school uses in spring, when there is exactly one."""
    c = g[g.division.str.startswith("college") & (g.season != 2021)]
    cols = ["division", "season", "team", "name", "date"]
    x = pd.concat(
        [
            c[["division", "season", "team", "team_name", "date"]].set_axis(cols, axis=1),
            c[["division", "season", "opp", "opp_name", "date"]].set_axis(cols, axis=1),
        ]
    )
    x["name"] = x.name.map(norm_name)
    last = x.groupby(["division", "season", "name", "team"]).date.max().dt.month.reset_index()
    swap = {}
    for _, t in last.groupby(["division", "season", "name"]):
        fall, spring = t[t.date >= 8].team, t[t.date < 8].team
        if len(spring) == 1:
            swap.update({f: spring.iloc[0] for f in fall})
    for t in ("team", "opp"):
        g[t] = [swap.get(i, i) for i in g[t]]


def check(games, nationals):
    """Every Nationals team should have a season behind it; print those that do not."""
    before = games[~games.nationals]
    n = pd.concat([before.team, before.opp]).value_counts()
    thin = nationals[nationals.team.map(n).fillna(0) < 4]
    if len(thin):
        print(f"WARNING {len(thin)} Nationals teams with under 4 earlier games:")
        print(thin[["division", "season", "name", "team"]].to_string(index=False))


def resolve_missing_ids(g):
    """Some events have team id 0. Use the id the same name has that season, otherwise a
    stable made-up id above FAKE_ID."""
    known = {}
    for t, n in (("team", "team_name"), ("opp", "opp_name")):
        for d, s, i, name in zip(g.division, g.season, g[t], g[n]):
            if i:
                known.setdefault((d, s, norm_name(name)), i)
    for t, n in (("team", "team_name"), ("opp", "opp_name")):
        g[t] = [
            i
            or known.get((d, s, norm_name(name)))
            or FAKE_ID + zlib.crc32(f"{d}{s}{norm_name(name)}".encode())
            for d, s, i, name in zip(g.division, g.season, g[t], g[n])
        ]


def _parse_file(f):
    games, events = {}, {}
    for e in json.loads(read(f))["hits"]:
        if re.search(r"beach|indoor|\b4s\b", e["EventName"], re.IGNORECASE):
            continue
        for grp in e.get("EventGroups") or []:
            div = division_of(grp["EventGroupName"])
            if not div:
                continue
            events[e["EventId"]] = {
                "event_id": e["EventId"],
                "event": e["EventName"].strip(),
                "type": e.get("EventTypeName"),
                "city": e.get("City"),
                "state": e.get("State"),
                "start": e["StartDate"][:10],
            }
            nats = is_nationals(e, div)
            for stage, bracket, g in walk_games(grp):
                hs, as_ = _score(g["HomeTeamScore"]), _score(g["AwayTeamScore"])
                if hs is None or as_ is None or hs + as_ < 3:
                    continue  # forfeits (1-0) and unreported scores
                (hn, hseed), (an, aseed) = (
                    split_seed(g["HomeTeamName"]),
                    split_seed(g["AwayTeamName"]),
                )
                if not hn or not an or hn == an:
                    continue
                start = pd.Timestamp(e["StartDate"][:10])
                date = pd.to_datetime(g["StartDate"], errors="coerce")
                if pd.isna(date) or abs((date - start).days) > 60:
                    date = start  # some games carry a year-1 placeholder
                games[g["EventGameId"]] = {
                    "game_id": g["EventGameId"],
                    "division": div,
                    "event_id": e["EventId"],
                    "event": e["EventName"].strip(),
                    "date": date,
                    "nationals": nats,
                    "stage": stage,
                    "bracket": bracket,
                    "team": real_id(g["HomeTeamId"]),
                    "opp": real_id(g["AwayTeamId"]),
                    "team_name": hn,
                    "opp_name": an,
                    "seed": hseed,
                    "opp_seed": aseed,
                    "score": hs,
                    "opp_score": as_,
                }
    return games, events


def add_manual(games, events):
    """Club Nationals 2019, absent from UltiRZR (see data/manual/README.md)."""
    path = MANUAL / "club_nationals_2019.csv"
    if not path.exists():
        return
    event = {"event_id": -2019, "event": "USA Ultimate National Championships 2019"}
    events[-2019] = {**event, "type": "National Championship Tournament", "city": "San Diego",
                     "state": "CA", "start": "2019-10-24"}  # fmt: skip
    for i, r in enumerate(pd.read_csv(path, keep_default_na=False).itertuples()):
        games[-i - 1] = {
            **event, "game_id": -i - 1, "division": r.division, "date": pd.Timestamp(r.date),
            "nationals": True, "stage": r.stage or "other",
            "bracket": r.bracket or ("Championship" if r.stage else None), "team": 0, "opp": 0,
            "team_name": r.team, "opp_name": r.opp,
            "seed": int(r.seed) if r.seed else None,
            "opp_seed": int(r.opp_seed) if r.opp_seed else None,
            "score": r.score, "opp_score": r.opp_score,
        }  # fmt: skip


def tables():
    games, events = {}, {}
    files = sorted((RAW / "rizr" / "events").glob("*.gz"))
    with ProcessPoolExecutor(min(6, max(1, (os.cpu_count() or 2) - 1))) as ex:
        for gs, es in ex.map(_parse_file, files, chunksize=8):
            games.update(gs)
            events.update(es)
    add_manual(games, events)
    g = pd.DataFrame(games.values()).sort_values(["date", "game_id"]).reset_index(drop=True)
    g["season"] = [season_of(d, t) for d, t in zip(g.division, g.date)]
    resolve_missing_ids(g)
    for t in ("team", "opp"):
        g[t] = [team_uid(d, s, i) for d, s, i in zip(g.division, g.season, g[t])]
    merge_fall(g)
    reattach(g)
    g = g[g.team != g.opp].copy()
    # Some tournaments were entered twice under different event ids.
    lo, hi = g[["team", "opp"]].min(axis=1), g[["team", "opp"]].max(axis=1)
    lo_score = g.score.where(g.team == lo, g.opp_score)
    key = pd.DataFrame(
        {
            "d": g.date,
            "div": g.division,
            "a": lo,
            "b": hi,
            "s": lo_score,
            "t": g.score + g.opp_score,
        }
    )
    g = g[~key.duplicated()].reset_index(drop=True)
    return g, pd.DataFrame(events.values())


STAGES = [
    (r"^(1st|first)?\s*(place)?\s*(final|finals|championship|1st place)s?$", 1),
    (r"^semi", 3),
    (r"^quarter", 5),
]


def finishes(games):
    """1 champion, 2 runner-up, 3 semifinalist, 5 quarterfinalist, 9 everyone else."""
    out = []
    for (div, season), n in games[games.nationals].groupby(["division", "season"]):
        teams, place = {}, {}
        for r in n.itertuples():
            teams[r.team] = (r.team_name, r.seed)
            teams[r.opp] = (r.opp_name, r.opp_seed)
        main = n[
            n.bracket.fillna("").str.contains(r"champion|1st|first|^finals?$", case=False)
            & ~n.bracket.fillna("").str.contains(r"\b\d*(?:3rd|[4-9]th|\d\dth)\b")
        ]
        for r in main.itertuples():
            tier = next(
                (t for pat, t in STAGES if re.search(pat, r.stage.strip(), re.IGNORECASE)), None
            )
            if tier is None:
                continue
            win, lose = (r.team, r.opp) if r.score > r.opp_score else (r.opp, r.team)
            place[lose] = min(place.get(lose, 99), 2 if tier == 1 else tier)
            if tier == 1:
                place[win] = 1
        for t, (name, seed) in teams.items():
            out.append(
                {
                    "division": div,
                    "season": season,
                    "team": t,
                    "name": name,
                    "seed": seed,
                    "finish": place.get(t, 9),
                }
            )
    return pd.DataFrame(out)


def team_info():
    """Metadata and rosters for teams already downloaded."""
    info, roster = [], []
    for f in (RAW / "rizr" / "teams").glob("*.gz"):
        d = json.loads(read(f)).get("team")
        if not d:
            continue
        info.append(
            {
                "team": d["TeamId"],
                "name": d["TeamName"],
                "school": d.get("SchoolName"),
                "city": d.get("City"),
                "state": state_code(d.get("State")),
                "year": d.get("Year"),
                "level": d.get("CompetitionLevel"),
                "group": d.get("GroupName"),
                "previous": d.get("PreviousSeasonTeamId"),
            }
        )
        roster += [
            {
                "team": d["TeamId"],
                "player": p.get("PlayerId") or f"name:{p.get('FullName')}",
                "name": p.get("FullName"),
            }
            for p in d.get("Roster") or []
            if (p.get("Role") or "Player") == "Player"
        ]
    return pd.DataFrame(info), pd.DataFrame(roster, columns=["team", "player", "name"])


def production(games):
    """Season goals + assists + blocks per player, from the rankings API: columns team (our
    uid), player (name key), points. Teams are matched by name within division and season."""
    ids = {}
    for t, name in (("team", "team_name"), ("opp", "opp_name")):
        cols = games[["division", "season", t, name]].drop_duplicates()
        for d, s, i, n in cols.itertuples(index=False):
            ids.setdefault((d, s, norm_name(n)), set()).add(i)  # rarely two ids, one team
    best = {}
    for f in sorted((RAW / "rankings" / "teams").glob("*.gz")):
        level, group, year, _ = f.name.split("_")
        for x in json.loads(read(f))["data"]["teams"]["nodes"]:
            # College names carry a nickname, sometimes nested: "Stanford (Stanford (Superfly))".
            short = x["name"].split("(")[0]
            names = (x["name"], short) if level == "college" else (x["name"],)
            k = next(
                (k for n in names if (k := (f"{level}_{group}", int(year), norm_name(n))) in ids),
                None,
            )
            points = {}
            for p in x["roster"] or []:
                if key := semipro.name_key(p["name"]):
                    n = sum(p[c] or 0 for c in ("goals", "assists", "blocks"))
                    points[" ".join(key)] = points.get(" ".join(key), 0) + n
            # Two teams with one name: keep the more active.
            if k and sum(points.values()) >= sum(best.get(k, {}).values()):
                best[k] = points
    rows = [(t, p, n) for k, r in best.items() for t in ids[k] for p, n in r.items()]
    return pd.DataFrame(rows, columns=["team", "player", "points"])


def build():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    g, ev = tables()
    n = finishes(g)
    g.to_parquet(PROCESSED / "games.parquet")
    ev.to_parquet(PROCESSED / "events.parquet")
    n.to_parquet(PROCESSED / "nationals.parquet")
    check(g, n)
    info, roster = team_info()
    info.to_parquet(PROCESSED / "teams.parquet")
    roster.to_parquet(PROCESSED / "rosters.parquet")
    pro = pd.concat(
        [
            semipro.match(semipro.ufa_players(), roster, info, exclude="Women"),
            semipro.match(semipro.women_players(), roster, info, exclude="Men"),
        ]
    ).drop_duplicates()
    production(g).to_parquet(PROCESSED / "production.parquet")
    pro.to_parquet(PROCESSED / "semipro.parquet")
    return g, n
