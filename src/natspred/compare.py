"""Compares a forecast with last season's Nationals and with other people's rankings."""

import json
from difflib import get_close_matches

import pandas as pd

from .config import DIVISIONS, ROOT
from .features import norm_name
from .forecast import FIELD

RANKINGS = ROOT / "data" / "rankings"
COLUMNS = ["source", "date", "division", "season", "team", "rank"]
ROUNDS = ["Won", "Final", "Semis", "Quarters", "Field", "Absent"]  # best to worst
_ROUND_OF_FINISH = {1: 0, 2: 1, 3: 2, 5: 3, 9: 4}
MAJOR_ROUNDS = 2
MAJOR_PLACES = 5


def ranked(forecast, division):
    """The forecast plus each team's projected rank and the round that rank corresponds to."""
    f = forecast.copy()
    f["rank"] = range(1, len(f) + 1)  # forecasts are sorted by title chance
    makes_it = f.qualify.rank(ascending=False, method="first") <= FIELD[division]
    f["round"] = [
        5 if not q else next((i for i, top in enumerate((1, 2, 4, 8)) if r <= top), 4)
        for r, q in zip(f["rank"], makes_it)
    ]
    return f


def with_last_season(forecast, division, season, store):
    """Teams at last season's Nationals or projected to be at the next one. `change` is in
    rounds, positive when the projection is better than last season's finish."""
    n = store.nationals
    n = n[(n.division == division) & (n.season == season - 1)]
    final = pd.Series(store.final_ratings(division, season - 1)).rank(ascending=False)
    x = ranked(forecast, division).merge(
        n[["team", "name", "seed", "finish"]].rename(columns={"team": "previous"}),
        on="previous",
        how="outer",
    )
    x["team"] = x.team.fillna(x.name)
    x["last_round"] = x.finish.map(_ROUND_OF_FINISH).fillna(5).astype(int)
    x["round"] = x["round"].fillna(5).astype(int)
    x["last_rating_rank"] = x.previous.map(final)
    x["change"] = x.last_round - x["round"]
    # Chance of doing at least as well as last season.
    col = ["title", "final", "semifinal", "quarterfinal", "qualify"]
    x["repeat"] = [
        None if r == 5 else 0.0 if pd.isna(p) else x.at[i, col[r]]
        for i, r, p in zip(x.index, x.last_round, x["rank"])
    ]
    x = x[(x.last_round < 5) | (x["round"] < 5)]
    return x.sort_values(["last_round", "rank"]).reset_index(drop=True)


def load_rankings(path=RANKINGS):
    """Every CSV in data/rankings, checked. See data/rankings/README.md."""
    parts = []
    for f in sorted(path.glob("*.csv")):
        d = pd.read_csv(f)
        if missing := [c for c in COLUMNS if c not in d]:
            raise SystemExit(f"{f}: missing column(s) {', '.join(missing)}")
        if bad := set(d.division) - set(DIVISIONS):
            raise SystemExit(f"{f}: unknown division(s) {bad}; use {', '.join(DIVISIONS)}")
        d["date"] = pd.to_datetime(d.date)
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def api_ranking(data, division, season, date, top=50):
    """The rankings API's list for one season as rows for data/rankings, or None before that
    season has eligible teams. `data`: the reply saved by `fetch rankings`."""
    rows = [r for r in data.get(f"s{season}") or [] if r["eligible"]]
    if not rows:
        return None
    rows = sorted(rows, key=lambda r: -r["rating"])[:top]
    college = division.startswith("college")
    names = [r["team"]["name"] for r in rows]
    return pd.DataFrame(
        {
            "source": "usau-rankings.fly.dev",
            "date": date,
            "division": division,
            "season": season,
            # College names carry a nickname: "Colorado (Mamabird)".
            "team": [n.split("(")[0].strip() if college else n for n in names],
            "rank": range(1, len(rows) + 1),
        }
    )


def import_api_rankings():
    """Save the newest API ranking for each division's next Nationals, once there is one."""
    from .config import PROCESSED, RAW
    from .fetch import read

    done = pd.read_parquet(PROCESSED / "nationals.parquet").groupby("division").season.max()
    for d in DIVISIONS:
        f = max((RAW / "rankings").glob(f"{d}_*.gz"))
        day = pd.to_datetime(f.stem.split("_")[-1]).date()
        season = int(done[d]) + 1
        x = api_ranking(json.loads(read(f))["data"], d, season, day)
        if x is None:
            print(f"{d}: no {season} ranking yet")
        else:
            x.to_csv(RANKINGS / f"usau-rankings_{d}_{season}.csv", index=False)
            print(f"{d}: saved {len(x)} teams for {season}")


def latest_rankings(rankings, division, season):
    """{source: its newest ranking} for one division and season."""
    r = rankings[(rankings.division == division) & (rankings.season == season)]
    return {s: g[g.date == g.date.max()].sort_values("rank") for s, g in r.groupby("source")}


def with_ranking(forecast, division, ranking):
    """Join someone's ranking to the forecast by team name. `change` is in places, positive
    when the forecast rates a team higher than they do. Also returns names not found."""
    f = ranked(forecast, division)
    ours = {norm_name(t): t for t in f.team}
    r = ranking[["team", "rank"]].rename(columns={"rank": "their_rank"})
    r = r.assign(team=[ours.get(norm_name(t), t) for t in r.team])
    lost = {t: get_close_matches(t, f.team, 3, 0.5) for t in r.team if t not in set(f.team)}
    x = r.merge(f, on="team", how="left")
    x["change"] = x.their_rank - x["rank"]
    return x.sort_values("their_rank").reset_index(drop=True), lost
