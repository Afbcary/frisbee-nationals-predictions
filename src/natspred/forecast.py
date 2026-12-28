"""Forward predictions, including for seasons that are unfinished or have not started."""

import numpy as np
import pandas as pd

from .config import season_of, usau_id
from .features import Context, available, matrix, norm_name
from .model import fit, simulate

FIELD = {"college_men": 20, "college_women": 20, "club_men": 16, "club_women": 16, "club_mixed": 16}


def stage_of(store, division, season, asof):
    """Which backtested cutoff best describes this date, and typical Nationals date."""
    n = store.games[
        store.games.nationals & (store.games.division == division) & (store.games.season != 2021)
    ]
    start = n[n.season == season].date.min()
    if pd.isna(start):
        doy = int(n.groupby("season").date.min().dt.dayofyear.median())
        start = pd.Timestamp(season, 1, 1) + pd.Timedelta(days=doy - 1)
    left = (start - asof).days
    g = store.by_season.get((division, season))
    played = 0 if g is None else int((g.date < asof).sum())
    # A handful of early results is still a preseason forecast.
    if left > 110 or played < 200:
        return "preseason", start
    return ("midseason" if left > 65 else "regular" if left > 21 else "eve"), start


def roll_forward(store, division, season):
    """Give last season's teams placeholder entries in a season with no teams yet."""
    t = store.teams
    have = {n for (d, s, n) in store.names if d == division and s == season}
    new = []
    for r in t[(t.division == division) & (t.season == season - 1)].itertuples():
        if norm_name(r.team_name) in have:
            continue
        tid = -int(r.team)
        store.where[tid] = (division, season, r.team_name)
        store.names[(division, season, norm_name(r.team_name))] = tid
        store.meta[tid] = {**store.meta.get(r.team, {}), "previous": usau_id(r.team)}
        new.append({"division": division, "season": season, "team": tid, "team_name": r.team_name})
    if new:
        store.teams = pd.concat([t, pd.DataFrame(new)], ignore_index=True)


def recent_finishes(store, team, years=3):
    """Finishes at the last few Nationals, newest first, such as "1/5/-" (- = not there)."""
    out, place = [], store.nationals.set_index("team").finish
    for _ in range(years):
        team = store.previous(team) if team else None
        out.append(str(place[team]) if team in place.index else "-")
    return "/".join(out)


def forecast(
    store,
    train_games,
    division,
    season,
    asof,
    names=None,
    venue=None,
    n=20000,
    spread=0.5,
    entry_noise=0.12,
    pool=60,
    field=None,
    seed=0,
):
    """Return a table of teams with P(qualify), P(QF), P(SF), P(final), P(title).

    `field`: team ids if the Nationals field is known. Otherwise the field is drawn in each
    simulation as the top teams after adding `entry_noise` (rating units) to every rating.
    Regional bid limits are not modelled yet.
    """
    asof = pd.Timestamp(asof)
    cutoff, _ = stage_of(store, division, season, asof)
    if cutoff == "preseason":
        roll_forward(store, division, season)
    ids = list(
        store.teams[(store.teams.division == division) & (store.teams.season == season)].team
    )
    ctx = Context(store, division, season, None if cutoff == "preseason" else asof, ids, venue)
    base = pd.Series(ctx.rating).reindex(ids).dropna().sort_values(ascending=False)
    k = FIELD[division]
    cand = list(field) if field is not None else list(base.index[:pool])
    ctx.teams = cand
    names = [f for f in (names or available(cutoff)) if f in available(cutoff)]
    tr = train_games[(train_games.cutoff == cutoff) & (train_games.season < season)]
    names = [f for f in names if tr[f].abs().sum() > 0]
    w = fit(tr[names].to_numpy(), tr.y.to_numpy())
    # Scale factors the way training did: relative to a Nationals-sized field.
    s = matrix(ctx, names, ref=cand[:k]).to_numpy() @ w
    rng = np.random.default_rng(seed)
    res = np.zeros((len(cand), 4))
    if field is not None:
        enter = np.ones(len(cand))
        res = simulate(s, n=n, spread=spread, rng=rng)
    else:
        r, enter, draws = base.loc[cand].to_numpy(), np.zeros(len(cand)), 400
        for _ in range(draws):
            f = np.argsort(-(r + entry_noise * rng.standard_normal(len(r))))[:k]
            enter[f] += 1 / draws
            res[f] += simulate(s[f], n=max(n // draws, 50), spread=spread, rng=rng) / draws
    out = pd.DataFrame(res, columns=["quarterfinal", "semifinal", "final", "title"])
    out.insert(0, "team", [store.where[t][2] for t in cand])
    out.insert(1, "qualify", enter)
    out.insert(2, "strength", s)
    out["recent"] = [recent_finishes(store, t) for t in cand]
    out["model"] = cutoff
    out["previous"] = pd.array([store.previous(t) for t in cand], dtype="Int64")
    out.attrs.update(cutoff=cutoff, factors=names)
    return out.sort_values(["title", "qualify"], ascending=False).reset_index(drop=True)


def load_field(store, division, season, path):
    """Read a CSV with columns team,seed; returns team ids and records the seeds."""
    rows, ids = pd.read_csv(path), {}
    for r in rows.itertuples():
        t = store.names.get((division, season, norm_name(r.team)))
        if t is None:
            raise SystemExit(f"{path}: no {division} team called {r.team!r} in {season}")
        ids[t] = int(r.seed)
    store.seeds = {(division, season): ids}
    return list(ids)


def upcoming(division, today):
    """The next Nationals not yet played."""
    s = season_of(division, today)
    done = (today.month >= 11) if division.startswith("club") else (5 < today.month < 8)
    return s + 1 if done else s
