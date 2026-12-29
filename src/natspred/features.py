"""Factor library.

A factor is a function (Context) -> {team_id: value}, registered with @factor. Larger is not
required to mean better: models learn the sign. Return only teams you have data for; missing
values become the field average.

A Context only exposes games before its cutoff, so a factor cannot see the future by accident.
"""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from . import ratings
from .build import norm_name
from .config import team_uid, usau_id
from .geo import distance_km

FACTORS = {}
CUTOFFS = {"preseason": None, "midseason": 85, "regular": 45, "eve": 0}  # days before Nationals


def factor(group, since="preseason", note=""):
    """`since`: earliest cutoff at which the information really exists."""

    def wrap(fn):
        FACTORS[fn.__name__] = {
            "fn": fn,
            "group": group,
            "since": since,
            "doc": note or (fn.__doc__ or "").strip(),
        }
        return fn

    return wrap


def available(cutoff):
    order = list(CUTOFFS)
    return [k for k, v in FACTORS.items() if order.index(v["since"]) <= order.index(cutoff)]


@dataclass
class Store:
    """All tables, plus cached end-of-season ratings used by later seasons."""

    games: pd.DataFrame
    nationals: pd.DataFrame
    events: pd.DataFrame
    info: pd.DataFrame
    rosters: pd.DataFrame
    _final: dict = field(default_factory=dict)

    def __post_init__(self):
        self.by_season = dict(tuple(self.games.groupby(["division", "season"])))
        a = self.games[["division", "season", "team", "team_name"]]
        b = self.games[["division", "season", "opp", "opp_name"]].set_axis(a.columns, axis=1)
        t = pd.concat([a, b]).drop_duplicates(["division", "season", "team"])
        self.teams = t
        self.names = {
            (r.division, r.season, norm_name(r.team_name)): r.team for r in t.itertuples()
        }
        self.where = {r.team: (r.division, r.season, r.team_name) for r in t.itertuples()}
        raw = self.info.set_index("team").to_dict("index") if len(self.info) else {}
        players = {t: set(p) for t, p in self.rosters.groupby("team").player}
        self.meta, self.roster = {}, {}
        for uid, (_, season, _) in self.where.items():
            i = usau_id(uid)
            if i in raw:
                self.meta[uid] = raw[i]
                # A reused id has one roster, which belongs to the year it is labelled with.
                if i in players and int(raw[i]["year"] or 0) == season:
                    self.roster[uid] = players[i]

    def previous(self, team):
        """The same team in an earlier season: reused id, then USAU's link, then same name.
        Looks two seasons back only when last season was cancelled or curtailed."""
        div, season, name = self.where.get(team, (None, None, None))
        if div is None:
            return None
        link = self.meta.get(team, {}).get("previous")
        ids = [usau_id(team)] if team > 0 else []
        ids += [int(link)] if link and not pd.isna(link) else []
        for back in (1, 2) if season in (2021, 2022) else (1,):
            for i in ids:
                if (uid := team_uid(div, season - back, i)) in self.where:
                    return uid
            if hit := self.names.get((div, season - back, norm_name(name))):
                return hit
        return None

    def final_ratings(self, division, season):
        key = (division, season)
        if key not in self._final:
            g = self.by_season.get(key)
            self._final[key] = ratings.margin(g, ridge=2.0) if g is not None else {}
        return self._final[key]

    def final_rating(self, team):
        if team not in self.where:
            return None
        div, season, _ = self.where[team]
        return self.final_ratings(div, season).get(team)


@dataclass
class Context:
    store: Store
    division: str
    season: int
    cutoff: pd.Timestamp | None  # None = before the first game
    teams: list
    venue: tuple | None = None  # state code of Nationals

    @cached_property
    def games(self):
        g = self.store.by_season.get((self.division, self.season))
        if g is None:
            return self.store.games.iloc[:0]
        if self.cutoff is None:
            return g.iloc[:0]
        return g[(g.date < self.cutoff) & ~g.nationals]

    @cached_property
    def prior(self):
        """Shrunken last-season rating for every team in the division."""
        s = self.store
        ids = s.teams[(s.teams.division == self.division) & (s.teams.season == self.season)].team
        out = {}
        for t in set(ids) | set(self.teams):
            p = s.previous(t)
            r = s.final_rating(p) if p else None
            if r is not None:
                out[t] = 0.8 * r
        return out

    @cached_property
    def rating(self):
        return ratings.margin(self.games, ridge=2.0, prior=self.prior)

    @cached_property
    def long(self):
        """One row per team-game with the residual against expectation."""
        g = self.games
        a = g[["team", "opp", "score", "opp_score", "date", "event"]]
        b = a.set_axis(["opp", "team", "opp_score", "score", "date", "event"], axis=1)
        x = pd.concat([a, b[a.columns]], ignore_index=True)
        x = x[x.team.isin(self.teams)]
        r = self.rating
        x["m"] = (x.score - x.opp_score) / np.maximum(x[["score", "opp_score"]].max(axis=1), 1)
        x["opp_r"] = x.opp.map(r)
        x["resid"] = x.m - (x.team.map(r) - x.opp_r)
        return x


def pick(d, teams):
    return {t: d[t] for t in teams if t in d and d[t] is not None}


# --- results this season -------------------------------------------------------------------


@factor("results", "midseason")
def usau_rating(c):
    """Official USAU algorithm."""
    if not len(c.games):
        return {}
    week = (c.games.date - c.games.date.min()).dt.days // 7
    return pick(ratings.usau(c.games, 2 ** (week / 12)), c.teams)


@factor("results", "midseason")
def margin_rating(c):
    """Ridge regression on score margin, this season only, all games equal."""
    return pick(ratings.margin(c.games, ridge=1.0), c.teams)


@factor("results", "midseason")
def recent_rating(c):
    """Margin rating with a 45-day half-life."""
    return pick(ratings.margin(c.games, asof=c.cutoff, half_life=45, ridge=1.0), c.teams)


@factor("results", "midseason")
def win_only_rating(c):
    """Rating that ignores score and sees only wins and losses."""
    g = c.games.assign(
        score=(c.games.score > c.games.opp_score).astype(int),
        opp_score=(c.games.score < c.games.opp_score).astype(int),
    )
    return pick(ratings.margin(g, ridge=1.0), c.teams)


@factor("results")
def prior_blend(c):
    """Margin rating pulled towards last season's final rating."""
    return pick(c.rating, c.teams)


@factor("results", "midseason")
def win_pct(c):
    """Raw winning percentage."""
    x = c.long
    return (x.score > x.opp_score).groupby(x.team).mean().to_dict()


@factor("results", "midseason")
def schedule_strength(c):
    """Average opponent rating."""
    return c.long.groupby("team").opp_r.mean().to_dict()


@factor("results", "midseason")
def games_played(c):
    """Number of games so far."""
    return c.long.groupby("team").size().astype(float).to_dict()


@factor("form", "midseason")
def vs_elite(c):
    """Average over/under-performance against top-20 opponents (shrunk)."""
    top = set(sorted(c.rating, key=c.rating.get, reverse=True)[:20])
    x = c.long[c.long.opp.isin(top)]
    a = x.groupby("team").resid.agg(["sum", "size"])
    return (a["sum"] / (a["size"] + 3)).to_dict()


@factor("form", "midseason")
def close_games(c):
    """Win rate in games decided by one or two goals (shrunk to 50%)."""
    x = c.long[(c.long.score - c.long.opp_score).abs() <= 2]
    a = (x.score > x.opp_score).groupby(x.team).agg(["sum", "size"])
    return ((a["sum"] + 2) / (a["size"] + 4)).to_dict()


@factor("form", "midseason")
def volatility(c):
    """Spread of game results around expectation."""
    s = c.long.groupby("team").resid.agg(["std", "size"])
    return s.loc[s["size"] >= 5, "std"].to_dict()


@factor("form", "midseason")
def momentum(c):
    """Recent rating minus full-season rating."""
    r, m = recent_rating(c), margin_rating(c)
    return {t: r[t] - m[t] for t in r}


@factor("form", "eve")
def regionals_form(c):
    """Over/under-performance at Regionals."""
    x = c.long[c.long.event.str.contains("region", case=False)]
    return x.groupby("team").resid.mean().to_dict()


@factor("seeding", "eve")
def nationals_seed(c):
    """USAU's seed at Nationals (mostly rank order; negative so larger is better)."""
    given = getattr(c.store, "seeds", {}).get((c.division, c.season))
    if given:
        return {t: -np.log(s) for t, s in given.items()}
    n = c.store.nationals
    n = n[(n.division == c.division) & (n.season == c.season)].dropna(subset=["seed"])
    return pick(dict(zip(n.team, -np.log(n.seed))), c.teams)


# --- history ------------------------------------------------------------------------------


@factor("history")
def last_season_rating(c):
    """Final rating last season, Nationals included."""
    return {t: c.prior.get(t, 0.0) for t in c.teams}  # unknown team = division average


@factor("history")
def two_seasons_ago(c):
    """Final rating two seasons ago."""
    out = {}
    for t in c.teams:
        p = c.store.previous(t)
        p = c.store.previous(p) if p else None
        if p and (r := c.store.final_rating(p)) is not None:
            out[t] = r
    return out


def _finish_points(store, team):
    if not hasattr(store, "_fin"):
        store._fin = dict(zip(store.nationals.team, store.nationals.finish))
    return {1: 5, 2: 4, 3: 3, 5: 2, 9: 1}.get(store._fin.get(team), 0)


@factor("history")
def last_nationals_finish(c):
    """Round reached at the last Nationals (0 = did not qualify)."""
    return {t: float(_finish_points(c.store, c.store.previous(t))) for t in c.teams}


@factor("history")
def nationals_pedigree(c):
    """Nationals points over the last three seasons, decayed."""
    out = {}
    for t in c.teams:
        pts, p = 0.0, t
        for k in range(3):
            p = c.store.previous(p) if p else None
            pts += 0.6**k * (_finish_points(c.store, p) if p else 0)
        out[t] = pts
    return out


# --- location -----------------------------------------------------------------------------


@factor("location")
def travel_distance(c):
    """Distance from home state to the Nationals state."""
    out = {}
    for t in c.teams:
        d = distance_km(c.store.meta.get(t, {}).get("state"), c.venue)
        if d is not None:
            out[t] = d / 1000
    return out


@factor("location", "midseason")
def local_strength(c):
    """Mean rating of the five best other teams in the home state."""
    st = {t: c.store.meta.get(t, {}).get("state") for t in c.rating}
    out = {}
    for t in c.teams:
        near = sorted(
            (r for o, r in c.rating.items() if o != t and st.get(o) and st[o] == st.get(t)),
            reverse=True,
        )[:5]
        if near:
            out[t] = float(np.mean(near))
    return out


# --- rosters ------------------------------------------------------------------------------
# UltiRZR shows each season's final roster, not dated snapshots, so before Nationals these
# assume the roster was already set. They are therefore only offered from midseason on.


@factor("roster", "midseason")
def roster_size(c):
    """Players on the roster."""
    return {t: float(len(r)) for t in c.teams if (r := c.store.roster.get(t))}


@factor("roster", "midseason")
def continuity(c):
    """Share of this roster that was on last season's roster."""
    out = {}
    for t in c.teams:
        now, p = c.store.roster.get(t), c.store.previous(t)
        old = c.store.roster.get(p) if p else None
        if now and old:
            out[t] = len(now & old) / len(now)
    return out


@factor("roster", "midseason")
def returning_production(c):
    """Share of last season's goals, assists and blocks made by players still on the roster."""
    made, out = getattr(c.store, "production", {}), {}
    for t in c.teams:
        now, old = made.get(t), made.get(c.store.previous(t))
        if now and old and sum(old.values()) >= 50:
            out[t] = sum(n for p, n in old.items() if p in now) / sum(old.values())
    return out


def _history(store, division, season):
    """player -> [(division, season, team rating, went to nationals)] known before this
    season's Nationals: earlier seasons anywhere, plus same-year college for club teams."""
    key = ("hist", division, season)
    if key not in store._final:
        out = {}
        went = set(store.nationals.team)
        for team, players in store.roster.items():
            if team not in store.where:
                continue
            d, s, _ = store.where[team]
            before = s < season or (
                s == season and division.startswith("club") and d.startswith("college")
            )
            if not before or s < season - 3:
                continue
            row = (d, s, store.final_rating(team), team in went)
            for p in players:
                out.setdefault(p, []).append(row)
        store._final[key] = out
    return store._final[key]


def _per_player(c, fn):
    hist = _history(c.store, c.division, c.season)
    return {
        t: float(np.mean([fn(hist.get(p, [])) for p in r]))
        for t in c.teams
        if (r := c.store.roster.get(t))
    }


@factor("roster", "midseason")
def nationals_experience(c):
    """Share of players who played at any Nationals in the previous three seasons."""
    return _per_player(c, lambda h: any(x[3] for x in h))


@factor("roster", "midseason")
def player_pedigree(c):
    """Average over players of the best rating among teams they played for recently."""
    return _per_player(c, lambda h: max((x[2] for x in h if x[2] is not None), default=0.0))


@factor("crossover", "midseason")
def cross_division(c):
    """Share of players who recently played on a tracked team in another division."""
    return _per_player(c, lambda h: any(x[0] != c.division for x in h))


@factor("crossover", "midseason")
def cross_division_quality(c):
    """Average best rating of players' recent teams in other divisions."""
    return _per_player(
        c, lambda h: max((x[2] for x in h if x[0] != c.division and x[2] is not None), default=0.0)
    )


def _semipro(c, years_back):
    """Share of players on a semi-pro (UFA, PUL or WUL) roster in the latest `years_back`
    seasons. The leagues play between March and August: over by club Nationals, unfinished at
    college Nationals."""
    pro = getattr(c.store, "semipro", None)
    if not pro:
        return {}
    last = c.season - 1 if c.division.startswith("college") else c.season
    return {
        t: float(np.mean([any((p, last - k) in pro for k in range(years_back)) for p in r]))
        for t in c.teams
        if (r := c.store.roster.get(t))
    }


@factor("crossover", "midseason")
def semipro_share(c):
    """Share of players on a semi-pro roster in the latest season."""
    return _semipro(c, 1)


@factor("crossover", "midseason")
def semipro_experience(c):
    """Share of players on a semi-pro roster in any of the latest three seasons."""
    return _semipro(c, 3)


def matrix(ctx, names=None, ref=None):
    """teams x factors, z-scored within the field; missing -> 0 (field average).
    `ref`: teams defining mean and spread, when ctx.teams is a wider candidate list."""
    names = names or list(FACTORS)
    x = pd.DataFrame(
        {n: pd.Series(FACTORS[n]["fn"](ctx), dtype=float) for n in names}, index=ctx.teams
    )
    base = x if ref is None else x.loc[list(ref)]
    z = (x - base.mean()) / base.std(ddof=0).replace(0, np.nan)
    return z.fillna(0.0).clip(-4, 4)
