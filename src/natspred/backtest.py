"""Forward-chaining backtests: every Nationals is predicted by a model trained only on
earlier years, from information available at the cutoff."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import DIVISIONS, PROCESSED
from .features import CUTOFFS, FACTORS, Context, Store, available, matrix
from .model import fit, log_loss, simulate

FIRST_TEST = 2017
BASELINE = ["usau_rating"]
# Only about 30 of 53 games recovered: fine for scoring games, not for scoring finishes.
PARTIAL = {("club_men", 2019), ("club_mixed", 2019)}


def load_store():
    g = pd.read_parquet(PROCESSED / "games.parquet")
    s = Store(
        g,
        pd.read_parquet(PROCESSED / "nationals.parquet"),
        pd.read_parquet(PROCESSED / "events.parquet"),
        pd.read_parquet(PROCESSED / "teams.parquet"),
        pd.read_parquet(PROCESSED / "rosters.parquet"),
    )
    pro = pd.read_parquet(PROCESSED / "semipro.parquet")
    s.semipro = set(zip(pro.player, pro.season))
    return s


def context(store, division, season, cutoff):
    """Context for a completed Nationals at a named cutoff."""
    g = store.by_season[(division, season)]
    n = g[g.nationals]
    start = n.date.min()
    ev = store.events.set_index("event_id").loc[n.event_id.iloc[0]]
    days = CUTOFFS[cutoff]
    f = store.nationals
    teams = list(f[(f.division == division) & (f.season == season)].team)
    when = None if days is None else start - pd.Timedelta(days=days)
    return Context(store, division, season, when, teams, ev.state), n


def _one_division(division):
    store = load_store()
    out = []
    for season in sorted(store.nationals.query("division == @division").season.unique()):
        for cutoff in CUTOFFS:
            ctx, n = context(store, division, season, cutoff)
            names = available(cutoff)
            X = matrix(ctx, names)
            D = X.loc[n.team].to_numpy() - X.loc[n.opp].to_numpy()
            games = pd.DataFrame(D, columns=names)
            games["y"] = (n.score.to_numpy() > n.opp_score.to_numpy()).astype(float)
            games.insert(0, "cutoff", cutoff)
            teams = X.reset_index(names="team").assign(cutoff=cutoff)
            for df in (games, teams):
                df["division"], df["season"] = division, season
            out.append((games, teams))
    return pd.concat([a for a, _ in out]), pd.concat([b for _, b in out])


def dataset(refresh=False):
    a, b = PROCESSED / "ds_games.parquet", PROCESSED / "ds_teams.parquet"
    if refresh or not a.exists():
        with ProcessPoolExecutor(min(len(DIVISIONS), max(1, (os.cpu_count() or 2) - 1))) as ex:
            parts = list(ex.map(_one_division, DIVISIONS))
        pd.concat([p[0] for p in parts], ignore_index=True).to_parquet(a)
        pd.concat([p[1] for p in parts], ignore_index=True).to_parquet(b)
    return pd.read_parquet(a), pd.read_parquet(b)


def predict(games, names, l2=10.0, first=FIRST_TEST):
    """Out-of-sample logits per game, plus the weights used for each test year."""
    z = pd.Series(np.nan, index=games.index)
    weights = {}
    X, y = games[names].to_numpy(), games.y.to_numpy()
    for season in sorted(games.season.unique()):
        if season < first:
            continue
        tr, te = (games.season < season).to_numpy(), (games.season == season).to_numpy()
        weights[season] = fit(X[tr], y[tr], l2)
        z[te] = X[te] @ weights[season]
    return z, weights


def score(games, names, l2=10.0):
    z, _ = predict(games, names, l2)
    ok = z.notna()
    return pd.Series(log_loss(z[ok], games.y[ok]), index=games.index[ok])


def compare(games, loss_a, loss_b, n=2000, seed=0):
    """Mean improvement of b over a (positive = b better) with a 90% interval from
    resampling whole tournaments, since games within one are not independent."""
    d = (loss_a - loss_b).groupby([games.division, games.season]).agg(["sum", "size"])
    d = d[d["size"] > 0].to_numpy()
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(d), (n, len(d)))
    boot = d[i, 0].sum(1) / d[i, 1].sum(1)
    return d[:, 0].sum() / d[:, 1].sum(), *np.quantile(boot, [0.05, 0.95])


def factor_table(games, cutoff, base):
    """Every factor alone, and added to `base`. Units: millinats of log loss per game."""
    g = games[games.cutoff == cutoff].reset_index(drop=True)
    coin = pd.Series(np.log(2), index=g.index)[g.season >= FIRST_TEST]
    b = score(g, base)
    rows = []
    for f in available(cutoff):
        if not g[f].abs().sum():
            continue  # no data for this factor
        alone = compare(g, coin, score(g, [f]))
        add = (np.nan,) * 3 if f in base else compare(g, b, score(g, base + [f]))
        w = fit(g[base + [f]].to_numpy() if f not in base else g[[f]].to_numpy(), g.y.to_numpy())
        rows.append(
            [f, FACTORS[f]["group"], *(1000 * v for v in alone), *(1000 * v for v in add), w[-1]]
        )
    cols = [
        "factor",
        "group",
        "alone",
        "alone_lo",
        "alone_hi",
        "adds",
        "adds_lo",
        "adds_hi",
        "weight",
    ]
    return pd.DataFrame(rows, columns=cols).sort_values("alone", ascending=False)


def tournament_scores(games, teams, store, cutoff, names, l2=10.0, spread=0.5, n=4000):
    """Per tournament: title probability given to the champion, and rank correlation between
    predicted strength and finish."""
    g = games[games.cutoff == cutoff].reset_index(drop=True)
    _, weights = predict(g, names, l2)
    fin = store.nationals.set_index("team")
    rows = []
    for (div, season), t in teams[teams.cutoff == cutoff].groupby(["division", "season"]):
        if season not in weights or (div, season) in PARTIAL:
            continue
        s = t[names].to_numpy() @ weights[season]
        f = fin.loc[t.team, "finish"].to_numpy()
        p = simulate(s, n=n, spread=spread)[:, 3]
        champ = int(np.argmin(f))
        rows.append(
            {
                "division": div,
                "season": season,
                "champion": fin.loc[t.team.iloc[champ], "name"],
                "p_champion": p[champ],
                "champ_rank": int((s > s[champ]).sum()) + 1,
                "favourite": fin.loc[t.team.iloc[int(np.argmax(p))], "name"],
                "p_favourite": p.max(),
                "field": len(t),
                "spearman": pd.Series(-s).corr(pd.Series(f), method="spearman")
                if np.ptp(s)
                else 0.0,
            }
        )
    return pd.DataFrame(rows)
