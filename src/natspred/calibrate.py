"""Fits the simulator's two noise constants on past seasons: `natspred calibrate`."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import backtest as bt
from .config import DIVISIONS
from .features import CUTOFFS
from .forecast import FIELD
from .report import model_sets

ENTRY = (0.05, 0.08, 0.11, 0.14, 0.18, 0.23, 0.3)
SPREAD = (0.0, 0.25, 0.5, 0.75, 1.0, 1.4)


def _entry(division):
    """Log loss of 'does this top-60 team reach Nationals' per cutoff and noise level."""
    store, rows = bt.load_store(), []
    rng = np.random.default_rng(0)
    seasons = store.nationals.query("division == @division and season >= 2016").season.unique()
    for season in seasons:
        for cutoff in CUTOFFS:
            ctx, _ = bt.context(store, division, season, cutoff)
            went = set(ctx.teams)
            ids = store.teams[
                (store.teams.division == division) & (store.teams.season == season)
            ].team
            r = pd.Series(ctx.rating).reindex(ids).dropna().nlargest(60)
            y = np.array([t in went for t in r.index])
            z = rng.standard_normal((2000, len(r)))
            for s in ENTRY:
                order = np.argsort(-(r.to_numpy() + s * z), axis=1)[:, : FIELD[division]]
                p = np.bincount(order.ravel(), minlength=len(r)) / len(z)
                p = p.clip(0.002, 0.998)
                rows.append(
                    (
                        cutoff,
                        s,
                        -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(),
                        (np.argsort(np.argsort(-r.to_numpy())) < FIELD[division])[y].mean(),
                    )
                )
    return rows


def run():
    with ProcessPoolExecutor(len(DIVISIONS)) as ex:
        rows = [r for part in ex.map(_entry, DIVISIONS) for r in part]
    e = pd.DataFrame(rows, columns=["cutoff", "noise", "loss", "caught"])
    print("Qualification log loss by noise (columns), lower is better")
    print(e.pivot_table(index="cutoff", columns="noise", values="loss").loc[list(CUTOFFS)].round(4))
    print("\nShare of the real field already inside the top 16/20 by rating")
    print(e.groupby("cutoff").caught.mean().loc[list(CUTOFFS)].round(3).to_string())

    games, teams = bt.dataset()
    store = bt.load_store()
    out = {}
    for cutoff in CUTOFFS:
        f = model_sets(cutoff, games)["all factors"]
        for s in SPREAD:
            t = bt.tournament_scores(games, teams, store, cutoff, f, spread=s, n=3000)
            out[(cutoff, s)] = -np.log(t.p_champion.clip(lower=1e-3)).mean()
    print("\nTitle log loss by strength uncertainty (columns)")
    print(pd.Series(out).unstack().loc[list(CUTOFFS)].round(3))
