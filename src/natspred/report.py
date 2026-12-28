"""Turns backtests into reports/."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import backtest as bt
from .config import REPORTS
from .features import CUTOFFS, available

# Compact set picked after seeing the first backtests, so its scores are slightly flattering;
# "all factors" involves no picking.
CORE = ["usau_rating", "prior_blend", "nationals_pedigree", "nationals_seed"]


def by_division(games):
    """Gain over a coin flip (millinats per game) for each division."""
    rows = []
    for cutoff in CUTOFFS:
        g = games[games.cutoff == cutoff].reset_index(drop=True)
        for name, f in model_sets(cutoff, games).items():
            gain = 1000 * (np.log(2) - bt.score(g, f))
            rows.append({"cutoff": cutoff, "model": name, **gain.groupby(g.division).mean()})
    return pd.DataFrame(rows)


def model_sets(cutoff, games):
    g = games[games.cutoff == cutoff]
    usable = [f for f in available(cutoff) if g[f].abs().sum() > 0]
    sets = {
        "last season only": ["last_season_rating"],
        "prior blend": ["prior_blend"],
        "USAU rating": ["usau_rating"],
        "Nationals seed": ["nationals_seed"],
        "margin rating": ["margin_rating"],
        "core": [f for f in CORE if f in usable],
        "all factors": usable,
    }
    return {k: v for k, v in sets.items() if set(v) <= set(usable)}


def models(games, teams, store, cutoffs=CUTOFFS):
    rows, detail = [], []
    for cutoff in cutoffs:
        g = games[games.cutoff == cutoff].reset_index(drop=True)
        coin = pd.Series(np.log(2), index=g.index)[g.season >= bt.FIRST_TEST]
        for name, f in model_sets(cutoff, games).items():
            z, _ = bt.predict(g, f)
            ok = z.notna()
            gain = bt.compare(g, coin, bt.score(g, f))
            t = bt.tournament_scores(games, teams, store, cutoff, f)
            rows.append(
                {
                    "cutoff": cutoff,
                    "model": name,
                    "games": int(ok.sum()),
                    "accuracy": ((z[ok] > 0) == (g.y[ok] > 0.5)).mean(),
                    "log_loss": np.log(2) - gain[0],
                    "gain": 1000 * gain[0],
                    "gain_lo": 1000 * gain[1],
                    "gain_hi": 1000 * gain[2],
                    "title_log_loss": -np.log(t.p_champion.clip(lower=1e-3)).mean(),
                    "favourite_won": (t.champ_rank == 1).mean(),
                    "champion_in_top3": (t.champ_rank <= 3).mean(),
                    "finish_corr": t.spearman.mean(),
                }
            )
            detail.append(t.assign(cutoff=cutoff, model=name))
    return pd.DataFrame(rows), pd.concat(detail, ignore_index=True)


def _models_at(cutoff):
    return models(*bt.dataset(), bt.load_store(), [cutoff])


def _factors_at(cutoff, base):
    """Factor table against `base`, or against the core model if None."""
    games, _ = bt.dataset()
    return bt.factor_table(games, cutoff, base or model_sets(cutoff, games)["core"])


def study(base):
    REPORTS.mkdir(exist_ok=True)
    games, _ = bt.dataset()
    bases = {c: [f for f in base if f in available(c)] or ["prior_blend"] for c in CUTOFFS}
    with ProcessPoolExecutor(min(6, max(1, (os.cpu_count() or 2) - 1))) as ex:
        ms = [ex.submit(_models_at, c) for c in CUTOFFS]
        tables = {c: (ex.submit(_factors_at, c, bases[c]), ex.submit(_factors_at, c, None))
                  for c in CUTOFFS}  # fmt: skip
        ms = [f.result() for f in ms]
        tables = {c: (t.result(), k.result()) for c, (t, k) in tables.items()}
    m = pd.concat([r for r, _ in ms], ignore_index=True)
    detail = pd.concat([d for _, d in ms], ignore_index=True)
    m.round(4).to_csv(REPORTS / "models.csv", index=False)
    detail.round(4).to_csv(REPORTS / "tournaments.csv", index=False)
    print(m.round(3).to_string(index=False))
    d = by_division(games)
    d.round(2).to_csv(REPORTS / "models_by_division.csv", index=False)
    print("\nGain over a coin flip by division (millinats per game)")
    print(d.round(0).to_string(index=False))
    for cutoff in CUTOFFS:
        t, c = tables[cutoff]
        c = c.set_index("factor")
        for col in ("adds", "adds_lo", "adds_hi"):
            t[col.replace("adds", "core")] = t.factor.map(c[col])
        t.round(3).to_csv(REPORTS / f"factors_{cutoff}.csv", index=False)
        print(f"\n== {cutoff}: factors alone, and added to {bases[cutoff]} (millinats per game)")
        print(t.round(1).to_string(index=False))
