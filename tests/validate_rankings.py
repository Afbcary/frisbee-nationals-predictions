"""Compare our USAU algorithm with usau-rankings.fly.dev in every season (needs `fetch rankings`).
The two were written separately and may take different games, so expect close, not equal.
Run: uv run python tests/validate_rankings.py"""

import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from natspred import ratings
from natspred.backtest import context, load_store
from natspred.build import norm_name
from natspred.config import DIVISIONS, RAW
from natspred.fetch import read


def check(division):
    store = load_store()
    data = json.loads(read(max((RAW / "rankings").glob(f"{division}_*.gz"))))["data"]
    college, out = division.startswith("college"), {}
    for season in store.nationals.query("division == @division").season.unique():
        rows = [r for r in data.get(f"s{season}") or [] if r["eligible"]]
        names = [r["team"]["name"] for r in rows]
        keys = [norm_name(n.split("(")[0] if college else n) for n in names]
        theirs = dict(zip(keys, (r["rating"] for r in rows)))
        ours = ratings.usau(context(store, division, season, "regular")[0].games)
        x = pd.DataFrame(
            [(r, theirs.get(norm_name(store.where[t][2]))) for t, r in ours.items()],
            dtype=float,
        ).dropna()
        out[season] = x[0].corr(x[1], method="spearman") if len(x) > 20 else None
    return pd.Series(out, name=division)


if __name__ == "__main__":
    with ProcessPoolExecutor(len(DIVISIONS)) as ex:
        print(pd.concat(ex.map(check, DIVISIONS), axis=1).sort_index().round(3).to_string())
