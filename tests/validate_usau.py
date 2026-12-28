"""Compare our USAU algorithm with Ultiworld's published ratings (needs `fetch live`).
Run: uv run python tests/validate_usau.py [division ...]"""

import sys

import numpy as np
import pandas as pd
from lxml import html

from natspred import fetch, parse, ratings
from natspred.config import RAW


def check(division, season="2026"):
    base = RAW / "ultiworld" / season / division
    doc = html.fromstring(fetch.read(next((base / "events_index").glob("*.gz"))))
    n_events = 0
    weight = {}
    for tr in doc.iter("tr"):
        t = tr.findall("td")
        if len(t) >= 9:
            n_events += 1
            weight[parse._text(t[1])] = float(t[7].get("data-value"))
    games = []
    files = list((base / "events").glob("*.gz"))
    for f in files:
        for g in parse.event_page(fetch.read(f)):
            hit = [v for k, v in weight.items() if g["event"].startswith(k)]
            games.append(
                {**g, "team": g["team_token"], "opp": g["opp_token"], "w": max(hit, default=1)}
            )
    g = pd.DataFrame(games).dropna(subset=["team", "opp"])
    g = g[g.score + g.opp_score > 0].reset_index(drop=True)
    r = ratings.usau(g, g.w)
    pub = pd.DataFrame(parse.rankings(fetch.read(next((base / "index").glob("*.gz")))))
    pub["ours"] = pub.token.map(r)
    m = pub.dropna(subset=["ours"])
    d = m.ours - m.rating
    d -= d.median()
    top = d.loc[m.index[:50]]
    print(
        f"{division}: {len(files)}/{n_events} events, {len(g)} games, {len(m)}/{len(pub)} teams; "
        f"spearman {m.ours.corr(m.rating, method='spearman'):.4f}; "
        f"|diff| median {np.abs(d).median():.1f}, top-50 max {np.abs(top).max():.1f}"
    )


if __name__ == "__main__":
    for d in sys.argv[1:] or ["college_men"]:
        check(d)
