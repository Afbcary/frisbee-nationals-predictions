"""One-off: rebuild Club Nationals 2019, which UltiRZR lacks, from archived
frisbee-rankings.com team pages captured after the event. Writes
data/manual/club_nationals_2019.csv. Every game is in both teams' logs, so scores are
cross-checked wherever both pages were archived."""

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, unquote

import pandas as pd

from natspred import fetch, parse
from natspred.config import MANUAL, RAW

fetch.THROTTLES["web.archive.org"] = fetch.Throttle(4.0)  # it refuses above ~15 a minute
BASE = RAW / "wayback2019"
SITE = "frisbee-rankings.com/usau/club"


def archived(url, ts, dest):
    fetch.get(f"https://web.archive.org/web/{ts}id_/{url}", dest)
    return fetch.read(dest) if dest.exists() else None


CHAMPIONS = {"club_men": "Sockeye", "club_women": "Brute Squad", "club_mixed": "AMP"}


def label_rounds(x):
    """Logs have no round names, but the bracket can be walked back from the champion: the
    final was their last game, the semifinals the finalists' previous games, and so on.
    `x` keeps each team page's order, which is chronological."""
    out = {}
    for div, champ in CHAMPIONS.items():
        own = {}
        for r in x[x.division == div].itertuples():
            own.setdefault(r.team, []).append((r.opp, r.score > r.opp_score, str(r.date)))
        alive = [(champ, len(own.get(champ, [])))]
        for stage in ("Final", "Semifinals", "Quarterfinals"):
            nxt = []
            for t, n in alive:
                if t not in own or n < 1:
                    print("cannot trace", div, stage, t)
                    continue
                opp, won, date = own[t][n - 1]
                if not won:
                    print("unexpected loss", div, stage, t, opp)
                    continue
                out[(div, frozenset((t, opp)), date)] = stage
                nxt.append((t, n - 1))
                if opp in own:  # their position just before losing this game
                    k = max(i for i, g in enumerate(own[opp]) if g[0] == t and g[2] == date)
                    nxt.append((opp, k))
                else:
                    print("no page for", div, stage, opp)
            alive = nxt
    return out


def main():
    pages, logs = [], []
    for div in ("men", "women", "mixed"):
        cdx = BASE / f"cdx_{div}.gz"
        fetch.get(
            f"https://web.archive.org/cdx/search/cdx?url={SITE}/{div}*&output=txt"
            "&fl=timestamp,original&filter=statuscode:200&from=20191028&to=20200531",
            cdx,
        )
        index, team = {}, {}
        for line in fetch.read(cdx).splitlines():
            ts, url = line.split(" ", 1)
            m = re.search(rf"/usau/club/{div}/?([^?]*)$", url)
            if m and not m[1]:
                index[ts] = url
            elif m and unquote(m[1]).endswith("="):
                team[unquote(m[1])] = (ts, url)
        ts = min(index)
        rows = parse.rankings(archived(index[ts], ts, BASE / f"index_{div}.gz"))
        want = [r for r in rows[:40] if r["token"] in team]
        print(div, "index", ts, "archived", len(want), "of top 40", flush=True)
        pages += [(div, r, *team[r["token"]]) for r in want]

    def one(p):
        div, r, ts, url = p
        name = quote(r["team"], safe="")
        return p, archived(url, ts, BASE / "teams" / f"{div}_{name}.gz")

    with ThreadPoolExecutor(2) as ex:
        for (div, r, *_), page in ex.map(one, pages):
            if page is None:
                continue
            for g in parse.team_page(page)[1]:
                if g["date"].isoformat() >= "2019-10-20" and "National" in g["event"]:
                    logs.append(
                        {
                            "division": f"club_{div}",
                            "date": g["date"],
                            "team": r["team"],
                            "score": g["score"],
                            "opp": g["opp"],
                            "opp_score": g["opp_score"],
                            "event": g["event"],
                        }
                    )
    if not logs:
        sys.exit("no Nationals games found")
    x = pd.DataFrame(logs)
    x.to_csv(BASE / "logs.csv", index=False)
    rounds = label_rounds(x)
    flip = x.team > x.opp
    x.loc[flip, ["team", "score", "opp", "opp_score"]] = x.loc[
        flip, ["opp", "opp_score", "team", "score"]
    ].to_numpy()
    n = x.groupby(["division", "date", "team", "opp", "score", "opp_score"], sort=False).size()
    g = n.rename("logs").reset_index()
    print(g.groupby("division").agg(games=("logs", "size"), both=("logs", lambda s: (s > 1).sum())))
    g["stage"] = [
        rounds.get((d, frozenset((a, b)), str(t)), "")
        for d, a, b, t in zip(g.division, g.team, g.opp, g.date)
    ]
    print(g[g.stage != ""].to_string())
    g.to_csv(MANUAL / "club_nationals_2019.csv", index=False)


if __name__ == "__main__":
    main()
