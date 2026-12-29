"""Polite, cached, resumable downloads.

  * ultirzr.app public API: every USAU event (pools, brackets, scores) since 2014 and rosters.
    Documented limit 100 requests/minute; we stay at 60.
  * projectedrankings.ultiworld.com: current season, used to validate our USAU algorithm.
  * usau-rankings.fly.dev GraphQL API: season stats per player, and ratings since 2014.
  * Semi-pro rosters: the UFA API, the PUL Stats Hub API and the WUL website's data files.

Not fetched: play.usaultimate.org, ultihub.app and westernultimateleague.shinyapps.io, whose
robots.txt excludes AI agents or all robots, and thelayout.app, which blocks automated
visitors. See data/manual/README.md.
"""

import gzip
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from urllib.parse import unquote

from .config import DIVISIONS, RAW

UA = "natspred/0.1 (personal research; low volume)"
UW = "https://projectedrankings.ultiworld.com"
RZR = "https://www.ultirzr.app/api/v1"
UFA = "https://www.backend.ufastats.com/api/v1"  # docs: https://www.docs.ufastats.com
RANK = "https://usau-rankings.fly.dev/api/graphql"  # schema explorer: usau-rankings.fly.dev/api
PUL = "https://pul-stats-hub.pages.dev/api/v1"  # docs: https://pul-stats-hub.pages.dev/api
WUL = "https://westernultimateleague.com/cdn/shop/files"
FIRST_YEAR = 2014
FIRST_WOMEN = 2023  # first season with players for both the PUL and the WUL


class Throttle:
    """Spaces request starts; a 429/503 pauses every worker."""

    def __init__(self, interval):
        self.interval, self.next, self.lock = interval, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.interval
        time.sleep(max(0.0, start - now))

    def penalise(self, seconds):
        with self.lock:
            self.next = max(self.next, time.monotonic() + seconds)


THROTTLES = {
    "www.ultirzr.app": Throttle(1.0),
    "projectedrankings.ultiworld.com": Throttle(1.0),
    "www.backend.ufastats.com": Throttle(2.0),
    "usau-rankings.fly.dev": Throttle(0.5),
    "pul-stats-hub.pages.dev": Throttle(1.0),
    "westernultimateleague.com": Throttle(1.0),
}


def get(url: str, dest, tries=4) -> bool:
    if dest.exists():
        return True
    throttle = THROTTLES[url.split("/")[2]]  # KeyError on purpose for unlisted hosts
    for attempt in range(tries):
        throttle.wait()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                body = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(body))
            tmp.replace(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (404, 403):
                break
            throttle.penalise(60 if e.code == 429 else 10 * (attempt + 1))
        except OSError:
            throttle.penalise(10 * (attempt + 1))
    print("FAILED", url, flush=True)
    return False


def read(path) -> str:
    return gzip.decompress(path.read_bytes()).decode("utf8", "replace")


def _many(jobs, workers=3):
    jobs = [(u, d) for u, d in jobs if not d.exists()]
    print(f"{len(jobs)} pages to download", flush=True)
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for ok in ex.map(lambda j: get(*j), jobs):
            done += ok
            if done % 100 == 0 and ok:
                print(f"  {done}/{len(jobs)}", flush=True)
    return done


def fetch_events(first=FIRST_YEAR, last=None, refresh_current=False):
    """All events, 20 per page, oldest first so finished pages never change."""
    last = last or date.today().year
    base = RAW / "rizr" / "events"
    if refresh_current:
        for f in base.glob(f"{last}_*.gz"):
            f.unlink()

    def job(year, page):
        q = urllib.parse.urlencode({"year": year, "sortStartDate": "asc", "page": page})
        return f"{RZR}/events/search?{q}", base / f"{year}_{page:03d}.gz"

    years = range(first, last + 1)
    _many([job(y, 1) for y in years])
    _many(
        [
            job(y, p)
            for y in years
            if job(y, 1)[1].exists()
            for p in range(2, json.loads(read(job(y, 1)[1]))["pages"] + 1)
        ]
    )


def team_file(team_id):
    return RAW / "rizr" / "teams" / f"{int(team_id)}.gz"


def fetch_teams(team_ids):
    _many([(f"{RZR}/teams/{int(t)}?include=roster", team_file(t)) for t in team_ids if t < 10**10])


def fetch_rosters(top=40):
    """Nationals teams, their two previous seasons, then the top teams of every division."""
    import pandas as pd

    from .config import PROCESSED, usau_id
    from .ratings import margin

    want = [usau_id(t) for t in pd.read_parquet(PROCESSED / "nationals.parquet").team]
    fetch_teams(want)
    for _ in range(2):
        prev = [
            json.loads(read(team_file(t)))["team"].get("PreviousSeasonTeamId")
            for t in want
            if team_file(t).exists()
        ]
        want = [int(p) for p in prev if p]
        fetch_teams(want)
    games = pd.read_parquet(PROCESSED / "games.parquet")
    strong = []
    for _, g in games.groupby(["season", "division"]):
        r = margin(g)
        strong += [usau_id(t) for t in sorted(r, key=r.get, reverse=True)[:top]]
    fetch_teams(strong)


def fetch_ufa(first=2012, last=None):
    """Semi-pro rosters from the documented UFA API: two requests per season."""
    base = RAW / "ufa"
    _many(
        [
            (f"{UFA}/{kind}?years={y}", base / f"{kind}_{y}.gz")
            for y in range(first, (last or date.today().year) + 1)
            for kind in ("players", "teams")
        ],
        workers=1,
    )


def fetch_women(first=FIRST_WOMEN, last=None):
    """Players in the PUL and WUL, the women's semi-pro leagues, two requests per season."""
    base, last = RAW / "women", last or date.today().year
    jobs = [(f"{PUL}/teams.json", base / "pul_teams.gz")]
    for y in range(first, last + 1):
        jobs += [
            (f"{PUL}/{y}/roster.json", base / f"pul_{y}.gz"),
            (f"{WUL}/wul-stats-{y}.json", base / f"wul_{y}.gz"),
        ]
    _many(jobs, workers=2)


def _graphql(query, dest):
    return get(f"{RANK}?{urllib.parse.urlencode({'query': query})}", dest)


def fetch_production(first=FIRST_YEAR, last=None, refresh_current=False):
    """Goals, assists and blocks per player for every team, 100 teams per request."""
    last = last or date.today().year
    base = RAW / "rankings" / "teams"
    if refresh_current:
        for f in base.glob(f"*_{last}_*.gz"):
            f.unlink()

    def season(job):
        d, y = job
        level, group = d.split("_")
        after, page = "", 1
        while True:
            dest = base / f"{d}_{y}_{page:02d}.gz"
            where = f'level:"{level.title()}",division:"{group.title()}",season:"{y}"'
            ok = _graphql(
                f"{{teams(first:100{after},filter:{{{where}}}){{pageInfo{{hasNextPage endCursor}}"
                "nodes{name roster{name goals assists blocks}}}}",
                dest,
            )
            info = ok and (json.loads(read(dest)).get("data") or {}).get("teams")
            if not info:
                print("FAILED", d, y, page, flush=True)
                return False
            if not info["pageInfo"]["hasNextPage"]:
                return True
            after, page = f',after:"{info["pageInfo"]["endCursor"]}"', page + 1

    with ThreadPoolExecutor(3) as ex:
        jobs = [(d, y) for d in DIVISIONS for y in range(first, last + 1)]
        print(f"{sum(ex.map(season, jobs))}/{len(jobs)} division-seasons", flush=True)


def fetch_rankings(first=FIRST_YEAR, last=None):
    """The rankings API's ratings from games before the postseason, all seasons at once."""
    stamp = date.today().strftime("%Y%m%d")
    last = last or date.today().year + 1  # college seasons carry next year's number by fall
    for d in DIVISIONS:
        level, group = d.split("_")
        name = ("D-I " if level == "college" else "") + group.title()
        where = f'level:"{level.title()}",division:"{name}",variant:OFFICIAL'
        parts = [
            f's{y}:rankings(filter:{{{where},season:"{y}"}}){{rank rating eligible team{{name}}}}'
            for y in range(first, last + 1)
        ]
        _graphql("{" + " ".join(parts) + "}", RAW / "rankings" / f"{d}_{stamp}.gz")


def fetch_live(season=None):
    """Current season from Ultiworld: rankings plus every event page (complete results)."""
    season = season or date.today().year
    stamp = date.today().strftime("%Y%m%d")
    for d in DIVISIONS:
        path = "/usau/" + d.replace("_", "/")
        base = RAW / "ultiworld" / str(season) / d
        get(UW + path, base / "index" / f"{stamp}.gz")
        ev = base / "events_index" / f"{stamp}.gz"
        get(f"{UW}{path}/events", ev)
        links = sorted(set(re.findall(rf'href="({path}/events/[^"?]+)"', read(ev))))
        _many(
            [
                (
                    UW + u,
                    base / "events" / (re.sub(r"[^\w-]", "_", unquote(u.split("/")[-1])) + ".gz"),
                )
                for u in links
            ],
            workers=2,
        )
