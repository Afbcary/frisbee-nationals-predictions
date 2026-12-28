"""One-off: replace the men's and mixed rows of data/manual/club_nationals_2019.csv, which
import_club_nationals_2019.py could only partly rebuild, with the full schedules from USAU
event pages saved by hand in a browser. Run it after that script. The replaced rows are
compared with the new ones first, since they come from a separate source."""

import re

import pandas as pd
from lxml import html

from natspred.config import MANUAL

PAGES = {"club_men": "mens_club_2019.html", "club_mixed": "mixed_club_2019.html"}
COLS = ["division", "date", "team", "opp", "score", "opp_score", "logs", "stage", "bracket"]
COLS += ["seed", "opp_seed"]


def text(node, kind):
    return " ".join(node.xpath(f"string(.//*[@data-type='{kind}'])").split())


def games(path):
    parser = html.HTMLParser(encoding="utf-8")
    doc = html.fromstring(path.read_bytes(), parser=parser)
    for t in doc.xpath("//table[contains(@class,'scores_table')]"):
        title = " ".join(t.xpath("string(.//thead)").split())
        title = title.replace(" Schedule & Scores", "")
        for g in t.xpath(".//tr[@data-game]"):
            month, day = text(g, "game-date").split()[1].split("/")
            yield g, f"2019-{int(month):02}-{int(day):02}", title, title, text(g, "game-status")
    for g in doc.xpath("//div[contains(concat(' ',@class,' '),' bracket_game ')]"):
        stage = g.xpath("string(preceding-sibling::h4[contains(@class,'col_title')][1])").strip()
        bracket = g.xpath("string(preceding::h3[contains(@class,'slide_trigger')][1])")
        day = g.xpath("string(.//span[@class='date'])").split()[0]
        date = pd.to_datetime(day, format="%m/%d/%Y").date().isoformat()
        status = g.xpath("string(.//span[@class='game-status'])")
        yield g, date, stage, " ".join(bracket.split()), status


def rows(div, path):
    for g, date, stage, bracket, status in games(path):
        (team, seed), (opp, opp_seed) = (
            re.fullmatch(r"(.+?) \((\d+)\)", text(g, f"game-team-{s}")).groups()
            for s in ("home", "away")
        )
        if status.strip() != "Final":
            raise ValueError(f"unfinished game: {team} v {opp}: {status!r}")
        score, opp_score = (int(text(g, f"game-score-{s}")) for s in ("home", "away"))
        r = (div, date, team, opp, score, opp_score, "", stage, bracket, int(seed), int(opp_seed))
        yield dict(zip(COLS, r))


def keys(x):
    return {
        (r.division, r.date, *sorted([(r.team, int(r.score)), (r.opp, int(r.opp_score))]))
        for r in x.itertuples()
    }


def main():
    path = MANUAL / "club_nationals_2019.csv"
    old = pd.read_csv(path, keep_default_na=False)
    new = pd.DataFrame([r for div, f in PAGES.items() for r in rows(div, MANUAL / f)])
    for div in PAGES:
        a, b = keys(old[old.division == div]), keys(new[new.division == div])
        n = new[new.division == div]
        seeds = set(zip(n.team, n.seed)) | set(zip(n.opp, n.opp_seed))
        assert len(seeds) == 16 and {s for _, s in seeds} == set(range(1, 17)), seeds
        print(f"{div}: {len(n)} games, {len(b)} distinct; {len(a & b)} of {len(a)} old rows agree")
        for k in sorted(a - b):
            print("  only in the old rows:", k)
    kept = old[~old.division.isin(PAGES)].reindex(columns=COLS, fill_value="")
    pd.concat([kept, new]).to_csv(path, index=False)


if __name__ == "__main__":
    main()
