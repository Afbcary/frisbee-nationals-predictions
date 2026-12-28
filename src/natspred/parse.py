"""HTML -> plain records. Handles the 2017-2025 and the 2026 page layouts."""

import re
from datetime import datetime
from urllib.parse import unquote

from lxml import html

TEAM_HREF = re.compile(
    r"^/usau/(?:club|college)/(?:men|women|mixed)/(?!region/|conference/|events)(.+)$"
)
SCORE = re.compile(r"(\d+)\s*-\s*(\d+)")


def _text(el):
    return re.sub(r"\s+", " ", el.text_content()).strip()


def token_from_href(href):
    m = TEAM_HREF.match(href or "")
    return unquote(m[1]) if m else None


def clean_name(name):
    return re.sub(r"\s+", " ", name.replace("*", "")).strip()


def _num(cell):
    v = cell.get("data-value")
    try:
        return float(v if v is not None else _text(cell))
    except ValueError:
        return None


def rankings(page):
    """Rows of a division's rankings table, best first."""
    doc = html.fromstring(page)
    out = []
    for tr in doc.iter("tr"):
        tds = tr.findall("td")
        if len(tds) < 8:
            continue
        for i, td in enumerate(tds):
            a = next((a for a in td.iter("a") if token_from_href(a.get("href"))), None)
            if a is not None:
                break
        else:
            continue
        if i + 5 >= len(tds) or not re.match(r"\d+-\d+", _text(tds[i + 1])):
            continue
        w, l = map(int, re.match(r"(\d+)-(\d+)", _text(tds[i + 1])).groups())
        out.append(
            {
                "token": token_from_href(a.get("href")),
                "team": clean_name(_text(a)),
                "wins": w,
                "losses": l,
                "rating": _num(tds[i + 2]),
                "region": re.sub(r"\s*\(\d+\)$", "", _text(tds[i + 4])),
                "section": re.sub(r"\s*\(\d+\)$", "", _text(tds[i + 5])),
            }
        )
    out = [r for r in out if r["rating"] is not None]
    return sorted(out, key=lambda r: -r["rating"])


def _date(value):
    for f in ("%Y-%m-%d", "%m-%d-%Y"):
        try:
            return datetime.strptime(value.strip(), f).date()
        except ValueError:
            pass
    return None


def team_page(page):
    """(team name, [game dicts]) from a team's game log."""
    doc = html.fromstring(page)
    m = re.search(r"#\s*(?:\d+|-)\s+(.+?)\s+\((\d+)-(\d+)\)", _text(doc))
    name = clean_name(m[1]) if m else None
    games = []
    for tr in doc.iter("tr"):
        tds = tr.findall("td")
        if len(tds) < 7:
            continue
        a = next((a for a in tds[1].iter("a") if token_from_href(a.get("href"))), None)
        res = re.search(r"(Win|Loss|Tie)\s+(\d+)\s*-\s*(\d+)", _text(tds[2]))
        when = next((d for td in tds[5:] if (d := _date(td.get("data-value") or ""))), None)
        if not res or not when:
            continue
        games.append(
            {
                "opp_token": token_from_href(a.get("href")) if a is not None else None,
                "opp": clean_name(_text(tds[1])),
                "score": int(res[2]),
                "opp_score": int(res[3]),
                "date": when,
                "event": _text(tds[-1]),
            }
        )
    return name, games


def event_page(page):
    """[game dicts] from a 2026-layout event page."""
    doc = html.fromstring(page)
    h1 = doc.find(".//h1")
    title = doc.findtext(".//title") or ""
    event = _text(h1) if h1 is not None else title.split("|")[0].strip()
    games = []
    for tr in doc.iter("tr"):
        tds = tr.findall("td")
        if len(tds) < 4 or not (when := _date(tds[0].get("data-value") or "")):
            continue
        s = SCORE.search(_text(tds[2]))
        ends = [next((x for x in tds[i].iter("a")), None) for i in (1, 3)]
        if not s:
            continue
        rec = {"date": when, "event": event, "score": int(s[1]), "opp_score": int(s[2])}
        for key, td, a in (("team", tds[1], ends[0]), ("opp", tds[3], ends[1])):
            rec[key] = clean_name(_text(td))
            rec[key + "_token"] = token_from_href(a.get("href")) if a is not None else None
        games.append(rec)
    return games
