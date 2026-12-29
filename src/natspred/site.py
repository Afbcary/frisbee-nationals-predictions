"""Writes site/: a static report on the method and the newest forecasts, from reports/."""

from datetime import date
from html import escape

import numpy as np
import pandas as pd

from . import backtest as bt
from . import compare
from .config import DIVISIONS, REPORTS, ROOT
from .features import CUTOFFS, FACTORS

SITE = ROOT / "site"
NAMES = {
    "college_men": "College men",
    "college_women": "College women",
    "club_men": "Club men",
    "club_women": "Club women",
    "club_mixed": "Club mixed",
}
PROJECTED = ["title", "final", "semis", "quarters", "field", "misses out"]
FINISH = {"1": "Won", "2": "Final", "3": "Semi", "5": "Quarter", "9": "Field", "-": "–"}
WHEN = {
    "preseason": "Before the season",
    "midseason": "85 days out",
    "regular": "45 days out",
    "eve": "Eve of Nationals",
}
LABELS = {
    "usau_rating": ("USAU rating", "USA Ultimate's own ranking algorithm"),
    "margin_rating": ("Score-margin rating", "Strength fitted to goal margins this season"),
    "recent_rating": ("Recent-form rating", "The same, with a 45-day half-life"),
    "win_only_rating": ("Win/loss rating", "Strength from results alone, ignoring score"),
    "prior_blend": ("Blended rating", "Score-margin rating pulled towards last season's"),
    "win_pct": ("Winning percentage", "Share of games won"),
    "schedule_strength": ("Schedule strength", "Average opponent rating"),
    "games_played": ("Games played", "Number of games so far"),
    "vs_elite": ("Results against elite teams", "Over- or under-performance against the top 20"),
    "close_games": ("Close-game record", "Win rate in one- and two-goal games"),
    "volatility": ("Volatility", "How much results vary around expectation"),
    "momentum": ("Momentum", "Recent form minus full-season form"),
    "regionals_form": ("Regionals form", "Over- or under-performance at Regionals"),
    "nationals_seed": ("Nationals seed", "The seed given by USA Ultimate"),
    "last_season_rating": ("Last season's rating", "Final rating, Nationals included"),
    "two_seasons_ago": ("Rating two seasons ago", "Final rating two seasons back"),
    "last_nationals_finish": ("Last Nationals finish", "Round reached the year before"),
    "nationals_pedigree": ("Recent Nationals finishes", "Three years, recent ones counting most"),
    "travel_distance": ("Travel distance", "Home state to host state"),
    "local_strength": ("Local strength", "The five best other teams in the home state"),
    "roster_size": ("Roster size", "Players on the roster"),
    "continuity": ("Roster continuity", "Share of players returning from last season"),
    "returning_production": (
        "Returning production",
        "Share of last season's goals, assists and blocks by players still on the team",
    ),
    "nationals_experience": ("Nationals experience", "Share who recently played at Nationals"),
    "player_pedigree": ("Player pedigree", "Strength of the players' recent teams"),
    "cross_division": ("Players in other divisions", "Share recently on a team in another one"),
    "cross_division_quality": ("Players' other-division teams", "How strong those teams were"),
    "semipro_share": ("Semi-pro players", "Share on a UFA, PUL or WUL roster in the latest season"),
    "semipro_experience": (
        "Semi-pro experience",
        "Share on a semi-pro roster in the last three seasons",
    ),
}


def label(f):
    return LABELS.get(f, (f.replace("_", " ").capitalize(), FACTORS[f]["doc"]))


def pct(p):
    if 0 < p < 0.005:
        return "&lt;1%"
    if 0.995 <= p < 1:
        return "&gt;99%"
    return f"{100 * p:.0f}%"


def signed(x):
    return "–" if pd.isna(x) else f"{x:+.1f}".replace("-", "−")


def longdate(d):
    return f"{d.day} {d:%B %Y}"


def table(head, rows, cls="", caption=""):
    """`head`: labels; a leading '#' marks a number column. Cells are already-escaped HTML."""
    num = [h.startswith("#") for h in head]
    th = "".join(
        f'<th scope="col"{" class=n" if n else ""}>{h.lstrip("#")}</th>' for h, n in zip(head, num)
    )
    body = "".join(
        "<tr>"
        + "".join(
            f'<th scope="row">{c}</th>' if i == 0 else f"<td{' class=n' if n else ''}>{c}</td>"
            for i, (c, n) in enumerate(zip(r, num))
        )
        + "</tr>"
        for r in rows
    )
    cap = f"<caption>{caption}</caption>" if caption else ""
    return (
        f'<div class="scroll" tabindex="0"><table class="{cls}">{cap}<thead><tr>{th}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def bar(p, top):
    return f'<i class="bar" style="width:{68 * p / top:.1f}%"></i><b>{pct(p)}</b>'


def latest_forecasts():
    out = {}
    for d in DIVISIONS:
        files = REPORTS.glob(f"forecast_{d}_*.csv")
        keyed = [(*f.stem.removeprefix(f"forecast_{d}_").split("_"), f) for f in files]
        season, asof, f = max(keyed, key=lambda k: (k[1], k[0]))
        out[d] = (int(season), date.fromisoformat(asof), pd.read_csv(f))
    return out


# --- predictions page ---------------------------------------------------------------------


def openness(forecasts):
    rows = []
    for d, (_, _, t) in forecasts.items():
        top = t.head(3)
        rest = max(0, 1 - top.title.sum())
        parts = [(escape(r.team), r.title) for r in top.itertuples()]
        parts.append(("everyone else", rest))
        seg = "".join(
            f'<i class="s{i}" style="flex-grow:{p:.4f}" tabindex="0" role="img" '
            f'aria-label="{n} {pct(p)}" data-v="{pct(p)}" data-l="{n}">{pct(p)}</i>'
            for i, (n, p) in enumerate(parts)
        )
        words = ", ".join(f"<b>{n}</b> {pct(p)}" for n, p in parts[:3])
        rows.append(
            f'<div class="open"><h3><a href="#{d}">{NAMES[d]}</a></h3><div class="seg">{seg}</div>'
            f"<p>{words}, everyone else {pct(rest)}</p></div>"
        )
    return "".join(rows)


def division(d, season, t, top, shown=8, more=24):
    head = ["Team"] + [str(season - k) for k in (3, 2, 1)]
    head += ["#Qualifies", "#Quarters", "#Semis", "#Final", "Wins title"]

    def row(r):
        past = [FINISH[x] for x in reversed(r.recent.split("/"))]
        past = [f"<em>{x}</em>" if x == "Won" else x for x in past]
        odds = [pct(x) for x in (r.qualify, r.quarterfinal, r.semifinal, r.final)]
        return [escape(r.team), *past, *odds, bar(r.title, top)]

    rows = [row(r) for r in t.head(more).itertuples()]
    return (
        f'<section id="{d}"><h2>{NAMES[d]}</h2>{_summary(t)}'
        f"{table(head, rows[:shown], 'odds')}"
        f"<details><summary>Next {len(rows) - shown} teams</summary>"
        f"{table(head, rows[shown:], 'odds')}</details></section>"
    )


def _summary(t):
    """One sentence built from the numbers, so it stays right when the forecast changes."""
    a, b = t.iloc[0], t.iloc[1]
    n = int((t.title.cumsum() < 0.8).sum()) + 1
    who = f"{escape(a.team)} ({pct(a.title)})"
    if a.title - b.title < 0.03:
        lead = f"{who} and {escape(b.team)} ({pct(b.title)}) are close to level."
    else:
        lead = f"{who} leads, with {escape(b.team)} next at {pct(b.title)}."
    return f"<p>{lead} The top {n} teams hold 80% of the title chances.</p>"


def index(forecasts, tours, diffs):
    seasons = {s for s, _, _ in forecasts.values()}
    season, asof = max(seasons), max(a for _, a, _ in forecasts.values())
    best = {d: t.iloc[0] for d, (_, _, t) in forecasts.items()}
    order = sorted(best, key=lambda d: -best[d].title)
    strong, open_ = order[0], order[-1]
    top = max(t.title.max() for _, _, t in forecasts.values())
    stage = {d: t.model.iloc[0] for d, (_, _, t) in forecasts.items()}
    pre = set(stage.values()) == {"preseason"}
    p = tours[(tours.cutoff == tours.division.map(stage)) & (tours.model == "all factors")]
    basis = f"results through the {season - 1} season" if pre else "results up to that date"
    trust = (
        f"""These are preseason forecasts. They know how teams did in past seasons, but nothing
about who is on a {season} roster, so a team that lost or gained star players will be misjudged."""
        if pre
        else "These forecasts combine past seasons with this season's results and rosters so far."
    )
    won, n = int((p.champ_rank == 1).sum()), len(p)
    body = f"""
<header class="lead"><h1>Who wins Nationals in {season}?</h1>
<p>{escape(best[strong].team)} in {NAMES[strong].lower()} is the strongest favourite, with a
{pct(best[strong].title)} chance of the title. {NAMES[open_]} is the most open: its favourite,
{escape(best[open_].team)}, has {pct(best[open_].title)}.</p>
<p class="meta">Forecast made {longdate(asof)}, using {basis}.
<a href="methodology.html">How it works</a></p></header>
<section><h2>Title chances at a glance</h2>
<div class="key"><span><i class="s0"></i>Favourite</span><span><i class="s1"></i>Second</span>
<span><i class="s2"></i>Third</span><span><i class="s3"></i>Everyone else</span></div>
{openness(forecasts)}</section>
<section><h2>What changes from {season - 1}</h2>
{changes(diffs, season)}</section>
<section><h2>How far to trust this</h2>
<p>{trust}</p>
<p>I made the same kind of forecast for {n} past tournaments, each time using only earlier years.
The favourite won {won} of them ({pct(won / n)}), close to the {pct(p.p_favourite.mean())} chance
those forecasts gave it on average. The champion was one of the top three
{pct((p.champ_rank <= 3).mean())} of the time. Expect most of the favourites here to lose.</p>
<p>Those tests knew which teams had qualified. This forecast has to guess the field from team
strength, and it ignores how many places each region gets.
<a href="methodology.html#limits">All limits</a></p></section>
<p class="meta wide">In the tables below, the year columns show how each team did at the last three
Nationals. “Field” means it played but missed the quarterfinals; a dash means it wasn't there.</p>
{"".join(division(d, s, t, top) for d, (s, _, t) in forecasts.items())}
"""
    return page(f"Nationals {season} predictions", "index.html", body)


# --- comparisons page -------------------------------------------------------------------


def join(names):
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def ordinal(n):
    n = int(n)
    suffix = "th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def majors(diffs):
    x = pd.concat([x.assign(division=d) for d, x in diffs.items()], ignore_index=True)
    x = x[(x.change.abs() >= compare.MAJOR_ROUNDS)]
    return x.sort_values(["change", "last_round"], ascending=[False, True])


def changes(diffs, season):
    """Short version for the front page."""
    champs = {d: x[x.last_round == 0].iloc[0] for d, x in diffs.items()}
    again = [f"{escape(c.team)} ({NAMES[d].lower()})" for d, c in champs.items() if c["rank"] == 1]
    keep = (
        f"Of the five {season - 1} champions, {join(again)} "
        f"{'is the only one' if len(again) == 1 else 'are the ones'} favoured to repeat."
        if again
        else f"None of the five {season - 1} champions is favoured to repeat."
    )
    big = majors(diffs)
    up, down = (
        [f"{escape(r.team)} ({NAMES[r.division].lower()})" for r in big[side].itertuples()]
        for side in (big.change > 0, big.change < 0)
    )
    text = f"<p>{keep}"
    if up:
        text += f" The biggest climb is projected for {join(up)}."
    if down:
        text += f" The biggest drops are {join(down)}."
    return text + ' <a href="compare.html">Compare every team</a></p>'


def arrow(change, unit):
    if pd.isna(change) or change == 0:
        return "–" if pd.isna(change) else "Same"
    n = abs(int(change))
    side = "gain" if change > 0 else "loss"
    word = "Up" if change > 0 else "Down"
    mark = "▲" if change > 0 else "▼"
    return f'<span class="{side}">{mark}</span> {word} {n} {unit}{"" if n == 1 else "s"}'


def projected(r):
    if pd.isna(r.rank):
        return "Outside our top 60"
    return f"#{int(r.rank)}, {PROJECTED[r.round]}"


def last_finish(r):
    return "Absent" if r.last_round == 5 else compare.ROUNDS[r.last_round]


def major_table(big, season):
    def earlier(r):
        past = [] if pd.isna(r.recent) else [FINISH[x] for x in r.recent.split("/")[1:]]
        return ", ".join(reversed(past)) or "–"

    rows = [
        [
            f"{escape(r.team)}<small>{NAMES[r.division]}</small>",
            last_finish(r),
            projected(r),
            arrow(r.change, "round"),
            "–" if pd.isna(r.seed) else ordinal(r.seed),
            "–" if pd.isna(r.last_rating_rank) else ordinal(r.last_rating_rank),
            earlier(r),
        ]
        for r in big.itertuples()
    ]
    head = ["Team", f"{season - 1} finish", f"{season} projection", "Difference"]
    head += [f"#{season - 1} seed", f"#{season - 1} final rating", f"{season - 3}, {season - 2}"]
    return table(head, rows, "factors")


def last_season_table(x, season):
    rows = [
        [
            f"<mark>{escape(r.team)}</mark>"
            if abs(r.change) >= compare.MAJOR_ROUNDS
            else escape(r.team),
            last_finish(r),
            projected(r),
            arrow(r.change, "round"),
            "–" if pd.isna(r.repeat) else bar(r.repeat, 1),
        ]
        for r in x.itertuples()
    ]
    head = ["Team", f"{season - 1} finish", f"{season} projection", "Difference"]
    return table([*head, "Chance of at least matching it"], rows, "versus")


def defended(store):
    """How often the reigning champion won again, over every pair of consecutive Nationals."""
    n = store.nationals
    champ = n[n.finish == 1].set_index(["division", "season"]).team
    hits = [
        store.previous(t) == champ[(d, s - 1)] for (d, s), t in champ.items() if (d, s - 1) in champ
    ]
    return sum(hits), len(hits)


def others(forecasts):
    """Section comparing the forecast with rankings in data/rankings; empty without any."""
    rankings, out = compare.load_rankings(), []
    for d, (season, _, t) in forecasts.items():
        for source, r in compare.latest_rankings(rankings, d, season).items():
            x, lost = compare.with_ranking(t, d, r)
            for name, close in lost.items():
                hint = f"; closest: {', '.join(close)}" if close else ""
                print(f"{source}, {d}: no forecast for {name!r}{hint}")
            both = x.dropna(subset=["rank"])
            top = min(8, len(x))
            shared = int((both.their_rank.le(top) & both["rank"].le(top)).sum())
            rows = [
                [
                    f"<mark>{escape(k.team)}</mark>"
                    if abs(k.change) >= compare.MAJOR_PLACES
                    else escape(k.team),
                    str(int(k.their_rank)),
                    "Not matched" if pd.isna(k.rank) else str(int(k.rank)),
                    arrow(k.change, "place"),
                    "–" if pd.isna(k.title) else pct(k.title),
                ]
                for k in x.itertuples()
            ]
            head = ["Team", "#Their rank", "#Our rank", "Ours against theirs", "#Our title chance"]
            out.append(
                f"<h3>{NAMES[d]}: {escape(source)}, {longdate(r.date.iloc[0])}</h3>"
                f"<p>The two lists share {shared} of their top {top}. Highlighted teams differ by "
                f"{compare.MAJOR_PLACES} places or more.</p>{table(head, rows, 'versus')}"
            )
    if not out:
        return ""
    return f'<section id="others"><h2>Against other rankings</h2>{"".join(out)}</section>'


def comparisons(forecasts, diffs, store):
    season = max(s for s, _, _ in forecasts.values())
    last, big = season - 1, majors(diffs)
    won, n = defended(store)
    quarters = [x[x.last_round <= 3] for x in diffs.values()]
    kept = sum(int((q["round"] <= 3).sum()) for q in quarters)
    parts = "".join(
        f'<section id="{d}"><h2>{NAMES[d]}</h2>{last_season_table(x, season)}</section>'
        for d, x in diffs.items()
    )
    body = f"""
<header class="lead"><h1>{season} projections against {last} results</h1>
<p>{kept} of the {sum(map(len, quarters))} teams that made a {last} quarterfinal are projected in
the top eight again. {len(big)} teams differ by two rounds or more.</p></header>
<section><h2>Biggest differences</h2>
{major_table(big, season)}
<p>“Final rating” is where the team's {last} results, Nationals included, ranked it in its division.
When that sits far from the finish, the model is treating part of the {last} run as good or bad
luck.</p></section>
<section><h2>How to read this</h2>
<p>A projected rank is an order, not a predicted finish. #1 is compared with winning, #2 with
the final, #3–4 with the semis and #5–8 with the quarters. Below that, a team counts as in the field
if it is among those likeliest to qualify.</p>
<p>Repeating is hard, so low chances are normal. The reigning champion has won again {won} times out
of {n} since 2015.</p></section>
{others(forecasts)}
<p class="meta wide">Every team that played at {last} Nationals or is projected to play in {season}.
Highlighted teams differ by two rounds or more.</p>
{parts}
"""
    return page(f"{season} projections against {last}", "compare.html", body)


# --- methodology page ---------------------------------------------------------------------


def svg(w, h, inner, desc):
    return (
        f'<div class="scroll plot" tabindex="0"><svg viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="{escape(desc)}">{inner}</svg></div>'
    )


def text(x, y, s, cls="", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{s}</text>'


def line(x1, y1, x2, y2, cls="grid"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>'


def accuracy_chart(m):
    series = [
        ("core", "Core model", "c0"),
        ("USAU rating", "USAU rating alone", "c1"),
        ("last season only", "Last season's rating alone", "c2"),
    ]
    acc = m.pivot(index="model", columns="cutoff", values="accuracy")
    w, h, l, r, t, b = 720, 300, 48, 60, 14, 34
    lo, hi = 0.60, 0.78
    xs = {c: l + 50 + i * (w - l - r - 80) / 3 for i, c in enumerate(CUTOFFS)}

    def y(v):
        return t + (hi - v) / (hi - lo) * (h - t - b)

    out = [
        line(l, y(v), w - r, y(v)) + text(l - 8, y(v) + 4, f"{100 * v:.0f}%", "tick", "end")
        for v in (0.60, 0.65, 0.70, 0.75)
    ]
    out += [text(xs[c], h - 10, WHEN[c], "tick", "middle") for c in CUTOFFS]
    for key, _, cls in reversed(series):
        pts = [(xs[c], y(acc.loc[key, c])) for c in CUTOFFS if pd.notna(acc.loc[key, c])]
        path = "M" + "L".join(f"{a:.1f},{b_:.1f}" for a, b_ in pts)
        out.append(f'<path d="{path}" class="ln {cls}"/>')
        out += [f'<circle cx="{a:.1f}" cy="{b_:.1f}" r="5" class="dot {cls}"/>' for a, b_ in pts]
    for c in CUTOFFS:  # one hover band per date, listing every series
        have = [(n, k) for k, n, _ in series if pd.notna(acc.loc[k, c])]
        tip = "|".join(f"{100 * acc.loc[k, c]:.1f}% {n}" for n, k in have)
        out.append(
            f'<rect x="{xs[c] - 75:.1f}" y="{t}" width="150" height="{h - t - b}" class="hit" '
            f'tabindex="0" role="img" aria-label="{WHEN[c]}: {tip.replace("|", ", ")}" '
            f'data-v="{WHEN[c]}" data-l="{tip}"/>'
        )
    key = "".join(f'<span><i class="k {c}"></i>{n}</span>' for _, n, c in series)
    rows = [
        [n] + [f"{100 * v:.1f}%" if pd.notna(v) else "–" for v in acc.loc[k, list(CUTOFFS)]]
        for k, n, _ in series + [("all factors", "All factors", "")]
    ]
    return (
        f'<div class="key">{key}</div>'
        + svg(w, h, "".join(out), "Share of Nationals games called correctly, by forecast date")
        + table(["Model"] + ["#" + WHEN[c] for c in CUTOFFS], rows)
    )


def calibration(games):
    """Stated chance against how often it came true, for preseason forecasts of single games."""
    g = games[games.cutoff == "preseason"].reset_index(drop=True)
    names = [f for f in bt.available("preseason") if g[f].abs().sum() > 0]
    z, _ = bt.predict(g, names)
    ok = z.notna()
    p = 1 / (1 + np.exp(-z[ok].abs()))
    right = (z[ok] > 0) == (g.y[ok] > 0.5)
    cut = pd.cut(p, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    x = pd.DataFrame({"p": p, "won": right}).groupby(cut, observed=True)
    return x.agg(p=("p", "mean"), won=("won", "mean"), n=("won", "size")).reset_index(drop=True)


def calibration_chart(c):
    w, h, l, t, b, r = 520, 340, 56, 14, 48, 20
    lo, hi = 0.45, 1.0

    def x(v):
        return l + (v - lo) / (hi - lo) * (w - l - r)

    def y(v):
        return t + (hi - v) / (hi - lo) * (h - t - b)

    out = []
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        out.append(line(l, y(v), w - r, y(v)))
        out.append(text(l - 8, y(v) + 4, pct(v), "tick", "end"))
        out.append(text(x(v), h - b + 18, pct(v), "tick", "middle"))
    out.append(line(x(0.5), y(0.5), x(1), y(1), "ref"))
    out.append(text(x(0.95) - 10, y(0.985), "Perfect", "tick", "end"))
    out.append(text((l + w - r) / 2, h - 6, "Chance the model gave its pick", "tick", "middle"))
    for k in c.itertuples():
        out.append(
            f'<g tabindex="0" role="img" aria-label="Forecast {pct(k.p)}, won {pct(k.won)}" '
            f'data-v="Won {100 * k.won:.0f}%" data-l="Forecast {100 * k.p:.0f}%|{k.n} games">'
            f'<circle cx="{x(k.p):.1f}" cy="{y(k.won):.1f}" r="14" class="hit"/>'
            f'<circle cx="{x(k.p):.1f}" cy="{y(k.won):.1f}" r="5" class="dot c0"/></g>'
        )
    rows = [[pct(k.p), pct(k.won), str(k.n)] for k in c.itertuples()]
    return (
        svg(w, h, "".join(out), "How often picks won, against the chance the model gave them")
        + "<details><summary>The numbers</summary>"
        + table(["#Chance given", "#Actually won", "#Games"], rows)
        + "</details>"
    )


def extra_chart(f):
    """What each factor adds to the core model, with its range."""
    f = f.dropna(subset=["core"]).sort_values("core", ascending=False)
    l, r, row, t = 210, 24, 24, 26
    w, h = 720, t + row * len(f) + 10
    lo, hi = np.floor(f.core_lo.min() / 5) * 5, np.ceil(f.core_hi.max() / 5) * 5

    def x(v):
        return l + (v - lo) / (hi - lo) * (w - l - r)

    out = []
    for v in np.arange(lo, hi + 1, 5):
        out.append(line(x(v), t - 6, x(v), h - 8, "zero" if v == 0 else "grid"))
        out.append(
            text(x(v), 14, "0" if v == 0 else f"{v:+.0f}".replace("-", "−"), "tick", "middle")
        )
    for i, k in enumerate(f.itertuples()):
        yy = t + row * (i + 0.5)
        cls = "up" if k.core_lo > 0 else "down" if k.core_hi < 0 else "flat"
        name = label(k.factor)[0]
        rng = f"likely range {signed(k.core_lo)} to {signed(k.core_hi)}"
        out.append(
            f'<g tabindex="0" role="img" aria-label="{name}: {signed(k.core)}, {rng}" '
            f'data-v="{signed(k.core)}" data-l="{name}|{rng}" class="{cls}">'
            f'<rect x="0" y="{yy - row / 2:.1f}" width="{w}" height="{row}" class="hit"/>'
            f"{text(l - 12, yy + 4, name, 'name', 'end')}"
            f"{line(x(k.core_lo), yy, x(k.core_hi), yy, 'rng')}"
            f'<circle cx="{x(k.core):.1f}" cy="{yy:.1f}" r="5" class="dot"/></g>'
        )
    key = (
        '<div class="key"><span><i class="up"></i>Helps</span>'
        '<span><i class="flat"></i>No clear effect</span>'
        '<span><i class="down"></i>Makes it worse</span></div>'
    )
    return key + svg(w, h, "".join(out), "Points each factor adds to the core model, 85 days out")


def factor_table(tables):
    mid, eve = (tables[c].set_index("factor") for c in ("midseason", "eve"))
    rows = []
    for f in eve.sort_values("alone", ascending=False).index:
        name, doc = label(f)
        a = [t.alone.get(f, np.nan) for t in (mid, eve)]
        b = [t.core.get(f, np.nan) for t in (mid, eve)]
        incore = f in ("usau_rating", "prior_blend", "nationals_pedigree", "nationals_seed")
        rows.append(
            [f"{name}<small>{doc}</small>"]
            + ["–" if pd.isna(v) else f"{v:.0f}".replace("-", "−") for v in a]
            + (["in core", "in core"] if incore else [signed(v) for v in b])
        )
    head = ["Factor", "#Alone, 85 days", "#Alone, eve", "#Added, 85 days", "#Added, eve"]
    return table(head, rows, "factors")


def history(tours):
    p = tours[(tours.cutoff == "preseason") & (tours.model == "all factors")]
    rows = []
    for r in p.sort_values(["season", "division"], ascending=[False, True]).itertuples():
        hit = "<em>Yes</em>" if r.champ_rank == 1 else f"No, ranked {r.champ_rank}"
        fav = f"{escape(r.favourite)} {pct(r.p_favourite)}"
        rows.append(
            [f"{r.season} {NAMES[r.division].lower()}", fav]
            + [f"{escape(r.champion)} {pct(r.p_champion)}", hit]
        )
    return table(["Tournament", "Favourite", "Champion", "Did the favourite win?"], rows)


def methodology(forecasts, tours):
    m = pd.read_csv(REPORTS / "models.csv")
    div = pd.read_csv(REPORTS / "models_by_division.csv")
    tables = {c: pd.read_csv(REPORTS / f"factors_{c}.csv") for c in CUTOFFS}
    games, _ = bt.dataset()
    store = bt.load_store()
    mid = tables["midseason"].set_index("factor")
    k = m.set_index(["cutoff", "model"])
    n_test = int(k.loc[("eve", "core"), "games"])
    core = div[div.model == "core"].set_index("cutoff")
    season = max(s for s, _, _ in forecasts.values())
    rows = [[NAMES[d]] + [f"{core.loc[c, d]:.0f}" for c in CUTOFFS] for d in DIVISIONS]

    uses = no_rosters = ""
    if all(t.model.iloc[0] == "preseason" for _, _, t in forecasts.values()):
        uses = f"""<h3>What the {season} forecast uses</h3>
<p>Before a season starts, only history is known: the blended rating (last season's, at this
stage), ratings from the last two seasons, and recent Nationals finishes. The blended rating and
three-year Nationals record carry most of the weight. Travel distance is in the model but has no
effect, because no host has been entered.</p>"""
        no_rosters = f"""<li><b>No {season} rosters.</b> The strongest new signals come from
rosters, and this forecast can't use them yet. Rerunning it midseason will help.</li>"""

    def g(c, model):
        return k.loc[(c, model), "gain"]

    def rng(f):
        r = mid.loc[f]
        return f"{signed(r.core)} (likely range {signed(r.core_lo)} to {signed(r.core_hi)})"

    body = f"""
<header class="lead"><h1>How the forecast works</h1>
<p>The model learns from past Nationals which facts about a team predict its results there, turns
them into a strength for each team, and plays the tournament thousands of times.</p>
<p class="meta"><a href="index.html">See the {season} predictions</a></p></header>

<section><h2>In short</h2><ul>
<li><b>Results matter most.</b> USA Ultimate's rating is the best single predictor by the eve of
Nationals. Earlier on, last season tells you more than this season's results so far.</li>
<li><b>Who is on the team matters too.</b> Midseason, the strength of the teams players have
recently been on adds the most to a model that already knows results.</li>
<li><b>Much of the folklore doesn't hold up.</b> Roster size, travel, close-game record and
the share of players returning don't improve the forecast. How much of last season's scoring
returns does help a little, midseason.</li></ul></section>

<section><h2>Data</h2>
<p>{len(store.games):,} games from 2014 to {store.games.date.max().year}, covering all five
divisions, including {len(games[games.cutoff == "preseason"]):,} games at Nationals. There was no
2020 Nationals.</p><ul>
<li><b>Results and rosters</b> come from the <a href="https://www.ultirzr.app/">UltiRZR</a> API.</li>
<li><b>Player stats</b> (goals, assists and blocks) come from the
<a href="https://usau-rankings.fly.dev/api">usau-rankings</a> API. Its ratings also served as an
independent check on mine.</li>
<li><b>Semi-pro rosters</b> come from the UFA's API, the <a
href="https://pul-stats-hub.pages.dev/api">PUL Stats Hub</a> and the <a
href="https://westernultimateleague.com/pages/stats">WUL's website</a>, matched to USA Ultimate
players by name and place.</li>
<li><b>Club Nationals 2019</b> was missing. Men's and mixed come from saved USA Ultimate pages, and
women's from archived team pages.</li></ul></section>

<section><h2>The model</h2><ol>
<li><b>Measure each team.</b> I tested {len(FACTORS)} factors, covering results, form, history,
location, rosters, other divisions and semi-pro players. Each is compared with the rest of the
Nationals field.</li>
<li><b>Learn the weights.</b> A logistic regression takes the difference between two teams' factors
and gives each side's chance of winning. It learns from single Nationals games, because five
champions a year are too few to tell factors apart. Weights are shrunk towards zero to limit
overfitting.</li>
<li><b>Guess the field.</b> Until teams qualify, each simulated tournament takes the top 20 college
or 16 club teams, after randomly nudging every rating.</li>
<li><b>Play it out.</b> Four pools, then prequarters and a bracket, about 20,000 times. Each team's
strength also varies from one simulated tournament to the next, since no rating is exact.</li></ol>
{uses}</section>

<section><h2>How it was tested</h2>
<p>Every Nationals from 2017 on was predicted by a model trained only on earlier years. Each was
forecast from four dates, and each forecast saw only games played before its date. That gives
{n_test:,} test games.</p>
<h3>Share of Nationals games called correctly</h3>
{accuracy_chart(m)}
<p>Between two evenly matched teams, no forecast can beat a coin flip, so 100% isn't a realistic
goal. The core model uses four factors: USAU rating, blended rating, recent Nationals finishes and,
on the eve, the seed. Using every factor does about as well.</p>
<h3>Do the percentages mean what they say?</h3>
<p>For single games, yes. When the preseason model gave its pick about a 75% chance, the pick won
about 75% of the time.</p>
{calibration_chart(calibration(games))}
<h3 id="history">Past preseason title forecasts</h3>
<p>Percentages are title chances given before the season.</p>
<details><summary>All {len(tours[(tours.cutoff == "preseason") & (tours.model == "all factors")])}
tournaments</summary>{history(tours)}</details></section>

<section id="factors"><h2>Which factors predict Nationals</h2>
<p>Factors are scored in points. Zero is a coin flip and a perfect forecast would score 693, but
real ones score far less: the core model gets {g("eve", "core"):.0f} on the eve. (One point is
0.001 of log loss per game, which rewards being confident and right and punishes being confident
and wrong.)</p>
<h3>Points added to the core model, 85 days out</h3>
{extra_chart(tables["midseason"])}
<p>Lines show the likely range (90%, from resampling whole tournaments). With this many factors,
one or two could look helpful by luck.</p><ul>
<li><b>Player pedigree</b> adds {rng("player_pedigree")}, and <b>Nationals experience</b> adds
{rng("nationals_experience")}. They overlap, since both describe proven players.</li>
<li><b>Returning production</b> adds {rng("returning_production")}. It asks how much of last
season's scoring and blocking is back, not just how many players.</li>
<li><b>Semi-pro players</b> add {rng("semipro_share")}. Women's league data starts in 2023, so
this mostly reflects the UFA.</li>
<li><b>Roster continuity</b> changes the score by {rng("continuity")}. That means it misled the model from year to
year, not that keeping players together hurts.</li>
<li><b>By the eve of Nationals</b> none of these gains is clearly above zero. The season's results
have already revealed what the rosters hinted at.</li></ul>
<h3>Every factor</h3>
<p>“Alone” is the score using only that factor. “Added” is what it contributes to the core
model.</p>
{factor_table(tables)}
<h3>Some divisions are harder than others</h3>
<p>Core model score by division. Mixed is the least predictable and the women's divisions the
most.</p>
{table(["Division"] + ["#" + WHEN[c] for c in CUTOFFS], rows)}</section>

<section id="limits"><h2>Limits</h2><ul>
{no_rosters}
<li><b>Qualifying is simplified.</b> The field is drawn from ratings alone. Regional bid limits
aren't modelled, so a strong team in a crowded region looks safer than it is.</li>
<li><b>The bracket is generic.</b> The simulated format is the usual one, not each year's exact
one.</li>
<li><b>The core model is slightly flattered.</b> I chose its four factors after seeing early
results. “All factors” involves no such choice.</li>
<li><b>The simulator's two randomness settings</b> were tuned on the same past tournaments used for
testing.</li>
<li><b>Rosters aren't dated.</b> Midseason tests of roster factors assume the final roster was
already set.</li>
<li><b>Women's semi-pro data is short.</b> PUL and WUL players are only covered from 2023, too few
seasons to judge their value in the women's divisions.</li></ul></section>
"""
    return page("How the forecast works", "methodology.html", body)


# --- shell --------------------------------------------------------------------------------


def page(title, here, body):
    nav = "".join(
        f'<a href="{h}"{" aria-current=page" if h == here else ""}>{n}</a>' for h, n in PAGES
    )
    if here != "methodology.html":
        nav += '<span class="jump">' + "".join(
            f'<a href="#{d}">{NAMES[d]}</a>' for d in DIVISIONS
        ) + "</span>"  # fmt: skip
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><link rel="stylesheet" href="style.css"></head>
<body><nav aria-label="Pages">{nav}</nav><main>{body}</main>
<div id="tip" role="status" hidden></div><script src="app.js"></script></body></html>
"""


CSS = """
:root{color-scheme:light;--bg:#fff;--ink:#191919;--ink2:#666;--rule:#e4e4e4;--wash:#f5f7fa;
--c0:#257de0;--c1:#f47230;--c2:#00b894;--mute:#a6a6a6;--bad:#ec4647;--link:#1b64be;
--s0:#0e3d7e;--s1:#2370cd;--s2:#84b9f3;--s3:#e4e4e4;--hi:#fdeab8}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--ink2:#a6a6a6;
--rule:#383838;--wash:#222426;--c0:#338ced;--c1:#e76624;--c2:#00a888;--mute:#7a7a7a;--bad:#eb6263;
--link:#84b9f3;--s0:#84b9f3;--s1:#338ced;--s2:#1757ac;--s3:#383838;--hi:#574514}}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:64px}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.55 system-ui,"Segoe UI",sans-serif}
nav{position:sticky;top:0;z-index:2;display:flex;gap:22px;overflow-x:auto;white-space:nowrap;
padding:13px max(20px,calc((100% - 880px)/2));background:var(--bg);
border-bottom:1px solid var(--rule);font-size:15px}
nav a{color:var(--ink2);text-decoration:none}nav a:hover{color:var(--ink)}
nav a[aria-current]{color:var(--ink);font-weight:650}
.jump{display:flex;gap:18px;margin-left:auto;padding-left:22px}
main{max-width:920px;margin:0 auto;padding:0 20px 96px}
main p,main li{max-width:68ch}main li{margin:7px 0}main ul,main ol{padding-left:22px}
a{color:var(--link)}
.lead{padding:52px 0 0}.lead p{font-size:20px;line-height:1.5}
h1{font-size:clamp(34px,6vw,52px);line-height:1.08;letter-spacing:-.025em;margin:0 0 20px;
text-wrap:balance}
h2{font-size:28px;letter-spacing:-.015em;line-height:1.2;margin:60px 0 12px}
h3{font-size:18px;margin:34px 0 8px}
.lead .meta,.meta{font-size:15px;color:var(--ink2)}.meta.wide{margin-top:60px}
.meta.wide+section h2{margin-top:32px}
.open{margin:20px 0 24px}.open h3{margin:0 0 6px;font-size:17px}.open h3 a{color:inherit;
text-decoration:none}.open h3 a:hover{text-decoration:underline}
.open p{margin:6px 0 0;max-width:none;font-size:15px;color:var(--ink2)}
.open p b{color:var(--ink);font-weight:600}
.seg{display:flex;gap:2px;height:28px}
.seg i{flex:1 1 0;min-width:0;border-radius:4px;font:600 13px/28px system-ui,"Segoe UI",sans-serif;
padding-left:8px;overflow:hidden;white-space:nowrap}
.s0{background:var(--s0);color:#fff}.s1{background:var(--s1);color:#fff}
.s2{background:var(--s2);color:#191919}.s3{background:var(--s3);color:var(--ink)}
@media(prefers-color-scheme:dark){.s0{color:#191919}.s1{color:#191919}.s2{color:#fff}}
.key{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:14px;color:var(--ink2);margin:12px 0}
.key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:7px;
vertical-align:-1px}
.key i.k{height:3px;width:18px;vertical-align:4px}
.key .c0{background:var(--c0)}.key .c1{background:var(--c1)}.key .c2{background:var(--c2)}
.key .up{background:var(--c0)}.key .flat{background:var(--mute)}.key .down{background:var(--bad)}
.scroll{overflow-x:auto;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
th,td{padding:8px 14px 8px 0;text-align:left;border-bottom:1px solid var(--rule);
white-space:nowrap;vertical-align:baseline}
thead th{font-weight:500;font-size:13.5px;color:var(--ink2);vertical-align:bottom}
tbody th{font-weight:600}td.n,th.n{text-align:right}
tbody tr:hover{background:var(--wash)}
.odds{table-layout:fixed;min-width:830px}
.odds th:first-child{width:205px;white-space:normal}
.odds th:nth-child(n+2):nth-child(-n+4){width:66px}.odds th:last-child{width:210px;padding-left:16px}
.odds td:last-child{padding-left:16px}
.odds td:nth-child(n+2):nth-child(-n+4){color:var(--ink2)}
em{font-style:normal;font-weight:650;color:var(--ink)}
.bar{display:inline-block;height:14px;min-width:1px;margin-right:8px;vertical-align:-2px;
border-radius:0 4px 4px 0;background:var(--c0)}
td b{font-weight:600}
.factors small{display:block;font-weight:400;font-size:13.5px;color:var(--ink2);white-space:normal}
.factors thead th.n{white-space:normal;width:92px}
.versus{table-layout:fixed;min-width:760px}.versus th:first-child{width:215px;white-space:normal}
.versus th:last-child{width:215px}
mark{background:var(--hi);color:inherit;padding:2px 5px;margin-left:-5px;border-radius:3px}
td.n+td,th.n+th:not(.n){padding-left:18px}
.gain{color:var(--c0)}.loss{color:var(--bad)}
details{margin:12px 0}summary{cursor:pointer;color:var(--link);font-size:15px;width:fit-content}
svg{display:block;width:100%;max-width:720px;min-width:560px;height:auto}
svg[viewBox^="0 0 520"]{max-width:520px;min-width:420px}
svg text{font:13px system-ui,"Segoe UI",sans-serif;fill:var(--ink)}svg .tick{fill:var(--ink2)}
.grid{stroke:var(--rule)}.zero{stroke:var(--ink2)}
.ref{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}
.ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.ln.c0{stroke:var(--c0)}.ln.c1{stroke:var(--c1)}.ln.c2{stroke:var(--c2)}
.dot{stroke:var(--bg);stroke-width:2}
.dot.c0,.up .dot{fill:var(--c0)}.dot.c1{fill:var(--c1)}.dot.c2{fill:var(--c2)}
.flat .dot{fill:var(--mute)}.down .dot{fill:var(--bad)}
.rng{stroke-width:2}.up .rng{stroke:var(--c0)}.flat .rng{stroke:var(--mute)}
.down .rng{stroke:var(--bad)}
.hit{fill:transparent}g:hover>rect.hit,rect.hit:hover{fill:var(--ink);fill-opacity:.05}
:focus-visible{outline:2px solid var(--c0);outline-offset:2px}
#tip{position:fixed;z-index:3;pointer-events:none;background:var(--ink);color:var(--bg);
padding:8px 11px;border-radius:6px;font-size:14px;line-height:1.4;max-width:280px}
#tip b,#tip span{display:block}#tip span{opacity:.82}
@media(max-width:600px){.odds{min-width:700px}
.odds th:first-child{position:sticky;left:0;background:var(--bg)}.odds th:first-child{width:150px}
.odds th:last-child{width:150px}.jump{margin-left:0}.lead{padding-top:36px}}
@media print{nav,summary{display:none}body{font-size:12pt}}
"""

JS = """
const tip = document.getElementById("tip");
function show(el, x, y) {
  const b = document.createElement("b");
  b.textContent = el.dataset.v;
  const lines = el.dataset.l.split("|").map((t) => {
    const s = document.createElement("span");
    s.textContent = t;
    return s;
  });
  tip.replaceChildren(b, ...lines);
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - r.width - 8)) + "px";
  tip.style.top = (y + 18 + r.height > innerHeight ? y - r.height - 12 : y + 18) + "px";
}
for (const el of document.querySelectorAll("[data-v]")) {
  el.addEventListener("pointermove", (e) => show(el, e.clientX, e.clientY));
  el.addEventListener("pointerleave", () => (tip.hidden = true));
  el.addEventListener("focus", () => {
    if (!el.matches(":focus-visible")) return;
    const r = el.getBoundingClientRect();
    show(el, r.left + r.width / 2, r.top + r.height / 2);
  });
  el.addEventListener("blur", () => (tip.hidden = true));
}
addEventListener("keydown", (e) => e.key === "Escape" && (tip.hidden = true));
"""


PAGES = (
    ("index.html", "Predictions"),
    ("compare.html", "Comparisons"),
    ("methodology.html", "Methodology"),
)


def write():
    forecasts, tours = latest_forecasts(), pd.read_csv(REPORTS / "tournaments.csv")
    store = bt.load_store()
    diffs = {d: compare.with_last_season(t, d, s, store) for d, (s, _, t) in forecasts.items()}
    SITE.mkdir(exist_ok=True)
    for name, content in {
        "index.html": index(forecasts, tours, diffs),
        "compare.html": comparisons(forecasts, diffs, store),
        "methodology.html": methodology(forecasts, tours),
        "style.css": CSS.lstrip(),
        "app.js": JS.lstrip(),
    }.items():
        (SITE / name).write_text(content, encoding="utf-8", newline="\n")
    return SITE / "index.html"
