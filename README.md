# natspred

Which factors best predict USA Ultimate Nationals? Backtests on every D-I College and Club
Nationals since 2014, plus forecasts for any date, including before a season starts.

Divisions: `college_men` (men's/open), `college_women`, `club_men` (men's/open), `club_women`,
`club_mixed`.

## Use

```sh
uv sync
uv run natspred fetch events            # ~420 API calls; add --refresh for new results
uv run natspred build                   # tables + factor values
uv run natspred fetch rosters           # needs `build` first; ~2,500 calls at 1 per second
uv run natspred fetch ufa               # men's/open semi-pro rosters, two calls per season
uv run natspred fetch women             # PUL and WUL players, two calls per season
uv run natspred fetch production        # goals, assists and blocks per player, ~200 calls
uv run natspred fetch rankings          # another site's ratings: a check, and a comparison
uv run natspred build                   # again, now with rosters
uv run natspred study                   # measure models and factors -> reports/
uv run natspred forecast                # next Nationals, all divisions, as of today
uv run natspred forecast --division club_men --season 2026 --asof 2026-08-01
uv run natspred forecast --division club_men --asof 2027-10-20 --field field.csv --venue CA
uv run pytest                           # unit tests, including leakage tests
```

`field.csv` has columns `team,seed`, for use once the Nationals field is known.

`uv run natspred site` turns the newest forecasts and study results into a website; open
`site/index.html`. It also compares the forecast with last season and with any published rankings
you add to `data/rankings` (see the README there).
Commit and push `site/` to publish it at <https://afbcary.github.io/frisbee-nationals-predictions/>.

## Add a factor

Write one function in `src/natspred/features.py`, then `build` and `study`:

```python
@factor("form", since="midseason")
def one_goal_losses(c):
    """Games lost by one."""
    x = c.long  # one row per team-game, already cut off at the forecast date
    return ((x.opp_score - x.score) == 1).groupby(x.team).sum().to_dict()
```

`since` is the earliest of `preseason`, `midseason` (85 days before Nationals), `regular`
(45 days) and `eve` at which the information exists. Take games from the context `c`, never
from `c.store.games`: the context only holds games before the cutoff.

## Method

* **Target.** Every game played at Nationals. There are only five champions a year, too few to
  tell factors apart; there are about 270 Nationals games a year.
* **Model.** Ridge logistic regression on the difference between the two teams' factors,
  standardised within the field. Bracket odds come from simulating pools and bracket.
* **Test.** Each year from 2017 is predicted by a model trained only on earlier years.
* **Score.** Log loss per game, shown as *millinats gained over a coin flip* (higher is better;
  a perfect forecast scores 693). Ranges are 90% intervals from resampling whole tournaments.
* **USAU algorithm.** Reimplemented in `ratings.py` and checked against Ultiworld's published
  2026 ratings: Spearman of at least 0.9997 in all five divisions
  (`fetch live`, then `uv run python tests/validate_usau.py college_men`). It also agrees with
  usau-rankings.fly.dev, an independent version, in every season since 2014: Spearman of 0.93 or
  more (`fetch rankings`, then `uv run python tests/validate_rankings.py`).

## Limits

* Many factors are tested on the same tournaments, so a small gain with an interval near zero
  is probably luck. Prefer `all factors`, which involves no picking, as the honest benchmark.
* Rosters are each season's final roster, not dated snapshots. Midseason tests of roster
  factors therefore assume the roster was already set.
* Forecasts before the field is known draw it from ratings alone. Regional bid limits are not
  modelled.
* The simulated format (four pools, prequarters, bracket) is the usual one, not each year's exact
  one.
* Club Nationals 2019 was added by hand and has no seeds for women; see `data/manual/README.md`.
* PUL and WUL players are covered from 2023 only, so the semi-pro factors mostly reflect the UFA.
  Players are matched by name and place, because the leagues have no USAU ids; someone who plays
  semi-pro far from their USAU team is missed.

## Data

Results and rosters come from the public [UltiRZR API](https://www.ultirzr.app/api/docs), kept
under its documented limit. Player stats and a second set of ratings come from the
[usau-rankings](https://usau-rankings.fly.dev/api) GraphQL API. Semi-pro rosters come from the
[UFA API](https://www.docs.ufastats.com), the
[PUL Stats Hub API](https://pul-stats-hub.pages.dev/api) and the data files behind the
[WUL stats page](https://westernultimateleague.com/pages/stats). The tool does not fetch
play.usaultimate.org, UltiHub or the WUL's shinyapps dashboard, whose `robots.txt` files exclude
AI agents or all robots, or thelayout.app, which blocks automated visitors. Downloaded data stays in `data/raw`,
which git ignores; rosters contain real names, so do not publish it.
