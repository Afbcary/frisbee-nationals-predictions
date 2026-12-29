import argparse
from datetime import date

import pandas as pd

from . import backtest, build, calibrate, compare, fetch, forecast, report, site
from .config import DIVISIONS, REPORTS
from .features import FACTORS

SOURCES = ["events", "rosters", "ufa", "women", "production", "rankings", "live"]


def main():
    p = argparse.ArgumentParser(prog="natspred", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download source data (cached, resumable)")
    f.add_argument("source", choices=SOURCES)
    f.add_argument("--refresh", action="store_true", help="re-download the current year")
    sub.add_parser("build", help="raw data -> tables -> factor values for every backtest")
    sub.add_parser("factors", help="list registered factors")
    s = sub.add_parser("study", help="measure every factor; writes reports/")
    s.add_argument("--base", nargs="+", default=backtest.BASELINE)
    sub.add_parser("calibrate", help="refit the simulator's noise constants")
    c = sub.add_parser("forecast", help="predict the next Nationals")
    c.add_argument("--division", choices=DIVISIONS, action="append")
    c.add_argument("--season", type=int)
    c.add_argument("--asof", type=date.fromisoformat, default=date.today())
    c.add_argument("--factors", nargs="+", help="override the factor set")
    c.add_argument("--venue", help="state code hosting Nationals, if known")
    c.add_argument("--field", help="CSV (team,seed) once the Nationals field is known")
    c.add_argument("--top", type=int, default=20)
    sub.add_parser("site", help="write the report website to site/ from the latest reports")
    a = p.parse_args()
    if a.cmd == "forecast" and a.field and len(a.division or []) != 1:
        p.error("--field needs exactly one --division")
    pd.set_option("display.width", 200, "display.max_columns", 30)

    if a.cmd == "fetch":
        if a.source in ("events", "production"):
            getattr(fetch, f"fetch_{a.source}")(refresh_current=a.refresh)
        else:
            getattr(fetch, f"fetch_{a.source}")()
            if a.source == "rankings":
                compare.import_api_rankings()
    elif a.cmd == "build":
        g, n = build.build()
        games, _ = backtest.dataset(refresh=True)
        print(f"{len(g)} games, {len(n)} Nationals team-seasons, {len(games)} rows to learn from")
    elif a.cmd == "factors":
        for k, v in FACTORS.items():
            print(f"{k:24}{v['group']:11}{v['since']:11}{v['doc']}")
    elif a.cmd == "study":
        report.study(a.base)
    elif a.cmd == "site":
        print(site.write())
    elif a.cmd == "calibrate":
        calibrate.run()
    elif a.cmd == "forecast":
        store = backtest.load_store()
        games, _ = backtest.dataset()
        REPORTS.mkdir(exist_ok=True)
        for d in a.division or DIVISIONS:
            season = a.season or forecast.upcoming(d, a.asof)
            field = a.field and forecast.load_field(store, d, season, a.field)
            t = forecast.forecast(
                store, games, d, season, a.asof, names=a.factors, venue=a.venue, field=field
            )
            print(f"\n{d} {season}, as of {a.asof} (model: {t.attrs['cutoff']})")
            print(t.drop(columns=["model", "previous"]).head(a.top).round(3).to_string(index=False))
            t.round(4).to_csv(REPORTS / f"forecast_{d}_{season}_{a.asof}.csv", index=False)


if __name__ == "__main__":
    main()
