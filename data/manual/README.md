# Data to add by hand

These sources would help but their `robots.txt` excludes AI agents (or every robot), so the
project does not download them. Files placed here are picked up by `natspred build` / `study`.

## `semipro.csv` - activates the `semipro_share` factor

    player,season
    651048fa8eac4d9bd3ae11,2024

`player` is the UltiRZR/USAU `PlayerId` (as in `data/processed/rosters.parquet`), `season` the
calendar year they were on a UFA, PUL or WUL roster. UFA rosters: https://www.docs.ufastats.com/
documents a public API, but its server's robots.txt disallows all robots, so ask them first.
Matching is by name, so expect to resolve common names by city.

## Known gaps

* Club Nationals 2019 is missing from UltiRZR; it is neither trained on nor tested.
* College 2020 and club 2020 had no Nationals.
* UltiHub (https://ultihub.app/api-access) offers API access and covers roster continuity and
  history; it is the best candidate for filling both gaps.
