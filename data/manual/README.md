# Hand-maintained data

`club_nationals_2019.csv` fills a hole in UltiRZR. It was rebuilt by
`scripts/import_club_nationals_2019.py` from archived frisbee-rankings.com team pages. Women's is
complete (53 games, each confirmed by both teams' pages). Men's has 29 games and mixed 30, so
those two count towards game scores but not finish-based metrics. `stage` is worked out by
walking back from the champion; blank means unknown. Add missing games as extra rows.

## Known gaps

* College 2020 and club 2020 had no Nationals.
* UltiHub (https://ultihub.app/api-access) offers API access and covers roster continuity and
  history; it is the best candidate for filling both gaps.
