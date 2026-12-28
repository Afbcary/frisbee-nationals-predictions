# Hand-maintained data

`club_nationals_2019.csv` fills a hole in UltiRZR. All three divisions are complete, with 53
games each.

* Men and mixed come from USAU's schedule pages, saved by hand in a browser and read by
  `scripts/import_usau_schedule_2019.py`. They include seeds and round names. The saved pages
  (`*.html`, `*_files/`) stay out of git.
* Women's was rebuilt by `scripts/import_club_nationals_2019.py` from archived
  frisbee-rankings.com team pages; each game is confirmed by both teams' pages. It has no seeds,
  and `stage` is worked out by walking back from the champion (blank means unknown).
* `logs` is how many team pages confirmed a game; it is blank for games from USAU pages.

To start over, run `import_club_nationals_2019.py` first, then `import_usau_schedule_2019.py`.
The first overwrites the whole file.

## Known gaps

* College 2020 and club 2020 had no Nationals.
* UltiHub (https://ultihub.app/api-access) offers API access and covers roster continuity and
  history.
