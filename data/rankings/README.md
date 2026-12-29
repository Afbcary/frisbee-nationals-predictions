# Other people's rankings

Put one CSV here per published ranking, under any file name, then run `uv run natspred site`.
The report's comparison page picks it up.

| Column | Meaning |
|---|---|
| `source` | Who published it, as it should appear in the report |
| `date` | Publication date, YYYY-MM-DD |
| `division` | `college_men`, `college_women`, `club_men`, `club_women` or `club_mixed` |
| `season` | Year of the Nationals it is about |
| `team` | Team name |
| `rank` | Its rank, 1 = best |

```csv
source,date,division,season,team,rank
Example Magazine,2027-02-01,college_men,2027,Oregon,1
Example Magazine,2027-02-01,college_men,2027,Carleton College,2
```

If a source publishes several, the report uses its newest. Teams are matched by name, ignoring
case and punctuation. `site` lists names it can't match and suggests the closest ones, so change
the spelling in the CSV to match. A team outside our top 60 shows as "Not matched" too.

`uv run natspred fetch rankings` adds one source for you: the ratings at
[usau-rankings.fly.dev](https://usau-rankings.fly.dev), saved here once the season has enough
games for teams to be eligible. Later runs replace the file.
