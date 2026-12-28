from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MANUAL = ROOT / "data" / "manual"
REPORTS = ROOT / "reports"

# "college_men" is the men's/open division, "club_men" likewise.
DIVISIONS = ["college_men", "college_women", "club_men", "club_women", "club_mixed"]


def team_uid(division: str, season: int, usau_id: int) -> int:
    """USAU ids are sometimes reused the next season, so a team here is always one
    division + season + id. Fits exactly in a float64, in case pandas converts it."""
    return (season * 10 + DIVISIONS.index(division)) * 10**11 + int(usau_id)


def usau_id(uid: int) -> int:
    return int(uid) % 10**11


def season_of(division: str, date) -> int | None:
    """Season (year of Nationals) a game date belongs to. Fall college games count
    towards the next spring's season."""
    if division.startswith("college"):
        if date.year == 2021:
            return 2021  # postponed: the 2021 series was played in fall, Nationals in December
        return date.year + 1 if date.month >= 8 else date.year
    return date.year
