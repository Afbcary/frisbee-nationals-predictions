import numpy as np
import pandas as pd
import pytest

from natspred import build, compare, model, ratings
from natspred.features import FACTORS, Context, Store, matrix


def test_usau_published_values():
    # USAU's worked example: 15-11 is worth 381; one-goal games 125; cap 600.
    d = ratings.usau_differential([15, 15, 11, 15, 13], [11, 14, 10, 7, 6])
    assert np.round(d).tolist() == [381, 125, 125, 600, 600]
    assert ratings.usau_score_weight(13, 2) == 1
    assert ratings.usau_score_weight(9, 8) < 1


def league(n=12, rounds=6, seed=0, season=2024, start="2024-06-01", base=0):
    rng = np.random.default_rng(seed)
    s = np.linspace(1, -1, n)
    rows = []
    for k in range(rounds):
        order = rng.permutation(n)
        for a, b in zip(order[::2], order[1::2]):
            p = 1 / (1 + np.exp(-2 * (s[a] - s[b])))
            lose = int(rng.integers(5, 14))
            sa, sb = (15, lose) if rng.random() < p else (lose, 15)
            rows.append(
                (a + base, b + base, sa, sb, pd.Timestamp(start) + pd.Timedelta(days=7 * k))
            )
    g = pd.DataFrame(rows, columns=["team", "opp", "score", "opp_score", "date"])
    return g.assign(
        division="club_men",
        season=season,
        nationals=False,
        event="x",
        team_name="T" + (g.team - base).astype(str),
        opp_name="T" + (g.opp - base).astype(str),
    ), s


@pytest.mark.parametrize("system", [ratings.usau, ratings.margin])
def test_ratings_recover_order(system):
    g, s = league(rounds=60)
    r = system(g)
    assert np.corrcoef(s, [r[i] for i in range(len(s))])[0, 1] > 0.9


def test_blowout_never_hurts_winner():
    g, _ = league(rounds=20)
    before = ratings.usau(g)
    top = max(before, key=before.get)
    weak = pd.concat(
        [
            pd.DataFrame({"team": [98], "opp": [99], "score": [3], "opp_score": [15]}),
            pd.DataFrame(
                {"team": [99] * 3, "opp": [0, 1, 2], "score": [1] * 3, "opp_score": [15] * 3}
            ),
        ]
    )
    base = pd.concat([g, weak], ignore_index=True)
    extra = pd.concat(
        [base, pd.DataFrame({"team": [top], "opp": [98], "score": [15], "opp_score": [0]})],
        ignore_index=True,
    )
    assert ratings.usau(extra)[top] >= ratings.usau(base)[top] - 1


def make_store(g):
    empty = pd.DataFrame(columns=["division", "season", "team", "name", "seed", "finish"])
    return Store(
        g, empty, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(columns=["team", "player", "height"])
    )


def test_factors_cannot_see_after_cutoff():
    """Changing every later result must leave every factor unchanged."""
    last, _ = league(season=2023, start="2023-06-01", base=100, seed=1)
    now, _ = league(rounds=10)
    cut = pd.Timestamp("2024-07-10")
    tampered = now.copy()
    late = tampered.date >= cut
    assert late.any() and (~late).any()
    tampered.loc[late, ["score", "opp_score"]] = tampered.loc[late, ["opp_score", "score"]].values
    x = [
        matrix(
            Context(
                make_store(pd.concat([last, n], ignore_index=True)),
                "club_men",
                2024,
                cut,
                list(range(12)),
                "CA",
            ),
            list(FACTORS),
        )
        for n in (now, tampered)
    ]
    pd.testing.assert_frame_equal(*x)
    assert x[0].prior_blend.std() > 0 and x[0].last_season_rating.std() > 0


def test_model_is_antisymmetric_and_learns():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 2))
    y = (rng.random(4000) < 1 / (1 + np.exp(-X[:, 0]))).astype(float)
    b = model.fit(X, y, 1)
    assert b[0] == pytest.approx(1, abs=0.15) and abs(b[1]) < 0.15
    assert np.allclose(model.fit(-X, 1 - y, 1), b, atol=1e-3)


@pytest.mark.parametrize("n", [16, 20])
def test_simulation_probabilities(n):
    p = model.simulate(np.linspace(1.5, -1.5, n), n=4000)
    assert np.allclose(p.sum(0), [8, 4, 2, 1])
    assert (np.diff(p, axis=1) <= 1e-12).all()
    assert p[0, 3] == p[:, 3].max()


def test_parse_helpers():
    assert build.split_seed("PoNY (10)") == ("PoNY", 10)
    assert build.division_of("College - Women ") == "college_women"
    assert build.division_of("Masters - Men ") is None
    ev = {"EventName": "2024 USA Ultimate Club Championships", "StartDate": "2024-10-24T06"}
    assert build.is_nationals(ev, "club_men")
    ev["EventName"] = "USA Ultimate D-III College Championships"
    ev["StartDate"] = "2024-05-18T06"
    assert not build.is_nationals(ev, "college_men")


def test_reused_ids_never_link_forward():
    from natspred.config import team_uid

    a, _ = league(season=2023, start="2023-06-01")
    b, _ = league(season=2024)
    for g, y in ((a, 2023), (b, 2024)):
        for c in ("team", "opp"):
            g[c] = [team_uid("club_men", y, i) for i in g[c]]
    s = make_store(pd.concat([a, b], ignore_index=True))
    old, new = team_uid("club_men", 2023, 3), team_uid("club_men", 2024, 3)
    s.meta = {old: {"previous": 3}, new: {"previous": 3}}
    assert s.previous(new) == old
    assert s.previous(old) is None


def test_fall_games_join_the_spring_team():
    g = pd.DataFrame(
        {
            "division": "college_men",
            "season": 2024,
            "team": [1, 2, 8],
            "opp": [5, 6, 5],
            "team_name": ["Brown", "Brown", "Yale"],
            "opp_name": ["Tufts", "MIT", "Tufts"],
            "date": pd.to_datetime(["2023-10-20", "2024-02-20", "2023-10-21"]),
        }
    )
    build.merge_fall(g)
    assert g.team.tolist() == [2, 2, 8]  # Yale has no spring id to join


def test_semipro_matching_needs_name_and_place():
    from natspred.semipro import match, name_key

    assert name_key("Ben Jagt") == name_key("Benjamin Jagt")
    ufa = pd.DataFrame({"key": [name_key("Ben Jagt")], "season": [2024], "state": ["NY"]})
    info = pd.DataFrame(
        {
            "team": [1, 2, 3],
            "state": ["NJ", "CA", "NY"],
            "group": "Men",
            "year": ["2024", "2024", "2021"],
        }
    )
    roster = pd.DataFrame(
        {"team": [1, 2, 3], "player": ["near", "far", "old"], "name": "Benjamin Jagt"}
    )
    assert match(ufa, roster, info).player.tolist() == ["near"]


def test_state_names_become_codes():
    from natspred.geo import distance_km, state_code

    names = [
        "California",
        "CA",
        "Quebec CA",
        "Qu\ufffdbec",
        "British Columbia",
        "District of Columbia",
    ]
    assert [state_code(s) for s in names] == ["CA", "CA", "QC", "QC", "BC", "DC"]
    assert state_code("Tokyo") == "Tokyo" and state_code(None) == ""
    assert distance_km(state_code("Ontario"), "NY") < 700


def test_womens_leagues_need_both_seasons(tmp_path, monkeypatch):
    import gzip
    import json

    from natspred import semipro

    def save(name, data):
        (tmp_path / "women").mkdir(exist_ok=True)
        (tmp_path / "women" / name).write_bytes(gzip.compress(json.dumps(data).encode()))

    monkeypatch.setattr(semipro, "RAW", tmp_path)
    save("wul_2022.gz", {"players": {"rows": [["a", "Ann Lee", "1", "SEA"]]}})
    save("wul_2023.gz", {"players": {"rows": [["a", "Ann Lee", "1", "SEA"]]}})
    save("pul_2023.gz", {"data": {"rows": [{"name": "Bo Diaz", "teamAbbrev": "ATL"}]}})
    w = semipro.women_players()
    assert sorted(zip(w.season, w.state)) == [(2023, "GA"), (2023, "WA")]


def test_returning_production_weights_players_by_output():
    from types import SimpleNamespace

    from natspred.features import returning_production

    store = SimpleNamespace(
        production={1: {"star": 90, "sub": 10}, 2: {"star": 5, "new": 5}, 4: {"x": 3}, 5: {"x": 1}},
        previous={2: 1, 3: None, 5: 4}.get,
    )
    # Team 3 has no history; team 5's last season has too few recorded stats to judge.
    assert returning_production(SimpleNamespace(teams=[2, 3, 5], store=store)) == {2: 0.9}


def test_api_ranking_becomes_a_published_ranking():
    from natspred.compare import COLUMNS, api_ranking

    def row(name, rating, eligible=True):
        return {"team": {"name": name}, "rating": rating, "eligible": eligible}

    data = {"s2027": [row("Yale (Ramona)", 900), row("Tufts (EWO (E))", 950), row("X", 999, False)]}
    x = api_ranking(data, "college_women", 2027, "2027-03-01")
    assert list(x.columns) == COLUMNS and x.team.tolist() == ["Tufts", "Yale"]
    assert api_ranking({"s2027": []}, "college_women", 2027, "2027-03-01") is None


def test_hand_added_2019_nationals_is_complete():
    games, events = {}, {}
    build.add_manual(games, events)
    g = pd.DataFrame(games.values()).assign(season=2019)
    g["team"], g["opp"] = g.team_name, g.opp_name
    n = build.finishes(g)
    assert (g.groupby("division").size() == 53).all()
    champions = n[n.finish == 1].set_index("division").name.to_dict()
    assert champions == {"club_men": "Sockeye", "club_mixed": "AMP", "club_women": "Brute Squad"}
    for _, d in n.groupby("division"):
        assert sorted(d.finish) == [1, 2, 3, 3] + [5] * 4 + [9] * 8
        assert d.seed.isna().all() or set(d.seed) == set(range(1, 17))


def test_published_rankings_are_compared_by_name(tmp_path):
    def row(source, day, team, rank):
        return dict(zip(compare.COLUMNS, (source, day, "club_men", 2027, team, rank)))

    old = [row("Mag", "2027-01-01", "Beta", 1)]
    new = [row("Mag", "2027-02-01", t, i + 1) for i, t in enumerate(["beta!", "Alpha", "Gama"])]
    pd.DataFrame(old + new).to_csv(tmp_path / "mag.csv", index=False)
    got = compare.latest_rankings(compare.load_rankings(tmp_path), "club_men", 2027)["Mag"]
    ours = pd.DataFrame({"team": ["Alpha", "Beta", "Gamma"], "qualify": [0.9, 0.8, 0.7]})
    x, lost = compare.with_ranking(ours, "club_men", got)
    assert list(x.change[:2]) == [-1, 1]  # we have Beta lower than they do, and Alpha higher
    assert lost["Gama"][0] == "Gamma"
