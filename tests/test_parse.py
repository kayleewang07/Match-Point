import pandas as pd

from matchpoint.parse import normalize_round, parse_scores


def test_duplicates_and_identity(parsed_fixture):
    a = parsed_fixture.audit
    assert a["exact_duplicate_rows_dropped"] == 1
    assert parsed_fixture.matches["match_id"].is_unique
    # "Alpha08  PLAYER" (double space) resolves to the same player as "Alpha08 PLAYER"
    p = parsed_fixture.players
    assert (p["identity_key"] == "alpha08 player").sum() == 1
    assert p.loc[p["identity_key"] == "alpha08 player", "n_name_variants"].iat[0] == 2
    # original spelling preserved on the participant row
    assert (parsed_fixture.participants["source_name"] == "Alpha08  PLAYER").any()


def test_every_match_has_two_distinct_players(parsed_fixture):
    g = parsed_fixture.participants.groupby("match_id")["player_id"].agg(["size", "nunique"])
    assert (g["size"] == 2).all() and (g["nunique"] == 2).all()
    assert parsed_fixture.participants.groupby("match_id")["is_winner"].sum().eq(1).all()


def test_reused_tournament_name_becomes_two_editions(parsed_fixture):
    t = parsed_fixture.tournaments
    fo = t[t["name"] == "Fixture Open"]
    assert len(fo) == 2 and set(fo["season"]) == {2020, 2021}
    assert fo["source_index_id"].notna().all()


def test_round_normalization_qf_is_not_qualification():
    r = normalize_round(pd.Series(["QF", "Q Qual. R32", "Q", "R1", "Group A", None, "Final"]))
    assert r["is_qualification"].tolist() == [False, True, True, False, False, False, False]
    assert r["round_stage"].tolist() == ["QF", "Qualification", "Qualification", "R64", "Group", "Unknown", "Final"]


def test_score_parsing_and_retirement(parsed_fixture):
    s = parse_scores(pd.Series(["21-15 17-21 21-16", "21-15 4-2", "11-8 7-11 11-7 11-9", "30-29 22-20"]),
                     pd.Series([21, 21, 11, 21]))
    assert s[["games1", "games2"]].values.tolist() == [[2, 1], [1, 0], [3, 1], [2, 0]]
    assert s["points1"].tolist() == [59, 25, 40, 52]
    assert parsed_fixture.audit["incomplete_score_matches"] >= 1
