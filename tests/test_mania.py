"""Regression tests for senku.mania, pinned to values cross-validated
against real leaderboard scores at authoring time (see module docstrings
for the validation methodology).
"""

import pytest

from senku.mania.beatmap import parse_osu_file
from senku.mania.difficulty import max_combo, star_rating
from senku.mania.performance import ManiaJudgements, calculate_pp

CASES = [
    pytest.param(
        "2089432.osu",
        dict(n_perfect=6770, n_great=1468, n_good=48, n_ok=9, n_meh=1, n_miss=7),
        10.316707634272712,
        1338.5574800856127,
        id="2089432",
    ),
    pytest.param(
        "5074941.osu",
        dict(n_perfect=5732, n_great=3075, n_good=381, n_ok=92, n_meh=41, n_miss=127),
        11.74067501797634,
        1358.0120496102206,
        id="5074941",
    ),
    pytest.param(
        "5107047.osu",
        dict(n_perfect=11752, n_great=4944, n_good=151, n_ok=21, n_meh=16, n_miss=16),
        11.627630733008322,
        1659.8213129270673,
        id="5107047",
    ),
]


@pytest.mark.parametrize("fixture_name, judgements, expected_sr, expected_pp", CASES)
def test_mania_star_rating_and_pp(load_fixture, fixture_name, judgements, expected_sr, expected_pp):
    beatmap = parse_osu_file(load_fixture(fixture_name))
    sr = star_rating(beatmap)
    pp = calculate_pp(sr, ManiaJudgements(**judgements))

    assert sr == pytest.approx(expected_sr, rel=1e-9)
    assert pp == pytest.approx(expected_pp, rel=1e-9)


MOD_SR_CASES = [
    # Cross-validated against the real .NET oracle (osu-tools PerformanceCalculator
    # `simulate mania -m dt`/`-m ht`) on real production farm maps -- star_rating()
    # takes clock_rate directly and had zero DT/HT coverage before this (only nomod
    # cases above), flagged as a risk during the lets vanilla-pp migration since a
    # cubic strain-to-pp curve amplifies any SR error. Confirmed exact match (rel
    # 1e-9) for both maps at both clock rates -- the mod-adjusted clock_rate path
    # itself was already correct; the discrepancy that surfaced during migration
    # testing was in lets' own old formula (a flat SR*1.30 DT heuristic), not senku.
    pytest.param("2155836.osu", 1.0, 7.580490198258658, id="2155836-nomod"),
    pytest.param("2155836.osu", 1.5, 8.873911985786679, id="2155836-dt"),
    pytest.param("2155836.osu", 0.75, 6.05345498072308, id="2155836-ht"),
    pytest.param("3939032.osu", 1.0, 8.746183255936167, id="3939032-nomod"),
    pytest.param("3939032.osu", 1.5, 9.918616086942205, id="3939032-dt"),
    pytest.param("3939032.osu", 0.75, 7.0254872223371985, id="3939032-ht"),
]


@pytest.mark.parametrize("fixture_name, clock_rate, expected_sr", MOD_SR_CASES)
def test_mania_star_rating_clock_rate_oracle(load_fixture, fixture_name, clock_rate, expected_sr):
    beatmap = parse_osu_file(load_fixture(fixture_name))
    sr = star_rating(beatmap, clock_rate=clock_rate)
    assert sr == pytest.approx(expected_sr, rel=1e-9)


DT_PP_LIVE_ORACLE_CASES = [
    # Cross-validated against a real live score from the official server
    # (osu.ppy.sh) rather than an offline reference calculator -- stronger
    # evidence than MOD_SR_CASES above, and the first case covering the
    # full SR->PP chain with a mod applied, not just star_rating() in
    # isolation. Score id 7182497814 (user "sdota"), FREEDOM DiVE [5K Easy]
    # (bid 4692835, ranked), mods=[DT]. Fixture's md5
    # (af3389ee6a661c67679686c885cc011a) matches the score's recorded
    # beatmap checksum exactly, confirming it's the exact file that score
    # was set on. Official API reports SR 1.00755 (nomod) and PP 7.11637
    # (DT) -- both rounded to 5 decimals for display; senku matches to full
    # precision (rel 1e-9 against its own more precise computation).
    pytest.param(
        "4692835.osu",
        1.5,
        dict(n_perfect=67, n_great=47, n_good=10, n_ok=0, n_meh=0, n_miss=0),
        1.239689910878788,
        7.116370653741202,
        id="4692835-dt-live-oracle",
    ),
]


@pytest.mark.parametrize("fixture_name, clock_rate, judgements, expected_sr, expected_pp", DT_PP_LIVE_ORACLE_CASES)
def test_mania_dt_pp_matches_live_oracle(load_fixture, fixture_name, clock_rate, judgements, expected_sr, expected_pp):
    beatmap = parse_osu_file(load_fixture(fixture_name))
    sr = star_rating(beatmap, clock_rate=clock_rate)
    pp = calculate_pp(sr, ManiaJudgements(**judgements))

    assert sr == pytest.approx(expected_sr, rel=1e-9)
    assert pp == pytest.approx(expected_pp, rel=1e-9)


def test_mania_nan_timestamp_is_dropped(load_fixture):
    """Regression test for a real "aspire"/troll beatmap: a mapper literally
    wrote "NaN" as a note's time field (float("NaN") parses successfully in
    both Python and C#).

    First fix (safe_round in the unstable sort's comparator) only stopped a
    crash -- round() on NaN raises in Python, where C#'s Math.Round(double)
    just returns NaN unchanged -- but left the NaN-timestamped note in the
    beatmap, silently producing a wrong star_rating of exactly 0.0 (found
    via a full accuracy sweep against the real .NET oracle, which gives a
    nonzero rating for this exact map: the note simply isn't there in the
    reference). A hit object's time field does NOT allow NaN the way a green
    timing line's beatLength does -- Parsing.ParseDouble throws
    OverflowException for it, and LegacyDecoder's per-line try/catch drops
    the whole object, same mechanism as the extreme-coordinate/pixel-length
    drop in osu/beatmap.py. Fixed by rejecting NaN/out-of-range x/time/
    end_time during HitObjects parsing instead of just tolerating NaN at
    sort time.
    """
    beatmap = parse_osu_file(load_fixture("mania_nan_timestamp_edge_case.osu"))

    assert len(beatmap.notes) == 3  # the NaN-timestamped note is dropped; 3 valid notes remain
    assert max_combo(beatmap) == 3

    sr = star_rating(beatmap)
    assert sr == pytest.approx(0.17433945686679722, rel=1e-9)


@pytest.mark.parametrize("sliders, settings, expected", [
    # Few sliders and spinners always give 7 columns, more of them leave it to the circle size and overall difficulty.
    (1, dict(cs=4, od=1), 7),
    (2, dict(cs=4, od=6), 7),
    (2, dict(cs=4, od=5), 6),
    (5, dict(cs=5, od=6), 7),
    (5, dict(cs=4, od=2), 4),
    (5, dict(cs=4, od=4), 5),
    (5, dict(cs=4, od=9), 7),
    (7, dict(cs=4, od=5), 5),
    (7, dict(cs=4, od=4), 4),
    # Halves are rounded to the even number: 4.5 to 4 and 5.5 to 6.
    (2, dict(cs=4, od=5.5), 7),
    (7, dict(cs=4.5, od=4.5), 4),
])
def test_mania_convert_column_count(osu_file, sliders, settings, expected):
    objects = ["0,0,%d,2,0,L|100:0,1,100" % (i * 1000) for i in range(sliders)]
    objects += ["0,0,%d,1,0" % (i * 1000) for i in range(sliders, 10)]
    text = osu_file(objects, difficulty=["CircleSize:%s" % settings["cs"], "OverallDifficulty:%s" % settings["od"]])

    assert parse_osu_file(text).column_count == expected
    assert parse_osu_file(text, mods=frozenset({"9K", "DT"})).column_count == 9


def test_mania_convert_to_one_column(osu_file):
    """One column leaves nothing to chance: a note for a circle, a hold for a slider or a spinner that lasts 100 ms."""
    text = osu_file([
        "0,0,500,1,0", "0,0,1000,2,0,L|140:0,2,140", "256,192,3000,12,0,3099", "256,192,4000,12,0,4100",
    ])
    beatmap = parse_osu_file(text, mods=frozenset({"1K"}))

    assert beatmap.is_convert
    assert [(n.start_time, n.end_time, n.column) for n in beatmap.notes] == [
        (500, 500, 0), (1000, 2000, 0), (3000, 3000, 0), (4000, 4100, 0)]


def test_mania_map_without_mode_is_an_osu_map(load_fixture):
    text = load_fixture("5136658.osu")
    assert "Mode: 0\n" in text
    assert parse_osu_file(text.replace("Mode: 0\n", "")) == parse_osu_file(text)


def test_mania_key_mods_do_not_change_native_maps(load_fixture):
    text = load_fixture("4692835.osu")
    beatmap = parse_osu_file(text)
    assert not beatmap.is_convert
    assert parse_osu_file(text, mods=frozenset({"4K"})) == beatmap


def test_mania_convert_matches_official(osu_file):
    """The map and the result of the reference's own conversion test ("basic")."""
    text = osu_file([
        "96,192,500,6,0,L|416:192,2,320",
        "256,192,3000,12,0,4000,0:0:0:0:",
        "256,192,4500,12,0,5500,0:0:0:0:",
        "256,192,6000,12,0,6500,0:0:0:0:",
        "256,128,7000,6,0,L|352:128,4,80",
        "32,192,8500,6,0,B|32:384|256:384|256:192|256:192|256:0|512:0|512:192,1,800",
        "256,192,11500,12,0,12000,0:0:0:0:",
        "512,320,12500,6,0,B|0:256|0:256|512:96|512:96|256:32,1,1280",
        "256,256,17000,6,0,L|160:256,4,80",
        "256,192,18500,12,0,19450,0:0:0:0:",
        "216,231,19875,6,0,B|216:135|280:135|344:135|344:199|344:263|248:327|248:327|120:327|120:327|56:39|408:39|408:39"
        "|472:150|408:342,1,1280",
    ], ["500,500,4,2,1,50,1,0", "13426,-100,4,3,1,45,0,0", "14884,-100,4,2,1,50,0,0"], [
        "HPDrainRate:6", "CircleSize:4", "OverallDifficulty:7", "ApproachRate:8.3", "SliderMultiplier:1.6", "SliderTickRate:1",
    ])
    assert sorted((n.start_time, n.end_time, n.column) for n in parse_osu_file(text).notes) == [
        (500, 2500, 0), (1500, 2500, 1), (3000, 4000, 2), (4500, 5500, 4), (6000, 6500, 2), (7000, 8000, 2),
        (8500, 11000, 0), (11500, 12000, 1), (12500, 16500, 4), (17000, 18000, 2), (18500, 19450, 0),
        (19875, 23875, 0), (19875, 23875, 1),
    ]


# senku's own output. The conversion and the star rating were compared with the official calculator on 351 other osu!
# maps with every key mod: identical notes, and star ratings within 1e-14.
_CONVERTS = [
    ("5127976.osu", set(), 1.0, 7, 170, 1.6991045108015073),
    ("5381367.osu", set(), 1.0, 7, 1456, 4.760037369414616),
    ("5381367.osu", {"4K"}, 1.5, 4, 1218, 6.226655566722928),
    ("5424081.osu", {"9K"}, 1.0, 9, 1648, 4.26294448976192),
    ("5136658.osu", {"1K"}, 1.0, 1, 111, 1.4121294902299337),
    ("old_format_slider_ticks_edge_case.osu", set(), 1.0, 7, 21, 0.740052350298439),
]


@pytest.mark.parametrize("fixture_name, mods, clock_rate, expected_columns, expected_notes, expected_sr", _CONVERTS)
def test_mania_convert_star_rating(load_fixture, fixture_name, mods, clock_rate, expected_columns, expected_notes, expected_sr):
    beatmap = parse_osu_file(load_fixture(fixture_name), mods=frozenset(mods))

    assert (beatmap.column_count, len(beatmap.notes)) == (expected_columns, expected_notes)
    assert star_rating(beatmap, clock_rate) == pytest.approx(expected_sr, rel=1e-9)
