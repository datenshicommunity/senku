"""Regression tests for senku.catch, pinned to values cross-validated
against real leaderboard scores at authoring time.
"""

import pytest

from senku.catch.beatmap import parse_osu_file
from senku.catch.difficulty import calculate
from senku.catch.performance import CatchJudgements, calculate_pp

CASES = [
    pytest.param(
        "341072.osu", frozenset(),
        dict(n_fruit=983, n_large_droplet=0, n_small_droplet=242, n_small_droplet_miss=0, n_miss=0),
        983,
        5.272840742728842,
        308.7067793217544,
        id="341072-nomod",
    ),
    pytest.param(
        "4921835.osu", frozenset(),
        dict(n_fruit=2544, n_large_droplet=77, n_small_droplet=79, n_small_droplet_miss=1, n_miss=1),
        2592,
        10.075895854357011,
        1408.4302505955438,
        id="4921835-nomod",
    ),
    # EZ scales CS/AR only (no RNG position jitter). Cross-validated against the
    # real .NET PerformanceCalculator: sr=4.742913161042276, pp=271.58405274144184.
    pytest.param(
        "341072.osu", frozenset({"EZ"}),
        dict(n_fruit=983, n_large_droplet=0, n_small_droplet=242, n_small_droplet_miss=0, n_miss=0),
        983,
        4.742912785864638,
        271.58400973979326,
        id="341072-EZ",
    ),
    # HR scales CS/AR (standard formula) AND runs CatchBeatmapProcessor's legacy
    # xorshift-RNG position-jitter pass (seed 1337) on every fruit/tiny-droplet/
    # banana in time order -- see _legacy_random.py + beatmap.py's
    # _apply_hard_rock_offset/_apply_random_offset/_apply_offset. Cross-validated
    # against the real .NET PerformanceCalculator: sr=5.491569610510469,
    # pp=368.35644056973155 (~3e-8 / ~6e-8 relative diff).
    pytest.param(
        "341072.osu", frozenset({"HR"}),
        dict(n_fruit=983, n_large_droplet=0, n_small_droplet=242, n_small_droplet_miss=0, n_miss=0),
        983,
        5.4915694384648175,
        368.35641747273104,
        id="341072-HR",
    ),
]


@pytest.mark.parametrize("fixture_name, mods, judgements, combo, expected_sr, expected_pp", CASES)
def test_catch_star_rating_and_pp(load_fixture, fixture_name, mods, judgements, combo, expected_sr, expected_pp):
    beatmap = parse_osu_file(load_fixture(fixture_name), mods=mods)
    attributes = calculate(beatmap)
    pp = calculate_pp(attributes, CatchJudgements(**judgements), max_combo_achieved=combo, approach_rate=beatmap.approach_rate)

    assert attributes.star_rating == pytest.approx(expected_sr, rel=1e-9)
    assert pp == pytest.approx(expected_pp, rel=1e-9)


# Relax (RX) support for catch, checked below. An earlier version of this module
# dampened movement-strain terms for is_relax=True as a first-guess heuristic (no
# official reference existed to check it against at the time). Verified directly
# against the official client source since (ppy/osu, checked 2026-08-02):
# CatchDifficultyCalculator.cs and CatchPerformanceCalculator.cs contain zero
# relax-mod-aware code -- unlike osu's Aim/Speed/Flashlight/Reading skills and
# OsuPerformanceCalculator, or taiko's TaikoDifficultyCalculator, which all do.
# CatchModRelax only hooks CatchScoreMultiplierCalculator (legacy scoring, 0.1x)
# and gameplay input remapping -- never difficulty/pp. is_relax is now a
# confirmed no-op for catch, matching the real game exactly, not a heuristic.

def test_catch_relax_matches_nomod(load_fixture):
    """is_relax must produce byte-identical output to nomod for catch -- the official
    client has no relax-aware catch difficulty/performance code at all (see module
    comment above), so unlike osu/taiko, there is nothing for senku to model here."""
    beatmap = parse_osu_file(load_fixture("341072.osu"), mods=frozenset())
    nomod = calculate(beatmap)
    relaxed = calculate(beatmap, is_relax=True)

    assert relaxed.star_rating == nomod.star_rating
    assert relaxed.max_combo == nomod.max_combo


def test_catch_relax_matches_nomod_direction_change_patterns(load_fixture):
    """Same as test_catch_relax_matches_nomod, on the zigzag/monotonic movement-pattern
    fixtures that used to isolate the (now-removed) RX-specific dampening terms --
    kept as regression coverage that is_relax is a true no-op regardless of movement
    pattern, not just on one map."""
    zigzag = parse_osu_file(load_fixture("catch_rx_zigzag_edge_case.osu"), mods=frozenset())
    monotonic = parse_osu_file(load_fixture("catch_rx_monotonic_edge_case.osu"), mods=frozenset())

    assert calculate(zigzag, is_relax=True).star_rating == calculate(zigzag).star_rating
    assert calculate(monotonic, is_relax=True).star_rating == calculate(monotonic).star_rating


def test_catch_old_format_map_matches_official(load_fixture):
    """Format v7 std map: slider ticks ignore slider velocity, and AR follows OD because the map has no AR line.
    Expected values are the official calculator's output (2026.1204.0 packages).
    """
    beatmap = parse_osu_file(load_fixture("old_format_slider_ticks_edge_case.osu"))
    attributes = calculate(beatmap)
    pp = calculate_pp(attributes, CatchJudgements(n_fruit=24), max_combo_achieved=40, approach_rate=beatmap.approach_rate)

    assert beatmap.approach_rate == 7.0
    assert attributes.max_combo == 42
    assert attributes.star_rating == pytest.approx(2.3261898082285235, rel=1e-6)
    assert pp == pytest.approx(53.916168621861104, rel=1e-6)


def test_catch_convert_stays_in_the_playfield(osu_file):
    """A slider made for osu! can leave the playfield, its fruits and droplets cannot (CatchHitObject.EffectiveX)."""
    objects = ["400,100,1000,2,0,L|680:100,1,280", "100,100,3000,2,0,L|-180:100,1,280", "256,100,5000,1,0"]
    convert = parse_osu_file(osu_file(objects))
    native = parse_osu_file(osu_file(objects, general=("Mode: 2",)))

    palpable = [[o.x for o in b.objects if o.kind.name in ("FRUIT", "DROPLET")] for b in (convert, native)]
    assert palpable[0] == pytest.approx([400, 512, 512, 100, 0, 0, 256])
    assert palpable[1] == pytest.approx([400, 540, 680, 100, -40, -180, 256])
    assert calculate(convert).star_rating < calculate(native).star_rating


def test_catch_convert_slider_before_the_first_timing_point(osu_file):
    """The first timing point also applies to what comes before it: a droplet every half beat of 400 ms."""
    text = osu_file(["100,100,999,2,0,L|240:100,1,140"], ["1000,400,4,2,0,100,1,0"], ["SliderTickRate:2"])
    palpable = [o.start_time for o in parse_osu_file(text).objects if o.kind.name in ("FRUIT", "DROPLET")]
    assert palpable == pytest.approx([999, 1199, 1399])


# senku's own output. The star ratings were compared with the official calculator on 351 other osu! maps with four
# mods: the combo is identical, and star ratings are within 1e-5 except for two (6e-4 at most).
_CONVERTS = [
    ("5127976.osu", set(), 1.0, 158, 1.1525863056031476),
    ("5381367.osu", {"HR"}, 1.0, 1371, 8.03617915760605),
    ("5129554.osu", set(), 1.5, 272, 3.58566973899099),
    ("std_back_and_forth_edge_case.osu", set(), 1.0, 48, 2.1164453025717616),
]


@pytest.mark.parametrize("fixture_name, mods, clock_rate, expected_combo, expected_sr", _CONVERTS)
def test_catch_convert_star_rating(load_fixture, fixture_name, mods, clock_rate, expected_combo, expected_sr):
    beatmap = parse_osu_file(load_fixture(fixture_name), mods=frozenset(mods))
    attributes = calculate(beatmap, clock_rate=clock_rate)

    assert beatmap.is_convert
    assert attributes.max_combo == expected_combo
    assert attributes.star_rating == pytest.approx(expected_sr, rel=1e-9)
