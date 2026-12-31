"""Regression tests for senku.taiko, pinned to values cross-validated
against real leaderboard scores at authoring time.
"""

import pytest

from senku.taiko.beatmap import parse_osu_file
from senku.taiko.difficulty import calculate
from senku.taiko.performance import TaikoJudgements, calculate_pp

CASES = [
    pytest.param(
        "4478259.osu", frozenset(), False,
        dict(n_great=940, n_ok=40, n_meh=0, n_miss=7),
        10.14411243345877,
        952.3863462916001,
        id="4478259-nomod",
    ),
    pytest.param(
        "4485117.osu", frozenset(), False,
        dict(n_great=2006, n_ok=31, n_meh=0, n_miss=0),
        8.491874836319077,
        760.029250597632,
        id="4485117-nomod",
    ),
    # HR scales OD (standard *1.4 capped at 10) AND SliderMultiplier (*1.8666666666666665,
    # a `double`-precision constant, not the float32 CS/AR/OD/HP scaling) -- the latter
    # feeds EffectiveBPM, which the Reading skill is very sensitive to (SR still moves
    # even when OD is already saturated at 10). Cross-validated against the real .NET
    # PerformanceCalculator: sr=10.727443687256669, pp_total=1111.784683277077.
    pytest.param(
        "4478259.osu", frozenset({"HR"}), False,
        dict(n_great=940, n_ok=40, n_meh=0, n_miss=7),
        10.727443687256669,
        1111.784683277077,
        id="4478259-HR",
    ),
    # EZ: OD *0.5, SliderMultiplier *0.8. Cross-validated: sr=10.035638641162588,
    # pp_total=784.926936584448.
    pytest.param(
        "4478259.osu", frozenset({"EZ"}), False,
        dict(n_great=940, n_ok=40, n_meh=0, n_miss=7),
        10.035638641162588,
        784.926936584448,
        id="4478259-EZ",
    ),
]

# Real production "farm" maps flagged for disproportionate relax std PP on datenshi (lets'
# own relax adapter gives wildly higher numbers than senku/oracle -- a lets-side bug, tracked
# separately). Added as regression coverage of senku's taiko RX handling (is_relax=True) on
# real content beyond the existing pinned test_taiko_relax case.
RX_CASES = [
    # Cross-validated against real .NET PerformanceCalculator: sr=4.662782825336713, pp=303.585859416989.
    pytest.param("3557681.osu", dict(n_great=658, n_ok=0, n_meh=0, n_miss=0),
                 4.662782825336713, 303.5858594169889, id="3557681-RX"),
    # Cross-validated against real .NET PerformanceCalculator: sr=4.042986521844872, pp=260.8221828928937.
    pytest.param("178067.osu", dict(n_great=1788, n_ok=0, n_meh=0, n_miss=0),
                 4.042986521844872, 260.82218289289386, id="178067-RX"),
]


@pytest.mark.parametrize("fixture_name, judgements, expected_sr, expected_pp", RX_CASES)
def test_taiko_relax_real_farm_maps(load_fixture, fixture_name, judgements, expected_sr, expected_pp):
    beatmap = parse_osu_file(load_fixture(fixture_name), mods=frozenset())
    attributes = calculate(beatmap, clock_rate=1.0, is_relax=True)
    result = calculate_pp(attributes, TaikoJudgements(**judgements), overall_difficulty=beatmap.overall_difficulty, clock_rate=1.0)

    assert attributes.star_rating == pytest.approx(expected_sr, rel=1e-9)
    assert result["total"] == pytest.approx(expected_pp, rel=1e-9)


@pytest.mark.parametrize("fixture_name, mods, is_convert, judgements, expected_sr, expected_pp", CASES)
def test_taiko_star_rating_and_pp(load_fixture, fixture_name, mods, is_convert, judgements, expected_sr, expected_pp):
    beatmap = parse_osu_file(load_fixture(fixture_name), mods=mods)
    attributes = calculate(beatmap, is_convert=is_convert)
    result = calculate_pp(attributes, TaikoJudgements(**judgements), overall_difficulty=beatmap.overall_difficulty)

    assert attributes.star_rating == pytest.approx(expected_sr, rel=1e-9)
    assert result["total"] == pytest.approx(expected_pp, rel=1e-9)


def test_taiko_duplicate_timestamp_does_not_crash(load_fixture):
    """Regression test for a crash on a real "aspire"/troll beatmap: two
    notes at the exact same timestamp give delta_time=0, and
    `obj.delta_time / previous.delta_time` raised ZeroDivisionError.
    Fixed via safe_divide (C# double division semantics: division by
    exact zero yields Infinity/NaN, not an exception).
    """
    beatmap = parse_osu_file(load_fixture("taiko_duplicate_timestamp_edge_case.osu"))
    attributes = calculate(beatmap)

    assert attributes.star_rating == pytest.approx(0.4416774106511118, rel=1e-9)


def test_taiko_relax(load_fixture):
    """RX is a genuine difficulty-level change in taiko (not performance-only like
    osu!std's RX) -- it zeroes colour's contribution and divides stamina's by 1.5
    inside the strain-peak combination (`combine_peaks` / `is_relax` in difficulty.py),
    which was already implemented and just needed validating. Cross-validated against
    the real .NET PerformanceCalculator: sr=7.311559353348244 (mod-independent of
    judgements, as expected), pp_total=528.3832547087891 (partial combo) /
    703.7161731015071 (full combo).
    """
    beatmap = parse_osu_file(load_fixture("4478259.osu"))
    attributes = calculate(beatmap, is_relax=True)

    assert attributes.star_rating == pytest.approx(7.311559353348244, rel=1e-9)

    partial = calculate_pp(attributes, TaikoJudgements(n_great=940, n_ok=40, n_meh=0, n_miss=7),
                            overall_difficulty=beatmap.overall_difficulty)
    assert partial["total"] == pytest.approx(528.3832547087891, rel=1e-9)

    full_combo = calculate_pp(attributes, TaikoJudgements(n_great=987, n_ok=0, n_meh=0, n_miss=0),
                               overall_difficulty=beatmap.overall_difficulty)
    assert full_combo["total"] == pytest.approx(703.7161731015071, rel=1e-9)


def test_taiko_drumrolls_do_not_crash_colour_ratio_penalty(load_fixture):
    """Regression test for a real crash found on ~60% of real-world taiko maps:
    colour.py's consistent-ratio-penalty backward search walks the raw
    (unfiltered) object chain and can land on a drumroll/swell, which never
    had `rhythm_data` assigned (previously only computed for hit objects).
    Fixed by splitting ratio assignment (all objects, matching the reference's
    per-object Ratio computed at construction time) from rhythm/pattern
    grouping (hit objects only) in rhythm.py -- see assign_ratios().
    """
    beatmap = parse_osu_file(load_fixture("taiko_drumroll_edge_case.osu"))
    attributes = calculate(beatmap)

    assert attributes.star_rating == pytest.approx(0.7746140919529283, rel=1e-9)

    result = calculate_pp(attributes, TaikoJudgements(n_great=8, n_ok=0, n_meh=0, n_miss=0),
                           overall_difficulty=beatmap.overall_difficulty)
    assert result["total"] == pytest.approx(4.644102321533991, rel=1e-9)


def _summary(beatmap):
    return [(n.start_time, n.kind.name, n.is_strong) for n in beatmap.notes]


def test_taiko_convert_objects(osu_file):
    """Worked out by hand: at 120 BPM and slider velocity 1.4, 140 pixels take one beat (500 ms)."""
    beatmap = parse_osu_file(osu_file([
        "0,0,0,1,0", "0,0,500,1,2", "0,0,1000,1,12",
        # Shorter than two beats: a hit for every beat, or for every end of the slider if those are closer together.
        "0,0,2000,2,0,L|140:0,1,140,0|4",
        "0,0,3000,2,0,L|70:0,3,70,8|0|2|0",
        # Two beats and longer stays a drum roll.
        "0,0,5000,2,4,L|280:0,1,280",
        # 8.25 hits for each second at overall difficulty 5.
        "256,192,8000,12,0,10000",
    ]))

    assert beatmap.is_convert
    assert _summary(beatmap) == [
        (0, "CENTRE", False), (500, "RIM", False), (1000, "RIM", True),
        (2000, "CENTRE", False), (2500, "CENTRE", True),
        (3000, "RIM", False), (3250, "CENTRE", False), (3500, "RIM", False), (3750, "CENTRE", False),
        (5000, "DRUMROLL", True), (8000, "SWELL", False),
    ]
    assert beatmap.notes[-2].end_time == 6000
    assert (beatmap.notes[-1].end_time, beatmap.notes[-1].required_hits) == (10000, 16)


@pytest.mark.parametrize("version, expected", [(14, "CENTRE"), (7, "DRUMROLL")])
def test_taiko_convert_slider_velocity_decides_in_old_maps_only(osu_file, version, expected):
    """At slider velocity 2, 280 pixels are one beat. Before format v8 that is compared to half a beat."""
    text = osu_file(["0,0,2000,2,0,L|280:0,1,280"], ["0,500,4,2,0,100,1,0", "1000,-50,4,2,0,100,0,0"], version=version)
    assert parse_osu_file(text).notes[0].kind.name == expected


def test_taiko_convert_scroll_speed(osu_file):
    """Slider velocities become scroll speeds at the first slider that uses them, and kiai takes them back to 1."""
    beatmap = parse_osu_file(osu_file(
        ["0,0,1500,1,0", "0,0,2000,2,0,L|140:0,1,140", "0,0,5000,2,0,L|140:0,1,140"],
        ["1000,500,4,2,0,100,1,0", "1000,-50,4,2,0,100,0,0", "3000,250,4,2,0,100,1,0", "3000,-50,4,2,0,100,0,0",
         "4000,-50,4,2,0,100,0,1"],
    ))
    assert [beatmap.bpm_and_slider_velocity_at(t) for t in (0, 1500, 2000, 3000, 4000, 5000)] == [
        (120, 1), (120, 1), (120, 2), (240, 2), (240, 1), (240, 1)]


def test_taiko_convert_does_not_see_difficulty_mods(osu_file):
    text = osu_file(["0,0,2000,2,0,L|280:0,1,280", "256,192,8000,12,0,10000"])
    nomod, hard_rock = parse_osu_file(text), parse_osu_file(text, mods=frozenset({"HR"}))

    assert hard_rock.notes == nomod.notes
    assert (hard_rock.overall_difficulty, hard_rock.slider_multiplier) == pytest.approx((7, 1.4 * 1.8666666666666665))


def test_taiko_difficulty_knows_converted_maps(load_fixture):
    converted = parse_osu_file(load_fixture("5136658.osu"))
    attributes = calculate(converted)

    assert attributes == calculate(converted, is_convert=True)
    assert attributes != calculate(converted, is_convert=False)

    judgements = TaikoJudgements(n_great=100)
    default, convert, native = (
        calculate_pp(attributes, judgements, converted.overall_difficulty, hidden=True, **options)["total"]
        for options in ({}, {"is_convert": True}, {"is_convert": False})
    )
    assert default == convert != native

    made_for_taiko = parse_osu_file(load_fixture("4478259.osu"))
    assert not made_for_taiko.is_convert and not calculate(made_for_taiko).is_convert


# Maps and results of the reference's own conversion tests ("slider-conversion-v14" and "slider-conversion-v6").
# The results there are in whole milliseconds and allow a difference of 2.
_OFFICIAL_CONVERSIONS = [
    pytest.param(14, [
        "48,32,2000,6,0,B|168:32,1,120,4|2",
        "312,68,4000,2,0,B|288:52|256:44|216:52|200:68,1,120,0|8",
        "184,224,6000,2,0,L|336:308,2,160,2|2|0,0:0|0:0|0:0,0:0:0:0:",
        "328,36,8000,6,0,L|332:16,32,10.7812504112721,0|0,0:0,0:0:0:0:",
    ], [
        "0,333.333333333333,4,1,0,50,1,0", "2000,-100,4,2,0,80,0,0", "6000,389.61038961039,4,2,1,60,1,0",
        "8000,428.571428571429,4,3,1,65,1,0", "8000,-133.333333333333,4,1,1,45,0,0",
    ], ["HPDrainRate:7", "CircleSize:4", "OverallDifficulty:8", "ApproachRate:9.2", "SliderMultiplier:2.3", "SliderTickRate:1"], [
        (2000, "CENTRE", True), (2173, "RIM", False), (4000, "CENTRE", False), (4173, "RIM", False),
        (6000, "RIM", False), (6271, "RIM", False), (6542, "CENTRE", False), (8000, "DRUMROLL", False),
    ], id="v14"),
    pytest.param(6, [
        "376,64,0,6,0,B|256:32|136:64,1,240,6|0", "256,120,2000,6,8,C|264:192|336:192,2,120,8|8|6",
    ], ["0,487.884208814441,4,1,0,60,1,0", "2000,-100,4,1,0,65,0,1"],
       ["HPDrainRate:3", "CircleSize:4", "OverallDifficulty:1", "SliderMultiplier:1.2", "SliderTickRate:3"], [
        (0, "RIM", True), (162, "CENTRE", False), (325, "RIM", True), (487, "CENTRE", False), (650, "RIM", True),
        (813, "CENTRE", False), (975, "RIM", True), (2000, "RIM", False), (2162, "RIM", False), (2325, "RIM", True),
        (2487, "RIM", False), (2650, "RIM", False), (2813, "RIM", True), (2975, "RIM", False),
    ], id="v6"),
]


@pytest.mark.parametrize("version, objects, timing, difficulty, expected", _OFFICIAL_CONVERSIONS)
def test_taiko_convert_matches_official(osu_file, version, objects, timing, difficulty, expected):
    notes = parse_osu_file(osu_file(objects, timing, difficulty, version=version)).notes

    assert [(n.kind.name, n.is_strong) for n in notes] == [(kind, strong) for _, kind, strong in expected]
    assert [n.start_time for n in notes] == pytest.approx([time for time, _, _ in expected], rel=0, abs=2)


def test_taiko_convert_difficulty_does_not_tell_drum_rolls_from_swells(osu_file):
    """Both have no hit type in the reference, so it makes no difference to the colour patterns which one it is."""
    def stars(use_swells):
        objects = []
        for i in range(12):
            start = i * 2000
            if use_swells and i % 2:
                objects.append("256,192,%d,12,0,%d" % (start, start + 1000))
            else:
                objects.append("0,0,%d,2,0,L|280:0,1,280" % start)
            objects += ["0,0,%d,1,%d" % (start + 1250 + 125 * j, 8 * (j // 2)) for j in range(4)]
        beatmap = parse_osu_file(osu_file(objects))
        assert {n.kind.name for n in beatmap.notes} >= ({"DRUMROLL", "SWELL"} if use_swells else {"DRUMROLL"})
        return calculate(beatmap).star_rating

    assert stars(True) == stars(False)


# senku's own output. The conversion and the star rating were compared with the official calculator on 351 other osu!
# maps with six mods: identical objects, and star ratings within 1e-14.
_CONVERTS = [
    ("5127976.osu", set(), 1.0, 158, 1.3253092493428176),
    ("5381367.osu", set(), 1.0, 1335, 7.735417515070017),
    ("5381367.osu", {"HR"}, 1.0, 1335, 7.810266581869129),
    ("5381367.osu", set(), 1.5, 1335, 10.194331510930036),
    ("5645843.osu", set(), 0.75, 1398, 5.788509495564246),
    ("5129554.osu", {"EZ"}, 1.5, 272, 7.132613047720696),
    ("old_format_slider_ticks_edge_case.osu", set(), 1.0, 36, 0.9093847550381613),
]


@pytest.mark.parametrize("fixture_name, mods, clock_rate, expected_objects, expected_sr", _CONVERTS)
def test_taiko_convert_star_rating(load_fixture, fixture_name, mods, clock_rate, expected_objects, expected_sr):
    beatmap = parse_osu_file(load_fixture(fixture_name), mods=frozenset(mods))

    assert len(beatmap.notes) == expected_objects
    assert calculate(beatmap, clock_rate=clock_rate).star_rating == pytest.approx(expected_sr, rel=1e-9)
