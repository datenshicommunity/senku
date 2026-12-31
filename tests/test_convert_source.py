"""What the official decoder makes of an osu! map before it is converted, including what it drops."""

import pytest

from senku._convert_source import CIRCLE, SLIDER, SPINNER, is_osu_beatmap, parse_source


@pytest.mark.parametrize("general, expected", [
    (("Mode: 0",), True),
    ((), True),  # osu! is the ruleset of maps that do not name one
    (("Mode:1",), False),
    (("Mode: 3",), False),
    (("Mode: 3", "Mode: 9"), False),  # there is no ruleset 9, so the second line is skipped
])
def test_is_osu_beatmap(osu_file, general, expected):
    assert is_osu_beatmap(osu_file(general=general)) is expected


def test_mode_outside_of_the_general_section_does_not_count(osu_file):
    assert is_osu_beatmap(osu_file(difficulty=("Mode: 3",)))


@pytest.mark.parametrize("line", [
    "256,192,NaN,1,0",
    "256,192,1000,1",  # no hit sound
    "200000,192,1000,1,0",
    "256,192,1000,1,0,0",  # a sample set without the one for additions
    "256,192,1000,0,0",  # no type
    "256,192,1000,2,0,L|300:192,9001,100",
    "256,192,1000,2,0,L|,1,100",
    "256,192,1000,2,0,B|300:192|P|L|350:192,1,100",  # nothing between two curve types
    "256,192,1000,8,0",  # a spinner without an end
])
def test_unreadable_objects_are_dropped(osu_file, line):
    beatmap = parse_source(osu_file(["0,0,500,1,0,0:0:0:0:", line, "0,0,1500,1,0"]))
    assert [o.start_time for o in beatmap.objects] == [500, 1500]


def test_objects(osu_file):
    circle, slider, spinner = parse_source(osu_file([
        "600,-5,1000,5,2,0:0:0:0:",
        "100,100,2000,2,0,L|200:100,3,100,2|0|x,0:0|0:0|0:0|0:0,0:0:0:0:",
        "0,0,3000,12,4,4500,0:0:0:0:",
    ])).objects

    assert (circle.kind, circle.x, circle.y, circle.hit_sound) == (CIRCLE, 512, 0, 2)
    # The third node has a sound that is not a number, the fourth has none and takes the one of the slider.
    assert (slider.kind, slider.span_count, slider.length, slider.node_sounds) == (SLIDER, 3, 100, [2, 0, 0, 0])
    assert (spinner.kind, spinner.x, spinner.y, spinner.duration) == (SPINNER, 256, 192, 1500)


def test_slider_that_goes_nowhere_does_not_repeat(osu_file):
    slider, = parse_source(osu_file(["100,100,2000,2,0,L|100:100,50,80,2|0|0|8"])).objects
    assert (slider.span_count, slider.length, slider.node_sounds) == (1, 80, [2, 0])


def test_points_at_the_same_time(osu_file):
    """The first uninherited line decides the beat length, the last inherited one the slider velocity and kiai."""
    beatmap = parse_source(osu_file(["0,0,1000,1,0"], timing=[
        "1000,-200,4,2,0,100,0,1", "1000,500,4,2,0,100,1,0", "1000,250,4,2,0,100,1,0", "1000,-50,4,2,0,100,0,0",
    ]))
    assert beatmap.beat_length_at(1000) == 500
    assert beatmap.beat_length_at(0) == 500  # the first timing point also applies to what comes before it
    assert beatmap.objects[0].slider_velocity == 2
    assert beatmap.kiai.at(1000) is False


def test_timing_without_points(osu_file):
    beatmap = parse_source(osu_file(["0,0,1000,1,0"], timing=[]))
    assert beatmap.beat_length_at(1000) == 1000


def test_old_maps_are_shifted(osu_file):
    beatmap = parse_source(osu_file(["0,0,1000,1,0", "0,0,2000,12,0,3000"], events=["2,1200,1500"], version=4))
    assert [o.start_time for o in beatmap.objects] == [1024, 2024]
    assert beatmap.objects[1].duration == 1000
    assert beatmap.beat_lengths.times == [24]
    assert beatmap.total_break_time == 300


def test_difficulty_settings(osu_file):
    beatmap = parse_source(osu_file(difficulty=["HPDrainRate:11", "OverallDifficulty:7.3", "CircleSize:abc",
                                                "SliderMultiplier:5", "SliderTickRate:0.1"]))
    assert beatmap.drain_rate == 10
    assert beatmap.circle_size == 5
    assert beatmap.overall_difficulty == pytest.approx(7.3, rel=1e-6) and beatmap.overall_difficulty != 7.3  # float32
    assert beatmap.approach_rate == beatmap.overall_difficulty  # maps without the setting use this one
    assert (beatmap.slider_multiplier, beatmap.slider_tick_rate) == (3.6, 0.5)
