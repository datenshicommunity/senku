"""Turns an osu! map into the osu!taiko map the official game makes of it.

Ported from ppy Pty Ltd's osu! (MIT Licence, see NOTICE): `TaikoBeatmapConverter`. The calculations for sliders
look like they could be simplified, but the official game depends on the rounding errors they leave behind.
"""

from __future__ import annotations

import math

import numpy as np

from .._convert_source import CIRCLE, CLAP, FINISH, SLIDER, WHISTLE, ControlPoints, SourceBeatmap, SourceObject, to_int32
from .._legacy_beat_length import precision_adjusted_beat_length
from .beatmap import TaikoNote, TaikoObjectKind, TimingPoint

# osu! is slower than osu!taiko, so converted sliders are sped up. Single precision in the reference.
_VELOCITY_MULTIPLIER = float(np.float32(1.4))
_SWELL_HIT_MULTIPLIER = float(np.float32(1.65))
_OSU_BASE_SCORING_DISTANCE = 100.0


def convert(source: SourceBeatmap) -> tuple[list[TaikoNote], list[TimingPoint]]:
    notes: list[TaikoNote] = []
    for obj in source.objects:
        if obj.kind == SLIDER:
            notes.extend(_convert_slider(obj, source))
        elif obj.kind == CIRCLE:
            notes.append(_hit(obj.start_time, obj.hit_sound))
        else:
            notes.append(TaikoNote(
                start_time=obj.start_time, kind=TaikoObjectKind.SWELL, end_time=obj.start_time + obj.duration,
                required_hits=int(max(1.0, obj.duration / 1000 * _swell_hits_per_second(source.overall_difficulty))),
            ))
    notes.sort(key=lambda n: n.start_time)
    return notes, _timing_points(source)


def _hit(time: float, hit_sound: int) -> TaikoNote:
    kind = TaikoObjectKind.RIM if hit_sound & (WHISTLE | CLAP) else TaikoObjectKind.CENTRE
    return TaikoNote(start_time=time, kind=kind, is_strong=bool(hit_sound & FINISH), end_time=time)


def _swell_hits_per_second(overall_difficulty: float) -> float:
    position = (overall_difficulty - 5) / 5
    return (5 + (2.5 if position > 0 else 2) * position) * _SWELL_HIT_MULTIPLIER


def _convert_slider(obj: SourceObject, source: SourceBeatmap) -> list[TaikoNote]:
    # Two separate multiplications, as in the reference.
    distance = obj.length * _VELOCITY_MULTIPLIER
    distance *= obj.span_count

    timing_beat_length = source.beat_length_at(obj.start_time)
    beat_length = precision_adjusted_beat_length(timing_beat_length, obj.slider_velocity, ruleset="taiko")

    tick_rate = source.slider_tick_rate
    scoring_point_distance = _OSU_BASE_SCORING_DISTANCE * (source.slider_multiplier * _VELOCITY_MULTIPLIER) / tick_rate
    taiko_velocity = scoring_point_distance * tick_rate
    duration = to_int32(distance / taiko_velocity * beat_length)
    osu_velocity = taiko_velocity * (1000.0 / beat_length)

    # Only old maps let the slider velocity decide how many hits a slider becomes.
    if source.format_version >= 8:
        beat_length = timing_beat_length
    tick_spacing = min(beat_length / tick_rate, duration / obj.span_count)

    if not (tick_spacing > 0 and distance / osu_velocity * 1000 < 2 * beat_length):
        return [TaikoNote(start_time=obj.start_time, kind=TaikoObjectKind.DRUMROLL,
                          is_strong=bool(obj.hit_sound & FINISH), end_time=obj.start_time + duration)]

    notes = []
    time = obj.start_time
    while time <= obj.start_time + duration + tick_spacing / 8:
        notes.append(_hit(time, obj.node_sounds[len(notes) % len(obj.node_sounds)]))
        time += tick_spacing
    return notes


def _timing_points(source: SourceBeatmap) -> list[TimingPoint]:
    """osu! slider velocities become scroll speeds, but only where a slider actually uses them."""
    effects = ControlPoints((False, 1.0))  # (kiai, scroll speed)
    # Where kiai starts or ends, the scroll speed goes back to 1 until the slider velocity next changes.
    for time, kiai in zip(source.kiai.times, source.kiai.values):
        effects.add(time, (kiai, 1.0))

    scroll_speed = 1.0
    for obj in source.objects:
        if obj.kind == SLIDER and obj.slider_velocity != scroll_speed:
            scroll_speed = obj.slider_velocity
            effects.add(obj.start_time, (effects.at(obj.start_time)[0], scroll_speed))

    # An uninherited point resets the scroll speed in TaikoBeatmap, so each one is followed by the current speed.
    points: list[TimingPoint] = []
    beat_lengths = source.beat_lengths
    for time in sorted({-math.inf, *beat_lengths.times, *effects.times}):
        scroll_speed = effects.at(time)[1]
        points.append(TimingPoint(time=time, beat_length=source.beat_length_at(time), scroll_speed=1.0))
        points.append(TimingPoint(time=time, beat_length=-100.0 / scroll_speed, scroll_speed=scroll_speed))
    return points
