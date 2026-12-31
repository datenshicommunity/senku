"""Reads an osu! map the way the official game does before it converts the map to another ruleset.

The converters (`mania/_convert.py`, `taiko/_convert.py`) feed what is read here into a seeded random number
generator and into hard thresholds, so a value that is off in the last bit, or one object too many, changes
everything that follows. This therefore reproduces the official decoder down to what it drops: a line it cannot
read is skipped as a whole, and which of two timing points at the same time wins depends on their order.

Ported from ppy Pty Ltd's osu! (MIT Licence, see NOTICE): `LegacyBeatmapDecoder`, `ConvertHitObjectParser`,
`ControlPointInfo`.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._legacy_beat_length import parse_format_version
from ._slider_path import slider_curve_would_throw

CIRCLE = 1 << 0
SLIDER = 1 << 1
SPINNER = 1 << 3
HOLD = 1 << 7

WHISTLE = 1 << 1
FINISH = 1 << 2
CLAP = 1 << 3

_MAX_COORDINATE_VALUE = 131072.0
_MAX_PARSE_VALUE = 2147483647.0
_MAX_SLIDER_REPEATS = 9000

# Maps older than format v5 were timed against a client that played them this much earlier.
_EARLY_VERSION_OFFSET = 24.0
# From this format on, positions are no longer cut down to whole osu! pixels.
_FIRST_FRACTIONAL_POSITION_VERSION = 128

_DEFAULT_BEAT_LENGTH = 1000.0

_SPACE = "[\t-\r ]*"
_REAL_NUMBER = re.compile(_SPACE + r"[+-]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][+-]?\d+)?" + _SPACE, re.ASCII)
_INTEGER = re.compile(_SPACE + r"[+-]?\d+" + _SPACE, re.ASCII)


class ControlPoints:
    """Control points of one kind, at most one for each time."""

    def __init__(self, default: Any) -> None:
        self.default = default
        self.times: list[float] = []
        self.values: list[Any] = []

    def at(self, time: float) -> Any:
        i = bisect_right(self.times, time) - 1
        return self.values[i] if i >= 0 else self.default

    def set(self, time: float, value: Any) -> None:
        i = bisect_left(self.times, time)
        if i < len(self.times) and self.times[i] == time:
            self.values[i] = value
        else:
            self.times.insert(i, time)
            self.values.insert(i, value)

    def add(self, time: float, value: Any) -> None:
        """Adds a point, unless it changes nothing compared to the points that are already there."""
        if value != self.at(time):
            self.set(time, value)


@dataclass
class SourceObject:
    kind: int  # CIRCLE, SLIDER, SPINNER or HOLD
    start_time: float
    x: float
    y: float
    hit_sound: int
    duration: float = 0.0  # spinners and holds only
    # Sliders only.
    length: float = 0.0  # as written in the file, not measured along the path; 0 when missing
    span_count: int = 1
    node_sounds: list[int] = field(default_factory=list)  # head, every repeat, tail
    slider_velocity: float = 1.0


@dataclass
class SourceBeatmap:
    format_version: int = 14
    # Single precision, widened to Python floats.
    drain_rate: float = 5.0
    circle_size: float = 5.0
    overall_difficulty: float = 5.0
    approach_rate: float = 5.0
    # Double precision.
    slider_multiplier: float = 1.4
    slider_tick_rate: float = 1.0
    total_break_time: float = 0.0
    objects: list[SourceObject] = field(default_factory=list)  # sorted by start_time
    beat_lengths: ControlPoints = field(default_factory=lambda: ControlPoints(_DEFAULT_BEAT_LENGTH))
    kiai: ControlPoints = field(default_factory=lambda: ControlPoints(False))

    def beat_length_at(self, time: float) -> float:
        """Unlike every other kind of point, the first timing point also applies to everything before it."""
        if self.beat_lengths.times and time < self.beat_lengths.times[0]:
            return self.beat_lengths.values[0]
        return self.beat_lengths.at(time)


def to_int32(value: float) -> int:
    """A cast to a 32-bit integer: truncates, and stops at the limits for values that do not fit."""
    if math.isnan(value):
        return 0
    return int(min(max(value, -2147483648.0), 2147483647.0))


def _parse_double(text: str, limit: float = _MAX_PARSE_VALUE, allow_nan: bool = False) -> float:
    if _REAL_NUMBER.fullmatch(text):
        value = float(text.replace(",", ""))
    elif allow_nan and text.strip().lower() in ("nan", "+nan", "-nan"):
        return math.nan
    else:
        raise ValueError("not a number: %r" % text)
    if abs(value) > limit:
        raise ValueError("out of range: %r" % text)
    return value


def _parse_float(text: str, limit: float = _MAX_PARSE_VALUE) -> float:
    return float(np.float32(_parse_double(text, limit)))


def _parse_int(text: str) -> int:
    if not _INTEGER.fullmatch(text):
        raise ValueError("not an integer: %r" % text)
    value = int(text)
    if abs(value) > _MAX_PARSE_VALUE:
        raise ValueError("out of range: %r" % text)
    return value


def _sections(text: str):
    """Yields (section, line) for every line with content."""
    section = "General"
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if section != "Metadata" and line.find("//") > 0:
            line = line[:line.find("//")]
        line = line.rstrip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        yield section, line


def _key_value(line: str) -> tuple[str, str]:
    key, _, value = line.partition(":")
    return key.strip(), value.strip()


def is_osu_beatmap(text: str) -> bool:
    """Whether the map was made for osu!, which is also what a map that does not name its ruleset is."""
    mode = 0
    for section, line in _sections(text):
        if section == "General":
            key, value = _key_value(line)
            if key == "Mode" and _INTEGER.fullmatch(value) and 0 <= int(value) <= 3:
                mode = int(value)
        elif section == "HitObjects":
            break
    return mode == 0


def parse_source(text: str) -> SourceBeatmap:
    first_line = text.lstrip("\ufeff").lstrip().split("\n", 1)[0]
    beatmap = SourceBeatmap(format_version=parse_format_version([first_line]))
    offset = _EARLY_VERSION_OFFSET if beatmap.format_version < 5 else 0.0
    timing = _TimingReader(beatmap)
    has_approach_rate = False

    for section, line in _sections(text):
        # Whatever is wrong with a line, the official decoder logs it and carries on with the next one.
        try:
            if section == "Difficulty":
                key, value = _key_value(line)
                if key == "HPDrainRate":
                    beatmap.drain_rate = _parse_float(value)
                elif key == "CircleSize":
                    beatmap.circle_size = _parse_float(value)
                elif key == "OverallDifficulty":
                    beatmap.overall_difficulty = _parse_float(value)
                    if not has_approach_rate:
                        beatmap.approach_rate = beatmap.overall_difficulty
                elif key == "ApproachRate":
                    beatmap.approach_rate = _parse_float(value)
                    has_approach_rate = True
                elif key == "SliderMultiplier":
                    beatmap.slider_multiplier = _parse_double(value)
                elif key == "SliderTickRate":
                    beatmap.slider_tick_rate = _parse_double(value)
            elif section == "Events":
                fields = line.split(",")
                if fields[0].strip() in ("2", "Break"):
                    start = _parse_double(fields[1]) + offset
                    end = max(start, _parse_double(fields[2]) + offset)
                    beatmap.total_break_time += end - start
            elif section == "TimingPoints":
                timing.read(line, offset)
            elif section == "HitObjects":
                beatmap.objects.append(_parse_object(line, offset, beatmap.format_version))
        except (ValueError, IndexError):
            continue

    timing.flush()

    beatmap.drain_rate = min(max(beatmap.drain_rate, 0.0), 10.0)
    beatmap.circle_size = min(max(beatmap.circle_size, 0.0), 10.0)
    beatmap.overall_difficulty = min(max(beatmap.overall_difficulty, 0.0), 10.0)
    beatmap.approach_rate = min(max(beatmap.approach_rate, 0.0), 10.0)
    beatmap.slider_multiplier = min(max(beatmap.slider_multiplier, 0.4), 3.6)
    beatmap.slider_tick_rate = min(max(beatmap.slider_tick_rate, 0.5), 8.0)

    beatmap.objects.sort(key=lambda o: o.start_time)
    for obj in beatmap.objects:
        obj.slider_velocity = timing.velocities.at(obj.start_time)[0]

    return beatmap


class _TimingReader:
    """Among the lines at one time, the last inherited one decides; without one, the first uninherited one does."""

    def __init__(self, beatmap: SourceBeatmap) -> None:
        self.beatmap = beatmap
        self.velocities = ControlPoints((1.0, True))  # (slider velocity, whether sliders get ticks)
        self._time = 0.0
        self._uninherited: tuple | None = None
        self._inherited: tuple | None = None

    def read(self, line: str, offset: float) -> None:
        fields = line.split(",")
        time = _parse_double(fields[0]) + offset
        beat_length = _parse_double(fields[1], allow_nan=True)
        slider_velocity = 100.0 / -beat_length if beat_length < 0 else 1.0

        # The time signature, sample set, sample index and volume do not matter here, but do make the line invalid.
        if len(fields) >= 3 and fields[2][0] != "0" and _parse_int(fields[2]) < 1:
            raise ValueError("invalid time signature: %r" % fields[2])
        for i in range(3, min(len(fields), 6)):
            _parse_int(fields[i])
        uninherited = len(fields) < 7 or fields[6][0] == "1"
        kiai = len(fields) >= 8 and _parse_int(fields[7]) & 1 == 1
        if uninherited and math.isnan(beat_length):
            raise ValueError("an uninherited timing point needs a beat length")

        if time != self._time:
            self.flush()
        self._time = time

        velocity = (min(max(slider_velocity, 0.1), 10.0), not math.isnan(beat_length))
        point = (min(max(beat_length, 6.0), 60000.0), velocity, kiai)
        if not uninherited:
            self._inherited = point
        elif self._uninherited is None:
            self._uninherited = point

    def flush(self) -> None:
        if self._uninherited is not None:
            self.beatmap.beat_lengths.set(self._time, self._uninherited[0])
        point = self._inherited or self._uninherited
        if point is not None:
            self.velocities.add(self._time, point[1])
            self.beatmap.kiai.add(self._time, point[2])
        self._uninherited = self._inherited = None


def _parse_object(line: str, offset: float, format_version: int) -> SourceObject:
    fields = line.split(",")

    x = min(max(_parse_float(fields[0], _MAX_COORDINATE_VALUE), 0.0), 512.0)
    y = min(max(_parse_float(fields[1], _MAX_COORDINATE_VALUE), 0.0), 512.0)
    if format_version < _FIRST_FRACTIONAL_POSITION_VERSION:
        x, y = float(int(x)), float(int(y))
    start_time = _parse_double(fields[2]) + offset
    object_type = _parse_int(fields[3])
    hit_sound = _parse_int(fields[4])

    if object_type & CIRCLE:
        if len(fields) > 5:
            _check_samples(fields[5])
        return SourceObject(CIRCLE, start_time, x, y, hit_sound)

    if object_type & SLIDER:
        return _parse_slider(fields, start_time, x, y, hit_sound, format_version)

    if object_type & SPINNER:
        duration = max(0.0, _parse_double(fields[5]) + offset - start_time)
        if len(fields) > 6:
            _check_samples(fields[6])
        return SourceObject(SPINNER, start_time, 256.0, 192.0, hit_sound, duration=duration)

    if object_type & HOLD:
        end_time = max(start_time, _parse_double(fields[2]))
        if len(fields) > 5 and fields[5]:
            end, _, samples = fields[5].partition(":")
            end_time = max(start_time, _parse_double(end))
            _check_samples(samples)
        return SourceObject(HOLD, start_time, x, y, hit_sound, duration=end_time + offset - start_time)

    raise ValueError("unknown object type: %r" % fields[3])


def _parse_slider(fields: list[str], start_time: float, x: float, y: float, hit_sound: int,
                  format_version: int) -> SourceObject:
    span_count = _parse_int(fields[6])
    if span_count > _MAX_SLIDER_REPEATS:
        raise ValueError("too many repeats: %r" % fields[6])
    span_count = max(1, span_count)

    length = 0.0
    if len(fields) > 7:
        length = max(0.0, _parse_double(fields[7], _MAX_COORDINATE_VALUE))

    if len(fields) > 10:
        _check_samples(fields[10], banks_only=True)
    if len(fields) > 9 and fields[9]:
        for samples in fields[9].split("|")[:span_count + 1]:
            _check_samples(samples)

    node_sounds = [hit_sound] * (span_count + 1)
    if len(fields) > 8 and fields[8]:
        for i, sound in enumerate(fields[8].split("|")[:span_count + 1]):
            try:
                node_sounds[i] = _parse_int(sound)
            except ValueError:
                node_sounds[i] = 0

    # A slider that goes nowhere does not repeat either.
    if _path_is_a_point(fields[5], x, y, format_version) or 0.0 < length <= 1e-7:
        span_count = 1
        node_sounds = [node_sounds[0], node_sounds[-1]]

    return SourceObject(SLIDER, start_time, x, y, hit_sound, length=length, span_count=span_count,
                        node_sounds=node_sounds)


def _path_is_a_point(path: str, x: float, y: float, format_version: int) -> bool:
    points: set[tuple[float, float]] = set()
    has_segment = False
    for token in path.split("|"):
        if token[0].isalpha():
            if not has_segment:
                # The path starts at the object itself, unless there are points before the first curve type.
                points = set() if points else {(x, y)}
                has_segment = True
            continue
        px, py = (_parse_float(value, _MAX_COORDINATE_VALUE) for value in token.split(":")[:2])
        if format_version < _FIRST_FRACTIONAL_POSITION_VERSION:
            px, py = float(int(px)), float(int(py))
        points.add((px, py))
    if slider_curve_would_throw(path):
        raise ValueError("empty path segment: %r" % path)
    return not has_segment or len(points) < 2


def _check_samples(samples: str, banks_only: bool = False) -> None:
    """The samples themselves are of no interest, but an object with unreadable ones does not exist."""
    if not samples:
        return
    fields = samples.split(":")
    _parse_int(fields[0])
    _parse_int(fields[1])
    if not banks_only:
        for value in fields[2:4]:
            _parse_int(value)
