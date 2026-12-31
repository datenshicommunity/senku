"""Turns an osu! map into the osu!mania map the official game makes of it.

The conversion places notes with a random number generator that is seeded from the difficulty settings of the
map. Every number drawn moves all notes after it, so the order of the draws below is part of the algorithm.

Ported from ppy Pty Ltd's osu! (MIT Licence, see NOTICE): `ManiaBeatmapConverter` and its pattern generators.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Callable

import numpy as np

from .._convert_source import CIRCLE, CLAP, FINISH, SLIDER, SPINNER, WHISTLE, SourceBeatmap, SourceObject, to_int32
from .._legacy_beat_length import precision_adjusted_beat_length
from .._legacy_random import LegacyRandom
from .beatmap import ManiaNote, _x_to_column

_MAX_NOTES_FOR_DENSITY = 7

# What a pattern may do.
_FORCE_STACK = 1 << 0
_FORCE_NOT_STACK = 1 << 1
_KEEP_SINGLE = 1 << 2
_LOW_PROBABILITY = 1 << 3
_GATHERED = 1 << 7
_MIRROR = 1 << 8
_REVERSE = 1 << 9
_CYCLE = 1 << 10
_STAIR = 1 << 11
_REVERSE_STAIR = 1 << 12


def column_count(source: SourceBeatmap, mods: frozenset[str] = frozenset()) -> int:
    for keys in range(1, 10):
        if "%dK" % keys in mods:
            return keys

    circle_size = round(source.circle_size)
    overall_difficulty = round(source.overall_difficulty)

    if source.objects:
        special = sum(1 for o in source.objects if o.kind != CIRCLE) / len(source.objects)
        if special < 0.2:
            return 7
        if special < 0.3 or circle_size >= 5:
            return 7 if overall_difficulty > 5 else 6
        if special > 0.6:
            return 5 if overall_difficulty > 4 else 4

    return max(4, min(overall_difficulty + 1, 7))


def convert(source: SourceBeatmap, columns: int) -> list[ManiaNote]:
    """The notes in the order of the official game: by start time, and as generated where that is the same."""
    converter = _Converter(source, columns)
    notes: list[ManiaNote] = []
    for obj in source.objects:
        notes.extend(converter.convert(obj))
    notes.sort(key=lambda n: n.start_time)
    return notes


class _Pattern:
    """The notes made from (a part of) one object."""

    def __init__(self) -> None:
        self.notes: list[ManiaNote] = []
        self.columns: set[int] = set()

    def add(self, column: int, start_time: float, end_time: float) -> None:
        self.notes.append(ManiaNote(start_time=float(start_time), end_time=float(end_time), column=column))
        self.columns.add(column)


def _conversion_difficulty(source: SourceBeatmap) -> float:
    if not source.objects:
        return 0.0
    drain_time = to_int32(
        (source.objects[-1].start_time - source.objects[0].start_time - source.total_break_time) / 1000)
    if drain_time == 0:
        drain_time = 10000

    settings = float(np.float32(source.drain_rate) + np.float32(min(max(source.approach_rate, 4.0), 7.0)))
    difficulty = (settings / 1.5 + len(source.objects) / drain_time * 9.0) / 38.0 * 5.0 / 1.15
    return min(difficulty, 12.0)


class _Converter:
    def __init__(self, source: SourceBeatmap, columns: int) -> None:
        self.source = source
        self.columns = columns
        # With 8 columns the first one is special: random notes stay out of it.
        self.first_column = 1 if columns == 8 else 0
        self.difficulty = _conversion_difficulty(source)
        self.random = LegacyRandom(
            round(float(np.float32(source.drain_rate) + np.float32(source.circle_size))) * 20
            + int(source.overall_difficulty * 41.2)
            + round(source.approach_rate)
        )

        self.previous = _Pattern()
        self.stair = _STAIR
        self.last_time = 0.0
        self.last_position = (0.0, 0.0)
        self.density = 2147483647.0
        self._density_times: deque = deque(maxlen=_MAX_NOTES_FOR_DENSITY)

    def convert(self, obj: SourceObject) -> list[ManiaNote]:
        if obj.kind == CIRCLE:
            self._update_density(obj.start_time)
            flags = self._circle_flags(obj)
            self.last_time, self.last_position = obj.start_time, (obj.x, obj.y)
            self.previous = self._convert_circle(obj, flags)
            return self.previous.notes

        if obj.kind == SLIDER:
            slider = _Slider(obj, self.source)
            for i in range(slider.span_count + 1):
                time = obj.start_time + slider.span_duration * i
                self.last_time, self.last_position = time, (obj.x, obj.y)
                self._update_density(time)
            return self._convert_slider(slider)

        end_time = obj.start_time + obj.duration
        self.last_time = end_time
        self.last_position = (obj.x, obj.y)
        self._update_density(end_time)
        if obj.kind == SPINNER:
            return self._convert_spinner(obj, to_int32(end_time)).notes
        pattern = _Pattern()
        pattern.add(_x_to_column(obj.x, self.columns), obj.start_time, end_time)
        return pattern.notes

    def _update_density(self, time: float) -> None:
        times = self._density_times
        times.append(time)
        if len(times) >= 2:
            self.density = (times[-1] - times[0]) / len(times)

    # Columns

    def _column_at(self, x: float) -> int:
        if self.columns == 8:
            return _x_to_column(x, 7) + 1
        return _x_to_column(x, self.columns)

    def _random_column(self, lower: int | None = None, upper: int | None = None) -> int:
        return self.random.next_range(self.first_column if lower is None else lower,
                                      self.columns if upper is None else upper)

    def _free_column(self, column: int, *patterns: _Pattern, lower: int | None = None,
                     upper: int | None = None, avoid: int | None = None,
                     next_column: Callable[[int], int] | None = None) -> int:
        """`column` itself if none of the patterns use it, otherwise the first free one that `next_column` finds."""
        def is_free(c: int) -> bool:
            return c != avoid and not any(c in p.columns for p in patterns)

        if is_free(column):
            return column

        first = self.first_column if lower is None else lower
        last = self.columns if upper is None else upper
        if not any(is_free(c) for c in range(first, last)):
            raise ValueError("there are not enough columns to convert this map")

        while True:
            column = self._random_column(first, last) if next_column is None else next_column(column)
            if is_free(column):
                return column

    def _note_count(self, p2: float, p3: float, p4: float = 0.0, p5: float = 0.0) -> int:
        """Draws how many notes to place at once, from the probabilities of 2, 3, 4 and 5 notes."""
        value = self.random.next_double()
        # The official converter also has a probability for 6 notes. It is always 0, and a value is always below 1.
        if value >= 1 - p5:
            return 5
        if value >= 1 - p4:
            return 4
        if value >= 1 - p3:
            return 3
        return 2 if value >= 1 - p2 else 1

    # Circles

    def _circle_flags(self, obj: SourceObject) -> int:
        beat_length = self.source.beat_length_at(obj.start_time)
        elapsed = obj.start_time - self.last_time
        dx, dy = obj.x - self.last_position[0], obj.y - self.last_position[1]
        is_close = math.sqrt(dx * dx + dy * dy) < 20

        if elapsed <= 80:
            flags = _FORCE_NOT_STACK | _KEEP_SINGLE
        elif elapsed <= 95:
            flags = _FORCE_NOT_STACK | _KEEP_SINGLE | self.stair
        elif elapsed <= 105:
            flags = _FORCE_NOT_STACK | _LOW_PROBABILITY
        elif elapsed <= 125:
            flags = _FORCE_NOT_STACK
        elif elapsed <= 135 and is_close:
            flags = _CYCLE | _KEEP_SINGLE
        elif elapsed <= 150 and is_close:
            flags = _FORCE_STACK | _LOW_PROBABILITY
        elif is_close and self.density >= beat_length / 2.5:
            flags = _REVERSE | _LOW_PROBABILITY
        elif self.density < beat_length / 2.5 or self.source.kiai.at(obj.start_time):
            flags = 0
        else:
            flags = _LOW_PROBABILITY

        if not flags & _KEEP_SINGLE:
            if obj.hit_sound & FINISH and self.columns != 8:
                flags |= _MIRROR
            elif obj.hit_sound & CLAP:
                flags |= _GATHERED

        return flags

    def _convert_circle(self, obj: SourceObject, flags: int) -> _Pattern:
        pattern = self._circle_pattern(obj, flags)
        for note in pattern.notes:
            if flags & _STAIR and note.column == self.columns - 1:
                self.stair = _REVERSE_STAIR
            if flags & _REVERSE_STAIR and note.column == self.first_column:
                self.stair = _STAIR
        return pattern

    def _circle_pattern(self, obj: SourceObject, flags: int) -> _Pattern:
        pattern = _Pattern()
        time = obj.start_time
        previous = self.previous

        if self.columns == 1:
            pattern.add(0, time, time)
            return pattern

        if previous.notes:
            last_column = previous.notes[0].column

            if flags & _REVERSE:
                for column in range(self.first_column, self.columns):
                    if column in previous.columns:
                        pattern.add(self._mirrored(column), time, time)
                return pattern

            if (flags & _CYCLE and len(previous.notes) == 1
                    and (self.columns != 8 or last_column != 0)
                    and (self.columns % 2 == 0 or last_column != self.columns // 2)):
                pattern.add(self._mirrored(last_column), time, time)
                return pattern

            if flags & _FORCE_STACK:
                for column in range(self.first_column, self.columns):
                    if column in previous.columns:
                        pattern.add(column, time, time)
                return pattern

            if len(previous.notes) == 1:
                if flags & _STAIR:
                    column = last_column + 1
                    pattern.add(self.first_column if column == self.columns else column, time, time)
                    return pattern
                if flags & _REVERSE_STAIR:
                    column = last_column - 1
                    pattern.add(self.columns - 1 if column == self.first_column - 1 else column, time, time)
                    return pattern

        if flags & _KEEP_SINGLE:
            return self._random_notes(obj, flags, 1)

        if flags & _MIRROR:
            if self.difficulty > 6.5:
                return self._mirrored_notes(obj, flags, 0.12, 0.38, 0.12)
            if self.difficulty > 4:
                return self._mirrored_notes(obj, flags, 0.12, 0.17, 0.0)
            return self._mirrored_notes(obj, flags, 0.12, 0.0, 0.0)

        low = flags & _LOW_PROBABILITY
        if self.difficulty > 6.5:
            return self._random_chord(obj, flags, *((0.78, 0.42) if low else (1.0, 0.62)))
        if self.difficulty > 4:
            return self._random_chord(obj, flags, *((0.35, 0.08) if low else (0.52, 0.15)))
        if self.difficulty > 2:
            return self._random_chord(obj, flags, *((0.18, 0.0) if low else (0.45, 0.0)))
        return self._random_chord(obj, flags, 0.0, 0.0)

    def _mirrored(self, column: int) -> int:
        return self.first_column + self.columns - column - 1

    def _random_notes(self, obj: SourceObject, flags: int, count: int) -> _Pattern:
        pattern = _Pattern()
        occupied = [pattern]
        if flags & _FORCE_NOT_STACK:
            count = min(count, self.columns - self.first_column - len(self.previous.columns))
            occupied.append(self.previous)

        def neighbour(column: int) -> int:
            return self.first_column if column + 1 == self.columns else column + 1

        column = self._column_at(obj.x)
        for _ in range(count):
            column = self._free_column(column, *occupied, next_column=neighbour if flags & _GATHERED else None)
            pattern.add(column, obj.start_time, obj.start_time)
        return pattern

    def _random_chord(self, obj: SourceObject, flags: int, p2: float, p3: float, p4: float = 0.0,
                      p5: float = 0.0) -> _Pattern:
        if self.columns == 2:
            p2 = p3 = p4 = p5 = 0.0
        elif self.columns == 3:
            p2 = min(p2, 0.1)
            p3 = p4 = p5 = 0.0
        elif self.columns == 4:
            p2 = min(p2, 0.23)
            p3 = min(p3, 0.04)
            p4 = p5 = 0.0
        elif self.columns == 5:
            p3 = min(p3, 0.15)
            p4 = min(p4, 0.03)
            p5 = 0.0
        if obj.hit_sound & CLAP:
            p2 = 1.0

        pattern = self._random_notes(obj, flags, self._note_count(p2, p3, p4, p5))
        self._add_special_note(pattern, obj)
        return pattern

    def _mirrored_notes(self, obj: SourceObject, flags: int, centre: float, p2: float, p3: float) -> _Pattern:
        if flags & _FORCE_NOT_STACK:
            return self._random_chord(obj, flags, 0.5 + p2 / 2, p2, (p2 + p3) / 2, p3)

        if self.columns == 2:
            centre = p2 = p3 = 0.0
        elif self.columns == 3:
            centre = min(centre, 0.03)
            p2 = p3 = 0.0
        elif self.columns == 4:
            centre = 0.0
            p2 = 1 - max((1 - p2) * 2, 0.8)
            p3 = 0.0
        elif self.columns == 5:
            centre = min(centre, 0.03)
            p3 = 0.0
        elif self.columns == 6:
            centre = 0.0
            p2 = 1 - max((1 - p2) * 2, 0.5)
            p3 = 1 - max((1 - p3) * 2, 0.85)

        centre_value = self.random.next_double()
        count = self._note_count(min(max(p2, 0.0), 1.0), min(max(p3, 0.0), 1.0))
        half = self.columns // 2

        pattern = _Pattern()
        column = self._random_column(upper=half)
        for _ in range(count):
            column = self._free_column(column, pattern, upper=half)
            pattern.add(column, obj.start_time, obj.start_time)
            pattern.add(self._mirrored(column), obj.start_time, obj.start_time)

        if self.columns % 2 != 0 and count != 3 and centre_value > 1 - centre:
            pattern.add(half, obj.start_time, obj.start_time)

        self._add_special_note(pattern, obj)
        return pattern

    def _add_special_note(self, pattern: _Pattern, obj: SourceObject) -> None:
        if self.first_column > 0 and obj.hit_sound & CLAP and obj.hit_sound & FINISH:
            pattern.add(0, obj.start_time, obj.start_time)

    # Sliders

    def _convert_slider(self, slider: _Slider) -> list[ManiaNote]:
        pattern = self._slider_pattern(slider)
        if len(pattern.notes) == 1:
            self.previous = pattern
            return pattern.notes

        # Only what lasts until the end of the slider counts as the previous pattern for the next object, and it
        # comes after the other notes.
        before_end, at_end = _Pattern(), _Pattern()
        for note in pattern.notes:
            part = at_end if note.end_time == slider.end_time else before_end
            part.add(note.column, note.start_time, note.end_time)
        self.previous = at_end
        return before_end.notes + at_end.notes

    def _slider_pattern(self, slider: _Slider) -> _Pattern:
        if self.columns == 1:
            pattern = _Pattern()
            pattern.add(0, slider.start_time, slider.end_time)
            return pattern

        if slider.span_count > 1:
            if slider.span_duration <= 90:
                return self._holds(slider, 1)
            if slider.span_duration <= 120:
                return self._scattered_notes(slider, slider.span_count + 1)
            if slider.span_duration <= 160:
                return self._stair_notes(slider)
            if slider.span_duration <= 200 and self.difficulty > 3:
                return self._double_notes(slider)
            if slider.end_time - slider.start_time >= 4000:
                return self._random_holds(slider, 0.23, 0.0, 0.0)
            if slider.span_duration > 400 and slider.span_count < self.columns - 1 - self.first_column:
                return self._tiled_holds(slider)
            return self._hold_with_notes(slider)

        if slider.span_duration <= 110:
            return self._scattered_notes(slider, 1 if slider.span_duration < 80 else 2)

        low = not slider.kiai
        if self.difficulty > 6.5:
            return self._random_holds(slider, *((0.78, 0.3, 0.0) if low else (0.85, 0.36, 0.03)))
        if self.difficulty > 4:
            return self._random_holds(slider, *((0.43, 0.08, 0.0) if low else (0.56, 0.18, 0.0)))
        if self.difficulty > 2.5:
            return self._random_holds(slider, *((0.3, 0.0, 0.0) if low else (0.37, 0.08, 0.0)))
        return self._random_holds(slider, 0.17 if low else 0.27, 0.0, 0.0)

    def _holds(self, slider: _Slider, count: int) -> _Pattern:
        pattern = _Pattern()
        free = self.columns - self.first_column - len(self.previous.columns)
        column = self._random_column()
        for _ in range(min(free, count)):
            column = self._free_column(column, pattern, self.previous)
            pattern.add(column, slider.start_time, slider.end_time)
        # `free` can be negative with 8 columns, which makes this add more than `count` notes. So does the official one.
        for _ in range(count - free):
            column = self._free_column(column, pattern)
            pattern.add(column, slider.start_time, slider.end_time)
        return pattern

    def _random_holds(self, slider: _Slider, p2: float, p3: float, p4: float) -> _Pattern:
        if self.columns == 2:
            p2 = p3 = p4 = 0.0
        elif self.columns == 3:
            p2 = min(p2, 0.1)
            p3 = p4 = 0.0
        elif self.columns == 4:
            p2 = min(p2, 0.3)
            p3 = min(p3, 0.04)
            p4 = 0.0
        elif self.columns == 5:
            p2 = min(p2, 0.34)
            p3 = min(p3, 0.1)
            p4 = min(p4, 0.03)
        if slider.kiai and (slider.hit_sound | slider.head_sound) & (CLAP | FINISH):
            p2 = 1.0

        return self._holds(slider, self._note_count(p2, p3, p4))

    def _scattered_notes(self, slider: _Slider, count: int) -> _Pattern:
        pattern = _Pattern()
        column = self._column_at(slider.x)
        if len(self.previous.columns) < self.columns:
            column = self._free_column(column, self.previous)
        time = slider.start_time
        for _ in range(count):
            pattern.add(column, time, time)
            column = self._free_column(column, avoid=column)
            time += slider.span_duration
        return pattern

    def _stair_notes(self, slider: _Slider) -> _Pattern:
        pattern = _Pattern()
        column = self._column_at(slider.x)
        step = 1 if self.random.next_double() > 0.5 else -1
        time = slider.start_time
        for _ in range(slider.span_count + 1):
            pattern.add(column, time, time)
            time += slider.span_duration
            if step > 0 and column >= self.columns - 1:
                step = -1
            elif step < 0 and column <= self.first_column:
                step = 1
            column += step
        return pattern

    def _double_notes(self, slider: _Slider) -> _Pattern:
        pattern = _Pattern()
        legacy = 1 if 4 <= self.columns <= 8 else 0
        interval = self.random.next_range(1, self.columns - legacy)
        column = self._column_at(slider.x)
        time = slider.start_time
        for _ in range(slider.span_count + 1):
            pattern.add(column, time, time)

            column += interval
            if column >= self.columns - self.first_column:
                column = column - self.columns - self.first_column + legacy
            column += self.first_column
            if self.columns > 2:
                pattern.add(column, time, time)

            column = self._random_column()
            time += slider.span_duration
        return pattern

    def _tiled_holds(self, slider: _Slider) -> _Pattern:
        pattern = _Pattern()
        # Not always the end of the slider, as the duration of a span is cut down to whole milliseconds.
        end_time = slider.start_time + slider.span_duration * slider.span_count
        column = self._column_at(slider.x)
        time = slider.start_time
        for _ in range(min(slider.span_count, self.columns)):
            column = self._free_column(column, pattern)
            pattern.add(column, time, end_time)
            time += slider.span_duration
        return pattern

    def _hold_with_notes(self, slider: _Slider) -> _Pattern:
        pattern = _Pattern()
        hold_column = self._column_at(slider.x)
        pattern.add(hold_column, slider.start_time, slider.end_time)

        column = self._random_column()
        if self.difficulty > 6.5:
            count = self._note_count(0.63, 0.0)
        elif self.difficulty > 4:
            count = self._note_count(0.12 if self.columns < 6 else 0.45, 0.0)
        elif self.difficulty > 2.5:
            count = self._note_count(0.0 if self.columns < 6 else 0.24, 0.0)
        else:
            count = 0
        count = min(self.columns - 1, count)

        silent_head = not slider.head_sound & (WHISTLE | FINISH | CLAP)
        time = slider.start_time
        for _ in range(slider.span_count + 1):
            row = _Pattern()
            if not (silent_head and time == slider.start_time):
                for _ in range(count):
                    column = self._free_column(column, row, avoid=hold_column)
                    row.add(column, time, time)
                    pattern.add(column, time, time)
            time += slider.span_duration
        return pattern

    # Spinners

    def _convert_spinner(self, obj: SourceObject, end_time: int) -> _Pattern:
        pattern = _Pattern()
        duration = end_time - obj.start_time

        if self.columns == 8 and obj.hit_sound & FINISH and duration < 1000:
            column = 0
        else:
            column = self._random_column()
            if len(self.previous.columns) != self.columns:
                column = self._free_column(column, self.previous)

        pattern.add(column, obj.start_time, obj.start_time + duration if duration >= 100 else obj.start_time)
        return pattern


class _Slider:
    """A slider with the whole milliseconds the official converter works with."""

    def __init__(self, obj: SourceObject, source: SourceBeatmap) -> None:
        self.x = obj.x
        self.hit_sound = obj.hit_sound
        self.head_sound = obj.node_sounds[0]
        self.span_count = obj.span_count
        self.kiai = source.kiai.at(obj.start_time)

        beat_length = precision_adjusted_beat_length(
            source.beat_length_at(obj.start_time), obj.slider_velocity, ruleset="mania")
        self.start_time = to_int32(round(obj.start_time))
        self.end_time = to_int32(math.floor(
            self.start_time + obj.length * beat_length * obj.span_count * 0.01 / source.slider_multiplier))
        self.span_duration = (self.end_time - self.start_time) // self.span_count
