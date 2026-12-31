# senku.catch

Difficulty and performance calculation for osu!catch.

## Pipeline

```python
from senku.catch.beatmap import parse_osu_file
from senku.catch.difficulty import calculate
from senku.catch.performance import calculate_pp, CatchJudgements

with open("beatmap.osu", encoding="utf-8-sig") as f:
    text = f.read()

beatmap = parse_osu_file(text)
attributes = calculate(beatmap)

pp = calculate_pp(
    attributes,
    CatchJudgements(n_fruit=983, n_large_droplet=0, n_small_droplet=242, n_small_droplet_miss=0, n_miss=0),
    max_combo_achieved=983,
    approach_rate=beatmap.approach_rate,
)

print(attributes.star_rating, pp)
```

## `parse_osu_file`

```python
def parse_osu_file(text: str, mods: frozenset[str] = frozenset()) -> CatchBeatmap
```

- `mods` — `HR`/`EZ` only. Both scale CS/AR with the standard formula.
  HR additionally runs a legacy xorshift-RNG position-jitter pass
  (`CatchBeatmapProcessor.ApplyPositionOffsets`, seed `1337`) over every
  fruit, tiny droplet, and (generated-but-otherwise-discarded) banana in
  time order, since the real client nudges non-slider fruit positions
  under HR and this changes hyperdash-target detection. See
  [`_legacy_random.py`](../src/senku/_legacy_random.py) and
  `_apply_hard_rock_offset`/`_apply_random_offset`/`_apply_offset` in
  `beatmap.py`. EZ does not jitter anything.

Returns a `CatchBeatmap`:

| Field | Type | Notes |
|---|---|---|
| `circle_size` | `float` | Determines catcher width via `catch_width()` |
| `approach_rate` | `float` | |
| `slider_multiplier` | `float` | |
| `slider_tick_rate` | `float` | |
| `objects` | `list[CatchObject]` | Sorted, includes bananas (see below) |
| `is_convert` | `bool` | `True` for a map that was made for osu! standard |

`CatchBeatmap.catch_width()` returns the catcher's effective catch width
in playfield units, derived from `circle_size` (no legacy rounding fudge,
matching `Catcher.CalculateCatchWidth` — this is also what hyperdash-target
detection at parse time uses; a *separate*, larger shrink for CS above 5.5
is applied only inside `difficulty.py`'s movement-object construction, not
here).

`CatchObject` has `start_time`, `x` (the *effective* X — already includes
any HR jitter offset), `kind`
(`CatchObjectKind.FRUIT/DROPLET/TINY_DROPLET/BANANA` — `BANANA` is
excluded from difficulty/combo entirely, and only exists at all to keep
HR's RNG stream synchronized past beatmaps containing spinners),
`from_slider` (`True` for a slider's head/tail/repeat pieces — these get
no HR jitter, unlike standalone fruits), `hyper_dash_target`, and
`distance_to_hyper_dash`; `hyper_dash` is `True` when
`hyper_dash_target is not None`.

osu! standard maps (`Mode: 0`, or no `Mode` line) are read the way the game
converts them. Their sliders can leave the playfield; `x` stays within 0 to
512 for those maps. Their star ratings usually agree with the game to 7 or more
digits, not to the last one as in mania and taiko: senku calculates slider
paths and hyperdashes in double precision, the game in single precision.

## `difficulty.calculate`

```python
def calculate(beatmap: CatchBeatmap, clock_rate: float = 1.0) -> CatchDifficultyAttributes
```

- `clock_rate` — `1.5` for DT/NC, `0.75` for HT.

Returns `CatchDifficultyAttributes`:

| Field | Meaning |
|---|---|
| `star_rating` | Final star rating |
| `max_combo` | Maximum achievable combo (fruits + droplets, excluding bananas) |

## `performance.calculate_pp`

```python
def calculate_pp(
    attributes: CatchDifficultyAttributes,
    judgements: CatchJudgements,
    max_combo_achieved: int,
    approach_rate: float,
    clock_rate: float = 1.0,
    hidden: bool = False,
    flashlight: bool = False,
    no_fail: bool = False,
) -> float
```

`CatchJudgements` fields (all default `0`, osu!catch's judgement naming
maps to standard terms as follows):

| Field | Standard equivalent |
|---|---|
| `n_fruit` | count300 / Great |
| `n_large_droplet` | count100 |
| `n_small_droplet` | count50 |
| `n_small_droplet_miss` | countkatu |
| `n_miss` | countmiss (fruit misses + large-droplet misses) |

- `max_combo_achieved` — the combo actually reached in the play.
- `approach_rate` — must already include the clock rate. Without DT/HT pass
  `beatmap.approach_rate`; with them pass
  `preempt_to_approach_rate(difficulty_range(beatmap.approach_rate, 1800, 1200, 450) / clock_rate)`.
- `clock_rate` — must match what was passed to `calculate`.
- `hidden` — HD multiplier; scales with `approach_rate` (steeper bonus
  below AR10, flatter above).
- `flashlight` — FL multiplier (`×1.35 × length_bonus`).
- `no_fail` — NF multiplier (`max(0.90, 1.0 - 0.02 × n_miss)`).

Helper functions also exported from `performance.py`:

- `_accuracy(judgements)` / `total_hits(judgements)` /
  `total_combo_hits(judgements)` — accuracy and hit-count helpers (private
  by convention but stable; used internally by `calculate_pp`).
- `preempt_to_approach_rate(preempt_ms)` — inverse of the standard AR→
  preempt-time formula, useful when only a raw preempt time is known.
- `difficulty_range(difficulty, min_value, mid_value, max_value)` — the
  standard OD/AR/CS/HP piecewise linear interpolation helper.

## Mod support matrix

| Mod | Where it's applied |
|---|---|
| `DT`/`NC` | `clock_rate=1.5` on both `calculate` and `calculate_pp` |
| `HT`/`DC` | `clock_rate=0.75` on both `calculate` and `calculate_pp` |
| `HR` | `parse_osu_file(text, mods={"HR"})` — CS/AR scaling + RNG position-jitter (see above) |
| `EZ` | `parse_osu_file(text, mods={"EZ"})` — CS/AR scaling only |
| `HD` | `hidden=True` on `calculate_pp` |
| `FL` | `flashlight=True` on `calculate_pp` |
| `NF` | `no_fail=True` on `calculate_pp` |

There's no CS/AR difficulty-adjust (`DA`) support for catch — only the
standard HR/EZ scaling above.
