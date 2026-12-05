# vedb-store

Session-level data access for the Visual Experience Database (VEDB).

vedb-store gives you objects for VEDB recording sessions and for time
intervals within them, and loads raw data streams (world and eye videos,
odometry) and the outputs of the [vedb-gaze](https://github.com/vedb/vedb-gaze)
gaze pipeline (pupils, gaze, gaze error) for them.

| Class | What it represents |
| --- | --- |
| `Session` | one recording session (a folder in the VEDB directory) |
| `SessionClip` | a time interval within one session, e.g. a labeled task |
| `SessionClipList` | several clips from the *same* session, on one timeline; supports `+`, `-`, `&`, `clip_and`, `clip_not`, `invert`, `dilate` |
| `ClipList` | clips from *many* sessions, e.g. a sample of VEDB to analyze; supports `+`, `-`, `&`, `clip_and`, `clip_not`, `dilate`, `by_session`, `save` / `load` |

All times are in seconds, zero-referenced to the start of the session (the
`*_timestamps_0start.npy` files).

## Installation

vedb-store builds on vedb-gaze, so install vedb-gaze first (see its README),
then vedb-store:

```bash
pip install git+https://github.com/vedb/vedb-gaze.git   # or: pip install -e /path/to/vedb-gaze
pip install -e .                                          # from this repository
```

`environment.yml` creates a conda environment with both packages and their
dependencies (`conda env create -f environment.yml`).

## Configuration

Data locations are set in the `[paths]` section of the user config at
`~/.config/vedb_store/options.cfg` (Linux; created on first import from
`vedb_store/defaults.cfg`):

| Key | Meaning | If empty |
| --- | --- | --- |
| `vedb_directory` | folder with VEDB session folders, `session_info.npz` and `session_error.npz` | `base_dir` from the vedb-gaze config |
| `proc_directory` | folder with processed outputs (`<proc>/<session>/*.npz`) | `proc_dir` from the vedb-gaze config |
| `sample_directory` | default folder for `ClipList.save` | current directory |

The defaults are empty, so vedb-store uses the same folders as vedb-gaze
(`~/.config/vedb-gaze/options.cfg`). Set a key only to override that. Older
`options.cfg` files are full copies of the old defaults and still contain
explicit paths; delete those lines to follow the vedb-gaze config instead.

`session_info.npz` (per-session field of view and validation checkerboard
size) is read on first use, not on import, so `import vedb_store` works
without access to the data.

## Usage

```python
from vedb_store import Session, SessionClip, ClipList

ses = Session('2021_02_27_10_12_44')          # folder name in vedb_directory
tt, frames = ses.load('world_camera', time_idx=(60, 65), size=0.25)
tt, odo = ses.load('odometry', time_idx=(60, 65))        # processed (see below)
tt, pitch = ses.load('odometry:pitch', time_idx=(60, 65))

# Gaze-pipeline outputs, for the default vedb-gaze tags (loaded on first use)
gaze = ses.gaze                                # {'left': ..., 'right': ...}
pupil = ses.pupil                              # also ses.eyelid
err = ses.error                                # validation epoch 0
best = ses.load_gaze(eye='best', clock='world_time')

# Another pipeline: give only the tags that differ from the defaults,
# with vedb-gaze's names ('pupil', 'calibration', 'error', ...).
# set_gaze_pipeline only sets which files are used (ses.pipeline,
# ses.gaze_paths) and clears already loaded pupil / eyelid / gaze / error
ses.set_gaze_pipeline(pipeline=dict(calibration='monocular_tps_default'))
gaze = ses.gaze                                # now from that pipeline

# Load every element of the set pipeline (pupil, eyelid, markers,
# calibration, gaze, error) into a dict; optionally keep pupil / eyelid /
# gaze / error as the session's properties. Passing pipeline= sets it first.
elements = ses.load_gaze_pipeline(load_as_properties=True)

# Clips (from <session>/<session>.csv, if present), as a SessionClipList
# (summaries, filters and time operators below work on it directly)
for clip in ses.clips:
    print(clip.tag, clip.duration)
clip = ses.clips[0]
gaze_clip = clip.gaze_best                     # gaze of the eye with lower error
odo_clip = clip.load('odometry')

# Samples across sessions
samples = ClipList([c for c in ses.clips if c.task == 'walking'], name='walking')
samples.save()                                 # sample_directory / walking.npz
samples = ClipList.load('walking.npz')
```

## Clips and clip lists

A clip is the time interval `[onset, offset)` on its session's clock: it
includes samples at or after `onset` and before `offset`. Clips compare by
value (`==`, sorting by session then time, usable in sets).

The operators on `SessionClipList` and `ClipList` work on **time**:

| Expression | Result |
| --- | --- |
| `A + B` | time covered by A or B; clips that overlap or touch are merged into one |
| `A & B` | time covered by both A and B (clips that only touch share no time) |
| `A - B` | time of A not covered by B; clips of A are trimmed or split |
| `A.clip_and(B)` | whole clips of A or B that overlap (or touch) a clip of the other list, merged; same as `B.clip_and(A)` |
| `A.clip_not(B)` | whole clips of A that do not overlap (or touch) any clip of B, unchanged |

For example, with walking `W = [0, 60)` and blinks `K = [10, 10.3), [30, 30.2)`:
`W - K` gives `[0, 10), [10.3, 30), [30.2, 60)`; `W & K` gives the two
blinks; `W + K` gives `[0, 60)`; `W.clip_and(K)` gives `[0, 60)`; and
`W.clip_not(K)` is empty (the walking clip contains blinks), while
`K.clip_not(W)` is also empty (every blink is within walking).

- **Tags:** trimmed or split clips keep their tag; merged clips and pieces
  of shared time combine the distinct tags with `|` (e.g.
  `'kitchen:cooking|kitchen:cleaning'`); clips made from a binary mask
  (`from_binary`, `invert`) have no tag. `clip.location` / `clip.task` parse
  each part (`'loc:task'`; a part without `:` is a task) and join unique
  values with `|`.
- **Sessions and mixed types:** `+`, `&`, `-`, `clip_and` and `clip_not`
  work between any of `SessionClip` (treated as a one-clip list),
  `SessionClipList`, `ClipList` and lists of clips, in either order, and
  only ever combine clips from the same session. With a `SessionClipList`
  on the left, the result is a `SessionClipList` for its session (clips of
  other sessions are ignored); with a `ClipList` on the left, every session
  is kept and handled separately (clips of different sessions never
  interact); two `SessionClip`s give a `ClipList`. Results are sorted by
  session and onset. `ClipList.by_session()` splits a ClipList into one SessionClipList
  per session; `SessionClipList.to_cliplist()` goes the other way.
- Empty results are empty `SessionClipList` / `ClipList` objects, so
  operations can be chained.

### Task and location summaries

`SessionClipList` and `ClipList` both have:

| Property / method | Result |
| --- | --- |
| `tasks`, `locations` | sorted unique labels (None last) |
| `clip_tasks`, `clip_locations` | the label of each clip |
| `task_count`, `location_count` | `{label: number of clips}` |
| `task_durations`, `location_durations` | `{label: total duration of its clips in seconds}` |
| `plot_durations(by='task' or 'location')` | pie chart of the durations (also `vedb_store.plot_durations(clips, by=...)`) |
| `durations` | duration (seconds) of each clip, as an array |
| `filter(task=, location=, session=, min_duration=, max_duration=)` | same kind of list with only the clips matching all given criteria (each name criterion is a string or a tuple of names; include `None` for unlabelled clips) |
| `filter_task(tasks)`, `filter_location(locations)`, `filter_duration(min, max)` | shortcuts for `filter` with one criterion |

A merged clip with a combined tag (e.g. `'kitchen:cooking|kitchen:cleaning'`)
counts under its combined label (task `'cooking|cleaning'`), so every second
is counted once (and a filter on `'cooking'` does not match it; names are
matched exactly as stored). A warning lists requested names that no clip
has. The pie shows at most 6 labelled wedges (the rest are
combined into "Other"); pass `colors={label: color}` to keep colors fixed
across charts.

```python
clips = ClipList.load('walking.npz')
clips.task_durations          # {'reading': 512.3, 'walking': 1830.0, ...}
clips.plot_durations(by='location', units='min')
walk_read = clips.filter_task(('walking', 'reading'))
long_kitchen = clips.filter(location='kitchen', min_duration=5)
```

## Relation to vedb-gaze

vedb-store does not keep its own copy of anything vedb-gaze defines:

- **File names** of pipeline outputs come from
  `vedb_gaze.utils.make_file_strings`, and the default processing tags from
  vedb-gaze's config (`vedb_store.session.pipeline_default` is
  `vedb_gaze.utils.defaults`). Loading always matches what
  `vedb_gaze.pipelines.pipeline_vedb` writes. Old-style pipeline keys ending
  in `_tag` (e.g. `pupil_tag`) still work, with a DeprecationWarning.
- **Pipelines** are set per `Session` / `SessionClip` with
  `set_gaze_pipeline(pipeline=, clock=, validation_epoch=)`; the set tags
  (`.pipeline`) are used by the `pupil`, `eyelid`, `gaze` and `error`
  properties and by `Session.load_gaze` / `SessionClip.load('gaze')`.
  `load_gaze_pipeline()` loads all elements with
  `vedb_gaze.utils.load_pipeline_elements` (for a clip, pupil / eyelid /
  gaze are clipped; calibration, markers and error are whole-session).
- **Data folders** default to vedb-gaze's `base_dir` / `proc_dir` (above).
  A session stored elsewhere can be opened with its full path,
  `Session('/elsewhere/2021_02_27_10_12_44', proc_path='/elsewhere/proc/2021_02_27_10_12_44')`
  (`proc_path` defaults to `proc_directory / <session>`). Its clips, and
  clips derived from them by `+ & -`, `dilate`, etc., keep these folders
  (`clip.path`, `clip.proc_path`), so `clip.load(...)` and the gaze
  properties read from them; a clip can also be made directly with
  `SessionClip(onset, offset, path=..., proc_path=...)` (its session name
  is then the folder name). `ClipList.save` / `load` keep the folders.
  Session metadata (field of view, checkerboard size, used to build gaze
  file names) still comes from `session_info.npz` in `vedb_directory`,
  by session name.
- **Utilities** in `vedb_store.utils` such as `onoff_from_binary`,
  `match_time_points` and `get_frame_indices` are vedb-gaze's functions.
- **Odometry** is loaded with `vedb_gaze.odometry.load_odometry`
  (resampled, smoothed, with `pitch` / `roll` / `yaw` in degrees). Pass
  `processed=False` to `Session.load` / `SessionClip.load` for the raw
  `odometry.pldata` records.
- **Best eye** (`Session.load_gaze(eye='best')`, `SessionClip.gaze_best`)
  is the eye with lower `gaze_err_weighted` in the pipeline's error files.

vedb-gaze does not import vedb-store. Its plotting functions that read video
frames (e.g. `vedb_gaze.visualization.plot_eye_at_marker`,
`plot_session_qc(..., session=ses)`) accept a `vedb_store.Session`.

`vedb_store.orm` is a deprecated alias for `vedb_store.session`, kept so old
imports keep working.

## License

GPL-3.0 (see `LICENSE`).
