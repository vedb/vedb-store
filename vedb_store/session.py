"""vedb_store.session
===================

Utilities for representing and working with VEDB recording sessions.

This module provides classes and helpers to manage session data and
temporal clips within sessions. Main classes and functions include

- Session
    Representation of a VEDB recording session. Methods load data
    streams, manage file paths, and interface with gaze pipelines.
- SessionClip
    Represents a labeled time interval within a session and provides
    methods to slice, sample, and visualize data for that interval.
- SessionClipList
    Container for multiple SessionClip instances WITHIN A SINGLE
    SESSION with logical operations and conversion utilities.
- ClipList
    Container for multiple SessionClip instances ACROSS sessions.
    These are each meant to constitute a sample of VEDB to be 
    analyzed. 

Notes
-----
Timestamps used throughout are typically zero-referenced to the
first frame of the world video (world_timestamps_0start.npy). Many
functions expect numpy arrays of timestamps and return time-indexed
slices of data.

Examples
--------
>>> from vedb_store import Session
>>> s = Session.from_folder('/path/to/session')
>>> tt, frames = s.load('world_camera', time_idx=(0, 5))
"""

from . import utils
from . import options
import file_io
import datetime
import warnings
import pathlib
import numpy as np
import copy
import os
import functools

from .utils import get_frame_indices, get_time_split, onoff_from_binary
# Gaze-pipeline file names and default processing tags come from vedb_gaze,
# so loading here always matches what vedb_gaze.pipelines.pipeline_vedb writes
from vedb_gaze.utils import make_file_strings, load_pipeline_elements, defaults as gaze_defaults
from vedb_gaze.options import config as gaze_config
from vedb_gaze.odometry import load_odometry


def _config_path(key, gaze_key=None):
    """Path from the vedb_store config `[paths]` section

    If the vedb_store value is empty (the default), fall back to `gaze_key`
    in the vedb_gaze config, so both packages use the same data folders.
    """
    value = options.config.get('paths', key, fallback='').strip()
    if (value == '') and (gaze_key is not None):
        value = gaze_config.get('paths', gaze_key, fallback='').strip()
    return pathlib.Path(value).expanduser()


BASE_PATH = _config_path('vedb_directory', 'base_dir')
PROC_PATH = _config_path('proc_directory', 'proc_dir')
SAMPLE_PATH = _config_path('sample_directory')
EYE_PRIVACY_SETTING = '' # '_blur'

# Tables of per-session metadata (in BASE_PATH), loaded on first use so that
# importing vedb_store does not require access to the data
_session_tables = {}


def _load_session_table(name):
    """Load (and cache) `BASE_PATH / <name>.npz` as a dict of arrays"""
    if name not in _session_tables:
        fpath = BASE_PATH / f'{name}.npz'
        if not fpath.exists():
            raise FileNotFoundError(f"{fpath} not found. Set `vedb_directory` in {options.usercfg} "
                                    "(or `base_dir` in the vedb_gaze config) to the folder with VEDB sessions.")
        _session_tables[name] = dict(np.load(fpath))
    return _session_tables[name]


def __getattr__(name):
    # Backward compatibility: SESSION_INFO / SESSION_ERROR* used to be loaded
    # at import; now they are loaded when first accessed
    if name == 'SESSION_INFO':
        return _load_session_table('session_info')
    if name == 'SESSION_ERROR':
        return _load_session_table('session_error')
    if name == 'SESSION_ERROR_LIST':
        return utils.arraydict_to_dictlist(_load_session_table('session_error'))
    if name == 'SESSION_ERROR_DICT':
        return dict((x['folder'], x) for x in utils.arraydict_to_dictlist(_load_session_table('session_error')))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import animation, patches


def _clip_arraydict(arraydict, index):
    """Apply `index` (slice or boolean array) along time to every field of
    `arraydict` that has one value per timestamp; other fields are dropped"""
    n = len(arraydict['timestamp'])
    return dict((k, v[index]) for k, v in arraydict.items()
                if isinstance(v, np.ndarray) and (np.ndim(v) > 0) and (len(v) == n))


def _as_path(path):
    """pathlib.Path (with ~ expanded) or None"""
    if path is None:
        return None
    return pathlib.Path(path).expanduser()


def get_session_info(session, session_info=None):
    """Metadata (e.g. 'fov', 'val_4x7', 'val_7x9') for one session from session_info.npz"""
    if session_info is None:
        session_info = _load_session_table('session_info')
    tmp = utils.arraydict_to_dictlist(session_info)
    si_dict = dict((x['folder'], x) for x in tmp)
    si = si_dict[session]
    return si


def _session_file_kwargs(session):
    """Session-specific kwargs for `make_file_strings`, from session_info.npz

    Returns `fov_str` (e.g. 'fov101'), which replaces the fov token in the
    error tag, and `validation_checkerboard_size` ('4x7' or '7x9').
    """
    si = get_session_info(session)
    if si['val_4x7']:
        validation_checkerboard_size = '4x7'
    elif si['val_7x9']:
        validation_checkerboard_size = '7x9'
    else:
        raise ValueError('Could not figure out what size validation checkerboard was for this session!')
    return dict(fov_str=f'fov{si["fov"]:.0f}',
                validation_checkerboard_size=validation_checkerboard_size)

def show_ellipse(ellipse, img=None, ax=None, center_color='r', **kwargs):
    """Show an OpenCV-style ellipse on a Matplotlib axis, optionally with an image underlay.

    Parameters
    ----------
    ellipse : dict
        Ellipse parameters in OpenCV format with keys:
        - 'center' : tuple of float (x, y)
        - 'axes' : tuple of float (width, height) lengths of the ellipse axes
        - 'angle' : float, rotation angle in degrees
    img : array_like, optional
        Image to display as a background under the ellipse. If ``None``, no
        image is shown. Default is ``None``.
    ax : matplotlib.axes.Axes, optional
        Axes in which to plot. If ``None``, a new figure and axes are created.
    center_color : str or tuple, optional
        Color for the ellipse center marker. Default is ``'r'``.
    **kwargs : dict, optional
        Additional keyword arguments passed to ``matplotlib.patches.Ellipse``.

    Returns
    -------
    tuple
        ``(patch_h, pt_h)`` where ``patch_h`` is the :class:`matplotlib.patches.Ellipse`
        instance added to the axes and ``pt_h`` is the scatter handle for the
        ellipse center.
    """
    if ax is None:
        fig, ax = plt.subplots()
    ell = patches.Ellipse(
        ellipse["center"], *ellipse["axes"], angle=ellipse["angle"], **kwargs
    )
    if img is not None:
        ax.imshow(img, cmap="gray")
    patch_h = ax.add_patch(ell)
    pt_h = ax.scatter(ellipse["center"][0], ellipse["center"][1], color=center_color)
    return patch_h, pt_h

def unique(seq, idfun=None): 
    """Returns only unique values in a list (with order preserved).
    (idfun can be defined to select particular values??)
    
    Stolen from the internets 11.29.11
    """
    # order preserving
    if idfun is None:
        def idfun(x): return x
    seen = {}
    result = []
    for item in seq:
        marker = idfun(item)
        if marker in seen: 
            seen[marker]+=1
            continue
        else:
            seen[marker] = 1
            result.append(item)         
    return result, seen

REQUIRED_FILES = [
    'accel.pldata',
    'accel_timestamps.npy',
    ('eye0.mp4','eye0_blur.mp4'),
    'eye0.pldata',
    'eye0_timestamps.npy',
    ('eye1.mp4', 'eye1_blur.mp4'),
    'eye1.pldata',
    'eye1_timestamps.npy',
    'gyro.pldata',
    'gyro_timestamps.npy',
    'odometry.pldata',
    'odometry_timestamps.npy',
    ('world.mp4', 'worldPrivate.mp4'),
    #'world.pldata',
    'world_timestamps.npy',
    ]


OPTIONAL_FILES = [
    'world.extrinsics',
    'world.intrinsics',
    'lens.json'
    ]

# Default processing tags for the gaze pipeline: the [defaults] section of
# the vedb_gaze config (keys 'pupil', 'eyelid', ..., 'calibration_epoch')
pipeline_default = gaze_defaults


def _get_pipeline(pipeline=None):
    """Full set of `make_file_strings` processing tags for `pipeline`

    Parameters
    ----------
    pipeline : dict or None
        processing tags, keyed as in `vedb_gaze.utils.make_file_strings`
        (e.g. 'pupil', 'calibration', 'error'). Tags not given are taken
        from `pipeline_default`. Old-style keys with a '_tag' suffix (e.g.
        'pupil_tag') are accepted, with a DeprecationWarning.
    """
    out = dict(pipeline_default)
    if pipeline is None:
        return out
    old_keys = [k for k in pipeline if k.endswith('_tag')]
    if len(old_keys) > 0:
        warnings.warn(f"Pipeline keys ending in '_tag' are deprecated ({old_keys}); "
                      "use vedb_gaze names, e.g. 'pupil' instead of 'pupil_tag'",
                      DeprecationWarning, stacklevel=3)
    for k, v in pipeline.items():
        k = k[:-len('_tag')] if k.endswith('_tag') else k
        if k not in out:
            raise ValueError(f"Unknown pipeline key '{k}'; valid keys: {list(out.keys())}")
        out[k] = v
    return out


# Lazily loaded gaze-pipeline data, cleared when a new pipeline is set
_PIPELINE_ATTRS = ('_pupil', '_eyelid', '_gaze', '_error')
# Pipeline elements that can be stored as properties by `load_gaze_pipeline`
_PROPERTY_ELEMENTS = ('pupil', 'eyelid', 'gaze', 'error')


def _set_pipeline_state(obj, pipeline=None, clock=None, validation_epoch=None):
    """Set pipeline tags / clock / validation epoch on `obj` and clear its
    lazily loaded pipeline data (shared by Session and SessionClip)"""
    obj.pipeline = _get_pipeline(pipeline)
    if clock is not None:
        obj.clock = clock
    if validation_epoch is not None:
        obj.validation_epoch = int(validation_epoch)
    for attr in _PIPELINE_ATTRS:
        setattr(obj, attr, None)
    obj.gaze_paths = None


def _build_gaze_paths(obj, session):
    """File name templates ('%s' for the eye) for `obj.pipeline`"""
    if obj.pipeline is None:
        obj.pipeline = _get_pipeline(None)
    obj.gaze_paths = make_file_strings(**obj.pipeline, **_session_file_kwargs(session), eye=None,
                                       validation_epoch=obj.validation_epoch)
    return obj.gaze_paths


def _store_pipeline_properties(obj, elements):
    """Fill lazily loaded properties from `load_pipeline_elements` output"""
    for k in _PROPERTY_ELEMENTS:
        value = elements.get(k)
        if value is None:
            continue
        if k == 'error':
            # one entry per eye, a list over the (single) set validation epoch
            value = dict((e, v[0]) for e, v in value.items())
            if any(v is None for v in value.values()):
                continue
        setattr(obj, '_' + k, value)


class Session(object):
    """Representation of a VEDB recording session.
    
    Contains paths to all relevant files (world video, eye videos, etc.)
    and means to load them, as well as meta-data about the session.
    """
    def __init__(self, folder, clip_labels='native', clock='native', raise_error=True, proc_path=None):
        """Class for a data collection session for vedb project

        Parameters
        ----------
        folder : str or pathlib.Path
            session folder: a full path (anywhere), or a folder name, which
            is looked for in the current directory and then in BASE_PATH
        clip_labels : str, tuple or None, optional
            labels for `self.clips` (see `load_clips`); None to skip
            loading clips
        clock : str, optional
            clock for loaded data, by default 'native'
        raise_error : bool, optional
            raise an error if raw data files are missing, by default True
        proc_path : str or pathlib.Path, optional
            folder with this session's processed (gaze pipeline) data, by
            default None (PROC_PATH / <folder name>; see `proc_path`)
        """
        # Check for existence of folder
        if not isinstance(folder, pathlib.Path):
            folder = pathlib.Path(folder)
        # Check if folder is locally defined
        if folder.parent == pathlib.Path('.'):
            if folder.exists():
                folder = folder.absolute()
            else:
                folder = pathlib.Path(BASE_PATH) / folder.name
        if not folder.exists():
            raise ValueError(f"Folder {folder.name} not found!")
        # Check on files available in folder
        missing_files = _check_paths(folder)
        if (len(missing_files) > 0) & raise_error:
            raise ValueError(f'Missing files: {missing_files}\n')
        
        self.folder = folder.name
        self.clock = clock
        self._base_path = folder.parent
        self._proc_path = _as_path(proc_path)
        self._path = None
        self._paths = None
        self._features = None
        # Gaze pipeline: default tags until `set_gaze_pipeline` is called;
        # file names (`gaze_paths`) are built when first needed
        self.validation_epoch = 0
        _set_pipeline_state(self)
        self._world_time = None
        self._recording_duration = self.world_time[-1] - self.world_time[0]
        if clip_labels is not None:
            self.load_clips(clip_labels)

    def load_clips(self, clip_labels='native'):
        """Set `self.clips`: a SessionClipList of the labelled clips in
        <session>/<session>.csv (empty if there is no csv or it can't be
        parsed), on this session's world-video timeline

        Parameters
        ----------
        clip_labels : str or tuple, optional
            'native' (default) to keep the csv's location / task labels, or
            (location_mapping, task_mapping), each 'native' or the name of a
            yaml file in BASE_PATH mapping csv labels to new labels
        """
        clip_file = pathlib.Path(self.path) / f'{self.folder}.csv'
        self.clips = []
        if clip_file.exists():
            try:
                self.clips = parse_csv(clip_file)
            except Exception as e:
                warnings.warn(f"Can't parse clips in {clip_file}: {e}")
        else:
            warnings.warn(f"No clips defined for {self.folder} (no file {clip_file.name})")
        if clip_labels == 'native':
            clip_labels = ('native', 'native')
        loc_mapping, task_mapping = clip_labels
        # Location mapping
        if loc_mapping == 'native':
            pass
        else:
            loc_mapping = utils.read_yaml(BASE_PATH / f'{loc_mapping}.yaml')
        # Task mapping
        if task_mapping == 'native':
            pass
        else:
            task_mapping = utils.read_yaml(BASE_PATH / f'{task_mapping}.yaml')
        for j in range(len(self.clips)):
            if loc_mapping == 'native':
                location = self.clips[j].location
            else:
                location = loc_mapping[self.clips[j].location]
            if task_mapping == 'native':
                task = self.clips[j].task
            else:
                task = task_mapping[self.clips[j].task]
            self.clips[j].tag = f'{location}:{task}'
        # Clips of this session, on its world-video timeline
        self.clips = SessionClipList([(c.onset, c.offset) for c in self.clips], self.world_time,
                                     session=self.folder, tags=[c.tag for c in self.clips],
                                     path=self.path, proc_path=self._proc_path)
        

    def set_gaze_pipeline(self, pipeline=None, clock=None, validation_epoch=None):
        """Set which gaze pipeline's outputs this session loads

        Stores the full set of processing tags in `self.pipeline`, builds
        the file name templates (`self.gaze_paths`, with '%s' for the eye;
        built by `vedb_gaze.utils.make_file_strings`, so they match the
        outputs of `vedb_gaze.pipelines.pipeline_vedb`), and clears any
        already loaded pipeline data (`pupil`, `eyelid`, `gaze`, `error`), so
        that these properties load from the new pipeline. Nothing is loaded
        here; see `load_gaze_pipeline` to load all pipeline elements.

        Parameters
        ----------
        pipeline : dict or None, optional
            dict of preprocessing step tags (strings), each of which
            identifies how a step of preprocessing was handled, keyed as in
            `vedb_gaze.utils.make_file_strings` (e.g. 'pupil', 'calibration',
            'error'). Tags not given are taken from `pipeline_default` (the
            vedb_gaze config defaults); None (default) sets all defaults.
        clock : str or None, optional
            clock for loaded data; None (default) keeps the current clock
            ('native' unless set otherwise)
        validation_epoch : int or None, optional
            validation epoch for the error file (`error` property); None
            (default) keeps the current epoch (0 unless set otherwise)
        """
        _set_pipeline_state(self, pipeline, clock=clock, validation_epoch=validation_epoch)
        _build_gaze_paths(self, self.folder)

    def load_gaze_pipeline(self, pipeline=None, load_as_properties=False, eye=('left', 'right'), **kwargs):
        """Load all elements of the gaze pipeline for this session

        Loads with `vedb_gaze.utils.load_pipeline_elements` from this
        session's processed data folder (`self.proc_path`), for the pipeline set by
        `set_gaze_pipeline` (the vedb_gaze defaults if it has not been
        called) and the set validation epoch.

        Parameters
        ----------
        pipeline : dict or None, optional
            if given, first call `set_gaze_pipeline(pipeline=pipeline)` to set
            (and clear previously loaded data for) a new pipeline. If None
            (default), use the currently set pipeline.
        load_as_properties : bool, optional
            if True, also store the loaded 'pupil', 'eyelid', 'gaze', and
            'error' (for the set validation epoch) as this session's
            `pupil`, `eyelid`, `gaze`, and `error` properties, so they are
            not loaded again. By default False.
        eye : str or tuple, optional
            eye(s) to load, by default ('left', 'right'); see
            `load_pipeline_elements`
        **kwargs
            passed to `load_pipeline_elements` (e.g. `fov_str`)

        Returns
        -------
        dict
            pipeline elements, as returned by `load_pipeline_elements`:
            'folder', plus e.g. 'pupil', 'eyelid', 'gaze' (dicts keyed by eye),
            'calibration' (eye -> Calibration), marker / cluster files, and
            'error' (per eye, a list with one entry for the set validation
            epoch). Steps whose tag is None are omitted.
        """
        if pipeline is not None:
            self.set_gaze_pipeline(pipeline=pipeline)
        elif self.gaze_paths is None:
            _build_gaze_paths(self, self.folder)
        kwargs = dict(_session_file_kwargs(self.folder), **kwargs)
        elements = load_pipeline_elements(self.proc_path, **self.pipeline, eye=eye,
                                          validation_epoch=self.validation_epoch, **kwargs)
        if load_as_properties:
            _store_pipeline_properties(self, elements)
        return elements

    def load_gaze(self, pipeline=None, eye='both', clock='native'):
        """Load estimate of gaze based on particular pipeline tag

        See also Session.gaze and Session.set_gaze_pipeline()

        Parameters
        ----------
        pipeline : dict, optional
            dict of preprocessing step tags (strings), keyed as in
            `vedb_gaze.utils.make_file_strings`. None (default) uses the
            pipeline set by `set_gaze_pipeline` (`self.pipeline`). A given
            `pipeline` is used for this call only (tags not given are taken
            from `pipeline_default`) and does not change the set pipeline.
        clock : str, optional
            which timestamps gaze should have. Default is 'native', which means at ~120 hz
            (native eye camera temporal resolution). 'world_time' specifies that gaze should be
            matched to nearest world timestamp (or averaged over a window according to
            `kwargs` that are passed on to `match_timepoints()`)
        """
        tags = self.pipeline if pipeline is None else _get_pipeline(pipeline)
        gaze_paths = make_file_strings(**tags, **_session_file_kwargs(self.folder), eye=None)

        gaze = dict(left=dict(np.load(self.proc_path / (gaze_paths['gaze']%'left'))),
                    right=dict(np.load(self.proc_path / (gaze_paths['gaze']%'right'))))
        # resample to `clock`
        if clock != 'native':
            if clock == 'world_time':
                this_time = self.world_time
            else:
                raise NotImplementedError("can only handle 'native' and 'world_time' for clocks so far")
            for e in gaze.keys():
                gaze[e] = utils.match_time_points(dict(timestamp=this_time), gaze[e])

        if eye == 'left':
            return gaze['left']
        elif eye == 'right':
            return gaze['right']
        elif eye == 'both':
            return gaze
        elif eye == 'best':
            if self.error['left']['gaze_err_weighted'] < self.error['right']['gaze_err_weighted']:
                return gaze['left']
            else:
                return gaze['right']
        return
    
    @property
    def pupil(self):
        """Pupil detection for both eyes (native eye video time), for the
        pipeline set by `set_gaze_pipeline()`"""
        if self.gaze_paths is None:
            _build_gaze_paths(self, self.folder)
        if self._pupil is None:
            self._pupil = dict((lr, dict(np.load(self.proc_path / (self.gaze_paths['pupil']%lr),
                                                 allow_pickle=True))) \
                               for lr in ['left','right'])
        return self._pupil

    @property
    def eyelid(self):
        """Eyelid detection for both eyes (native eye video time), for the
        pipeline set by `set_gaze_pipeline()`; None if the pipeline's
        'eyelid' tag is None"""
        if self.gaze_paths is None:
            _build_gaze_paths(self, self.folder)
        if (self._eyelid is None) and (self.gaze_paths['eyelid'] is not None):
            self._eyelid = dict((lr, dict(np.load(self.proc_path / (self.gaze_paths['eyelid']%lr),
                                                  allow_pickle=True))) \
                                for lr in ['left','right'])
        return self._eyelid

    @property
    def gaze(self):
        """Always native eye video time for both eyes, if you want other clocks use Session.load_gaze()"""
        if self.gaze_paths is None:
            _build_gaze_paths(self, self.folder)
        if self._gaze is None:
            self._gaze = dict((lr, dict(np.load(self.proc_path / (self.gaze_paths['gaze']%lr)))) \
                               for lr in ['left','right'])
        return self._gaze

    @property
    def error(self):
        """Gaze error for both eyes, for the validation epoch set in
        `set_gaze_pipeline()` (epoch 0 by default)"""
        if self.gaze_paths is None:
            _build_gaze_paths(self, self.folder)
        if self._error is None:
            # gaze_paths['error'] is a list with one file, for the set
            # validation epoch
            self._error = dict((lr, dict(np.load(self.proc_path / (self.gaze_paths['error'][0]%lr)))) \
                               for lr in ['left','right'])
        return self._error
    
    def load(self, data_type, time_idx=None, frame_idx=None, processed=True, **kwargs):
        """
        Parameters
        ----------
        data_type : string
            one of: 'world_camera', 'eye_left', 'eye_right', 'odometry'.
            some data types have multiple sub-components; these can be accessed
            with colon syntax, e.g. data_type='odometry:pitch'
        time_idx : tuple
            (start time, end time) in seconds since the start of the session.
            Note that some streams (e.g. world_camera) may not start right at
            0 seconds, because they take some time to get started
        frame_idx : tuple
            (start_frame, end_frame). For processed odometry, these index
            the resampled samples.
        processed : bool, optional
            odometry only. If True (default), load with
            `vedb_gaze.odometry.load_odometry` (resampled, smoothed, with
            'pitch', 'roll', 'yaw' in degrees); the data are a dict of
            arrays (or one array, for 'odometry:<field>'). If False, load
            the raw records from odometry.pldata (a list of dicts, or an
            array for 'odometry:<field>').
        kwargs : dict
            passed to relevant loading function (for processed odometry,
            to `load_odometry`, e.g. `resample`, `fps`, `smooth_kwargs`).
            Note that for movie data, you can reshape and change the color format
            by using e.g. `size=(90, 120)` or `color='gray'` (see file_io.load_mp4)

        Returns
        -------
        timestamps, data
        """
        # Input check
        if 'idx' in kwargs:
            # Backward compatibility
            warnings.warn('`idx` argument to load() has been deprecated - please use `time_idx` instead!')
            time_idx = kwargs.pop("idx")
        if (time_idx is not None) and (frame_idx is not None):
            raise ValueError("Please specify EITHER time_idx OR frame_idx, but not both!")
        if ':' in data_type:
            data_type, sub_type = data_type.split(':')
        else:
            sub_type = None
        if (data_type == 'odometry') and processed:
            odo = load_odometry(self.path, **kwargs)
            if time_idx is not None:
                st_i, fin_i = get_frame_indices(*time_idx, odo['timestamp'])
            elif frame_idx is not None:
                st_i, fin_i = frame_idx
            else:
                raise ValueError('Please specify either `time_idx` or `frame_idx`')
            odo = _clip_arraydict(odo, slice(st_i, fin_i))
            if sub_type is not None:
                return odo['timestamp'], odo[sub_type]
            return odo['timestamp'], odo
        tf, df = self.paths[data_type]
        tt = np.load(tf)
        if time_idx is not None:
            st, fin = time_idx
            st_i, fin_i = get_frame_indices(st, fin, tt)
            tt_clip = tt[st_i:fin_i]
        elif frame_idx is not None:
            st_i, fin_i = frame_idx
            tt_clip = tt[st_i:fin_i]
        else:
            raise ValueError('Please specify either `time_idx` or `frame_idx`')
        if 'odometry' in data_type:
            # Consider handling indices in load_msgpack; currently
            # an arg for idx is there, but not functional.
            dd = file_io.load_msgpack(df)
            dd = dd[st_i:fin_i]
            if sub_type is not None:
                dd = np.array([x[sub_type] for x in dd])
        else:
            dd = file_io.load_array(df, idx=(st_i, fin_i), **kwargs)
        return tt_clip, dd

    def get_video_handle(self, stream):
        """Return an opencv """
        return file_io.VideoCapture(str(self.paths[stream][1]))
    
    def get_video_time(self, stream):
        return np.load(self.paths[stream][0])

    def get_frame_indices(self, start_time, end_time, stream='world_camera'):
        all_time = self.get_video_time(stream) 
        return get_frame_indices(start_time, end_time, all_time)

    def check_paths(self, check_type='comprehensive'):
        """Return a list of missing files from the directory of this session"""
        return _check_paths(self.path)
            
    @property
    def world_time(self):
        if self._world_time is None:
            self._world_time = np.load(self.paths['world_camera'][0])
        return self._world_time
        
    @property
    def recording_duration(self):
        """Duration of recording in seconds"""
        if self._recording_duration is None:
            durations = []
            for k, v in self.paths.items():
                time_path, data_path = v
                if not os.path.exists(time_path):
                    continue
                tt = np.load(time_path)
                stream_time = tt[-1]
                durations.append(stream_time)
            self._recording_duration = np.min(durations)
        return self._recording_duration
        
    @property
    def datetime(self):
        if self.date is None:
            return None
        else:
            dt = datetime.datetime.strptime(self.date, '%Y_%m_%d_%H_%M_%S')
            return dt
    
    @property
    def path(self):
        if self._path is None:
            self._path = self._base_path / self.folder
        return self._path

    @property
    def proc_path(self):
        """Folder with this session's processed (gaze pipeline) data: the
        `proc_path` given to the Session, or PROC_PATH / <folder name>"""
        if self._proc_path is not None:
            return self._proc_path
        return PROC_PATH / self.folder

    @property
    def paths(self):
        if self._paths is None:
            to_find = [('world.mp4','worldPrivate.mp4'),  ('eye1.mp4', 'eye1_blur.mp4'), ('eye0.mp4','eye0_blur.mp4'), 'odometry.pldata']
            names = ['world_camera', 'eye_left', 'eye_right', 'odometry']
            _paths = {}
            base_path = self.path # TODO: re-implement? self._resolve_sync_dir(self.path)
            for fnm, nm in zip(to_find, names):
                if isinstance(fnm, tuple):
                    ff = 'no_file.nope'
                    for f in fnm:
                        if (base_path / f).exists():
                            ff = copy.copy(f)
                            break
                else:
                    ff = copy.copy(fnm)
                fstem, _ = os.path.splitext(ff)
                if fstem == 'worldPrivate':
                    fstem = 'world'
                if 'blur' in fstem:
                    fstem = fstem[:4]
                data_path = base_path / ff
                timestamp_path = base_path / (fstem + '_timestamps_0start.npy')
                if data_path.exists() & timestamp_path.exists():
                    _paths[nm] = (timestamp_path, data_path)
                else:
                    print(f'failed for {nm}:', timestamp_path, data_path)
            self._paths = _paths
        return self._paths
    
    @classmethod
    def from_folder(cls, folder, raise_error=True, load_label_csv=True, proc_path=None):
        """Creates a new instance of this class from the given `docdict`.

        Parameters
        ----------
        folder : string
            full path to folder name
        dbinterface : vedb-store.docdb.dbinterface
            db interface
        raise_error : bool
            Whether to raise an error if fields are missing. True simply raises an error,
            False allows manual input of missing fields.
        proc_path : str or pathlib.Path, optional
            folder with this session's processed data (see `Session`)



        """
        ob = cls.__new__(cls)
        if not isinstance(folder, pathlib.Path):
            folder = pathlib.Path(folder)
        # Check if folder is locally defined
        if folder.parent == pathlib.Path('.'):
            if folder.exists():
                folder = folder.absolute()
            else:
                folder = pathlib.Path(BASE_PATH) / folder.name
        if not folder.exists():
            raise ValueError(f"Folder {folder.name} not found!")
        # Check on files available in folder
        missing_files = _check_paths(folder)
        if (len(missing_files) > 0) & raise_error:
            raise ValueError(f'Missing files: {missing_files}\n')

        # VEDB specific things: folder name as date, csv file for task, location labels
        # look for session csv for vedb
            
        # Set date    (& be explicit about what constitutes date)    
        try:
            # Assume year_month_day_hour_min_second for date specification in folder title
            session_date = datetime.datetime.strptime(folder.name, '%Y_%m_%d_%H_%M_%S')
            date = folder.name
        except:
            # Switch on verbosity?
            date = None
            print('Folder name not parseable as a date')

        # Pass the resolved folder (not just its name), so sessions outside
        # BASE_PATH are found
        ob.__init__(
              folder=folder,
              raise_error=raise_error,
              proc_path=proc_path,
              )
        
        return ob


@functools.total_ordering
class SessionClip(object):
    """Clip of a session: the time interval [onset, offset) on the session's clock.

    Clips compare by value: two clips are equal if session, onset, offset and
    tag are equal, and clips sort by (session, onset, offset). They are
    hashable on the same fields, so they can be used in sets / as dict keys;
    note that `dilate(overwrite=True)` changes a clip in place (and so its
    hash), so don't do that to clips stored in a set or dict.

    The tag is by convention 'location:task'; tags of merged clips are
    combined with '|' (e.g. 'kitchen:cooking|kitchen:cleaning'). See
    `location` and `task`.
    """
    def __init__(self, onset, offset, session=None, tag=None, path=None, proc_path=None):
        """Representation of a time inteval (event, clip) within a session in VEDB

        Times used with this class should be on a clock with zero at the first frame
        of the world video.

        Parameters
        ----------
        onset : scalar
            Time for start of clip. Times are given w.r.t. common
            zero of all timestreams in VEDB data.
        offset : scalar
            Time for end of clip. Times are given w.r.t. common
            zero of all timestreams in VEDB data.
        session : str
            string name (date) for session to which this clip belongs. If
            None and `path` is given, the name of the `path` folder.
        tag : str
            descriptive string for this clip. By convention, often
            '<location>:<task>'
        path : str or pathlib.Path, optional
            session folder with the raw data (videos, timestamps, odometry),
            if not the default BASE_PATH / <session> (see `path` property)
        proc_path : str or pathlib.Path, optional
            folder with this session's processed (gaze pipeline) data, if
            not the default PROC_PATH / <session> (see `proc_path` property)

        """
        self.onset = onset
        self.offset = offset
        self._path = _as_path(path)
        self._proc_path = _as_path(proc_path)
        if (session is None) and (self._path is not None):
            session = self._path.name
        self.session = session
        self.tag = tag
        # lazy loading
        self._session_obj = None
        self._odometry = None
        # Gaze pipeline: default tags until `set_gaze_pipeline` is called;
        # file names (`gaze_paths`) are built when first needed
        self.clock = 'native'
        self.validation_epoch = 0
        _set_pipeline_state(self)

    @classmethod
    def from_indices(cls, onset_i, offset_i, timestamps, session=None, tag=None, path=None, proc_path=None):
        ob = cls.__new__(cls)
        ob.__init__(timestamps[onset_i], timestamps[offset_i], session=session, tag=tag,
                    path=path, proc_path=proc_path)
        return ob

    @property
    def duration(self,):
        return self.offset - self.onset

    @property
    def path(self):
        """Session folder with the raw data: the `path` given to the clip,
        or BASE_PATH / <session> (None if the clip has neither)"""
        if self._path is not None:
            return self._path
        if self.session is None:
            return None
        return BASE_PATH / str(self.session)

    @property
    def proc_path(self):
        """Folder with this session's processed (gaze pipeline) data: the
        `proc_path` given to the clip, or PROC_PATH / <session> (None if
        the clip has neither)"""
        if self._proc_path is not None:
            return self._proc_path
        if self.session is None:
            return None
        return PROC_PATH / str(self.session)

    def _locations(self):
        """Explicitly given (path, proc_path), to pass on to derived clips"""
        return dict(path=self._path, proc_path=self._proc_path)

    def _session(self):
        """Session object for this clip's session folder (cached)"""
        if self.path is None:
            raise ValueError('Cannot load data for a clip without a `session` or `path`')
        if self._session_obj is None:
            self._session_obj = Session(self.path, clip_labels=None, proc_path=self._proc_path)
        return self._session_obj
    
    def _tag_parts(self):
        """(location, task) for each '|'-separated part of the tag; a part
        without ':' is a task with location None"""
        if self.tag is None:
            return []
        parts = []
        for part in str(self.tag).split('|'):
            if ':' in part:
                location, task = part.split(':', 1)
            else:
                location, task = None, part
            parts.append((location, task))
        return parts

    @property
    def task(self,):
        """Task(s) from the tag ('location:task'); unique tasks of a combined
        tag are joined with '|'. None if there is no task."""
        return _join_unique([task for _, task in self._tag_parts()])
    
    @property
    def location(self,):
        """Location(s) from the tag ('location:task'); unique locations of a
        combined tag are joined with '|'. None if there is no location."""
        return _join_unique([location for location, _ in self._tag_parts()])

    def _value(self):
        # The session folder is included, so clips of same-named sessions in
        # different folders differ; clips with default folders compare as
        # (session, onset, offset, tag)
        path = None if self.path is None else str(self.path)
        return (self.session, float(self.onset), float(self.offset), self.tag, path)

    def _sort_key(self):
        # Clips without a session sort last
        return (self.session is None, '' if self.session is None else str(self.session),
                float(self.onset), float(self.offset))

    def __eq__(self, other):
        if not isinstance(other, SessionClip):
            return NotImplemented
        return self._value() == other._value()

    def __lt__(self, other):
        if not isinstance(other, SessionClip):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    def __hash__(self):
        return hash(self._value())

    # Time-based operators with another SessionClip or a list of clips give a
    # ClipList (per session; see ClipList). With a SessionClipList or ClipList
    # on the other side, that list's operator is used (via NotImplemented), so
    # e.g. `clip & A` is a SessionClipList when A is one.
    def __add__(self, other):
        if isinstance(other, (SessionClipList, ClipList)):
            return NotImplemented
        return ClipList([self]) + other

    def __radd__(self, other):
        return ClipList(_as_clips(other)) + self

    def __and__(self, other):
        if isinstance(other, (SessionClipList, ClipList)):
            return NotImplemented
        return ClipList([self]) & other

    def __rand__(self, other):
        return ClipList(_as_clips(other)) & self

    def __sub__(self, other):
        if isinstance(other, (SessionClipList, ClipList)):
            return NotImplemented
        return ClipList([self]) - other

    def __rsub__(self, other):
        return ClipList(_as_clips(other)) - self
    
    def set_gaze_pipeline(self, pipeline=None, clock=None, validation_epoch=None):
        """Set which gaze pipeline's outputs this clip loads

        Stores the full set of processing tags in `self.pipeline`, builds
        the file name templates (`self.gaze_paths`, with '%s' for the eye),
        and clears any already loaded pipeline data (`pupil`, `eyelid`,
        `gaze`, `error`), so that these properties load from the new
        pipeline. Nothing is loaded here; see `load_gaze_pipeline`. See
        `Session.set_gaze_pipeline` for the arguments; `clock` ('native' or
        'world_time') also sets the clock that `pupil`, `eyelid` and `gaze`
        are matched to. If the clip has no session, only the tags, clock and
        validation epoch are set (`gaze_paths` stays None).
        """
        _set_pipeline_state(self, pipeline, clock=clock, validation_epoch=validation_epoch)
        if self.session is not None:
            _build_gaze_paths(self, self.session)

    def _ensure_gaze_paths(self):
        """Build `gaze_paths` for the set pipeline if needed"""
        if self.session is None:
            raise ValueError('Cannot load gaze pipeline data for a clip with no `session`')
        if self.gaze_paths is None:
            _build_gaze_paths(self, self.session)
        return self.gaze_paths

    def _clip_eye_data(self, per_eye):
        """Clip each eye's arraydict to this clip and match it to `self.clock`"""
        out = dict((e, self(d)) for e, d in per_eye.items())
        if self.clock != 'native':
            if self.clock == 'world_time':
                this_time = self.load('world_time')
            else:
                raise NotImplementedError("can only handle 'native' and 'world_time' for clocks so far")
            for e in out.keys():
                out[e] = utils.match_time_points(dict(timestamp=this_time), out[e])
        return out

    def load_gaze_pipeline(self, pipeline=None, load_as_properties=False, eye=('left', 'right'), **kwargs):
        """Load all elements of the gaze pipeline for this clip

        As `Session.load_gaze_pipeline`, but the per-eye time series
        ('pupil', 'eyelid', 'gaze') are clipped to this clip and matched to
        the set clock (as the `pupil`, `eyelid` and `gaze` properties are).
        Calibration, marker / cluster files and 'error' are for the whole
        session.

        Parameters
        ----------
        pipeline : dict or None, optional
            if given, first call `set_gaze_pipeline(pipeline=pipeline)`; if
            None (default), use the currently set pipeline
        load_as_properties : bool, optional
            if True, also store the loaded 'pupil', 'eyelid', 'gaze', and
            'error' as this clip's `pupil`, `eyelid`, `gaze`, and `error`
            properties. By default False.
        eye : str or tuple, optional
            eye(s) to load, by default ('left', 'right')
        **kwargs
            passed to `vedb_gaze.utils.load_pipeline_elements`

        Returns
        -------
        dict
            pipeline elements (see `Session.load_gaze_pipeline`), with
            'pupil', 'eyelid' and 'gaze' clipped
        """
        if pipeline is not None:
            self.set_gaze_pipeline(pipeline=pipeline)
        self._ensure_gaze_paths()
        kwargs = dict(_session_file_kwargs(self.session), **kwargs)
        elements = load_pipeline_elements(self.proc_path, **self.pipeline, eye=eye,
                                          validation_epoch=self.validation_epoch, **kwargs)
        for k in ('pupil', 'eyelid', 'gaze'):
            if elements.get(k) is not None:
                elements[k] = self._clip_eye_data(elements[k])
        if load_as_properties:
            _store_pipeline_properties(self, elements)
        return elements

    def quickshow(self, n=5, buffer=0.05, with_gaze_box=True, axs=None):
        if self.session is None:
            raise ValueError('Must have session defined to work.')
        ar = 4/3 # Questionable to hard code this
        rect_size = (600, 600)
        ses = self._session()
        st, fin = self.indices(ses.world_time)
        dur = fin - st
        # Allow a buffer at start and end
        st = int(np.round(st + dur * buffer))
        fin = int(np.round(fin - dur * buffer))
        ii = np.round(np.linspace(st, fin, n)).astype(int)
        samples = []
        for i in ii:
            # TO DO: incorporate option for gaze-centered
            img = ses.load('world_camera', size=0.25, frame_idx=(i, i+1))[1][0]
            samples.append(img)
        if axs is None:
            scale = 2
            fig, axs = plt.subplots(1, n, figsize=(n * scale * ar, scale))
            do_tight_layout = True
        else:
            do_tight_layout = False
        if with_gaze_box:
            gaze = utils.match_time_points(dict(timestamp=ses.world_time), self.gaze_best)
            _, vh, vw, _ = file_io.list_array_shapes(str(ses.paths['world_camera'][1]))
            rect_width = rect_size[0] / vw
            rect_height = rect_size[1] / vh            
        for j, img, ax in zip(ii, samples, axs.flatten()):
            ax.imshow(img, extent=(0, 1, 1, 0), aspect='auto')
            ax.axis('off')
            # Show gaze rect
            if with_gaze_box:
                gaze_rect(gaze['norm_pos'][j], rect_width, rect_height, ax=ax, linewidth=2, edgecolor=(1, 0.95, 0))
        if do_tight_layout:
            plt.tight_layout()

    @property
    def pupil(self):
        """Pupil detection for both eyes, clipped to this clip and matched
        to the set clock, for the pipeline set by `set_gaze_pipeline()`"""
        paths = self._ensure_gaze_paths()
        if self._pupil is None:
            self._pupil = self._clip_eye_data(dict(
                (lr, dict(np.load(self.proc_path / (paths['pupil']%lr), allow_pickle=True)))
                for lr in ['left','right']))
        return self._pupil

    @property
    def eyelid(self):
        """Eyelid detection for both eyes, clipped to this clip and matched
        to the set clock; None if the pipeline's 'eyelid' tag is None"""
        paths = self._ensure_gaze_paths()
        if (self._eyelid is None) and (paths['eyelid'] is not None):
            self._eyelid = self._clip_eye_data(dict(
                (lr, dict(np.load(self.proc_path / (paths['eyelid']%lr), allow_pickle=True)))
                for lr in ['left','right']))
        return self._eyelid

    @property
    def gaze(self):
        """Gaze for both eyes, clipped to this clip and matched to the set
        clock, for the pipeline set by `set_gaze_pipeline()`"""
        paths = self._ensure_gaze_paths()
        if self._gaze is None:
            self._gaze = self._clip_eye_data(dict(
                (lr, dict(np.load(self.proc_path / (paths['gaze']%lr))))
                for lr in ['left','right']))
        return self._gaze

    @property
    def error(self):
        """Gaze error for both eyes (whole session, not clipped), for the
        validation epoch set in `set_gaze_pipeline()` (epoch 0 by default)"""
        paths = self._ensure_gaze_paths()
        if self._error is None:
            # gaze_paths['error'] is a list with one file, for the set
            # validation epoch
            self._error = dict((lr, dict(np.load(self.proc_path / (paths['error'][0]%lr)))) \
                               for lr in ['left','right'])
        return self._error

    @property
    def gaze_best(self):
        """Gaze for the eye with lower weighted gaze error (as in
        `Session.load_gaze(eye='best')`)"""
        if self.error['left']['gaze_err_weighted'] < self.error['right']['gaze_err_weighted']:
            return self.gaze['left']
        else:
            return self.gaze['right']

    def binary(self, timestamps, comparison_type=('>=', '<'), pre=0, post=0):
        """Get binary index for this clip within `timestamps`
        
        Parameters
        ----------
        timestamps : array-like
            array of timestamps. Method returns a vector of True values for all
            timestamps within this array that are after self.onset and before 
            self.offset (see next kwarg for nuance of how these are handled)
        comparison_type: tuple
            two-tuple for how to handle boundaries of clip. First value in the 
            tuple is '>' or '>=', second value is '<' or '<='. These strings 
            indicate whether to take all times e.g. GREATER THAN the onset or
            GREATER THAN OR EQUAL TO the onset. 
        pre : scalar
            time in seconds to extend onset back in time (PRIOR to onset)
        post : scalar
            time in seconds to extend offset forward in time (AFTER onset)
        """
        if comparison_type[0] == '>=':
            after_start = timestamps >= (self.onset - pre)
        elif comparison_type[0] == '>':
            after_start = timestamps > (self.onset - pre)
        else:
            raise ValueError('only "<=", "<", ">=", or ">" are allowed for elements of `comparison_type`')
        if comparison_type[1] == '<=':
            before_end = timestamps <= (self.offset + post)
        elif comparison_type[1] == '<':
            before_end = timestamps < (self.offset + post)
        else:
            raise ValueError('only "<=", "<", ">=", or ">" are allowed for elements of `comparison_type`')
        return after_start & before_end

    def dilate(self, pre=0, post=0, tlimits=(0, np.inf), overwrite=False):
        """Dilate this clip in time by adding `pre` to onset and `post` 
        to offset.
        """
        on = np.maximum(tlimits[0], self.onset - pre)
        off = np.minimum(tlimits[1], self.offset + post)
        if overwrite:
            self.onset = on
            self.offset = off
        else:
            return SessionClip(on, off, self.session, tag=self.tag, **self._locations())

    def times(self, include_duration=False):
        if include_duration:
            return self.onset, self.offset, self.duration
        else:
            return self.onset, self.offset    
        
    def indices(self, timestamps, comparison_type=('>=', '<')):
        binary_index = self.binary(timestamps, comparison_type=comparison_type)
        if ~np.any(binary_index):
            # Timesamps provided do not contain any within bounds of this clip
            # Throw error?
            return None, None
        integer_indices, = np.nonzero(binary_index)
        return (integer_indices[0], integer_indices[-1]+1)
    
    def __call__(self, inpt, key=None, pre=0, post=0):
        """Select the samples of an arraydict that fall within this clip

        Parameters
        ----------
        inpt : dict
            arraydict with a 'timestamp' field (on the session clock)
        key : str, optional
            if given, return only this field
        pre, post : scalar, optional
            seconds to extend the clip before / after, by default 0

        Returns
        -------
        dict or array
            fields with one value per timestamp, restricted to the clip;
            other fields (dicts, scalars, metadata) are left out
        """
        assert isinstance(inpt, dict), "Input must be dictionary!"
        assert 'timestamp' in inpt, "dict input must have 'timestamp' field!"
        tt = np.asarray(inpt['timestamp'])
        output = _clip_arraydict(dict(inpt, timestamp=tt), self.binary(tt, pre=pre, post=post))
        if key is not None:
            return output[key]
        return output
        
    def load(self, data_type, processed=True, **kwargs):
        """Load data for this clip

        Parameters
        ----------
        data_type : str
            'world_camera', 'world_time', 'gaze', 'odometry', 'eye_left' or
            'eye_right'
        processed : bool, optional
            odometry only: if True (default), use
            `vedb_gaze.odometry.load_odometry` (resampled, smoothed, with
            'pitch', 'roll', 'yaw'); if False, the raw odometry.pldata
            records, as a dict of arrays
        **kwargs
            passed to the loading function (for processed odometry, to
            `load_odometry`)

        Raw data are loaded from the clip's session folder (`self.path`);
        gaze from its processed data folder (`self.proc_path`).
        """
        if self.path is None:
            raise ValueError('Cannot load data for a clip without a `session` or `path`')
        if data_type == 'world_camera':
            fname = self.path / 'worldPrivate.mp4'
            ftime = self.path / 'world_timestamps_0start.npy'
            world_time = np.load(ftime)
            data = file_io.load_video(fname, frames=self.indices(world_time), **kwargs)
            time = world_time[self.binary(world_time)]
            return time, data
        elif data_type == 'world_time': 
            ftime = self.path / 'world_timestamps_0start.npy'
            world_time = np.load(ftime)
            time = world_time[self.binary(world_time)]
            return time
        elif data_type == 'gaze':
            ses = self._session()
            # use this clip's pipeline unless one is given
            kwargs.setdefault('pipeline', self.pipeline)
            gaze = ses.load_gaze(**kwargs)
            return self(gaze)
        elif (data_type == 'odometry') and processed:
            odo = load_odometry(self.path, **kwargs)
            return _clip_arraydict(odo, self.binary(odo['timestamp']))
        elif data_type == 'odometry':
            odo = file_io.load_msgpack((self.path / 'odometry.pldata'))
            odo = utils.dictlist_to_arraydict(odo)
            # Replace odometry time with 0-referenced time
            odo_t = np.load(self.path / 'odometry_timestamps_0start.npy')
            odo['timestamp'] = odo_t
            return self(odo)
        elif data_type in ('eye_left', 'eye_right'):
            lr = '1' if 'left' in data_type else '0'
            fname = self.path / f'eye{lr}{EYE_PRIVACY_SETTING}.mp4'
            ftime = self.path / f'eye{lr}_timestamps_0start.npy'
            data_time = np.load(ftime)
            data = file_io.load_video(fname, frames=self.indices(data_time), **kwargs)
            time = data_time[self.binary(data_time)]            
            return time, data
        else:
            raise NotImplementedError('Coming soon!')
            
    def sample(self,
           n_samples=1,
           sample_duration=3,
           start_jitter_fraction=0.5, # This seems to create a bias toward the center over iterations, which is... fine?
          frac_to_vary=0.2):
        """Choose `n_samples` non-overlapping random samples within this clip

        Raises
        ------
        ValueError
            if the clip is shorter than `n_samples * sample_duration`
        """
        if self.duration < n_samples * sample_duration:
            raise ValueError(f'Clip is {self.duration:.2f} s long, too short for {n_samples} '
                             f'samples of {sample_duration} s')
        wiggle_room = self.duration - (sample_duration * n_samples)
        start_jitter = wiggle_room * np.random.rand() * start_jitter_fraction
        wiggle_room -= start_jitter
        start_times = np.arange(0, n_samples*sample_duration, sample_duration).astype(float)
        start_times += start_jitter
        time_to_add = get_time_split(wiggle_room * np.random.rand(), n_samples, frac_to_vary=frac_to_vary)
        start_times += np.cumsum(time_to_add)
        start_times += self.onset
        output = np.array([start_times, start_times+sample_duration]).T
        return [SessionClip(*times, tag=self.tag, session=self.session, **self._locations()) for times in output]

    def shade_bg(self, ax=None, fcol=(.9, .9, .9), yl=None, vert=False, zorder=-1):
        """Shade in xtick grid (every other tick mark is gray/white)"""
        if ax is None:
            fig, ax = plt.subplots()
        st, fin = self.onset, self.offset
        if yl is None:
            if vert:
                yl = ax.get_xlim()
            else:
                yl = ax.get_ylim()
        if vert:
            # interpret yl as xlim, w as height
            ax.fill([yl[0], yl[0], yl[1], yl[1]],
                [st, fin, fin, st],
                color=fcol, edgecolor='none', zorder=zorder)
            ax.set_xlim(yl)
        else:
            ax.fill([st, fin, fin, st],
                [yl[0], yl[0], yl[1], yl[1]],
                color=fcol, edgecolor='none', zorder=zorder)
            ax.set_ylim(yl)
        

    def make_gaze_animation(self,
                            rect_size=(600,600),
                            pupil_str=None,
                            gaze_str=None,
                            fps=30, 
                            world_size_factor=0.25,
                            hspace=0.1,
                            wspace=None,
                            eye_left_color=(1.0, 0.5, 0.0),  # orange
                            eye_right_color=(0.0, 0.5, 1.0),  # cyan
                            raise_error=False,
                        ):
        """Make radical gaze animation

        Parameters
        ----------
        pupil_str, gaze_str : str or None, optional
            pupil / gaze file name templates (with '%s' for the eye) in
            the clip's `proc_path`. By default None, which uses this clip's
            pipeline (`self.gaze_paths`, set by `set_gaze_pipeline()`; the
            vedb_gaze default tags if it has not been called).
        """
        if (pupil_str is None) or (gaze_str is None):
            paths = self._ensure_gaze_paths()
            if pupil_str is None:
                pupil_str = paths['pupil']
            if gaze_str is None:
                gaze_str = paths['gaze']
        if ('%s' not in pupil_str) or ('%s' not in gaze_str):
            raise ValueError("pupil / gaze file names need a '%s' placeholder for the eye")
        global eye_left_frame
        global eye_left_image
        global eye_right_frame    
        global eye_right_image
        eye_video_size = 400 # x 400, square
        si = get_session_info(self.session)
        
        try:
            ses = Session.from_folder(self.path, raise_error=raise_error, proc_path=self._proc_path)
            pl = self.proc_path / (pupil_str%'left')
            gl = self.proc_path / (gaze_str%'left')
            pr = self.proc_path / (pupil_str%'right')
            gr = self.proc_path / (gaze_str%'right')
            include_left_eye = 'eye_left' in ses.paths
            include_right_eye = 'eye_right' in ses.paths
            
            if include_left_eye:
                eltf, elvf = ses.paths['eye_left']
                eye_left_frame = 0
                eye_left_time = np.load(eltf)
                eye_left_vid = ses.get_video_handle('eye_left')
            if include_right_eye:
                ertf, ervf = ses.paths['eye_right']    
                eye_right_frame = 0
                eye_right_time = np.load(ertf)
                eye_right_vid = ses.get_video_handle('eye_right')
            
            _, vh, vw, _ = file_io.list_array_shapes(str(ses.paths['world_camera'][1]))
            n_frames = len(self(dict(timestamp=ses.world_time))['timestamp'])
            #frame = world[0]
            rect_width = rect_size[0] / vw
            rect_height = rect_size[1] / vh
            ar = vw / vh

            fig = plt.figure(figsize=(8, 8 * 13.5/12)) #* 14 / 12))
            gs = GridSpec(2,3, figure=fig,  hspace=hspace, wspace=wspace,
                        height_ratios=[1, 2], width_ratios=[1, 1, 1])
            ax_eye_left = fig.add_subplot(gs[0,0])
            ax_eye_right = fig.add_subplot(gs[0,1])
            ax_gc = fig.add_subplot(gs[0, 2])
            ax_vid = fig.add_subplot(gs[1,:])
            ax_vid.axis([0, 1, 1, 0])
            ax_vid.set_xticks([]) # To visual field size?
            ax_vid.set_yticks([])

            # Initialize all plots
            if gl.exists():
                gaze_left = dict(np.load(gl))
                gaze_rect_pixel_size = rect_size
                # FIX ME
                wt = ses.world_time[self.binary(ses.world_time)]
                g_matched = utils.match_time_points(dict(timestamp=wt), gaze_left)
                _, gaze_centered_video = wt, wv = self.load('world_camera', 
                                                            center=g_matched['norm_pos'],
                                                            crop_size=gaze_rect_pixel_size)

            if gr.exists():
                gaze_right = dict(np.load(gr))
            world_time, world = self.load('world_camera', size=world_size_factor)
            world_h = ax_vid.imshow(world[0], extent=[0, 1, 1, 0], aspect='auto')
            # For now: choose best, don't rely on left.
            if gl.exists():
                gaze_rect_lh = gaze_rect(gaze_left['norm_pos'][0], rect_width, rect_height, ax=ax_vid, linewidth=3, edgecolor=eye_left_color)
                gaze_dot_lh = ax_vid.scatter(*gaze_left['norm_pos'][0], c=eye_left_color)
                gc_h = ax_gc.imshow(gaze_centered_video[0], extent=[0, 1, 1, 0])
            else:
                gaze_rect_lh = gaze_rect([-1,-1], rect_width, rect_height, ax=ax_vid, linewidth=3)
                gaze_dot_lh = ax_vid.scatter(*[-1,-1], c='black')
                gc_h = ax_gc.imshow(np.zeros((200,200)), extent=[0, 1, 1, 0])

            if gr.exists():
                gaze_rect_rh = gaze_rect(gaze_right['norm_pos'][0], rect_width, rect_height, ax=ax_vid, linewidth=3, edgecolor=eye_right_color)
                gaze_dot_rh = ax_vid.scatter(*gaze_right['norm_pos'][0], c=eye_right_color)
                #gc_h = ax_gc.imshow(gaze_centered_video[0], extent=[0, 1, 1, 0])
            else:
                gaze_rect_rh = gaze_rect([-1,-1], rect_width, rect_height, ax=ax_vid, linewidth=3)
                gaze_dot_rh = ax_vid.scatter(*[-1,-1], c='black')
                #gc_h = ax_gc.imshow(np.zeros((200,200)), extent=[0, 1, 1, 0])

                
            if include_left_eye:
                success, eye_left_image = eye_left_vid.VideoObj.read()
                eye_left_h = ax_eye_left.imshow(eye_left_image, extent=[0, 1, 1, 0])
                
            if pl.exists():
                pupil_left = dict(np.load(pl, allow_pickle=True))
                ellipse_data_left = dict((k, np.array(v) / eye_video_size)
                                        for k, v in pupil_left['ellipse'][0].items())
                pupil_left_eh, pupil_left_dh = show_ellipse(ellipse_data_left,
                                        center_color=eye_left_color,
                                        facecolor=eye_left_color +
                                        (0.5,),
                                        ax=ax_eye_left)

            if include_right_eye:
                success, eye_right_image = eye_right_vid.VideoObj.read()
                eye_right_h = ax_eye_right.imshow(eye_right_image, extent=[0, 1, 1, 0])
                
            if pr.exists():
                pupil_right = dict(np.load(pr, allow_pickle=True))
                ellipse_data_right = dict((k, np.array(v) / eye_video_size)
                                        for k, v in pupil_right['ellipse'][0].items())
                pupil_right_eh, pupil_right_dh = show_ellipse(ellipse_data_right,
                                        center_color=eye_right_color,
                                        facecolor=eye_right_color +
                                        (0.5,),
                                        ax=ax_eye_right)
                
            ax_eye_left.axis([1, 0, 1, 0]) # [0,1, 0, 1]
            #ax_eye_left.axis([0, 1, 0, 1]) # [0,1, 0, 1]
            ax_eye_left.set_xticks([])
            ax_eye_left.set_yticks([])
            
            ax_eye_right.axis([1, 0, 1, 0]) # [0,1, 0, 1]
            #ax_eye_right.axis([0, 1, 0, 1]) #[1, 0, 1, 0]
            ax_eye_right.set_xticks([])
            ax_eye_right.set_yticks([])

            
            gaze_box_vis_degrees = si['fov'] * rect_width
            vmx_deg = gaze_box_vis_degrees / 2
            tick_labels = ['%.1f'%x for x in [-vmx_deg, 0, vmx_deg]]
            ax_gc.set_xticks([0, 0.5, 1])
            ax_gc.set_xticklabels(tick_labels)
            ax_gc.set_yticks([0, 0.5, 1])
            ax_gc.set_yticklabels(tick_labels)
            ax_gc.grid('on', linestyle=':', color=(0.95, 0.85, 0))
            # Close figure
            plt.close(fig)
            
            def set_ellipse(ellipse_h, dot_h, ellipse, frame):
                """h_s are two handles: for ellipse, for center dot"""
                tmp = ellipse[frame]
                ellipse_data = dict((k, np.array(v) / eye_video_size)
                            for k, v in tmp.items())
                ellipse_h.set_center(ellipse_data['center'])
                ellipse_h.set_height(ellipse_data['axes'][1])
                ellipse_h.set_width(ellipse_data['axes'][0])
                ellipse_h.set_angle(tmp['angle'])
                # Accumulate?
                dot_h.set_offsets([ellipse_data['center']])
                return ellipse_h, dot_h
            
            def init():
                to_return = [world_h]
                world_h.set_array(np.zeros_like(world[0]))
                
                if gl.exists():
                    gaze_rect_lh.set_xy([0.5, 0.5] - np.array([rect_width/2, rect_height/2]))
                    gaze_dot_lh.set_offsets([0.5, 0.5])
                    gc_h.set_array(np.zeros_like(gaze_centered_video[0]))
                    to_return.extend([gaze_rect_lh, gaze_dot_lh, gc_h])
                
                if include_left_eye:
                    eye_left_h.set_array(np.zeros((400,400), dtype=np.uint8))
                    to_return.append(eye_left_h)
                    
                if pl.exists():
                    _ = set_ellipse(pupil_left_eh, pupil_left_dh,
                                                                pupil_left['ellipse'], 0)
                    to_return.extend([pupil_left_eh, pupil_left_dh])
                    
                if include_right_eye:
                    eye_right_h.set_array(np.zeros((400,400), dtype=np.uint8)) #np.zeros_like(eye_right_ds[0]))
                    to_return.append(eye_right_h)
                    
                if pr.exists():
                    _ = set_ellipse(pupil_right_eh, pupil_right_dh,
                                                                pupil_right['ellipse'], 0)
                    to_return.extend([pupil_right_eh, pupil_right_dh])
                
                return to_return

            def animate(i):
                global eye_left_frame
                global eye_right_frame
                global eye_right_image
                global eye_left_image
                #success, world_im = world_vid.VideoObj.read()
                world_h.set_data(world[i]) # world_im)
                world_time_this_frame = world_time[i]
                to_return = [world_h]
                
                
                if include_left_eye:
                    while eye_left_time[eye_left_frame] < world_time_this_frame:
                        eye_left_frame += 1
                        success, eye_left_image = eye_left_vid.VideoObj.read()
                    eye_left_h.set_data(eye_left_image)
                    to_return.append(eye_left_h)
                if pl.exists():
                    _ = set_ellipse(pupil_left_eh, pupil_left_dh,
                                                                pupil_left['ellipse'], eye_left_frame)
                    to_return.extend([pupil_left_eh, pupil_left_dh])
                if include_right_eye:
                    while eye_right_time[eye_right_frame] < world_time_this_frame:
                        eye_right_frame += 1
                        success, eye_right_image = eye_right_vid.VideoObj.read()
                    eye_right_h.set_data(eye_right_image)
                    to_return.append(eye_right_h)
                if pr.exists():
                    _ = set_ellipse(pupil_right_eh, pupil_right_dh,
                                                                pupil_right['ellipse'], eye_right_frame)
                    to_return.extend([pupil_right_eh, pupil_right_dh])

                if gl.exists():
                    gaze_rect_lh.set_xy(gaze_left['norm_pos'][eye_left_frame] - np.array([rect_width/2, rect_height/2]))
                    gaze_dot_lh.set_offsets(gaze_left['norm_pos'][eye_left_frame])
                    try:
                        gc_h.set_data(gaze_centered_video[i])
                    except:
                        pass
                    to_return.extend([gaze_rect_lh, gaze_dot_lh, gc_h])
                    
                if gr.exists():
                    gaze_rect_rh.set_xy(gaze_right['norm_pos'][eye_right_frame] - np.array([rect_width/2, rect_height/2]))
                    gaze_dot_rh.set_offsets(gaze_right['norm_pos'][eye_right_frame])
                    to_return.extend([gaze_rect_rh, gaze_dot_rh])

                
                return to_return



            anim = animation.FuncAnimation(fig, animate, init_func=init, frames=n_frames, interval=1/fps * 1000, blit=True)
        except:
            try:
                eye_left_vid.VideoObj.release()
                eye_right_vid.VideoObj.release()
            except:
                pass
            raise
        return anim

        
    def __repr__(self,):
        return (f'Clip for {self.session}\n'
                f'> {self.duration:.2f}s, from {self.onset:.2f}-{self.offset:.2f}\n'
                f'> {self.tag}'
               )
    

def _join_unique(values):
    """Unique non-empty values (in order) joined with '|'; None if there are none"""
    out = []
    for v in values:
        if (v is None) or (v == ''):
            continue
        if v not in out:
            out.append(v)
    return '|'.join(out) if len(out) > 0 else None


def _combine_tags(clips):
    """Tag for a clip made from `clips`: their distinct tags (or tag parts of
    already-combined tags) in time order, joined with '|'; None if none"""
    parts = []
    for clip in _sort_by_time(clips):
        if clip.tag is not None:
            parts.extend(str(clip.tag).split('|'))
    return _join_unique(parts)


def _sort_by_time(clips):
    """Clips sorted by (onset, offset, tag), deterministic for equal times"""
    return sorted(clips, key=lambda c: (float(c.onset), float(c.offset), str(c.tag)))


def _first_session(clips):
    """First session that is not None among `clips` (None if all are None)"""
    for clip in clips:
        if clip.session is not None:
            return clip.session
    return None


def _clip_locations(clips):
    """Explicit (path, proc_path) of `clips` (one session), to pass on to
    clips derived from them: the first explicitly given value of each (None
    if none was given). Warns if the clips give different folders."""
    out = {}
    for key, attr in (('path', '_path'), ('proc_path', '_proc_path')):
        given = [getattr(c, attr, None) for c in clips]
        given = [g for g in given if g is not None]
        if len(set(given)) > 1:
            warnings.warn(f"Clips of session {_first_session(clips)} have different `{key}` folders "
                          f"({sorted(set(str(g) for g in given))}); using {given[0]}")
        out[key] = given[0] if len(given) > 0 else None
    return out


def _merge_clips(clips):
    """Merge clips that overlap or touch (one session) into single clips

    The merged clip spans all the clips it is made from; its tag combines
    their tags (see `_combine_tags`).
    """
    groups = []
    for clip in _sort_by_time(clips):
        if (len(groups) > 0) and (clip.onset <= groups[-1][1]):
            groups[-1][1] = max(groups[-1][1], clip.offset)
            groups[-1][2].append(clip)
        else:
            groups.append([clip.onset, clip.offset, [clip]])
    return [SessionClip(on, off, session=_first_session(cc), tag=_combine_tags(cc), **_clip_locations(cc))
            for on, off, cc in groups]


def _intersect_clips(clips_a, clips_b):
    """Time shared by `clips_a` and `clips_b` (one session), merged

    Each piece of shared time gets the combined tags of the two clips it
    comes from. Clips that only touch share no time.
    """
    pieces = []
    for a in clips_a:
        for b in clips_b:
            on, off = max(a.onset, b.onset), min(a.offset, b.offset)
            if off > on:
                pieces.append(SessionClip(on, off, session=_first_session([a, b]),
                                          tag=_combine_tags([a, b]), **_clip_locations([a, b])))
    return _merge_clips(pieces)


def _subtract_clips(clips_a, clips_b):
    """Time of `clips_a` not covered by `clips_b` (one session)

    Clips of `clips_a` are trimmed or split; the pieces keep the tag of the
    clip they come from (pieces are not merged with each other).
    """
    out = []
    for a in clips_a:
        pieces = [(a.onset, a.offset)]
        for b in clips_b:
            remaining = []
            for on, off in pieces:
                if (b.offset <= on) or (b.onset >= off):
                    # No shared time
                    remaining.append((on, off))
                    continue
                if b.onset > on:
                    remaining.append((on, b.onset))
                if b.offset < off:
                    remaining.append((b.offset, off))
            pieces = remaining
        out.extend(SessionClip(on, off, session=a.session, tag=a.tag, **a._locations())
                   for on, off in pieces if off > on)
    return _sort_by_time(out)


def _overlaps_any(clip, others):
    """Whether `clip` overlaps or touches any clip in `others` (whole-clip test
    used by `clip_and` / `clip_not`)"""
    return any((o.onset <= clip.offset) and (o.offset >= clip.onset) for o in others)


def _clip_and(clips_a, clips_b):
    """Whole clips of either list that overlap (or touch) a clip of the other
    list, with overlapping / touching clips merged (one session; symmetric)"""
    keep = [a for a in clips_a if _overlaps_any(a, clips_b)] + [b for b in clips_b if _overlaps_any(b, clips_a)]
    return _merge_clips(keep)


def _clip_not(clips_a, clips_b):
    """Whole clips of `clips_a` that do not overlap (or touch) any clip of
    `clips_b`, unchanged (one session)"""
    keep = [a for a in clips_a if not _overlaps_any(a, clips_b)]
    return _sort_by_time([SessionClip(a.onset, a.offset, session=a.session, tag=a.tag, **a._locations())
                          for a in keep])


def _as_clips(clips):
    """List of SessionClips from a SessionClip, SessionClipList, ClipList,
    or list / tuple of SessionClips"""
    if isinstance(clips, SessionClip):
        return [clips]
    if isinstance(clips, (SessionClipList, ClipList, list, tuple)):
        out = list(clips)
        if not all(isinstance(c, SessionClip) for c in out):
            raise TypeError('Expected SessionClip objects')
        return out
    raise TypeError(f'Expected a SessionClip, SessionClipList, ClipList, or list of '
                    f'SessionClips, got {type(clips).__name__}')


def _group_by_session(clips):
    """dict of session -> list of clips"""
    out = {}
    for clip in clips:
        out.setdefault(clip.session, []).append(clip)
    return out


def _timeline_end(timestamps):
    """Time just after the last sample: last timestamp + median sample interval"""
    timestamps = np.asarray(timestamps)
    if len(timestamps) < 2:
        return timestamps[-1]
    return timestamps[-1] + np.median(np.diff(timestamps))


def _indices_to_times(onoff_indices, native_timestamps):
    """(onset, offset) sample indices -> times in `native_timestamps`

    Offsets are exclusive (index of the first sample after the clip). An
    offset of len(native_timestamps) (a clip still on at the end, as given by
    `onoff_from_binary`) is mapped to one sample interval past the last
    timestamp, so that the clip includes the last sample.
    """
    native_timestamps = np.asarray(native_timestamps)
    n = len(native_timestamps)
    out = []
    for ii in onoff_indices:
        on_i, off_i = int(ii[0]), int(ii[1])
        on = native_timestamps[on_i]
        off = native_timestamps[off_i] if off_i < n else _timeline_end(native_timestamps)
        out.append((on, off))
    return out


class _ClipSummaries(object):
    """Task / location summaries and filters shared by SessionClipList and ClipList

    Labels come from each clip's `task` / `location` (see SessionClip). A
    merged clip with a combined tag (e.g. 'kitchen:cooking|kitchen:cleaning')
    counts under its combined label (e.g. task 'cooking|cleaning'), so every
    second is counted once.
    """
    @property
    def clip_tasks(self):
        """Task of each clip"""
        return [x.task for x in self]

    @property
    def clip_locations(self):
        """Location of each clip"""
        return [x.location for x in self]

    @property
    def tasks(self):
        """Sorted unique tasks (None last)"""
        return _sort_unique(self.clip_tasks)

    @property
    def locations(self):
        """Sorted unique locations (None last)"""
        return _sort_unique(self.clip_locations)

    @property
    def task_count(self):
        """dict of task -> number of clips"""
        return unique(self.clip_tasks)[1]

    @property
    def location_count(self):
        """dict of location -> number of clips"""
        return unique(self.clip_locations)[1]

    @property
    def task_durations(self):
        """dict of task -> total duration of its clips (seconds), in the order
        of `tasks`"""
        return _durations_by(self.clip_tasks, self)

    @property
    def location_durations(self):
        """dict of location -> total duration of its clips (seconds), in the
        order of `locations`"""
        return _durations_by(self.clip_locations, self)

    @property
    def durations(self):
        """Duration (seconds) of each clip, as an array"""
        return np.asarray([x.duration for x in self], dtype=float)

    def filter(self, task=None, location=None, session=None, min_duration=0, max_duration=np.inf):
        """Clips that match all of the given criteria, as the same kind of list

        Parameters
        ----------
        task, location, session : str, iterable, or None, optional
            keep clips whose task / location / session is one of these
            (a single string is one name). Names are matched exactly as
            stored (labels from `parse_csv` are lower case, with spaces
            instead of underscores); a combined label such as
            'cooking|cleaning' only matches that full label. Include None
            to keep clips without a task / location. By default None (no
            filtering on that field). A warning lists requested names that
            no clip in this list has (e.g. typos).
        min_duration, max_duration : scalar, optional
            keep clips with min_duration < duration < max_duration
            (seconds), by default 0 and inf

        Returns
        -------
        SessionClipList or ClipList
            same kind as this list (same session / timeline or name),
            with the matching clips in their original order
        """
        criteria = []
        for field, wanted in (('task', task), ('location', location), ('session', session)):
            if wanted is None:
                continue
            wanted = {wanted} if isinstance(wanted, str) else set(wanted)
            available = set(getattr(c, field) for c in self)
            missing = [w for w in wanted if w not in available]
            if len(missing) > 0:
                warnings.warn(f'No clips with {field} {_sort_unique(missing)} in this list; '
                              f'available: {_sort_unique(available)}')
            criteria.append((field, wanted))
        keep = [c for c in self
                if all(getattr(c, field) in wanted for field, wanted in criteria)
                and (c.duration > min_duration) and (c.duration < max_duration)]
        return self._subset(keep)

    def filter_task(self, tasks):
        """Clips whose task is one of `tasks` (str or iterable); see `filter`"""
        return self.filter(task=tasks)

    def filter_location(self, locations):
        """Clips whose location is one of `locations` (str or iterable); see `filter`"""
        return self.filter(location=locations)

    def filter_duration(self, min_duration=0, max_duration=np.inf):
        """Clips with min_duration < duration < max_duration (seconds); see `filter`"""
        return self.filter(min_duration=min_duration, max_duration=max_duration)

    def plot_durations(self, by='task', **kwargs):
        """Pie chart of the time taken up by each task or location; see the
        module-level `plot_durations` for arguments"""
        return plot_durations(self, by=by, **kwargs)


def _durations_by(labels, clips):
    """dict of label -> summed clip duration (seconds), keys sorted (None last)"""
    totals = {}
    for label, clip in zip(labels, clips):
        totals[label] = totals.get(label, 0.0) + float(clip.duration)
    return dict((k, totals[k]) for k in _sort_unique(totals.keys()))


class SessionClipList(_ClipSummaries):
    """Clips within ONE session, on that session's timeline

    Logical operators work on time (on the session clock):

    - `A + B`: union; clips that overlap or touch are merged into one.
    - `A & B`: time shared by A and B (merged); touching clips share no time.
    - `A - B`: time of A not covered by B; clips of A are trimmed or split.
    Whole-clip methods (clips are kept or dropped as a whole, never cut):

    - `A.clip_and(B)`: whole clips of A or B that overlap (or touch) a clip
      of the other list, merged; same result as `B.clip_and(A)`.
    - `A.clip_not(B)`: whole clips of A that do not overlap (or touch) any
      clip of B, unchanged (tags kept). Every clip of A ends up in exactly
      one of `A.clip_and(B)` (merged with what it overlaps) or
      `A.clip_not(B)`. Not symmetric.

    Tags: trimmed / split clips keep their tag; merged clips and pieces of
    shared time get the distinct tags combined with '|' (e.g. 'a:b|c:d').
    Clips made from a binary mask (`from_binary`, `invert`) have tag None.
    The operators `+ & -` and `clip_and` / `clip_not` accept a SessionClip
    (treated as a one-clip list), a SessionClipList, a ClipList, or a list
    of clips, on either side of the operator, and use only the clips from
    this list's session (or without a session), ignoring the rest; the
    result is a SessionClipList for this session (use a ClipList on the
    left to keep all sessions). A list with session None takes the session
    of the clips it is combined with. Empty results are empty
    SessionClipLists.
    """
    def __init__(self, onsets_offsets, native_timestamps, session=None, tags=None, path=None, proc_path=None):
        """List of clips

        all times passed to this and its methods must be normalized to session start
        i.e. starting when the first data stream for a session came online.

        Parameters
        ----------
        onsets_offsets : array-like
            (n, 2) onset, offset times (a third column, e.g. duration, is ignored)
        native_timestamps : array
            timestamps of the session timeline (e.g. world video time)
        session : str, optional
            session (folder) name; if None and `path` is given, the name of
            the `path` folder
        tags : list, optional
            one tag per clip
        path, proc_path : str or pathlib.Path, optional
            session folder (raw data) and processed data folder, if not the
            defaults BASE_PATH / <session> and PROC_PATH / <session>; given
            to every clip (see `SessionClip`)
        """
        self.clip_list = []
        self.native_timestamps = native_timestamps
        self._path = _as_path(path)
        self._proc_path = _as_path(proc_path)
        if (session is None) and (self._path is not None):
            session = self._path.name
        self.session = session
        if not isinstance(onsets_offsets, np.ndarray):
            onsets_offsets = np.asarray(onsets_offsets)
        if onsets_offsets.size == 0:
            # No clips
            onsets_offsets = onsets_offsets.reshape(0, 2)
        for j, onoff in enumerate(onsets_offsets):
            onset, offset = onoff[:2]
            if tags is None:
                tag = None
            else:
                tag = tags[j]
            self.clip_list.append(SessionClip(onset, offset, session=session, tag=tag,
                                              path=self._path, proc_path=self._proc_path))

    @property
    def path(self):
        """Session folder (raw data): `path` given to the list, or
        BASE_PATH / <session> (None without a session)"""
        if self._path is not None:
            return self._path
        return None if self.session is None else BASE_PATH / str(self.session)

    @property
    def proc_path(self):
        """Processed data folder: `proc_path` given to the list, or
        PROC_PATH / <session> (None without a session)"""
        if self._proc_path is not None:
            return self._proc_path
        return None if self.session is None else PROC_PATH / str(self.session)

    def _new(self, clips, session=None):
        """SessionClipList with `clips` on the same timeline (and in the same
        folders: this list's, or else those of `clips`)"""
        if session is None:
            session = self.session
        locations = _clip_locations(clips)
        path = self._path if self._path is not None else locations['path']
        proc_path = self._proc_path if self._proc_path is not None else locations['proc_path']
        return SessionClipList([(c.onset, c.offset) for c in clips], self.native_timestamps,
                               session=session, tags=[c.tag for c in clips],
                               path=path, proc_path=proc_path)

    def binary(self, timestamps=None, comparison_type=('>=', '<')):
        """Return binary version of this list over full duration of 
        `native_timestamps` (or of `timestamps`, if given)
        
        i.e., convert this SessionClipList to a vector of True values for native 
        timestamps *during* clips and False values for native timestamps 
        *outside* of clips. For extended clips, `dilate()` first.
        """
        if timestamps is None:
            timestamps = self.native_timestamps
        timestamps = np.asarray(timestamps)
        out = np.zeros(timestamps.shape, dtype=bool)
        for clip in self:
            out |= clip.binary(timestamps, comparison_type=comparison_type)
        return out

    def indices(self, timestamps=None, comparison_type=('>=', '<')):
        """(n_clips, 2) array of (start, end) indices of each clip in
        `timestamps` (default `native_timestamps`); end is exclusive. A clip
        with no samples gives start == end."""
        if timestamps is None:
            timestamps = self.native_timestamps
        timestamps = np.asarray(timestamps)
        side_on = 'left' if comparison_type[0] == '>=' else 'right'
        side_off = 'left' if comparison_type[1] == '<' else 'right'
        out = [(np.searchsorted(timestamps, clip.onset, side=side_on),
                np.searchsorted(timestamps, clip.offset, side=side_off)) for clip in self]
        out = np.array(out, dtype=int).reshape(-1, 2)
        out[:, 1] = np.maximum(out[:, 0], out[:, 1])
        return out

    @property
    def native_indices(self):
        """(n_clips, 2) array of (start, end) indices of each clip in `native_timestamps`"""
        return self.indices()
    
    def times(self, include_duration=False):
        return np.asarray([clip.times(include_duration) for clip in self.clip_list])
        
    def _subset(self, clips):
        """SessionClipList with `clips` (in the given order) on the same timeline"""
        return self._new(clips)

    def dilate(self, pre=0, post=0, merge=False):
        """dilate time for each clip. Times in seconds.

        Clips are limited to the timeline (`native_timestamps`). If `merge`,
        dilated clips that overlap or touch are merged (tags combined).
        """
        # Don't overwrite self
        mn = np.min(self.native_timestamps)
        mx = _timeline_end(self.native_timestamps)
        clips = [x.dilate(pre=pre, post=post, tlimits=(mn, mx)) for x in self]
        if merge:
            clips = _merge_clips(clips)
        return self._new(clips)

    def invert(self, comparison_type=('>=', '<')):
        """Clips for the time between clips (on `native_timestamps`); tags are None"""
        out = SessionClipList.from_binary(~self.binary(comparison_type=comparison_type),
                                          self.native_timestamps, session=self.session,
                                          path=self._path, proc_path=self._proc_path)
        # Kill any 1-frame clips
        out.clip_list = [clip for clip in out if clip.duration > 0]
        return out

    @property
    def tags(self):
        return [x.tag for x in self]

    @classmethod
    def from_indices(cls, onoff_indices, native_timestamps, session=None, tags=None, path=None, proc_path=None):
        ob = cls.__new__(cls)
        onoffs = _indices_to_times(onoff_indices, native_timestamps)
        ob.__init__(onoffs, native_timestamps, session=session, tags=tags, path=path, proc_path=proc_path)
        return ob

    @classmethod
    def from_binary(cls, binary, native_timestamps, session=None, tags=None, path=None, proc_path=None):
        """Clips for runs of True in `binary` (one value per native timestamp).
        Tags are None unless `tags` (one per run) is given."""
        ob = cls.__new__(cls)
        onoff_indices = onoff_from_binary(binary, return_duration=False)
        onoffs = _indices_to_times(onoff_indices, native_timestamps)
        ob.__init__(onoffs, native_timestamps, session=session, tags=tags, path=path, proc_path=proc_path)
        return ob
    
    @classmethod
    def from_clips(cls, list_of_clips, native_timestamps):
        ob = cls.__new__(cls)
        # Require that all clips are from same session. For now, clip lists must tbe same session.
        session = _first_session(list_of_clips)
        assert all([x.session in (session, None) for x in list_of_clips]),\
              'SessionClip objects in SessionClipList must be from same session!'
        onoffs = [(x.onset, x.offset) for x in list_of_clips]
        tags = [x.tag for x in list_of_clips]
        ob.__init__(onoffs, native_timestamps, session=session, tags=tags, **_clip_locations(list_of_clips))
        return ob

    def to_cliplist(self, name='MyClipList'):
        """ClipList with the clips of this list"""
        return ClipList(list(self), name=name)

    # Time-based operators. The other operand may be a SessionClip, a
    # SessionClipList, a ClipList, or a list of SessionClips; only its clips
    # from this list's session (or without a session) are used, and the
    # result is a SessionClipList for this session.
    def __add__(self, clips):
        """Time union; overlapping or touching clips are merged (tags combined)"""
        others, session = self._same_session_clips(clips)
        return self._new(_merge_clips(list(self) + others), session=session)

    # union and intersection are symmetric (`clip + A`, `[clips] & A`)
    __radd__ = __add__

    def __and__(self, clips):
        """Time shared with `clips` (tags combined)"""
        others, session = self._same_session_clips(clips)
        return self._new(_intersect_clips(list(self), others), session=session)

    __rand__ = __and__

    def __sub__(self, clips):
        """Time of this list not covered by `clips` (clips trimmed / split)"""
        others, session = self._same_session_clips(clips)
        return self._new(_subtract_clips(list(self), others), session=session)

    def __rsub__(self, clips):
        """`clips - A` with a SessionClip or list of clips on the left: time of
        `clips` (this session's) not covered by this list"""
        others, session = self._same_session_clips(clips)
        return self._new(_subtract_clips(others, list(self)), session=session)

    def _same_session_clips(self, clips):
        """Clips of `clips` (SessionClip, SessionClipList, ClipList, or list)
        from this list's session (or without a session), and the session of
        the result"""
        clips = _as_clips(clips)
        if self.session is not None:
            return [c for c in clips if c.session in (self.session, None)], self.session
        sessions = set(c.session for c in clips) - {None}
        if len(sessions) > 1:
            raise ValueError('This SessionClipList has no session, so it cannot be combined '
                             f'with clips from several sessions ({sorted(sessions)}); set its '
                             '`session` or use ClipList')
        return clips, (sessions.pop() if len(sessions) == 1 else None)

    def clip_and(self, clips):
        """Whole clips of this list or `clips` that overlap (or touch) a clip
        of the other, merged (tags combined); `A.clip_and(B)` == `B.clip_and(A)`

        `clips` may be a SessionClip (treated as a one-clip list), a
        SessionClipList, a ClipList, or a list of SessionClips. Only clips
        from this list's session (or without a session) are used; clips of
        other sessions are ignored.
        """
        others, session = self._same_session_clips(clips)
        return self._new(_clip_and(list(self), others), session=session)

    def clip_not(self, clips):
        """Whole clips of this list that do not overlap (or touch) any clip
        of `clips`, unchanged (tags kept). A clip that overlaps a clip of
        `clips` at all is dropped entirely (compare `A - B`, which only
        removes the overlapping time).

        `clips` may be a SessionClip (treated as a one-clip list), a
        SessionClipList, a ClipList, or a list of SessionClips. Only clips
        from this list's session (or without a session) are used; clips of
        other sessions exclude nothing.
        """
        others, session = self._same_session_clips(clips)
        return self._new(_clip_not(list(self), others), session=session)

    def __len__(self):
        return(len(self.clip_list))
    
    def __getitem__(self, i):
        return self.clip_list[i]
    
    def __iter__(self):
        return iter(self.clip_list)

    def __repr__(self):
        return f'SessionClipList for {self.session}: {len(self)} clips'


def _sort_unique(values):
    """Sorted unique values, None last"""
    return sorted(set(values), key=lambda v: (v is None, '' if v is None else str(v)))


class ClipList(_ClipSummaries):
    """Clips from potentially many sessions (e.g. a sample of VEDB)

    Logical operators and `clip_and` / `clip_not` work like those of
    SessionClipList (see there), separately for each session: clips of
    different sessions never interact. The other operand may be a
    SessionClip, SessionClipList, ClipList, or list of clips (on either side
    of `+ & -`). Sessions in only one operand pass through `+`, drop out of
    `&` and `clip_and`, and are unchanged by `-` and `clip_not` (sessions
    only in the base list). Results are sorted by (session, onset) and keep
    this list's name.
    """
    def __init__(self, clips, name='MyClipList', load_gaze_centered=False):
        """List of clips from potentially disparate sessions
        
        all times passed to this and its methods must be normalized to session start
        i.e. starting when the first data stream for a session came online.

        Parameters
        ----------
        clips : iterable
            SessionClips, or SessionClipLists / ClipLists (whose clips are
            added), or a mix; the list is copied
        """
        clip_list = []
        for clip in clips:
            if isinstance(clip, (SessionClipList, ClipList)):
                clip_list.extend(list(clip))
            else:
                clip_list.append(clip)
        self.clip_list = clip_list
        self.name = name
        self.load_gaze_centered = load_gaze_centered

    def _new(self, clips):
        return ClipList(sorted(clips), name=self.name, load_gaze_centered=self.load_gaze_centered)

    def dilate(self, pre=0, post=0, tlimits=(0, np.inf)):
        """Dilate time for each clip. 

        No notion of merging clips - all clips in a ClipList are treated as independent.
        SessionClipList clips are known to be on the same clock wrt each other, and can
        be merged.
        
        Parameters
        ----------
        pre : scalar
            time to add before clip in seconds.
        post : scalar
            time to add after clip in seconds.
        tlimits : tuple, optional
            (min, max) times to which dilated onsets / offsets are limited,
            by default (0, np.inf). A ClipList has no single session
            timeline, so offsets are not limited to each session's duration.
        """
        # Don't overwrite self
        clips = [x.dilate(pre=pre, post=post, tlimits=tlimits) for x in self]
        return ClipList(clips, name=self.name, load_gaze_centered=self.load_gaze_centered)

    @property
    def sessions(self):
        """Sorted unique sessions (None last)"""
        return _sort_unique(self.clip_sessions)

    @property
    def clip_sessions(self):
        """Session of each clip"""
        return [x.session for x in self]

    @property
    def session_count(self):
        """dict of session -> number of clips"""
        return unique(self.clip_sessions)[1]
    
    # tasks, locations, *_count, *_durations, clip_tasks / clip_locations
    # and plot_durations come from _ClipSummaries

    @property
    def tags(self):
        """Tag of each clip"""
        return [x.tag for x in self]

    def times(self, include_duration=False):
            return np.asarray([clip.times(include_duration) for clip in self])

    def _subset(self, clips):
        """ClipList with `clips` (in the given order) and this list's name"""
        return ClipList(clips, name=self.name, load_gaze_centered=self.load_gaze_centered)

    def _per_session(self, cliplist, fn, left_only=False, right_only=False):
        """Apply `fn(clips_a, clips_b)` per session; sessions present only in
        this list (`left_only`) or only in `cliplist` (`right_only`) are
        passed through `fn` with an empty list for the other side if True,
        dropped if False"""
        a = _group_by_session(self)
        b = _group_by_session(cliplist)
        out = []
        for session in set(a) | set(b):
            clips_a, clips_b = a.get(session, []), b.get(session, [])
            if (len(clips_a) > 0) and (len(clips_b) > 0):
                out.extend(fn(clips_a, clips_b))
            elif (len(clips_a) > 0) and left_only:
                out.extend(fn(clips_a, []))
            elif (len(clips_b) > 0) and right_only:
                out.extend(fn([], clips_b))
        return self._new(out)

    # Time-based operators, per session. The other operand may be a
    # SessionClip, a SessionClipList, a ClipList, or a list of SessionClips.
    def __add__(self, clips):
        """Time union per session; overlapping or touching clips are merged"""
        return self._per_session(_as_clips(clips), lambda a, b: _merge_clips(a + b),
                                 left_only=True, right_only=True)

    # union and intersection are symmetric (`clip + L`, `[clips] & L`)
    __radd__ = __add__

    def __and__(self, clips):
        """Time shared with `clips`, per session"""
        return self._per_session(_as_clips(clips), _intersect_clips)

    __rand__ = __and__

    def __sub__(self, clips):
        """Time not covered by `clips`, per session (clips trimmed / split)"""
        return self._per_session(_as_clips(clips), _subtract_clips, left_only=True)

    def __rsub__(self, clips):
        """`clips - L` with a SessionClip or list of clips on the left: their
        time not covered by this list, per session"""
        left = ClipList(_as_clips(clips), name=self.name, load_gaze_centered=self.load_gaze_centered)
        return left._per_session(list(self), _subtract_clips, left_only=True)

    def clip_and(self, clips):
        """Whole clips of this list or `clips` that overlap (or touch) a clip
        of the other in the same session, merged; symmetric. `clips` may be a
        SessionClip, SessionClipList, ClipList, or list of SessionClips."""
        return self._per_session(_as_clips(clips), _clip_and)

    def clip_not(self, clips):
        """Whole clips of this list that do not overlap (or touch) any clip
        of `clips` in the same session, unchanged; sessions only in this list
        are kept entirely. `clips` may be a SessionClip, SessionClipList,
        ClipList, or list of SessionClips."""
        return self._per_session(_as_clips(clips), _clip_not, left_only=True)

    def by_session(self, native_timestamps=None):
        """Split into one SessionClipList per session

        Parameters
        ----------
        native_timestamps : dict or array, optional
            timeline for each session's SessionClipList: a dict of session
            -> timestamps, or one array (only if there is one session). By
            default, each session's world video timestamps
            (world_timestamps_0start.npy in the session folder: the clips'
            `path`, by default BASE_PATH / <session>).

        Returns
        -------
        dict
            session -> SessionClipList
        """
        groups = _group_by_session(self)
        if (native_timestamps is not None) and (not isinstance(native_timestamps, dict)) and (len(groups) > 1):
            raise ValueError('Give `native_timestamps` as a dict of session -> timestamps for several sessions')
        out = {}
        for session in _sort_unique(groups.keys()):
            clips = groups[session]
            locations = _clip_locations(clips)
            if native_timestamps is None:
                folder = locations['path'] if locations['path'] is not None else BASE_PATH / str(session)
                timestamps = np.load(folder / 'world_timestamps_0start.npy')
            elif isinstance(native_timestamps, dict):
                timestamps = native_timestamps[session]
            else:
                timestamps = native_timestamps
            out[session] = SessionClipList([(c.onset, c.offset) for c in clips], timestamps,
                                           session=session, tags=[c.tag for c in clips], **locations)
        return out
    
    def save(self, fname=None, path=SAMPLE_PATH):
        """Save clips (onset, offset, session, tag, and any explicitly given
        `path` / `proc_path` folders) to `path / fname` (by default
        `<name>.npz` in SAMPLE_PATH)"""
        if fname is None:
            fname = f'{self.name}.npz'
        fpath = pathlib.Path(path) / fname
        save_clips(self, fpath)


    @classmethod
    def load(cls, fpath):
        if not isinstance(fpath, pathlib.Path):
            fpath = pathlib.Path(fpath)
        ob = cls.__new__(cls)
        ob.__init__(load_clips(fpath), name=fpath.stem)
        return ob

    def __len__(self):
       return(len(self.clip_list))
    
    def __getitem__(self, i):
        return self.clip_list[i]
    
    def __iter__(self):
        return iter(self.clip_list)

    def __repr__(self):
        return f'ClipList {self.name}: {len(self)} clips from {len(self.sessions)} sessions'
    

def _clean_str(x): 
    return x.lower().strip().replace('_',' ')    

def parse_csv(folder):
    """parse csv file for folder
    
    folder is a full path or pathlib.Path instance pointing to a folder in VEDB official folder,
    or a full path to the csv file to be read. If file name is not included, it is assumed to be
    the same name as the folder (which it should be) + .csv
    
    
    """
    if not isinstance(folder, pathlib.Path):
        folder = pathlib.Path(folder)
    if not folder.exists():
        raise ValueError('`folder` input does not exist')
    if 'csv' not in folder.name:
        fname = folder / f'{folder.name}.csv'
    else:
        fname = copy.copy(folder)
        folder = folder.parent
    time_file = str(folder / 'world_timestamps_0start.npy')
    world_time = np.load(time_file) 
    n = len(world_time)
    assumed_fps = 30 # ?
    with fname.open() as fid:
        lines = fid.readlines()
        locations = []
        tasks = []
        # Initialize frames to start at beginning (first frame)
        # all other frames are LAST frame for an activity
        frames = [0]
        
        for line in lines[1:]:
            parsed_line = line.strip().strip(',').split(',')
            # Check for all-commas, other manual errors
            if len(parsed_line) == 1:
                if parsed_line[0].strip(' ') == '':
                    continue
                else:
                    raise ValueError(f'Unclear line parsing for {fname}')
            elif len(parsed_line) == 4:
                # Does not contain frame
                continue
            elif len(parsed_line) == 5:
                _, minute, loc, task, tmp = parsed_line
                if not (('frame' in tmp.lower()) or (tmp == '')):
                    raise ValueError(f'Unclear line parsing for {fname}; no "frame" in last pos')
                fr = int(tmp.split('.')[0][5:])
            else:
                raise ValueError(f'Unclear line parsing for {fname}')
            frames.append(fr)
            locations.append(_clean_str(loc))
            tasks.append(_clean_str(task))
                
    clips = []
    for st, fin, loc_, lab_ in zip(frames[:-1], frames[1:], locations, tasks):
        st = np.minimum(st, n-1)
        fn = np.minimum(fin, n-1)
        clip = SessionClip.from_indices(st, fn, world_time, session=str(folder.name), tag=f'{loc_}:{lab_}', path=folder)
        clips.append(clip)
    
    return clips

def _check_paths(fpath):
    file_check = os.listdir(fpath)
    missing_files = []
    for fname in REQUIRED_FILES:
        if isinstance(fname, tuple):
            found = False
            for fnm in fname:
                found = fnm in file_check
                if found:
                    break
            if not found:
                missing_files.append(fname[-1])
        else:
            # TEMP: Use timestamps_0start only
            if 'timestamps' in fname:
                fname = fname.replace('timestamps', 'timestamps_0start')
            if not fname in file_check:
                missing_files.append(fname)
    return missing_files

def save_clips(clips, fname):
    """Save clips (onset, offset, session, tag, and explicitly given `path`
    / `proc_path` folders, as strings or None) to an .npz file"""
    to_save = []
    for x in clips:
        record = dict((k, getattr(x, k)) for k in ['onset', 'offset', 'session', 'tag'])
        for k, v in x._locations().items():
            record[k] = None if v is None else str(v)
        to_save.append(record)
    np.savez(fname, **utils.dictlist_to_arraydict(to_save))

def load_clips(fname):
    """Load clips saved by `save_clips` / `ClipList.save` (files saved
    without `path` / `proc_path` load with the default folders)"""
    cc = utils.arraydict_to_dictlist(dict(np.load(fname, allow_pickle=True)))
    out = []
    for c in cc:
        for k in ('path', 'proc_path'):
            if k in c and c[k] is not None:
                c[k] = str(c[k])
        out.append(SessionClip(**c))
    return out



# Maybe move me: 

# Pie chart colors: slots 1-6 of the reference categorical palette, in fixed
# order (adjacent wedges, incl. the last-to-first wrap, are validated for
# color-vision-deficient and normal-vision separation); "Other" is a muted gray
_PIE_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
_PIE_OTHER_COLOR = '#898781'
_PIE_SURFACE = '#fcfcfb'
_PIE_INK = '#0b0b0b'
_PIE_INK_SECONDARY = '#52514e'
_TIME_UNITS = {'s': 1., 'min': 60., 'h': 3600.}


def plot_durations(clips, by='task', ax=None, units='min', max_slices=6, colors=None,
                   none_label='(none)', title=None):
    """Pie chart of the total time taken up by each task or location

    One wedge per task (or location), sized by the summed duration of its
    clips (`task_durations` / `location_durations`). Wedges are in label
    order (the order of `tasks` / `locations`), starting at 12 o'clock and
    going clockwise, so the same label set always gets the same colors. If
    there are more than `max_slices` labels, the smallest are combined into
    a gray "Other" wedge. The legend gives each label's duration and share
    of the total.

    Parameters
    ----------
    clips : SessionClipList, ClipList, SessionClip, or list of SessionClips
    by : str, optional
        'task' or 'location', by default 'task'
    ax : matplotlib axis, optional
        axis into which to plot, by default None (new figure)
    units : str, optional
        's', 'min' or 'h', units for durations in the legend, by default 'min'
    max_slices : int, optional
        maximum number of labelled wedges (the rest go into "Other"), by
        default 6 (at most 6 with the default colors)
    colors : dict or None, optional
        label -> color, to keep colors fixed across charts; labels not in
        the dict get default colors. By default None (default colors)
    none_label : str, optional
        legend name for clips without a task / location, by default '(none)'
    title : str or None, optional
        axis title, by default 'Time by <task / location> (total ...)'

    Returns
    -------
    matplotlib axis
    """
    if by not in ('task', 'location'):
        raise ValueError(f"`by` must be 'task' or 'location', got {by!r}")
    if units not in _TIME_UNITS:
        raise ValueError(f"`units` must be one of {list(_TIME_UNITS)}, got {units!r}")
    clips = _as_clips(clips)
    durations = _durations_by([getattr(c, by) for c in clips], clips)
    total = sum(durations.values())
    if total <= 0:
        raise ValueError('No clip time to plot (no clips, or all clips have zero duration)')
    labels = list(durations)
    if len(labels) > max_slices:
        largest = sorted(labels, key=lambda label: -durations[label])[:max_slices]
        shown = [label for label in labels if label in largest]
    else:
        shown = labels
    other = total - sum(durations[label] for label in shown)
    if (colors is None) and (len(shown) > len(_PIE_COLORS)):
        raise ValueError(f'At most {len(_PIE_COLORS)} wedges with the default colors; '
                         'lower `max_slices` or give `colors`')
    colors = {} if colors is None else colors
    wedge_colors = [colors.get(label, _PIE_COLORS[j % len(_PIE_COLORS)]) for j, label in enumerate(shown)]
    values = [durations[label] for label in shown]
    names = [none_label if label is None else str(label) for label in shown]
    if other > 0:
        values.append(other)
        names.append('Other')
        wedge_colors.append(colors.get('Other', _PIE_OTHER_COLOR))

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    wedges, _ = ax.pie(values, colors=wedge_colors, startangle=90, counterclock=False,
                       wedgeprops=dict(edgecolor=_PIE_SURFACE, linewidth=2))
    ax.set_aspect('equal')
    scale = _TIME_UNITS[units]
    entries = [f'{name}: {value / scale:.1f} {units} ({value / total:.0%})'
               for name, value in zip(names, values)]
    ax.legend(wedges, entries, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False,
              labelcolor=_PIE_INK_SECONDARY)
    if title is None:
        title = f'Time by {by} (total {total / scale:.1f} {units})'
    ax.set_title(title, color=_PIE_INK)
    return ax


def gaze_rect(gaze_position, hdim, vdim, ax=None, linewidth=1, edgecolor='r', **kwargs):
    if ax is None:
        ax = plt.gca()
    # Create a Rectangle patch
    gp = gaze_position - np.array([hdim, vdim]) / 2
    rect = patches.Rectangle(gp, hdim, vdim,
                             facecolor='none',
                             edgecolor=edgecolor,
                             linewidth=linewidth,
                             **kwargs)
    # Add the patch to the Axes
    rh = ax.add_patch(rect)
    return rh


