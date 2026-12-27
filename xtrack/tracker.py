# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2021.                 #
# ######################################### #
import logging
from collections import UserDict, defaultdict
from time import perf_counter
from typing import Literal, Union
from warnings import warn

import numpy as np
import xobjects as xo
from scipy.constants import c as clight

import xtrack as xt

from .base_element import (_handle_per_particle_blocks, _tpsa_field_owners,
                           _validate_tpsa_descriptor)
from .beam_elements import Drift
from .general import DEPRECATION_INFO_PREP_1_0, _pkg_root
from .internal_record import new_io_buffer
from .line import Line, _is_collective, _is_thick
from .line import freeze_longitudinal as _freeze_longitudinal
from .magnet_plans import MagnetPlanArray, MagnetPlans, plan_source
from .pipeline import PipelineStatus
from .progress_indicator import progress
from .synctime import _SyncTimeController
from .tpsa import ParticlesTpsa
from .track_flags import TrackFlags
from .tracker_data import TrackerData, _expand_element_classes_with_slice_classes

logger = logging.getLogger(__name__)


class Tracker:

    '''
    Xsuite tracker class. It is the core of the xsuite package and allows tracking
    particles in a given beam line. Methods to match particle distributions
    and to compute twiss parameters are also available.
    '''

    def __init__(
        self,
        _context=None,
        _buffer=None,
        line=None,
        compile=True,
        io_buffer=None,
        use_prebuilt_kernels=True,
        enable_pipeline_hold=False,
        track_kernel=None,
        particles_monitor_class=None,
        extra_headers=(),
    ):
        # Check if there are collective elements
        self.iscollective = False
        for ee in line._elements:
            if _is_collective(ee, line):
                self.iscollective = True
                break

        if enable_pipeline_hold and not self.iscollective:
            raise ValueError("`enable_pipeline_hold` is not implemented in "
                             "non-collective mode")

        if not particles_monitor_class:
            particles_monitor_class = self._get_default_monitor_class()

        self.line = line
        self.particles_monitor_class = particles_monitor_class
        self.extra_headers = extra_headers
        self._enable_pipeline_hold = enable_pipeline_hold
        self.use_prebuilt_kernels = use_prebuilt_kernels
        self.track_flags = TrackFlags()

        # Some data for collective mode prepared also for non-collective lines
        # to allow collective actions by the tracker (e.g. time-functions on knobs)
        (parts, part_names, _element_part, _element_index_in_part,
            _part_element_index, noncollective_xelements) = (
            self._split_parts_for_collective_mode(line, _buffer))

        assert len(line.element_names) == len(_element_index_in_part)
        assert len(line.element_names) == len(_element_part)
        if len(line.element_names) > 0:
            assert _element_part[-1] == len(parts) - 1
        self._parts = parts
        self._part_names = part_names
        self._element_part = _element_part
        self._element_index_in_part = _element_index_in_part

        if self.iscollective:
            # Build tracker for all non-collective elements
            # (with collective elements replaced by Drifts)
            ele_dict_non_collective = line._element_dict.copy() # need to keep the parents
            for nn, ee in zip(line.element_names, noncollective_xelements):
                ele_dict_non_collective[nn] = ee
        else:
            ele_dict_non_collective = line._element_dict

        tt = line.get_table()
        element_s_locations = tt.s[:-1]  # remove _end_point
        line_length = tt.s[-1]

        tracker_data_base = TrackerData(
            allow_move=True, # Will move elements to the same buffer
            element_dict=ele_dict_non_collective,
            element_names=line.element_names,
            element_s_locations=element_s_locations,
            line_length=line_length,
            kernel_element_classes=None,
            extra_element_classes=(xt.MultiElementMonitor._XoStruct,),
            _context=_context,
            _buffer=_buffer)

        tracker_data_base._line_table = tt
        tracker_data_base._element_names_unique = tuple(
                tracker_data_base._line_table.name[:-1]) # remove _endpoint
        if 'SyncTime' in tracker_data_base._line_table.element_type:
            self._sync_time_controller = _SyncTimeController(line, tracker_data_base)
        else:
            self._sync_time_controller = None
        line._freeze()

        if np.any([hasattr(ee, 'needs_rng') and ee.needs_rng for ee in line._elements]):
            line._needs_rng = True

        _buffer = tracker_data_base._buffer

        # Make a "marker" element to increase at_element
        if self.iscollective:
            self._zerodrift = Drift(_context=_buffer.context, length=0)

        self._track_kernel = track_kernel or {}
        self._tracker_data_cache = {}
        self._tracker_data_cache[None] = tracker_data_base
        self._magnet_plans = None  # MagnetPlans, built at the first track call

        self._get_twiss_mask_markers() # to cache it

        self.line = line
        self._init_io_buffer(io_buffer)
        self.line.tracker = self

        if compile:
            _ = self.get_track_kernel_and_data_for_present_config()  # This triggers compilation

    def _init_io_buffer(self, io_buffer=None):
        if io_buffer is None:
            io_bufs = []
            for nn in self.line.element_names:
                buf = getattr(self.line._element_dict[nn], 'io_buffer', None)
                if buf is not None:
                    io_bufs.append(buf)
            if len(io_bufs) == 0:
                io_buffer = new_io_buffer(_context=self._context)
            elif len(np.unique([id(buf) for buf in io_bufs])) > 1:
                raise ValueError("Different io buffers found in elements!")
            else:
                io_buffer = io_bufs[0]
        self.io_buffer = io_buffer

    def _split_parts_for_collective_mode(self, line, _buffer):

        # Split the sequence
        parts = []
        part_names = []
        _element_part = []
        _element_index_in_part = []
        _part_element_index = defaultdict(list)
        this_part = line.env.new_line()
        ii_in_part = 0
        i_part = 0
        idx = 0
        for nn in line.element_names:
            ee = line._element_dict[nn]
            if not _is_collective(ee, line):
                this_part.append(nn)
                _element_part.append(i_part)
                _element_index_in_part.append(ii_in_part)
                ii_in_part += 1
                _part_element_index[i_part].append(idx)
            else:
                if len(this_part) > 0:
                    parts.append(this_part)
                    part_names.append(f'part_{i_part}_non_collective')
                    i_part += 1
                parts.append(ee)
                part_names.append(nn)
                _element_part.append(i_part)
                _element_index_in_part.append(None)
                _part_element_index[i_part].append(idx)
                i_part += 1
                this_part = line.env.new_line()
                ii_in_part = 0
            idx += 1
        if len(this_part) > 0:
            parts.append(this_part)
            part_names.append(f'part_{i_part}_non_collective')

        # Build drifts to replace non-collective elements
        noncollective_xelements = []
        for ii, pp in enumerate(parts):
            if isinstance(pp, Line):
                noncollective_xelements += [
                    pp._element_dict[nn] for nn in pp.element_names]
            else:
                if _is_thick(pp, line):
                    ldrift = pp.length
                else:
                    ldrift = 0.

                if _buffer is None:
                    if hasattr(pp, '_buffer'):
                        pp_buffer = pp._buffer
                    else:
                        pp_buffer = None
                else:
                    pp_buffer = _buffer

                noncollective_xelements.append(
                    Drift(_buffer=pp_buffer, length=ldrift))

        # Build TrackerPartNonCollective objects for non-collective parts
        for ii, pp in enumerate(parts):
            if isinstance(pp, Line):
                ele_start = _part_element_index[ii][0]
                ele_stop = _part_element_index[ii][-1] + 1
                parts[ii] = TrackerPartNonCollective(
                    tracker=self,
                    ele_start_in_tracker=ele_start,
                    ele_stop_in_tracker=ele_stop,
                )

        return (parts, part_names, _element_part, _element_index_in_part,
                _part_element_index, noncollective_xelements)

    @property
    def track_kernel(self):
        return self._track_kernel

    @property
    def _tracker_data_base(self):
        return self._tracker_data_cache[None]

    @property
    def line_element_classes(self):
        return self._tracker_data_cache[None].line_element_classes

    @property
    def config(self):
        if not isinstance(self.line.config, TrackerConfig):
            self.line.config = TrackerConfig(self.line.config)
        return self.line.config

    @property
    def _buffer(self):
        return self._tracker_data_cache[None]._buffer

    @property
    def num_elements(self):
        return len(self.line.element_names)

    @property
    def _element_dict_non_collective(self):
        return self._tracker_data_cache[None]._element_dict

    @property
    def matrix_responsiveness_tol(self):
        return self.line.matrix_responsiveness_tol

    @property
    def matrix_stability_tol(self):
        return self.line.matrix_stability_tol

    @property
    def _radiation_model(self):
        return self.line._radiation_model

    @property
    def _beamstrahlung_model(self):
        return self.line._beamstrahlung_model

    @property
    def _bhabha_model(self):
        return self.line._bhabha_model

    def _invalidate(self):
        if self.iscollective:
            self._invalidated_parts = self._parts
            self._parts = None
        else:
            self._tracker_data_cache = None
        self._is_invalidated = True

    def _check_invalidated(self):
        if hasattr(self, '_is_invalidated') and self._is_invalidated:
            raise RuntimeError(
                "This tracker is not anymore valid, most probably because the corresponding line has been unfrozen. "
                "Please rebuild the tracker, for example using `line.build_tracker(...)`.")

    def _track(self, particles, *args, **kwargs):
        original_tpsa_track = self.config.XTRACK_TPSA_TRACK
        self.config.XTRACK_TPSA_TRACK = isinstance(particles, ParticlesTpsa)
        try:
            return self._track_with_current_config(particles, *args, **kwargs)
        finally:
            self.config.XTRACK_TPSA_TRACK = original_tpsa_track

    def _track_with_current_config(
            self, particles, *args, with_progress: Union[bool, int] = False,
            time=False, multi_element_monitor_at=None, monitor_monomials=None, **kwargs):

        # Re-evaluate on each call: time-dependent variables can be toggled
        # after tracker construction. Element-driven reference ramps retain
        # conventional zeta updates even when their clock is approximate.
        self.track_flags.XS_FLAG_USE_TIME_BASED_ZETA_UPDATE = (
            self._sync_time_controller is not None
            or (self.line.energy_program is not None
                and self.line.enable_time_dependent_vars))

        # if not self.config.get('XTRACK_MULTIPOLE_NO_SYNRAD', False):
        #     # Radiation and spin share a compile flag. BFieldExpansion may
        #     # track without radiating, but spin transport is not implemented.
        #     for element_class in self.line_element_classes:
        #         if issubclass(element_class._DressingClass,
        #                       (xt.BFieldExpansion, xt.ThickSliceBFieldExpansion)):
        #             if self.line._spin_model:
        #                 raise NotImplementedError(
        #                     'BFieldExpansion does not support spin tracking.')
        #             # Twiss can request spin directly through this flag,
        #             # without setting line._spin_model.
        #             xt.BFieldExpansion._check_spin_tracking(particles)
        #             break

        out = None

        if time:
            t0 = perf_counter()

        if isinstance(particles, ParticlesTpsa):
            out = self._track_tpsa(
                particles,
                *args,
                with_progress=with_progress,
                multi_element_monitor_at=multi_element_monitor_at,
                monitor_monomials=monitor_monomials,
                **kwargs,
            )
            if time:
                self._context.synchronize()
                self.time_last_track = perf_counter() - t0
            else:
                self.time_last_track = None
            return out

        if (self.track_flags.XS_FLAG_SR_KICK_SAME_AS_FIRST
                or self.config.get('XTRACK_SYNRAD_SCALE_SAME_AS_FIRST', False)):
            if not isinstance(self._context, xo.ContextCpu) or self._context.openmp_enabled:
                raise ValueError(
                    'kick_as_co and scale_as_co radiation modes require a serial CPU context')

        if not isinstance(self._context, xo.ContextCpu):
            tpsa_enabled = self.line.attr['_tpsa_enabled']
            if np.any(tpsa_enabled):
                raise RuntimeError(
                    'TPSA-enabled elements are not supported on GPU contexts. '
                    'Disable TPSA on the line before tracking on a GPU.'
                )

        assert self.iscollective in (True, False)
        if (self.iscollective or self.line.enable_time_dependent_vars
            or 'log' in kwargs and kwargs['log'] is not None):
            tracking_func = self._track_with_collective
        else:
            tracking_func = self._track_no_collective

        if with_progress:
            if self.enable_pipeline_hold:
                raise ValueError("Progress indicator is not supported with pipeline hold")

            try:
                num_turns = kwargs['num_turns']
            except KeyError:
                raise ValueError('Tracking with progress indicator is only '
                                 'possible over more than one turn.')

            if with_progress is True:
                batch_size = scaling = 100
            else:
                batch_size = int(with_progress)
                scaling = with_progress if batch_size > 1 else None

            # Adjust num turns to account for incomplete turn
            ele_start = kwargs.get('ele_start') or 0
            ele_stop = kwargs.get('ele_stop')
            if ele_stop is None:
                ele_stop = len(self.line)
            if ele_start >= ele_stop:
                # we need an additional turn and space in the monitor for
                # the incomplete turn
                num_turns += 1

            if kwargs.get('turn_by_turn_monitor') is True:
                _, monitor, _, _ = self._get_monitor(particles, True, num_turns)
                kwargs['turn_by_turn_monitor'] = monitor

            multi_element_monitor = self._get_multi_element_monitor(
                particles=particles,
                multi_element_monitor_at=multi_element_monitor_at,
                num_turns=num_turns,
                monitor_monomials=monitor_monomials,
            )

            for ii in progress(
                    range(0, num_turns, batch_size),
                    desc='Tracking',
                    unit_scale=scaling,
            ):
                one_turn_kwargs = kwargs.copy()
                is_first_batch = ii == 0
                is_last_batch = ii + batch_size >= num_turns

                if is_first_batch and is_last_batch:
                    # This is the only batch, we track as normal
                    pass
                elif is_first_batch:
                    # Not the last batch, so track until the last element
                    one_turn_kwargs['ele_stop'] = None
                    one_turn_kwargs['num_turns'] = batch_size
                elif is_last_batch:
                    # Not the first batch, so track from the first element
                    one_turn_kwargs['ele_start'] = None
                    remaining_turns = num_turns % batch_size
                    if remaining_turns == 0:
                        remaining_turns = batch_size
                    one_turn_kwargs['num_turns'] = remaining_turns
                    one_turn_kwargs['_reset_log'] = False
                elif not is_first_batch and not is_last_batch:
                    # A 'middle batch', track from first to last element
                    one_turn_kwargs['num_turns'] = batch_size
                    one_turn_kwargs['ele_start'] = None
                    one_turn_kwargs['ele_stop'] = None
                    one_turn_kwargs['_reset_log'] = False

                tracking_func(particles, *args, **one_turn_kwargs,
                              multi_element_monitor=multi_element_monitor)
                # particles.reorganize() # could be done in the future to optimize GPU usage
        else:
            multi_element_monitor = self._get_multi_element_monitor(
                particles=particles,
                multi_element_monitor_at=multi_element_monitor_at,
                num_turns=kwargs.get('num_turns', 1),
                monitor_monomials=monitor_monomials,
            )
            out = tracking_func(particles, *args, **kwargs,
                               multi_element_monitor=multi_element_monitor)

        if time:
            self._context.synchronize()
            t1 = perf_counter()
            self.time_last_track = t1 - t0
        else:
            self.time_last_track = None

        return out

    def _track_tpsa(
        self,
        particles,
        ele_start=0,
        ele_stop=None,
        num_elements=None,
        num_turns=None,
        turn_by_turn_monitor=None,
        freeze_longitudinal=False,
        backtrack=False,
        multi_element_monitor_at=None,
        monitor_monomials=None,
        with_progress=False,
        **kwargs,
    ):
        self._check_invalidated()
        if args := kwargs:
            raise TypeError(f"unsupported TPSA tracking arguments: {sorted(args)}")
        if self.iscollective or self.line.enable_time_dependent_vars:
            raise NotImplementedError("TPSA tracking is not implemented for collective/time-dependent tracking")
        if not isinstance(self._context, xo.ContextCpu):
            raise NotImplementedError("TPSA tracking is implemented only for ContextCpu")
        if freeze_longitudinal:
            raise NotImplementedError("freeze_longitudinal is not implemented for TPSA tracking")
        if backtrack:
            raise NotImplementedError("backtracking is not implemented for TPSA tracking")
        if with_progress:
            raise NotImplementedError("progress tracking is not implemented for TPSA tracking")
        if turn_by_turn_monitor not in (None, False):
            raise NotImplementedError("TPSA turn-by-turn monitors are not implemented yet")
        if self.line.config.data.get("XTRACK_MULTIPOLE_NO_SYNRAD", False) is not True:
            raise NotImplementedError(
                "TPSA tracking does not support synchrotron radiation. "
                "Set line.config.XTRACK_MULTIPOLE_NO_SYNRAD = True."
            )

        if isinstance(ele_start, str):
            ele_start = self.line.element_names.index(ele_start)
        if ele_start is None:
            ele_start = 0

        (
            num_elements_first_turn,
            num_middle_turns,
            num_elements_last_turn,
        ) = self._split_track_range(
            ele_start=ele_start,
            ele_stop=ele_stop,
            num_elements=num_elements,
            num_turns=num_turns,
        )

        self._validate_tpsa_track_descriptors(
            particles.descriptor, ele_start, num_elements_first_turn,
            num_middle_turns, num_elements_last_turn)

        track_kernel, tracker_data = self.get_track_kernel_and_data_for_present_config()
        track_kernel.description.n_threads = 1

        p = particles._xobject
        p.state = 1
        p.at_element = int(ele_start)
        p.track_flags = self.track_flags.get_flags_register()
        p.line_length = float(tracker_data.line_length)

        if num_elements_last_turn > 0:
            monitor_turns = num_middle_turns + 2
        else:
            monitor_turns = num_middle_turns + 1

        multi_element_monitor = self._get_multi_element_monitor(
            multi_element_monitor_at, particles, monitor_turns,
            tpsa_descriptor=particles.descriptor,
            monitor_monomials=monitor_monomials)
        dummy_buffer = p._buffer.buffer
        if multi_element_monitor is not None:
            buffer_multi_element_monitor = multi_element_monitor._xobject._buffer.buffer
            offset_multi_element_monitor = multi_element_monitor._xobject._offset
        else:
            buffer_multi_element_monitor = dummy_buffer
            offset_multi_element_monitor = -1

        if self.skip_end_turn_actions:
            flag_end_first_turn_actions = False
            flag_end_middle_turn_actions = False
        else:
            flag_end_first_turn_actions = (
                num_elements_first_turn + ele_start == self.num_elements)
            flag_end_middle_turn_actions = True

        # t_sim is the clock advance (seconds) per completed turn, here equal
        # to the reference revolution period. It also sets the end-turn zeta shift.
        p.t_sim = tracker_data.line_length / (p.beta0 * clight)
        if np.isnan(p.reference_turns):
            p.reference_turns = p.time_s / p.t_sim if p.t_sim else 0.

        def run_track_kernel(num_turns, ele_start, num_ele_track, flag_end_turn_actions):
            track_kernel(
                buffer=tracker_data._buffer.buffer,
                tracker_data=tracker_data._element_ref_data,
                particles=p,
                num_turns=int(num_turns),
                ele_start=int(ele_start),
                num_ele_track=int(num_ele_track),
                flag_end_turn_actions=flag_end_turn_actions,
                flag_reset_s_at_end_turn=self.reset_s_at_end_turn,
                flag_monitor=0,
                num_ele_line=len(tracker_data.element_names),
                line_length=tracker_data.line_length,
                buffer_tbt_monitor=dummy_buffer,
                offset_tbt_monitor=0,
                buffer_multi_element_monitor=buffer_multi_element_monitor,
                offset_multi_element_monitor=offset_multi_element_monitor,
                io_buffer=self.io_buffer.buffer,
                track_flags=p.track_flags,
            )
            self._advance_particle_time_s_and_reference_turns(
                particles, int(num_turns)*flag_end_turn_actions)

        run_track_kernel(
            num_turns=1,
            ele_start=ele_start,
            num_ele_track=num_elements_first_turn,
            flag_end_turn_actions=flag_end_first_turn_actions,
        )
        if num_middle_turns > 0:
            run_track_kernel(
                num_turns=num_middle_turns,
                ele_start=0,
                num_ele_track=self.num_elements,
                flag_end_turn_actions=flag_end_middle_turn_actions,
            )
        if num_elements_last_turn > 0:
            run_track_kernel(
                num_turns=1,
                ele_start=0,
                num_ele_track=num_elements_last_turn,
                flag_end_turn_actions=False,
            )
        self.record_multi_element_last_track = multi_element_monitor
        if p.state <= 0:
            at = p.at_element
            name = self.line.element_names[at] if at < len(self.line.element_names) else "?"
            raise RuntimeError(f"TPSA map lost at element index {at} ('{name}')")
        return particles

    def _validate_tpsa_track_descriptors(self, descriptor, ele_start,
                                        first_count, middle_turns, last_count):
        # The frozen tracker fixes element identities (including replica targets
        # and slice parents). Cache only the potential owners, not their current
        # enabled state or descriptor, which can change during knob propagation.
        # This cache and validation are never used by the scalar tracking path.
        tracker_data = self._tracker_data_base
        if not hasattr(tracker_data, "_tpsa_field_owners"):
            tracker_data._tpsa_field_owners = tuple(
                (index, name, owner)
                for index, (name, element) in enumerate(
                    zip(tracker_data.element_names, tracker_data.elements, strict=True))
                for owner in _tpsa_field_owners(element)
            )
        seen = set()
        for index, name, owner in tracker_data._tpsa_field_owners:
            if not (middle_turns or ele_start <= index < ele_start + first_count
                    or index < last_count):
                continue
            key = id(owner)
            if key not in seen:
                _validate_tpsa_descriptor(owner, descriptor, name)
                seen.add(key)

    def _split_track_range(self, ele_start, ele_stop, num_elements, num_turns):
        # Logic to split the tracking turns:
        # Case 1: 0 <= start < stop <= L
        #      Track first turn from start until stop (with num_elements_first_turn=stop-start)
        # Case 2: 0 <= start < L < stop < 2L
        #      Track first turn from start until L    (with num_elements_first_turn=L-start)
        #      Track last turn from 0 until stop      (with num_elements_last_turn=stop)
        # Case 3: 0 <= start < L < stop=nL
        #      Track first turn from start until L    (with num_elements_first_turn=L-start)
        #      Track middle turns from 0 until (n-1)L (with num_middle_turns=n-1)
        # Case 4: 0 <= start < L < nL < stop
        #      Track first turn from start until L    (with num_elements_first_turn=L-start)
        #      Track middle turns from 0 until (n-1)L (with num_middle_turns=n-1)
        #      Track last turn from 0 until stop      (with num_elements_last_turn=stop)
        assert ele_start >= 0
        assert ele_start <= self.num_elements

        num_middle_turns = 0
        num_elements_last_turn = 0

        if num_elements is not None:
            assert num_elements >= 0
            if ele_stop is not None:
                raise ValueError("Cannot use both num_elements and ele_stop!")
            if num_turns is not None:
                raise ValueError("Cannot use both num_elements and num_turns!")
            if num_elements + ele_start <= self.num_elements:
                num_elements_first_turn = num_elements
            else:
                num_elements_first_turn = self.num_elements - ele_start
                num_middle_turns, ele_stop = np.divmod(
                    ele_start + num_elements, self.num_elements)
                num_elements_last_turn = ele_stop
                num_middle_turns -= 1
        else:
            if num_turns is None:
                num_turns = 1
            else:
                assert num_turns > 0
            if ele_stop is None:
                num_elements_first_turn = self.num_elements - ele_start
                num_middle_turns = num_turns - 1
            else:
                if isinstance(ele_stop, str):
                    ele_stop = self.line.element_names.index(ele_stop)
                assert ele_stop >= 0
                assert ele_stop <= self.num_elements
                if ele_stop <= ele_start:
                    num_turns += 1
                if num_turns == 1:
                    num_elements_first_turn = ele_stop - ele_start
                else:
                    num_elements_first_turn = self.num_elements - ele_start
                    num_middle_turns = num_turns - 2
                    num_elements_last_turn = ele_stop

        return num_elements_first_turn, num_middle_turns, num_elements_last_turn

    @property
    def particle_ref(self) -> xt.Particles:
        self._check_invalidated()
        return self.line.particle_ref

    @particle_ref.setter
    def particle_ref(self, value: xt.Particles):
        self.line.particle_ref = value

    @property
    def vars(self):
        self._check_invalidated()
        return self.line.vars

    # Not really used, we try to take it away, let's see if anybody complains
    # @property
    # def element_refs(self):
    #     self._check_invalidated()
    #     return self.line.element_refs

    @property
    def enable_pipeline_hold(self):
        return self._enable_pipeline_hold

    @enable_pipeline_hold.setter
    def enable_pipeline_hold(self, value):
        if not self.iscollective:
            raise ValueError(
                'enable_pipeline_hold is not supported for non-collective trackers')
        else:
            self._enable_pipeline_hold = value

    @property
    def _context(self):
        return self._buffer.context

    def _build_kernel(
            self,
            compile: Union[bool, Literal['force']],
            module_name=None,
            containing_dir='.',
            extra_classes=[],
            extra_kernels={},
    ):
        extra_classes = list(extra_classes)
        if (not self.config.XTRACK_TPSA_TRACK
                and self.particles_monitor_class._XoStruct not in extra_classes):
            extra_classes.append(self.particles_monitor_class._XoStruct)

        if compile == 'force' or xo.settings.force_kernel_compilation:
            use_prebuilt_kernels = False
        elif not self._context.allow_prebuilt_kernels:  # only CPU serial
            use_prebuilt_kernels = False
        else:
            use_prebuilt_kernels = self.use_prebuilt_kernels

        if use_prebuilt_kernels:
            try:
                from xsuite import (
                    PREBUILT_KERNELS_LOCATION,
                    get_suitable_kernel,
                )
            except ImportError as err:
                requested_classes = (
                    list(self.line_element_classes) + list(extra_classes)
                )
                if not xo.context_cpu.require_prebuilt_kernel(
                        self._context, classes=requested_classes):
                    kernel_info = None
                else:
                    raise ImportError(
                        'Xsuite is required to load prebuilt kernels but could '
                        'not be imported. Please install it with '
                        f'`pip install xsuite`. '
                        f'{xo.context_cpu.kernel_compilation_help_message()}'
                    ) from err
            else:
                kernel_info = get_suitable_kernel(
                    config=self.config,
                    tracker_element_classes=self.line_element_classes,
                    classes=extra_classes,
                    context=self._context,
                )

            if kernel_info:
                kernel_element_classes = [
                    cc if issubclass(cc, xo.Struct) else cc._XoStruct
                    for cc in kernel_info['tracker_element_classes']
                ]
                particle_data_class = None
                include_auxiliary_kernels = True
                if self.config.XTRACK_TPSA_TRACK:
                    from madng_tpsa.paths import core_library

                    from xtrack.tpsa.particles import TpsaParticleData

                    particle_data_class = TpsaParticleData
                    include_auxiliary_kernels = False
                    preload_libraries = (core_library(),)
                else:
                    preload_libraries = ()
                kernel_description = self.get_kernel_descriptions(
                    kernel_element_classes=kernel_element_classes,
                    particle_data_class=particle_data_class,
                    include_auxiliary_kernels=include_auxiliary_kernels,
                )
                if self.config.XTRACK_TPSA_TRACK:
                    kernel_description.update(
                        self._tpsa_element_kernel_descriptions(
                            kernel_element_classes))
                kernels = self._context.kernels_from_file(
                    module_name=kernel_info['module_name'],
                    containing_dir=PREBUILT_KERNELS_LOCATION,
                    kernel_descriptions=kernel_description,
                    preload_libraries=preload_libraries,
                )
                self._context.kernels.update(kernels)
                track_kernel = kernels['track_line']
                track_kernel.prepare_magnet_plans = kernels.get('prepare_magnet_plans')
                return track_kernel

        kernel_info = self._compile_kernel_from_classes(
            context=self._tracker_data_base._buffer.context,
            config=self.config,
            tracker_element_classes=self._tracker_data_base.kernel_element_classes,
            extra_classes=extra_classes,
            extra_headers=self.extra_headers,
            module_name=module_name,
            containing_dir=containing_dir,
            compile=compile,
        )
        return kernel_info['kernel']

    @classmethod
    def _compile_kernel_from_classes(
            cls,
            context,
            config,
            tracker_element_classes,
            extra_classes=(),
            extra_headers=(),
            module_name=None,
            containing_dir='.',
            compile=True,
    ):
        tpsa_track = config.XTRACK_TPSA_TRACK
        kernel_element_classes = _expand_element_classes_with_slice_classes(
            tracker_element_classes)
        kernel_element_classes = sorted(
            kernel_element_classes,
            key=lambda cc: cc._DressingClass.__name__)

        extra_xostructs = [
            extra_class if issubclass(extra_class, xo.Struct)
            else extra_class._XoStruct
            for extra_class in extra_classes
        ]

        all_classes = list(kernel_element_classes)
        for extra_class in extra_xostructs:
            if extra_class not in all_classes:
                all_classes.append(extra_class)

        extra_kernels = {}
        if tpsa_track:
            extra_kernels.update(cls._tpsa_element_kernel_descriptions(
                kernel_element_classes))
        else:
            for element_class in all_classes:
                extra_kernels.update(element_class._kernels)

        headers = []

        headers.extend(extra_headers)
        headers.append(_pkg_root.joinpath("headers/constants.h"))
        headers.append(TrackFlags.c_header_flag_mapping)

        # Magnets are tracked from plans (magnet_plans.py)
        magnet_kernel_classes = [
            (ii, cc) for ii, cc in enumerate(kernel_element_classes)
            if cc._DressingClass._magnet_plan
        ]

        src_lines = []
        # TPSA tracking prepares each magnet in one plan, made once per call
        src_lines.append(
            '#define XT_TPSA_PLAN_DECL '
            + ('MagnetPlanTpsaStorage magnet_plan_tpsa;' if magnet_kernel_classes else '')
        )
        src_lines.append(plan_source(magnet_kernel_classes))
        src_lines.append(
            r"""
            GPUKERN
            void track_line(
                GPUGLMEM int8_t* buffer,
                             ElementRefData elem_ref_data,
#ifndef XTRACK_TPSA_TRACK
                             ParticlesData particles,
#else
                             TpsaParticleData particles,
#endif
                             int num_turns,
                             int ele_start,
                             int num_ele_track,
                             int flag_end_turn_actions,
                             int flag_reset_s_at_end_turn,
                             int flag_monitor,
                             int num_ele_line,
                             double line_length,
                GPUGLMEM int8_t* buffer_tbt_monitor,
                             int64_t offset_tbt_monitor,
                GPUGLMEM int8_t* buffer_multi_element_monitor,
                             int64_t offset_multi_element_monitor,
                GPUGLMEM int8_t* io_buffer,
                             uint64_t track_flags
#ifndef XTRACK_TPSA_TRACK
                             ,
                             ArrNMagnetPlan magnet_plans,
                GPUGLMEM int64_t* magnet_plan_slots
#endif
                             ){

#ifndef XTRACK_TPSA_TRACK
            #define CONTEXT_OPENMP  //only_for_context cpu_openmp
            #ifdef CONTEXT_OPENMP
                const int64_t capacity = ParticlesData_get__capacity(particles);
                const int num_threads = omp_get_max_threads();

                #ifndef XT_OMP_SKIP_REORGANIZE
                    const int64_t num_particles_to_track = ParticlesData_get__num_active_particles(particles);

                    {
                        LocalParticle lpart;
                        lpart.io_buffer = io_buffer;
                        Particles_to_LocalParticle(particles, &lpart, 0, capacity);
                        check_is_active(&lpart);
                        count_reorganized_particles(&lpart);
                        LocalParticle_to_Particles(&lpart, particles, 0,
                            1); // set_scalar
                    }
                #else // When we skip reorganize, we cannot just batch active particles
                    const int64_t num_particles_to_track = capacity;
                #endif

                int64_t chunk_size = (num_particles_to_track + num_threads - 1)/num_threads; // ceil division
                if (chunk_size == 0) {
                    chunk_size = 1;
                }
            #endif // CONTEXT_OPENMP

            #pragma omp parallel for                                                           //only_for_context cpu_openmp
            for (int chunk = 0; chunk < num_threads; chunk++) {                                //only_for_context cpu_openmp
            int64_t part_id = chunk * chunk_size;                                              //only_for_context cpu_openmp
            int64_t end_id = (chunk + 1) * chunk_size;                                         //only_for_context cpu_openmp
            if (end_id > num_particles_to_track) end_id = num_particles_to_track;              //only_for_context cpu_openmp

            int64_t part_id = 0;                                      //only_for_context cpu_serial
            int64_t part_id = blockDim.x * blockIdx.x + threadIdx.x;  //only_for_context cuda
            int64_t part_id = get_global_id(0);                       //only_for_context opencl
            int64_t end_id = 0; // unused outside of openmp           //only_for_context cpu_serial cuda opencl

            LocalParticle lpart;
            lpart.io_buffer = io_buffer;
            lpart.track_flags = track_flags;
            lpart.line_length = line_length;

            GPUGLMEM int8_t* tbt_mon_pointer =
                            buffer_tbt_monitor + offset_tbt_monitor;
            ParticlesMonitorData tbt_monitor =
                            (ParticlesMonitorData) tbt_mon_pointer;

            int64_t part_capacity = ParticlesData_get__capacity(particles);
            if (part_id<part_capacity){
            Particles_to_LocalParticle(particles, &lpart, part_id, end_id);

            int64_t isactive = check_is_active(&lpart);
#else
            LocalParticle lpart;
            Particles_to_LocalParticle(particles, &lpart, 0, 1);
            lpart.line_length = line_length;
            lpart._num_active_particles = 1;
            lpart._num_lost_particles = 0;
            lpart.track_flags = track_flags;
            lpart.io_buffer = io_buffer;
            xt_tpsa::default_scope xt_tpsa_default_scope(lpart.x);
            xt_tpsa::error_scope xt_tpsa_error_scope;
            XT_TPSA_PLAN_DECL

            try {

            LocalParticle_set_state(&lpart, 1);
            LocalParticle_set_at_element(&lpart, ele_start);
            LocalParticle_derive_delta_rvv_rpp_from_pzeta(&lpart);
            LocalParticle_set_ax(&lpart, 0.0);
            LocalParticle_set_ay(&lpart, 0.0);

#endif

            GPUGLMEM int8_t* multi_elem_mon_pointer =
                    buffer_multi_element_monitor + offset_multi_element_monitor;
            MultiElementMonitorData tbt_multi_elem_monitor =
                    (MultiElementMonitorData) multi_elem_mon_pointer;

            for (int64_t iturn=0; iturn<num_turns; iturn++){

#ifndef XTRACK_TPSA_TRACK
                if (!isactive){
#else
                if (LocalParticle_get_state(&lpart) <= 0){
#endif
                    break;
                }

                int64_t const ele_stop = ele_start + num_ele_track;

                int64_t elem_idx, increm;
#ifndef XTRACK_TPSA_TRACK
                if (LocalParticle_check_track_flag(&lpart, XS_FLAG_BACKTRACK)) {
                    elem_idx = ele_stop - 1;
                    increm = -1;
                    if (flag_end_turn_actions>0){
                        increment_at_turn(&lpart, flag_reset_s_at_end_turn,
                                          line_length, num_ele_line,
                                          -1); // direction
                    }
                }
                else{
                    if (flag_monitor==1){
                        ParticlesMonitor_track_local_particle(tbt_monitor, &lpart);
                    }
                    elem_idx = ele_start;
                    increm = 1;
                }
#else
                elem_idx = ele_start;
                increm = 1;
#endif

                for (; ((elem_idx >= ele_start) && (elem_idx < ele_stop)); elem_idx+=increm){
#ifndef XTRACK_TPSA_TRACK
                        if (flag_monitor==2){
                            ParticlesMonitor_track_local_particle(tbt_monitor, &lpart);
                        }
#endif
                        if (offset_multi_element_monitor >= 0){
                            MultiElementMonitor_track_local_particle(
                                tbt_multi_elem_monitor, &lpart);
                        }

                        // Get the pointer to and the type id of the `elem_idx`th
                        // element in `element_ref_data.elements`:
                        GPUGLMEM void* el = ElementRefData_member_elements(
                            elem_ref_data, elem_idx);
                        int64_t elem_type = ElementRefData_typeid_elements(elem_ref_data, elem_idx);

                        switch(elem_type){
        """
        )

        magnet_ids = [ii for ii, _ in magnet_kernel_classes]
        for ii, cc in enumerate(kernel_element_classes):
            if ii in magnet_ids:
                continue  # Magnets share the branch below.
            ccnn = cc.__name__.replace("Data", "")
            src_lines.append(
                f"""
                        case {ii}:
"""
            )
            src_lines.append(
                f"""
                            {ccnn}_track_local_particle_with_transformations(({ccnn}Data) el, &lpart);"""
            )
            # MetaBeamElement stores a literal class declaration
            # `isthick = True` as `_isthick = True`. Use `vars()` to inspect
            # the class namespace without invoking descriptors: for elements
            # with a dynamic `isthick` property (e.g. Multipole), `_isthick`
            # can be a field descriptor. The identity check therefore selects
            # only classes whose thickness is statically and literally True.
            if vars(cc._DressingClass).get('_isthick') is True:
                src_lines.append(
                    """
                            #ifdef XTRACK_GLOBAL_XY_LIMIT
                            global_aperture_check(&lpart);
                            #endif

                            """
                )
            src_lines.append(
                """
                            break;"""
            )

        if magnet_ids:
            for type_id in magnet_ids:
                src_lines.append(f"                        case {type_id}:")
            src_lines.append(
                """
                        {
#ifdef XTRACK_TPSA_TRACK
                            // Prepare the TPSA plan of this magnet.
                            const MagnetPlan plan = magnet_plan_tpsa.plan();
                            prepare_magnet_plan(el, elem_type, plan, &lpart);
#else
                            // The plan prepared for this track call
                            const MagnetPlan plan = ArrNMagnetPlan_getp1(
                                magnet_plans, magnet_plan_slots[elem_idx]);
#endif
                            track_magnet_particles(&lpart, plan);
                            #ifdef XTRACK_GLOBAL_XY_LIMIT
                            if (MagnetPlan_get_is_thick(plan)) global_aperture_check(&lpart);
                            #endif
                            break;
                        }
                """
            )

        src_lines.append(
            r"""
                        } //switch

#ifndef XTRACK_TPSA_TRACK
                    // Setting the below flag will break particle losses
                    #ifndef DANGER_SKIP_ACTIVE_CHECK_AND_SWAPS

                    isactive = check_is_active(&lpart);
                    if (!isactive){
                        break;
                    }

                    if (LocalParticle_check_track_flag(&lpart, XS_FLAG_BACKTRACK)) {
                        increment_at_element(&lpart, -1);
                    } else {
                        increment_at_element(&lpart, 1);
                    }

                    #endif //DANGER_SKIP_ACTIVE_CHECK_AND_SWAPS
#else
                    if (LocalParticle_get_state(&lpart) <= 0){
                        break;
                    }
                    increment_at_element(&lpart, 1);
#endif

                } // for elements

#ifndef XTRACK_TPSA_TRACK
                if (flag_monitor==2){
                    // End of turn (element-by-element mode)
                    ParticlesMonitor_track_local_particle(tbt_monitor, &lpart);
                }

                if (LocalParticle_check_track_flag(&lpart, XS_FLAG_BACKTRACK)) {
                    if (flag_monitor==1){
                        ParticlesMonitor_track_local_particle(tbt_monitor, &lpart);
                    }
                }
                else if (flag_end_turn_actions>0){
                    if (isactive){
                        increment_at_turn(&lpart, flag_reset_s_at_end_turn,
                                          line_length, num_ele_line,
                                          1); // direction
                    }
                }
#else
                if (flag_end_turn_actions>0
                        && LocalParticle_get_state(&lpart) > 0){
                    increment_at_turn(&lpart, flag_reset_s_at_end_turn,
                                      line_length, num_ele_line,
                                      1); // direction
                }
#endif
            } // for turns

#ifndef XTRACK_TPSA_TRACK
            LocalParticle_to_Particles(&lpart, particles, part_id,
                part_id == 0); // set_scalar

            }// if partid
            } //only_for_context cpu_openmp

            // On OpenMP we want to additionally by default reorganize all
            // the particles.
            #ifndef XT_OMP_SKIP_REORGANIZE                             //only_for_context cpu_openmp
            LocalParticle lpart;                                       //only_for_context cpu_openmp
            lpart.io_buffer = io_buffer;                               //only_for_context cpu_openmp
            Particles_to_LocalParticle(particles, &lpart, 0, capacity);//only_for_context cpu_openmp
            check_is_active(&lpart);                                   //only_for_context cpu_openmp
            count_reorganized_particles(&lpart);                       //only_for_context cpu_openmp
            LocalParticle_to_Particles(&lpart, particles, 0, //only_for_context cpu_openmp
                1); // set_scalar //only_for_context cpu_openmp
            #endif                                                     //only_for_context cpu_openmp
#else
            } catch (const xt_tpsa::tracking_error&) {
                LocalParticle_set_state(&lpart, XT_LOST_ON_TPSA_ERROR);
            }
            LocalParticle_to_Particles(&lpart, particles, 0,
                1); // set_scalar
#endif
        }//kernel
        """
        )

        source_track = "\n".join(src_lines)

        particle_data_class = None
        if tpsa_track:
            from xtrack.tpsa.particles import TpsaParticleData
            particle_data_class = TpsaParticleData

        kernels = cls.get_kernel_descriptions(
            kernel_element_classes,
            particle_data_class=particle_data_class,
            include_auxiliary_kernels=not tpsa_track,
        )
        kernels.update(extra_kernels)

        # Compile!
        if context.allow_prebuilt_kernels:
            kwargs = {
                'containing_dir': containing_dir,
                'module_name': module_name,
            }
        else:
            # Saving kernels is unsupported on GPU
            kwargs = {}

        apply_to_source = [_handle_per_particle_blocks]

        sources = [source_track]
        extra_compile_args = ()
        extra_link_args = ()
        preload_libraries = ()
        compiler_language = "c"

        if tpsa_track:
            from madng_tpsa.paths import core_library

            tpsa_sources = [
                '#include "xtrack/particles/headers/local_particle.h"',
            ]
            sources = [*tpsa_sources, source_track]
            extra_compile_args = (
                "-include", "complex",
            )
            preload_libraries = (core_library(),)
            compiler_language = "c++"
            headers.insert(0, "#define restrict __restrict")

        build_kwargs = {
            'sources': sources,
            'kernel_descriptions': kernels,
            'extra_headers': cls._config_to_headers_from_config(config) + headers,
            'extra_classes': all_classes,
            'apply_to_source': apply_to_source,
            'specialize': True,
            'compile': compile,
            'save_source_as': f'{module_name}.c' if module_name else None,
            'extra_compile_args': extra_compile_args,
            **kwargs,
        }
        if isinstance(context, xo.ContextCpu):
            build_kwargs.update(
                extra_link_args=extra_link_args,
                preload_libraries=preload_libraries,
                compiler_language=compiler_language,
            )

        out_kernels = context.build_kernels(**build_kwargs)
        # Keep preparation with the track kernel: both use the type ids of this build.
        track_kernel = out_kernels['track_line']
        track_kernel.prepare_magnet_plans = out_kernels.get('prepare_magnet_plans')
        return {
            'kernel': track_kernel,
            'tracker_element_classes': kernel_element_classes,
            'all_classes': all_classes,
        }

    @staticmethod
    def _tpsa_element_kernel_descriptions(element_classes):
        descriptions = {}
        for element_class in element_classes:
            dressing_class = getattr(element_class, '_DressingClass', element_class)
            description = dressing_class._tpsa_track_kernel_description()
            if description is not None:
                descriptions[description.c_name] = description
        return descriptions

    @staticmethod
    def get_kernel_descriptions(
        kernel_element_classes,
        particle_data_class=None,
        include_auxiliary_kernels=True,
    ):

        tdata_type = _element_ref_data_class_from_element_classes(
            kernel_element_classes)
        if particle_data_class is None:
            particle_data_class = xt.Particles._XoStruct

        kernel_descriptions = {
            "track_line": xo.Kernel(
                c_name='track_line',
                args=[
                    xo.Arg(xo.Int8, pointer=True, name="buffer"),
                    xo.Arg(tdata_type, name="tracker_data"),
                    xo.Arg(particle_data_class, name="particles"),
                    xo.Arg(xo.Int32, name="num_turns"),
                    xo.Arg(xo.Int32, name="ele_start"),
                    xo.Arg(xo.Int32, name="num_ele_track"),
                    xo.Arg(xo.Int32, name="flag_end_turn_actions"),
                    xo.Arg(xo.Int32, name="flag_reset_s_at_end_turn"),
                    xo.Arg(xo.Int32, name="flag_monitor"),
                    xo.Arg(xo.Int32, name='num_ele_line'),
                    xo.Arg(xo.Float64, name='line_length'),
                    xo.Arg(xo.Int8, pointer=True, name="buffer_tbt_monitor"),
                    xo.Arg(xo.Int64, name="offset_tbt_monitor"),
                    xo.Arg(xo.Int8, pointer=True, name="buffer_multi_element_monitor"),
                    xo.Arg(xo.Int64, name="offset_multi_element_monitor"),
                    xo.Arg(xo.Int8, pointer=True, name="io_buffer"),
                    xo.Arg(xo.UInt64, name="track_flags"),
                ],
            )
        }

        if particle_data_class is xt.Particles._XoStruct:
            # Magnets are tracked from plans (magnet_plans.py)
            kernel_descriptions['track_line'].args += [
                xo.Arg(MagnetPlanArray, name="magnet_plans"),
                xo.Arg(xo.Int64, pointer=True, name="magnet_plan_slots"),
            ]
            if any(cc._DressingClass._magnet_plan for cc in kernel_element_classes):
                kernel_descriptions['prepare_magnet_plans'] = xo.Kernel(
                    c_name='prepare_magnet_plans',
                    args=[
                        xo.Arg(xo.Int8, pointer=True, name="buffer"),
                        xo.Arg(tdata_type, name="tracker_data"),
                        xo.Arg(MagnetPlanArray, name="magnet_plans"),
                        xo.Arg(xo.Int64, pointer=True, name="magnet_plan_elements"),
                        xo.Arg(xo.Int64, name="first_plan"),
                        xo.Arg(xo.Int64, name="num_plans"),
                        xo.Arg(xo.Int8, pointer=True, name="io_buffer"),
                        xo.Arg(xo.UInt64, name="track_flags"),
                    ],
                    n_threads='num_plans',
                )

        if include_auxiliary_kernels:
            # Random number generator init kernel
            kernel_descriptions.update(xt.Particles._kernels)

            # Multisetter
            kernel_descriptions.update(xt.MultiSetter._kernels)

        return kernel_descriptions

    def _prepare_collective_track_session(self, particles, ele_start, ele_stop,
                                       num_elements, num_turns, turn_by_turn_monitor):

        # Start position
        if particles.start_tracking_at_element >= 0:
            if ele_start != 0:
                raise ValueError("The argument ele_start is used, but particles.start_tracking_at_element is set as well. "
                                 "Please use only one of those methods.")
            ele_start = particles.start_tracking_at_element
            particles.start_tracking_at_element = -1
        if isinstance(ele_start, str):
            ele_start = self.line.element_names.index(ele_start)

        # ele_start can only have values of existing element id's,
        # but also allowed: all elements+1 (to perform end-turn actions)
        assert ele_start >= 0
        assert ele_start < self.num_elements

        # Stop position
        if num_elements is not None:
            # We are using ele_start and num_elements
            if ele_stop is not None:
                raise ValueError("Cannot use both num_elements and ele_stop!")
            if num_turns is not None:
                raise ValueError("Cannot use both num_elements and num_turns!")
            num_turns, ele_stop = np.divmod(ele_start + num_elements, self.num_elements)
            if ele_stop == 0:
                ele_stop = None
            else:
                num_turns += 1
        else:
            # We are using ele_start, ele_stop, and num_turns
            if num_turns is None:
                num_turns = 1
            else:
                assert num_turns > 0
            if isinstance(ele_stop, str):
                ele_stop = self.line.element_names.index(ele_stop)

            # If ele_stop comes before ele_start, we need to add an additional turn to
            # reach the required ele_stop
            if ele_stop == 0:
                ele_stop = None

            if ele_stop is not None and ele_stop <= ele_start:
                num_turns += 1

        if ele_stop is not None:
            assert ele_stop >= 0
            assert ele_stop <= self.num_elements

        assert num_turns >= 1

        (flag_monitor, monitor, buffer_monitor, offset_monitor
            ) = self._get_monitor(particles, turn_by_turn_monitor, num_turns)

        if particles._num_active_particles < 0:
            _context_needs_clean_active_lost_state = True
        else:
            _context_needs_clean_active_lost_state = False

        if self.line._needs_rng and not particles._has_valid_rng_state():
            particles._init_random_number_generator()

        return (ele_start, ele_stop, num_turns, flag_monitor, monitor,
                buffer_monitor, offset_monitor,
                _context_needs_clean_active_lost_state)

    def _prepare_particles_for_part(self, particles, pp,
                                    moveback_to_buffer, moveback_to_offset,
                                    _context_needs_clean_active_lost_state):
        if hasattr(self, '_slice_sets'):
            # If pyheadtail object, remove any stored slice sets
            # (they are made invalid by the xtrack elements changing zeta)
            self._slice_sets = {}

        if (hasattr(pp, 'needs_cpu') and pp.needs_cpu):
            # Move to CPU if not already there
            if (moveback_to_buffer is None
                and not isinstance(particles._buffer.context, xo.ContextCpu)):
                moveback_to_buffer = particles._buffer
                moveback_to_offset = particles._offset
                particles.move(_context=xo.ContextCpu())
                particles.reorganize()
        else:
            # Move to GPU if not already there
            if moveback_to_buffer is not None:
                particles.move(_buffer=moveback_to_buffer, _offset=moveback_to_offset)
                moveback_to_buffer = None
                moveback_to_offset = None
                if _context_needs_clean_active_lost_state:
                    particles._num_active_particles = -1
                    particles._num_lost_particles = -1

        # Hide lost particles if required by element
        _need_unhide_lost_particles = False
        if (hasattr(pp, 'needs_hidden_lost_particles')
            and pp.needs_hidden_lost_particles):
            if not particles.lost_particles_are_hidden:
                _need_unhide_lost_particles = True
            particles.hide_lost_particles()

        return _need_unhide_lost_particles, moveback_to_buffer, moveback_to_offset

    def _track_part(self, particles, pp, tt, ipp, ele_start, ele_stop, num_turns,
                    monitor, multi_element_monitor):
        ret = None
        skip = False
        stop_tracking = False

        if tt == 0 and ipp < self._element_part[ele_start]:
            # Do not track before ele_start in the first turn
            skip = True

        elif tt == 0 and self._element_part[ele_start] == ipp:
            # We are in the part that contains the start element
            i_start_in_part = self._element_index_in_part[ele_start]
            if i_start_in_part is None:
                # The start part is collective
                if multi_element_monitor is not None:
                    multi_element_monitor.track(particles)
                ret = pp.track(particles)
            else:
                # The start part is a non-collective tracker
                if (ele_stop is not None and ele_stop < self.num_elements
                    and tt == num_turns - 1 and self._element_part[ele_stop] == ipp):
                    # The stop element is also in this part, so track until ele_stop
                    i_stop_in_part = self._element_index_in_part[ele_stop]
                    ret = pp.track(particles, ele_start=i_start_in_part, ele_stop=i_stop_in_part,
                                   turn_by_turn_monitor=monitor,
                                   multi_element_monitor=multi_element_monitor)
                    stop_tracking = True
                else:
                    # Track until end of part
                    ret = pp.track(particles, ele_start=i_start_in_part,
                                   turn_by_turn_monitor=monitor,
                                   multi_element_monitor=multi_element_monitor)
        elif (ele_stop is not None and ele_stop < self.num_elements
                and tt == num_turns-1 and self._element_part[ele_stop] == ipp):
            # We are in the part that contains the stop element
            i_stop_in_part = self._element_index_in_part[ele_stop]
            if i_stop_in_part is not None:
                # If not collective, track until ele_stop
                ret = pp.track(particles, num_elements=i_stop_in_part,
                               turn_by_turn_monitor=monitor,
                               multi_element_monitor=multi_element_monitor)
            stop_tracking = True

        else:
            # We are in between the part that contains the start element,
            # and the one that contains the stop element, so track normally
            if isinstance(pp, TrackerPartNonCollective):
                ret = pp.track(particles, turn_by_turn_monitor=monitor,
                               multi_element_monitor=multi_element_monitor)
            else:
                if hasattr(monitor, 'ebe_mode') and monitor.ebe_mode == 1:
                    assert monitor._context is particles._context, (
                        'Element-by-element monitor not supported in multi-context'
                        ' mode')
                    monitor.track(particles)
                if multi_element_monitor is not None:
                    multi_element_monitor.track(particles)
                ret = pp.track(particles)

        return stop_tracking, skip, ret

    def resume(self, session):
        """
        Resume a track session that had been placed on hold.
        """
        return self._track_with_collective(particles=None, _session_to_resume=session,
                                           _reset_log=False)

    def _track_with_collective(
        self,
        particles,
        ele_start=None,
        ele_stop=None,     # defaults to full lattice
        num_elements=None, # defaults to full lattice
        num_turns=None,    # defaults to 1
        turn_by_turn_monitor=None,
        freeze_longitudinal=False,
        backtrack=False,
        log=None,
        multi_element_monitor=None,
        _session_to_resume=None,
        _reset_log=True,
    ):

        if ele_start is None:
            ele_start = 0

        if self._sync_time_controller is not None:
            if (ele_start != 0 or ele_stop is not None or num_elements is not None
                    or _session_to_resume is not None or self._enable_pipeline_hold
                    or self.skip_end_turn_actions or not self.reset_s_at_end_turn
                    or particles.start_tracking_at_element >= 0):
                raise NotImplementedError(
                    'Frame-clock SyncTime currently requires complete frames')

        if freeze_longitudinal:
            raise NotImplementedError('freeze_longitudinal not implemented yet'
                                      ' for collective tracking')

        if backtrack:
            raise NotImplementedError('backtrack not available for collective'
                                      ' tracking')

        if log is not None:
            if isinstance(log, (list, tuple)):
                log = Log(*log)
            elif not isinstance(log, Log):
                log = Log(log)
        if log is not None and _reset_log:
            self.line.log_last_track = {}

        self._check_invalidated()

        if (isinstance(self._buffer.context, xo.ContextCpu)
                and _session_to_resume is None):
            if not (particles._num_active_particles >= 0 and
                    particles._num_lost_particles >= 0):
                raise ValueError("Particles state is not valid to run on CPU, "
                                 "please call `particles.reorganize()` first.")

        if _session_to_resume is not None:
            if isinstance(_session_to_resume, PipelineStatus):
                _session_to_resume = _session_to_resume.data

            assert not(_session_to_resume['resumed']), (
                "This session has already been resumed")

            assert _session_to_resume['tracker'] is self, (
                "This session was not created by this tracker")

            ele_start = _session_to_resume['ele_start']
            ele_stop = _session_to_resume['ele_stop']
            num_turns = _session_to_resume['num_turns']
            flag_monitor = _session_to_resume['flag_monitor']
            monitor = _session_to_resume['monitor']
            _context_needs_clean_active_lost_state = _session_to_resume[
                                    '_context_needs_clean_active_lost_state']
            tt_resume = _session_to_resume['tt']
            ipp_resume = _session_to_resume['ipp']
            log = _session_to_resume['log']
            _session_to_resume['resumed'] = True
        else:
            (ele_start, ele_stop, num_turns, flag_monitor, monitor,
                buffer_monitor, offset_monitor,
                _context_needs_clean_active_lost_state
                ) = self._prepare_collective_track_session(
                                particles, ele_start, ele_stop,
                                num_elements, num_turns, turn_by_turn_monitor)
            tt_resume = None
            ipp_resume = None

        for tt in range(num_turns):
            if tt_resume is not None and tt < tt_resume:
                continue

            if (flag_monitor and (ele_start == 0 or tt>0) # second condition is for delayed start
                and not _is_resume_within_turn(tt, tt_resume)):
                    monitor.track(particles)

            # Sample the machine at turn entry, including reference momentum.
            if self.line.enable_time_dependent_vars:
                if not _is_resume_within_turn(tt, tt_resume):
                    self._handle_time_dependent_vars(particles=particles)
                elif _session_to_resume['t_turn_s'] is not None:
                    # Restore the sampled machine time without repeating the
                    # reference-momentum transformation of particle coordinates.
                    t_turn = _session_to_resume['t_turn_s']
                    # Retain the sample time for the next scheduled update.
                    self.line._t_last_update_time_dependent_vars = (
                        _session_to_resume['t_last_update_time_dependent_vars'])
                    if self.vars.val['t_turn_s'] != t_turn:
                        self.vars['t_turn_s'] = t_turn

            # Reference clock and diagnostics are prepared once per turn.
            if particles is not None and not _is_resume_within_turn(tt, tt_resume):
                self._prepare_particle_time_s_and_reference_turns(particles)

            if log is not None and not _is_resume_within_turn(tt, tt_resume):
                self._handle_log(_session_to_resume=_session_to_resume,
                                 particles=particles, log=log)

            moveback_to_buffer = None
            moveback_to_offset = None
            for ipp, pp in enumerate(self._parts):
                if (ipp_resume is not None and ipp < ipp_resume):
                    continue
                elif (ipp_resume is not None and ipp == ipp_resume):
                    assert particles is None
                    particles = _session_to_resume['particles']
                    pp = self._parts[ipp]
                    moveback_to_buffer = _session_to_resume['moveback_to_buffer']
                    moveback_to_offset = _session_to_resume['moveback_to_offset']
                    _context_needs_clean_active_lost_state = _session_to_resume[
                                    '_context_needs_clean_active_lost_state']
                    _need_unhide_lost_particles = _session_to_resume[
                                    '_need_unhide_lost_particles']
                    # Clear
                    tt_resume = None
                    ipp_resume = None
                else:
                    (_need_unhide_lost_particles, moveback_to_buffer,
                        moveback_to_offset) = self._prepare_particles_for_part(
                                            particles, pp,
                                            moveback_to_buffer, moveback_to_offset,
                                            _context_needs_clean_active_lost_state)

                if monitor is not None and monitor.ebe_mode == 1:
                    monitor_part = monitor
                else:
                    monitor_part = None

                # Track!
                stop_tracking, skip, returned_by_track = self._track_part(
                        particles, pp, tt, ipp, ele_start, ele_stop, num_turns, monitor_part,
                        multi_element_monitor=multi_element_monitor)

                if returned_by_track is not None:
                    if returned_by_track.on_hold:

                        assert self.enable_pipeline_hold, (
                            "Hold session not enabled for this tracker.")

                        session_on_hold = {
                            'particles': particles,
                            'tracker': self,
                            'status_from_element': returned_by_track,
                            'ele_start': ele_start,
                            'ele_stop': ele_stop,
                            'num_elements': num_elements,
                            'num_turns': num_turns,
                            'flag_monitor': flag_monitor,
                            'monitor': monitor,
                            # Machine time and time of last scheduled sample.
                            't_turn_s': (self.vars.val['t_turn_s']
                                         if self.line.enable_time_dependent_vars
                                         else None),
                            't_last_update_time_dependent_vars':
                                self.line._t_last_update_time_dependent_vars,
                            '_context_needs_clean_active_lost_state':
                                        _context_needs_clean_active_lost_state,
                            '_need_unhide_lost_particles':
                                        _need_unhide_lost_particles,
                            'moveback_to_buffer': moveback_to_buffer,
                            'moveback_to_offset': moveback_to_offset,
                            'ipp': ipp,
                            'tt': tt,
                            'resumed': False,
                            'log': log
                        }
                    return PipelineStatus(on_hold=True, data=session_on_hold)

                # Do nothing before ele_start in the first turn
                if skip:
                    continue

                # For collective parts increment at_element
                if not isinstance(pp, TrackerPartNonCollective) and not stop_tracking:
                    if moveback_to_buffer is not None: # The particles object is temporarily on CPU
                        if not hasattr(self, '_zerodrift_cpu'):
                            self._zerodrift_cpu = self._zerodrift.copy(
                                _context=particles._buffer.context)
                        self._zerodrift_cpu.track(particles, increment_at_element=True)
                    else:
                        self._zerodrift.track(particles, increment_at_element=True)

                if _need_unhide_lost_particles:
                    particles.unhide_lost_particles()

                # Break from loop over parts if stop element reached
                if stop_tracking:
                    break

            ## Break from loop over turns if stop element reached
            if stop_tracking:
                break

            if moveback_to_buffer is not None:
                particles.move(
                        _buffer=moveback_to_buffer, _offset=moveback_to_offset)
                moveback_to_buffer = None
                moveback_to_offset = None
                if _context_needs_clean_active_lost_state:
                    particles._num_active_particles = -1
                    particles._num_lost_particles = -1

            if monitor is not None and monitor.ebe_mode == 1 and (
                ele_stop is None or ele_stop == self.num_elements):
                monitor.track(particles)

            # Increment at_turn and reset at_element
            # (use the non-collective track method to perform only end-turn actions)
            self._track_no_collective(particles,
                               ele_start=self.num_elements,
                               num_elements=0)

        self.record_last_track = monitor
        self.record_multi_element_last_track = multi_element_monitor

    def _track_no_collective(
        self,
        particles,
        ele_start=None,
        ele_stop=None,     # defaults to full lattice
        num_elements=None, # defaults to full lattice
        num_turns=None,    # defaults to 1
        turn_by_turn_monitor=None,
        freeze_longitudinal=False,
        backtrack=False,
        log=None,
        multi_element_monitor=None,
        _force_no_end_turn_actions=False,
        _reset_log=True,
    ):

        self._check_invalidated()

        if log is not None:
            raise NotImplementedError(
                'log can be set only when time-dependent variables are enabled')

        if backtrack != False:
            kwargs = locals().copy()
            if isinstance(backtrack, str):
                assert backtrack == 'force'
                force_backtrack = True
            else:
                force_backtrack = False
            if not(force_backtrack) and not(self._tracker_data_base._is_backtrackable):
                raise ValueError("This line is not backtrackable.")
            kwargs.pop('self')
            kwargs.pop('backtrack')
            with xt.line._preserve_track_flags(self.line):
                self.track_flags.XS_FLAG_BACKTRACK = True
                return self._track_no_collective(**kwargs)

        if freeze_longitudinal:
            kwargs = locals().copy()
            kwargs.pop('self')
            kwargs.pop('freeze_longitudinal')

            with _freeze_longitudinal(self.line):
                return self._track_no_collective(**kwargs)

        if isinstance(self._buffer.context, xo.ContextCpu):
            assert (particles._num_active_particles >= 0 and
                    particles._num_lost_particles >= 0), (
                        "Particles state is not valid to run on CPU, please "
                        "call `particles.reorganize()` first."
                    )

        # Start position
        if particles.start_tracking_at_element >= 0:
            if ele_start != 0:
                raise ValueError("The argument ele_start is used, but particles.start_tracking_at_element is set as well. "
                                 "Please use only one of those methods.")
            ele_start = particles.start_tracking_at_element
            particles.start_tracking_at_element = -1
        if isinstance(ele_start, str):
            ele_start = self.line.element_names.index(ele_start)

        if ele_start is None:
            ele_start = 0

        assert ele_start >= 0
        assert ele_start <= self.num_elements

        track_flags = self.track_flags.get_flags_register()

        (
            num_elements_first_turn,
            num_middle_turns,
            num_elements_last_turn,
        ) = self._split_track_range(
            ele_start=ele_start,
            ele_stop=ele_stop,
            num_elements=num_elements,
            num_turns=num_turns,
        )

        if self.skip_end_turn_actions or _force_no_end_turn_actions:
            flag_end_first_turn_actions = False
            flag_end_middle_turn_actions = False
        else:
            flag_end_first_turn_actions = (
                    num_elements_first_turn + ele_start == self.num_elements)
            flag_end_middle_turn_actions = True

        if num_elements_last_turn > 0:
            # One monitor record for the initial turn, num_middle_turns records for the middle turns,
            # and one for the last turn
            monitor_turns = num_middle_turns + 2
        else:
            # One monitor record for the initial turn, and num_middle_turns records for the middle turns
            monitor_turns = num_middle_turns + 1

        (flag_monitor, monitor, buffer_monitor, offset_monitor
            ) = self._get_monitor(particles, turn_by_turn_monitor, monitor_turns)

        if multi_element_monitor is not None:
            if backtrack:
                raise NotImplementedError('Multi-element monitor not implemented yet'
                                          ' for backtracking')
            buffer_multi_element_monitor = multi_element_monitor._buffer.buffer
            offset_multi_element_monitor = multi_element_monitor._offset
        else:
            buffer_multi_element_monitor = particles._buffer.buffer  # I just need a valid buffer
            offset_multi_element_monitor = -1

        if self.line._needs_rng and not particles._has_valid_rng_state():
            particles._init_random_number_generator()

        self._prepare_particle_time_s_and_reference_turns(particles)

        track_kernel, tracker_data = self.get_track_kernel_and_data_for_present_config()
        track_kernel.description.n_threads = particles._capacity

        # The plans of the magnets tracked by this call
        if self._magnet_plans is None:
            self._magnet_plans = MagnetPlans(tracker_data, self._context)
        if num_middle_turns > 0 or num_elements_last_turn > 0:
            plan_start, plan_stop = 0, self.num_elements
        else:
            plan_start, plan_stop = ele_start, ele_start + num_elements_first_turn
        self._magnet_plans.prepare(
            track_kernel, tracker_data, self.io_buffer.buffer,
            track_flags, plan_start, plan_stop)

        # First turn
        assert num_elements_first_turn >= 0
        track_kernel(
            buffer=tracker_data._buffer.buffer,
            tracker_data=tracker_data._element_ref_data,
            particles=particles._xobject,
            num_turns=1,
            ele_start=ele_start,
            num_ele_track=num_elements_first_turn,
            flag_end_turn_actions=flag_end_first_turn_actions,
            flag_reset_s_at_end_turn=self.reset_s_at_end_turn,
            flag_monitor=flag_monitor,
            num_ele_line=len(tracker_data.element_names),
            line_length=tracker_data.line_length,
            buffer_tbt_monitor=buffer_monitor,
            offset_tbt_monitor=offset_monitor,
            buffer_multi_element_monitor=buffer_multi_element_monitor,
            offset_multi_element_monitor=offset_multi_element_monitor,
            io_buffer=self.io_buffer.buffer,
            track_flags=track_flags,
            **self._magnet_plans.track_args(),
        )

        self._advance_particle_time_s_and_reference_turns(
            particles, flag_end_first_turn_actions)

        # Middle turns
        if num_middle_turns > 0:
            assert self.num_elements > 0
            track_kernel(
                buffer=tracker_data._buffer.buffer,
                tracker_data=tracker_data._element_ref_data,
                particles=particles._xobject,
                num_turns=num_middle_turns,
                ele_start=0, # always full turn
                num_ele_track=self.num_elements, # always full turn
                flag_end_turn_actions=flag_end_middle_turn_actions,
                flag_reset_s_at_end_turn=self.reset_s_at_end_turn,
                flag_monitor=flag_monitor,
                num_ele_line=len(tracker_data.element_names),
                line_length=tracker_data.line_length,
                buffer_tbt_monitor=buffer_monitor,
                offset_tbt_monitor=offset_monitor,
                buffer_multi_element_monitor=buffer_multi_element_monitor,
                offset_multi_element_monitor=offset_multi_element_monitor,
                io_buffer=self.io_buffer.buffer,
                track_flags=track_flags,
                **self._magnet_plans.track_args(),
            )

            self._advance_particle_time_s_and_reference_turns(
                particles, num_middle_turns*flag_end_middle_turn_actions)

        # Last turn, only if incomplete
        if num_elements_last_turn > 0:
            assert num_elements_last_turn > 0
            track_kernel(
                buffer=tracker_data._buffer.buffer,
                tracker_data=tracker_data._element_ref_data,
                particles=particles._xobject,
                num_turns=1,
                ele_start=0,
                num_ele_track=num_elements_last_turn,
                flag_end_turn_actions=False,
                flag_reset_s_at_end_turn=self.reset_s_at_end_turn,
                flag_monitor=flag_monitor,
                num_ele_line=len(tracker_data.element_names),
                line_length=tracker_data.line_length,
                buffer_tbt_monitor=buffer_monitor,
                offset_tbt_monitor=offset_monitor,
                buffer_multi_element_monitor=buffer_multi_element_monitor,
                offset_multi_element_monitor=offset_multi_element_monitor,
                io_buffer=self.io_buffer.buffer,
                track_flags=track_flags,
                **self._magnet_plans.track_args(),
            )

        self.record_last_track = monitor
        self.record_multi_element_last_track = multi_element_monitor

    @staticmethod
    def _get_default_monitor_class():
        return xt.ParticlesMonitor

    @staticmethod
    def _get_first_active_turn(particles):
        ctx2np = particles._buffer.context.nparray_from_context_array
        mask_active = ctx2np(particles.state) > 0
        return int(np.min(ctx2np(particles.at_turn)[mask_active]))

    def _get_monitor(self, particles, turn_by_turn_monitor, num_turns):

        if turn_by_turn_monitor is None or turn_by_turn_monitor is False:
            flag_monitor = 0
            monitor = None
            buffer_monitor = particles._buffer.buffer  # I just need a valid buffer
            offset_monitor = 0
        elif turn_by_turn_monitor is True:
            flag_monitor = 1
            start_at_turn = self._get_first_active_turn(particles)
            monitor = self.particles_monitor_class(
                _context=particles._buffer.context,
                start_at_turn=start_at_turn,
                stop_at_turn=start_at_turn + num_turns,
                particle_id_range=particles.get_active_particle_id_range()
            )
            buffer_monitor = monitor._buffer.buffer
            offset_monitor = monitor._offset
        elif turn_by_turn_monitor == 'ONE_TURN_EBE':
            num_records = len(self.line.element_names) + 1
            (_, monitor, buffer_monitor, offset_monitor
                ) = self._get_monitor(particles, turn_by_turn_monitor=True,
                                      num_turns=num_records)
            monitor.ebe_mode = 1
            # In this mode the window refers to the elements and not to the turns
            monitor.start_at_turn = 0
            monitor.stop_at_turn = num_records
            flag_monitor = 2
        elif isinstance(turn_by_turn_monitor, self.particles_monitor_class):
            if turn_by_turn_monitor.ebe_mode == 1:
                flag_monitor = 2
            else:
                flag_monitor = 1
            monitor = turn_by_turn_monitor
            buffer_monitor = monitor._buffer.buffer
            offset_monitor = monitor._offset
        else:
            raise ValueError('Please provide a valid monitor object')

        return flag_monitor, monitor, buffer_monitor, offset_monitor

    def _multi_element_monitor_mapping(self, multi_element_monitor_at):
        """``(at_element_mapping, obs_names)`` for the observed element names.

        ``at_element_mapping`` sends an element index to its slot, and -1 to the elements
        that are not observed. Shared by the doubles and the TPSA monitor.
        """
        tt = self._tracker_data_base._line_table # reuse cached table
        if (isinstance(multi_element_monitor_at, str)
            and multi_element_monitor_at == '_all_'):
            multi_element_monitor_at = tt.name[:-1] # exclude _end_point
        if not isinstance(self._context, xo.ContextCpu):
            raise NotImplementedError(
                'Multi-element monitor is only supported on CPU trackers for now.')
        assert isinstance(multi_element_monitor_at, (list, tuple, np.ndarray)), \
            '`multi_element_monitor_at` must be a list, tuple or array of element names'
        names = tuple(multi_element_monitor_at)
        cached = getattr(self, '_multi_element_monitor_mapping_cache', None)
        if cached is not None and cached[0] is tt and cached[1] == names:
            return cached[2], cached[3].copy()

        indices_obs = tt.rows.indices[list(names)]
        if len(indices_obs) != len(multi_element_monitor_at):
            missing = set(multi_element_monitor_at) - set(
                tt.name[indices_obs])
            raise ValueError(f'Elements not found in line: {missing}')

        if len(set(indices_obs)) != len(indices_obs):
            raise ValueError("Duplicate multi-element monitor locations")
        if np.any(indices_obs >= self.num_elements):
            raise ValueError("The end point is not a trackable monitor location")
        at_element_mapping = np.zeros(len(tt), dtype=np.int64)
        at_element_mapping[:] = -1
        at_element_mapping[indices_obs] = np.arange(len(indices_obs), dtype=np.int64)

        obs_names = tt.name[indices_obs] # to ensure the right order
        # Retain only the latest selection; tracker/table replacement invalidates
        # it. Each monitor owns its names, so user edits cannot corrupt the cache.
        self._multi_element_monitor_mapping_cache = (tt, names, at_element_mapping, obs_names)
        return at_element_mapping, obs_names.copy()

    def _get_multi_element_monitor(self, multi_element_monitor_at, particles,
                                   num_turns, tpsa_descriptor=None,
                                   monitor_monomials=None):
        """The monitor for a track. With a descriptor it also records the maps.

        Without `monitor_monomials` the full TPSA map is recorded at every observed
        location, with it only the requested coefficients are.
        """

        if isinstance(multi_element_monitor_at, xt.MultiElementMonitor):
            if tpsa_descriptor is None:
                raise ValueError("Preallocated multi-element monitor reuse requires TPSA tracking")
            if monitor_monomials is not None:
                raise ValueError("A preallocated monitor already defines its monomials")
            mon = multi_element_monitor_at
            num_turns = num_turns if num_turns is not None else 1
            if (mon._descriptor is not tpsa_descriptor
                    or mon._truncation_order != particles.truncation_order):
                raise ValueError("Preallocated monitor has incompatible TPSA descriptor or order")
            if mon.data.shape != (num_turns, 1, 9, len(mon)):
                raise ValueError("Preallocated monitor has incompatible recording dimensions")
            if getattr(mon, "_tracker_data", None) is not self._tracker_data_base:
                mapping, _ = self._multi_element_monitor_mapping(mon.obs_names)
                if not np.array_equal(mapping, np.asarray(mon.at_element_mapping)):
                    raise ValueError("Preallocated monitor has incompatible line locations")
                mon._tracker_data = self._tracker_data_base
            # Explicit reuse overwrites all previous results, including any
            # previously returned map views. Clear unvisited slots as well.
            mon.start_at_turn = int(particles.at_turn)
            mon.stop_at_turn = mon.start_at_turn + num_turns
            mon.part_id_start = int(particles.particle_id)
            mon.part_id_end = mon.part_id_start + 1
            mon.data[:] = 0
            if mon.recorded_monomials is not None:
                mon.coefficients[:] = 0
            elif mon._map_series is not None:
                for turn in mon._map_series:
                    for location in turn:
                        for series in location:
                            series.clear()
            else:
                raise ValueError("Preallocated monitor has no owned TPSA recording storage")
            return mon

        if multi_element_monitor_at is None or len(multi_element_monitor_at) == 0:
            if monitor_monomials is not None:
                raise ValueError(
                    '`monitor_monomials` needs `multi_element_monitor_at` locations')
            return None
        if monitor_monomials is not None and tpsa_descriptor is None:
            raise ValueError('`monitor_monomials` needs TPSA tracking')

        at_element_mapping, obs_names = self._multi_element_monitor_mapping(
            multi_element_monitor_at)

        # Very simple constructor for now, can be made more solid and flexible later
        if tpsa_descriptor is None:
            part_id_start, part_id_end = particles.get_active_particle_id_range()
            start_at_turn = self._get_first_active_turn(particles)
        else:
            part_id_start = int(particles.particle_id)
            start_at_turn = int(particles.at_turn)
            part_id_end = part_id_start + 1  # a map is a single particle
        num_particles = part_id_end - part_id_start
        # Preserve scalar monitor's delta while storing canonical pzeta.
        # TPSA optics also needs beta0 local to each observation point.
        num_coordinates = 9 if tpsa_descriptor is not None else 8
        num_elements = len(obs_names)
        num_turns = num_turns if num_turns is not None else 1

        map_series = None
        tpsa_addresses = (0, 0, 0)
        if monitor_monomials is None and tpsa_descriptor is not None:
            map_series, tpsa_addresses = xt.MultiElementMonitor.build_tpsa_addresses(
                tpsa_descriptor, num_elements, num_turns, particles.truncation_order)

        multi_element_monitor = xt.MultiElementMonitor(
            start_at_turn=start_at_turn,
            stop_at_turn=start_at_turn + num_turns,
            part_id_start=part_id_start,
            part_id_end=part_id_end,
            at_element_mapping=at_element_mapping,
            data=(num_turns, num_particles, num_coordinates, num_elements),
            tpsa_addresses=tpsa_addresses,
            monomials=monitor_monomials,
            descriptor=tpsa_descriptor,
            truncation_order=(particles.truncation_order
                              if tpsa_descriptor is not None else None),
            obs_names=obs_names
        )
        multi_element_monitor._map_series = map_series
        if tpsa_descriptor is not None:
            multi_element_monitor._tracker_data = self._tracker_data_base

        return multi_element_monitor

    def to_binary_file(self, path):

       raise NotImplementedError('to_binary_file not implemented anymore')

    @classmethod
    def from_binary_file(cls, path, particles_monitor_class=None, **kwargs) -> 'Tracker':
        raise NotImplementedError('from_binary_file not implemented anymore')

    def _hashable_config(self):
        items = ((k, v) for k, v in self.config.items() if v is not False)
        return tuple(sorted(items))

    def _config_to_headers(self):
        return self._config_to_headers_from_config(self.config)

    @staticmethod
    def _config_to_headers_from_config(config, skip=()):
        skip = set(skip)
        headers = []
        for k, v in config.items():
            if k in skip:
                continue
            if not isinstance(v, bool):
                headers.append(f'#define {k} {v}')
            elif v is True:
                headers.append(f'#define {k}')
            else:
                headers.append(f'#undef {k}')
        return headers

    def _get_twiss_mask_markers(self):
        if hasattr(self._tracker_data_base, 'mask_markers_for_twiss'):
            return self._tracker_data_base.mask_markers_for_twiss
        tt = self._tracker_data_base._line_table
        mask_twiss = np.ones(len(tt) + 1, dtype=bool)
        if len(tt) == 0: return mask_twiss
        mask_twiss[:-1] = tt.element_type == 'Marker'
        self._tracker_data_base.mask_markers_for_twiss = mask_twiss
        return mask_twiss

    def get_track_kernel_and_data_for_present_config(self):

        hash_config = self._hashable_config()

        if hash_config not in self.track_kernel:
            new_kernel = self._build_kernel(compile=True)
            self.track_kernel[hash_config] = new_kernel

        out_kernel = self.track_kernel[hash_config]

        if hash_config not in self._tracker_data_cache:
            kernel_element_classes = _element_classes_from_track_kernel(out_kernel)
            td_base = self._tracker_data_base
            td = TrackerData(
                element_dict=td_base._element_dict,
                element_names=td_base._element_names,
                element_s_locations=td_base.element_s_locations,
                line_length=td_base.line_length,
                cache=td_base.cache.copy(),
                kernel_element_classes=kernel_element_classes,
                extra_element_classes=td_base.extra_element_classes,
                _context=self._context,
                _buffer=self._buffer)

            self._tracker_data_cache[hash_config] = td

        out_tracker_data = self._tracker_data_cache[hash_config]

        # sanity check
        assert (len(_element_classes_from_track_kernel(out_kernel))
                == len(out_tracker_data.kernel_element_classes))

        return out_kernel, out_tracker_data

    @property
    def reset_s_at_end_turn(self):
        return self.line.reset_s_at_end_turn

    @reset_s_at_end_turn.setter
    def reset_s_at_end_turn(self, value):
        self.line.reset_s_at_end_turn = value

    @property
    def skip_end_turn_actions(self):
        return self.line.skip_end_turn_actions

    @skip_end_turn_actions.setter
    def skip_end_turn_actions(self, value):
        self.line.skip_end_turn_actions = value

    def __dir__(self):
        return list(set(object.__dir__(self) + dir(self.line)))

    def __getstate__(self):
        if not isinstance(self._context, xo.ContextCpu):
            raise TypeError("Only CPU trackers can be pickled.")

        # Compiled kernels and prepared plans are rebuilt after unpickling.
        state = self.__dict__.copy()
        state['_track_kernel'] = {}
        state['_magnet_plans'] = None
        return state

    def check_compatibility_with_prebuilt_kernels(self):
        from xsuite import get_suitable_kernel
        get_suitable_kernel(
            config=self.line.config,
            tracker_element_classes=self.line_element_classes,
            classes=[],
            context=self._context,
            verbose=True
        )

    def _prepare_particle_time_s_and_reference_turns(self, particles):
        if np.isnan(particles.reference_turns):
            particles.reference_turns = self._get_reference_turns(particles)
        if self._sync_time_controller is not None:
            return  # The first SyncTime supplies the fractional-turn duration.
        program = self.line.energy_program
        if program is not None and self.line.enable_time_dependent_vars:
            turn = particles.reference_turns
            particles.t_sim = ((program.get_t_s_at_turn(turn + 1) - particles.time_s)
                               - particles.time_s_error)
        else:
            length = self._tracker_data_base.line_length
            beta0 = particles._xobject.beta0[0]
            particles.t_sim = length / (beta0 * clight)

    def _advance_particle_time_s_and_reference_turns(self, particles, num_turns):
        if num_turns:
            # Bypass the public time_s setter: both values advance together,
            # so this is not a change of clock origin requiring reinitialization.
            p = particles._xobject
            direction = -1 if self.track_flags.XS_FLAG_BACKTRACK else 1
            n = int(direction * num_turns)
            period = float(p.t_sim)
            advance = n * period
            # Preserve the product residual as well (works on supported Python
            # versions without math.fma).
            if abs(n) > 1:
                a, b = period.as_integer_ratio()
                c, d = advance.as_integer_ratio()
                error = (n*a*d - c*b) / (b*d)
            else:
                error = 0.
            clock = (xt.CompensatedFloat(p.time_s, p.time_s_error)
                     + xt.CompensatedFloat(advance, error))
            p.time_s, p.time_s_error = clock.hi, clock.lo
            turn_step = (self._sync_time_controller.fraction
                         if self._sync_time_controller is not None else 1.)
            p.reference_turns += direction * num_turns * turn_step

    def _get_reference_turns(self, particles):
        program = self.line.energy_program
        if program is not None and self.line.enable_time_dependent_vars:
            return program.get_turn_at_t_s(particles.time_s)
        length = self._tracker_data_base.line_length
        beta_c = particles._xobject.beta0[0] * clight
        return particles.time_s * beta_c / length if length else 0.

    def _handle_time_dependent_vars(self, particles):

        t_turn = particles.time_s

        # Invalidate the sample when the reference clock moves backwards.
        if (self.line._t_last_update_time_dependent_vars is not None and
            t_turn < self.line._t_last_update_time_dependent_vars):
            self.line._t_last_update_time_dependent_vars = None

        # Sample on eligible turns and at every SyncTime frame.
        if (self._sync_time_controller is not None
            or self.line._t_last_update_time_dependent_vars is None
            or self.line.dt_update_time_dependent_vars is None
            or t_turn > self.line._t_last_update_time_dependent_vars
                        + self.line.dt_update_time_dependent_vars):
            self.line._t_last_update_time_dependent_vars = t_turn
            self.vars['t_turn_s'] = t_turn

            if self.line.energy_program is not None:
                p0c = self.line.particle_ref._xobject.p0c[0]
                if self._sync_time_controller is not None:
                    # Include particles temporarily paused by SyncTime: they
                    # must follow the reference-momentum change while waiting,
                    # preserving their physical energy and arrival time.
                    # The controller excludes particles that are actually lost.
                    mask = self._sync_time_controller.surviving_mask(particles)
                else:
                    # Use the default mask: only active particles (state > 0).
                    mask = None
                particles.update_p0c_and_energy_deviations(
                    p0c, update_pxpy=True, _mask=mask)
        else:
            # Zero-order hold of machine settings between samples, including
            # interleaved tracking in environments with a shared t_turn_s.
            t_held = self.line._t_last_update_time_dependent_vars
            if self.vars.val['t_turn_s'] != t_held:
                self.vars['t_turn_s'] = t_held

    def _handle_log(self, _session_to_resume, particles, log):
        if _session_to_resume is not None:
            plog = _session_to_resume['particles']
        else:
            plog = particles
        for kk in log:
            if log[kk] == None:
                if kk not in self.line.log_last_track:
                    self.line.log_last_track[kk] = []
                self.line.log_last_track[kk].append(self.line[kk])
            else:
                ff = log[kk]
                val = ff(self.line, plog)
                if hasattr(ff, '_store'):
                    for nn in ff._store:
                        if nn not in self.line.log_last_track:
                            self.line.log_last_track[nn] = []
                        self.line.log_last_track[nn].append(val[nn])
                else:
                    if kk not in self.line.log_last_track:
                        self.line.log_last_track[kk] = []
                    self.line.log_last_track[kk].append(val)


class TrackerConfig(UserDict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __setitem__(self, idx, val):
        if idx == 'XTRACK_TPSA_TRACK':
            if val:
                super(TrackerConfig, self).__setitem__(idx, True)
            elif idx in self.data:
                del self.data[idx]
            return
        if val is False and idx in self:
            del(self[idx]) # We don't want to store flags that are False
        else:
            super(TrackerConfig, self).__setitem__(idx, val)

    def __setattr__(self, idx, val):
        if idx == 'XTRACK_USE_EXACT_DRIFTS' and val is True:
            warn('XTRACK_USE_EXACT_DRIFTS is deprecated, please use '
                 '`Line.config_drift_model("exact")`.'
                 + DEPRECATION_INFO_PREP_1_0, FutureWarning)
        if idx == 'data':
            object.__setattr__(self, idx, val)
        elif idx == 'XTRACK_TPSA_TRACK':
            if val:
                self.data[idx] = True
            elif idx in self.data:
                del self.data[idx]
        elif val is not False and val is not None:
            self.data[idx] = val
        elif idx in self:
            del(self.data[idx])

    def __getattr__(self, idx):
        if idx == 'data':
            return object.__getattribute__(self, idx)
        if idx == 'XTRACK_TPSA_TRACK':
            return self.data.get(idx, False)
        if idx in self.data:
            return self.data[idx]
        else:
            raise AttributeError(f'No attribute {idx}')

    def update(self, other, **kwargs):
        super().update(other, **kwargs)
        keys_for_none_vals = [k for k, v in self.items() if v is False]
        for k in keys_for_none_vals:
            del self[k]


class TrackerPartNonCollective:
    def __init__(self, tracker, ele_start_in_tracker, ele_stop_in_tracker):
        self.tracker = tracker
        self.ele_start_in_tracker = ele_start_in_tracker
        self.ele_stop_in_tracker = ele_stop_in_tracker

    def track(self, particles, ele_start=None, ele_stop=None, num_elements=None,
              turn_by_turn_monitor=None, multi_element_monitor=None):
        if ele_start is None:
            temp_ele_start = self.ele_start_in_tracker
        else:
            temp_ele_start = self.ele_start_in_tracker + ele_start

        if ele_stop is None:
            temp_ele_stop = self.ele_stop_in_tracker
        else:
            temp_ele_stop = self.ele_start_in_tracker + ele_stop

        if num_elements is None:
            temp_num_elements = temp_ele_stop - temp_ele_start
        else:
            temp_num_elements = num_elements

        self.tracker._track_no_collective(particles, ele_start=temp_ele_start,
                           num_elements=temp_num_elements, turn_by_turn_monitor=turn_by_turn_monitor,
                           _force_no_end_turn_actions=True,
                           multi_element_monitor=multi_element_monitor)

    def __repr__(self):
        return (f'TrackerPartNonCollective({self.ele_start_in_tracker}, '
                f'{self.ele_stop_in_tracker})')


def _element_classes_from_track_kernel(kernel):
    assert kernel.description.args[1].name == 'tracker_data'
    kernel_tracker_data_type = kernel.description.args[1].atype
    kernel_element_ref_class = kernel_tracker_data_type.elements.ftype._itemtype
    kernel_element_classes = kernel_element_ref_class._reftypes
    return kernel_element_classes

def _element_ref_data_class_from_element_classes(element_classes):

    # extract XoStruct if needed
    element_classes_xostruct = []
    for cc in element_classes:
        if issubclass(cc, xo.Struct):
            element_classes_xostruct.append(cc)
        else:
            element_classes_xostruct.append(cc._XoStruct)

    # We sort the element classes by name for consistency
    # This is needed for reproducibility in Xboinc
    element_classes_xostruct = sorted(element_classes_xostruct, key=lambda s: s._DressingClass.__name__)

    class ElementRefClass(xo.UnionRef):
        _reftypes = element_classes_xostruct

    class ElementRefData(xo.Struct):
        elements = ElementRefClass[:]
        names = xo.String[:]

    return ElementRefData


class Log(dict):

    def __init__(self, *args, **kwargs):
        self.__dict__ = self
        self.update(kwargs)
        unnamed_indx = 0
        for arg in args:
            if isinstance(arg, str):
                self[arg] = None
            else:
                self[f'_unnamed_{unnamed_indx}'] = arg
                unnamed_indx += 1

def _is_resume_within_turn(tt, tt_resume):
    return tt_resume is not None and tt == tt_resume
