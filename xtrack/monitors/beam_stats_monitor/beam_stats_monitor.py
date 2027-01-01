import numpy as np
import xobjects as xo

from ...base_element import BeamElement
from ..._filling_pattern import _FillingPattern, _validate_integer_array
from .covariance import (
    CANONICAL_COORDS as _CANONICAL_COORDS,
    COVARIANCE_OPTICS_STATS as _COVARIANCE_OPTICS_STATS,
    NORMAL_MODE_EMITTANCE_STATS as _NORMAL_MODE_EMITTANCE_STATS,
    PLANES as _PLANES,
    covariance_optics_from_sigma as _covariance_optics_from_sigma,
)
from .hdf5 import (
    initialize_output_file as _initialize_output_file,
    save_to_file as _save_to_file,
)


_C_LIGHT = 299792458.0
_COORDS = (
    'x', 'px', 'y', 'py', 'zeta', 'delta', 'pzeta',
)
_PARTICLE_PROPERTIES = (
    'charge_ratio', 'mass_ratio',
)
_FIRST_MOMENTS = (
    *_COORDS,
    *_PARTICLE_PROPERTIES,
)
_PARTICLE_PROPERTY_SUM_STATS = (
    *(f'sum_{name}' for name in _PARTICLE_PROPERTIES),
)
_STAT_ALIASES = {
    'normal_mode_emittances': _NORMAL_MODE_EMITTANCE_STATS,
    'covariance_optics': _COVARIANCE_OPTICS_STATS,
}

_SECOND_MOMENTS = (
    'x_x', 'x_px', 'x_y', 'x_py', 'x_zeta', 'x_delta', 'x_pzeta',
    'px_px', 'px_y', 'px_py', 'px_zeta', 'px_delta', 'px_pzeta',
    'y_y', 'y_py', 'y_zeta', 'y_delta', 'y_pzeta',
    'py_py', 'py_zeta', 'py_delta', 'py_pzeta',
    'zeta_zeta', 'zeta_delta', 'zeta_pzeta',
    'delta_delta',
    'pzeta_pzeta',
)

_DEFAULT_STATS = (
    'num_particles',
    'mean_x', 'mean_y',
    'sigma_x', 'sigma_y',
)
_FULL_COVARIANCE_MOMENTS = (
    *_CANONICAL_COORDS,
    *(f'{coord1}_{coord2}'
      for ii, coord1 in enumerate(_CANONICAL_COORDS)
      for coord2 in _CANONICAL_COORDS[ii:]),
)
# Covariance optics also requires the total weight and weighted beta0*gamma0.
_COVARIANCE_READOUT_MOMENTS = (
    'num_particles', 'sum_beta0_gamma0', *_FULL_COVARIANCE_MOMENTS)


class BeamStatsMonitorRecord(xo.HybridClass):
    _xofields = {
        'num_particles': xo.Float64[:],
        'sum_beta0_gamma0': xo.Float64[:],
        'sum_x': xo.Float64[:],
        'sum_px': xo.Float64[:],
        'sum_y': xo.Float64[:],
        'sum_py': xo.Float64[:],
        'sum_zeta': xo.Float64[:],
        'sum_delta': xo.Float64[:],
        'sum_pzeta': xo.Float64[:],
        'sum_charge_ratio': xo.Float64[:],
        'sum_mass_ratio': xo.Float64[:],
        'sum_x_x': xo.Float64[:],
        'sum_x_px': xo.Float64[:],
        'sum_x_y': xo.Float64[:],
        'sum_x_py': xo.Float64[:],
        'sum_x_zeta': xo.Float64[:],
        'sum_x_delta': xo.Float64[:],
        'sum_x_pzeta': xo.Float64[:],
        'sum_px_px': xo.Float64[:],
        'sum_px_y': xo.Float64[:],
        'sum_px_py': xo.Float64[:],
        'sum_px_zeta': xo.Float64[:],
        'sum_px_delta': xo.Float64[:],
        'sum_px_pzeta': xo.Float64[:],
        'sum_y_y': xo.Float64[:],
        'sum_y_py': xo.Float64[:],
        'sum_y_zeta': xo.Float64[:],
        'sum_y_delta': xo.Float64[:],
        'sum_y_pzeta': xo.Float64[:],
        'sum_py_py': xo.Float64[:],
        'sum_py_zeta': xo.Float64[:],
        'sum_py_delta': xo.Float64[:],
        'sum_py_pzeta': xo.Float64[:],
        'sum_zeta_zeta': xo.Float64[:],
        'sum_zeta_delta': xo.Float64[:],
        'sum_zeta_pzeta': xo.Float64[:],
        'sum_delta_delta': xo.Float64[:],
        'sum_pzeta_pzeta': xo.Float64[:],
    }


class BeamStatsMonitorTouchedRecords(xo.HybridClass):
    _xofields = {
        'value': xo.Int64[:],
    }


class BeamStatsMonitorProfileRecord(xo.HybridClass):
    _xofields = {
        'counts': xo.Float64[:],
        'offsets': xo.Int64[:],
        'num_bins': xo.Int64[:],
        'coord_id': xo.Int64[:],
        'min': xo.Float64[:],
        'bin_width': xo.Float64[:],
    }


class BeamStatsMonitor(BeamElement):
    """
    Monitor weighted beam statistics.

    The monitor records beam statistics over selected turns. It operates in
    one of four modes selected from the constructor inputs:

    - beam mode: no bunch or slice inputs are provided. One value is recorded
      per logged turn for the whole beam.
    - bunch mode: bunch inputs are provided without slice inputs. One value is
      recorded per logged turn and selected physical slot. Whole-beam
      statistics are also available.
    - slice mode: `zeta_range` and `num_slices` are provided. One value is
      recorded per logged turn, selected physical slot, and longitudinal slice.
      Per-bunch and whole-beam statistics are also available.
    - coasting mode: `coasting=True` and `num_slices` are provided. One value
      is recorded per logged turn and full-turn slice. Whole-beam statistics
      are also available.

    Coasting mode bins arrival coordinates on a fixed zeta grid relative to
    the monitor: ``reference_turns - zeta / line_length``. A particle with
    ``zeta=0`` records at ``reference_turns`` regardless of monitor position;
    no flight-time offset from the start of the line is included. The tracker
    supplies accumulated reference turns automatically, including during an
    EnergyProgram. ``start_at_turn`` and ``stop_at_turn`` select reference-turn
    bins, not SyncTime frames or individual particles' revolution counts.

    In this monitor, "slot" means a bunch position on the bunch pattern grid,
    where adjacent slots are separated in `zeta` by `bunch_spacing_zeta`.
    Note that `bunch_spacing_zeta` is distinct from an RF bucket, which can be
    finer than the bunch spacing.

    The bunch pattern to be monitored can be specified using either
    `filling_pattern` or `filled_slots`. For example,
    `filling_pattern=[1, 0, 1, 1]` is equivalent to
    `filled_slots=[0, 2, 3]`. The `selected_slots` argument can be used to
    record only a subset of the filled slots. Filling inputs are copied, and
    the public `filled_slots` property returns a copy. A "slice" is a
    longitudinal subdivision inside a bunch, or a full-turn subdivision in
    coasting mode.

    All statistics are weighted by ``particles.weight``. The public
    ``num_particles`` quantity is therefore the sum of particle weights in each
    bin, not the number of macroparticles.
    Particle species diagnostics can be requested with ``sum_charge_ratio``,
    ``mean_charge_ratio``, ``sum_mass_ratio``, and ``mean_mass_ratio``; these
    quantities use the same ``particles.weight`` weighting.
    The optional ``particle_id_range=(start, stop)`` argument restricts
    recording to particles with ``particle_id`` in the inclusive-lower,
    exclusive-upper range ``[start, stop)``.

    Whole-beam statistics, obtained with ``level="beam"``, are computed from
    all accepted particles for the same effective turn. In bunched and sliced
    modes, this means summing the recorded weighted sums over the selected
    slots and slices; unselected filled slots do not contribute.

    Requested statistics are available as attributes at the most detailed
    recorded level, for example ``monitor.mean_x``. The :meth:`get` method
    gives access to a specific aggregation level and accepts physical
    selectors:

    .. code-block:: python

        monitor.get("mean_x")
        # Default level, with shape depending on the monitor mode.

        monitor.get("mean_x", level="beam")
        # Shape: (n_logged_turns,)

        monitor.get("mean_x", level="bunch")
        # Shape: (n_logged_turns, n_selected_slots)

        monitor.get("mean_x", level="bunch", slot=3)
        # Shape: (n_logged_turns,)

        monitor.get("mean_x", level="slice")
        # Shape: (n_logged_turns, n_selected_slots, n_slices)

        monitor.get("mean_x", level="slice", slot=3, slice_index=12)
        # Shape: (n_logged_turns,)

    Scalar selectors such as ``turn=10``, ``slot=3``, or ``slice_index=12``
    remove the selected axis by default. Use ``keepdims=True`` to preserve
    length-one axes.

    Parameters
    ----------
    start_at_turn : int, optional
        First turn to record, inclusive.
    stop_at_turn : int, optional
        Last turn to record, exclusive. If omitted, record only
        `start_at_turn`.
    every_n_turns : int, optional
        Record turns separated by this stride.
    zeta_range : tuple[float, float], optional
        Longitudinal range for slice mode. Must be provided together with
        `num_slices`.
    num_slices : int, optional
        Number of longitudinal slices per selected bunch.
    bunch_spacing_zeta : float, optional
        Longitudinal spacing between adjacent bunch slots.
    num_bunches : int, optional
        Number of consecutive filled slots. Mutually exclusive with
        `filled_slots` and `filling_pattern`.
    filling_pattern : array_like, optional
        Slot-indexed boolean/integer filling pattern identifying filled slots.
        Mutually exclusive with `num_bunches` and `filled_slots`.
    filling_scheme : array_like, optional
        Compatibility alias for `filling_pattern`.
    filled_slots : array_like, optional
        Explicit slot numbers which are filled. Mutually exclusive
        with `num_bunches` and `filling_pattern`.
    selected_slots : array_like, optional
        Filled slots to record, given as integers. Output follows this order.
    coasting : bool, optional
        If True, slice the full turn periodically for a coasting beam.
        Requires `num_slices` and rejects bunched-beam filling inputs.
    particle_id_range : tuple[int, int], optional
        Inclusive-lower, exclusive-upper particle-id range to record. By
        default all particles are recorded.
    stats : sequence of str, optional
        Requested public statistics.
    output_file : str or path-like, optional
        HDF5 file where :meth:`save_to_file` appends the current frame.
    profiles : dict, optional
        Optional weighted profile histograms, keyed by coordinate. Each value
        must define ``range=(min, max)`` and ``num_bins``.
    """

    _xofields = {
        'start_at_turn': xo.Int64,
        'stop_at_turn': xo.Int64,
        'every_n_turns': xo.Int64,
        '_mode': xo.Int64,
        '_num_records': xo.Int64,
        '_num_selected_slots': xo.Int64,
        '_num_slices': xo.Int64,
        '_z_min_edge': xo.Float64,
        '_dzeta': xo.Float64,
        '_bunch_spacing_zeta': xo.Float64,
        '_particle_id_start': xo.Int64,
        '_particle_id_stop': xo.Int64,
        '_selected_slots': xo.Int64[:],
        '_filled_slots': xo.Int64[:],
        '_slot_to_selected': xo.Int64[:],
        'data': BeamStatsMonitorRecord,
        'touched_records': BeamStatsMonitorTouchedRecords,
        '_profile_data': BeamStatsMonitorProfileRecord,
    }

    _extra_c_sources = [
        '#include "xtrack/monitors/beam_stats_monitor.h"',
    ]

    behaves_like_drift = True
    allow_loss_refinement = True

    _RAW_FIELDS = ('num_particles', 'sum_beta0_gamma0',
                   *(f'sum_{coord}' for coord in _FIRST_MOMENTS),
                   *(f'sum_{moment}' for moment in _SECOND_MOMENTS))

    def __init__(self, *,
                 start_at_turn=0,
                 stop_at_turn=None,
                 every_n_turns=1,
                 zeta_range=None,
                 num_slices=None,
                 bunch_spacing_zeta=None,
                 num_bunches=None,
                 filling_pattern=None,
                 filled_slots=None,
                 selected_slots=None,
                 coasting=False,
                 particle_id_range=None,
                 stats=None,
                 profiles=None,
                 output_file=None,
                 filling_scheme=None,
                 _xobject=None,
                 **kwargs):
        """
        Initialize the monitor configuration and primitive moment storage.
        """

        if _xobject is not None:
            super().__init__(_xobject=_xobject)
            self._profile_coords = _profile_coords_from_ids(
                _to_nparray(self._profile_data.coord_id))
            self._output_file = None
            return

        provided_slot_definitions = sum(value is not None for value in (
            num_bunches, filling_pattern, filled_slots, filling_scheme))
        if provided_slot_definitions > 1:
            raise ValueError(
                'Only one of `num_bunches`, `filled_slots`, and '
                '`filling_pattern` can be provided')
        filling = _FillingPattern.from_inputs(
            filling_pattern=filling_pattern,
            filled_slots=filled_slots,
            filling_scheme=filling_scheme)

        coasting = bool(coasting)
        if coasting and num_slices is None:
            raise ValueError('`num_slices` must be provided in coasting mode')
        if coasting and zeta_range is not None:
            raise ValueError('`zeta_range` cannot be used in coasting mode')
        slice_mode = (
            (zeta_range is not None or num_slices is not None)
            and not coasting)
        if (not coasting) and (zeta_range is None) != (num_slices is None):
            raise ValueError(
                '`zeta_range` and `num_slices` must be provided together')
        start_at_turn = _as_int(start_at_turn, 'start_at_turn')
        if stop_at_turn is None:
            stop_at_turn = start_at_turn + 1
        stop_at_turn = _as_int(stop_at_turn, 'stop_at_turn')
        every_n_turns = _as_int(every_n_turns, 'every_n_turns')
        if every_n_turns <= 0:
            raise ValueError('`every_n_turns` must be positive')
        if num_slices is not None:
            num_slices = _as_int(num_slices, 'num_slices')
            if num_slices <= 0:
                raise ValueError('`num_slices` must be positive')
        particle_id_start, particle_id_stop = _validate_particle_id_range(
            particle_id_range)

        # Keep requested stats in user order while ignoring duplicates.
        raw_stats = _DEFAULT_STATS if stats is None else _expand_stats(stats)
        stats = []
        for stat in raw_stats:
            if stat not in stats:
                stats.append(stat)
        stats = tuple(stats)

        num_bunches_provided = num_bunches is not None

        # Bunch mode is selected by any bunch-related input, unless slice
        # inputs already selected the more detailed slice mode.
        bunch_mode = (
            not slice_mode
            and not coasting
            and (filling is not None
                 or selected_slots is not None
                 or bunch_spacing_zeta is not None
                 or num_bunches_provided))
        if coasting and (
                filling is not None
                or selected_slots is not None
                or bunch_spacing_zeta is not None
                or num_bunches_provided):
            raise ValueError(
                'Bunched-beam filling inputs cannot be used in coasting mode')

        if coasting:
            filled_slots = np.array([0], dtype=np.int64)
            selected_slots = np.array([0], dtype=np.int64)
        elif slice_mode or bunch_mode:
            # Normalize the public filling inputs into physical filled slots
            # and selected slots. The output bunch axis follows selected_slots.
            if filling is not None:
                filled_slots = filling.filled_slots
            elif num_bunches_provided:
                filled_slots = np.arange(
                    _as_int(num_bunches, 'num_bunches'), dtype=np.int64)
            else:
                filled_slots = np.array([0], dtype=np.int64)

            if len(filled_slots) == 0:
                raise ValueError('At least one filled slot is required')
            if selected_slots is None:
                selected_slots = filled_slots.copy()
            else:
                selected_slots = _validate_integer_array(
                    selected_slots, argument_name='selected_slots')
            if len(np.unique(selected_slots)) != len(selected_slots):
                raise ValueError('`selected_slots` cannot contain duplicates')

            filled_slot_set = set(filled_slots)
            missing = [
                slot for slot in selected_slots if slot not in filled_slot_set]
            if missing:
                raise ValueError(f'`selected_slots` contains unfilled slots: '
                                 f'{missing}')
            if len(selected_slots) > 1 and bunch_spacing_zeta is None:
                raise ValueError(
                    '`bunch_spacing_zeta` must be provided when more than one '
                    'slot is selected')
            if (bunch_spacing_zeta is None
                    and (len(filled_slots) != 1 or filled_slots[0] != 0
                         or len(selected_slots) != 1
                         or selected_slots[0] != 0)):
                raise ValueError(
                    '`bunch_spacing_zeta` is required unless the monitor uses '
                    'only physical slot 0')
            if bunch_spacing_zeta is not None:
                bunch_spacing_zeta = float(bunch_spacing_zeta)
                if not np.isfinite(bunch_spacing_zeta) or bunch_spacing_zeta <= 0:
                    raise ValueError(
                        '`bunch_spacing_zeta` must be finite and positive')
        else:
            filled_slots = np.array([], dtype=np.int64)
            selected_slots = np.array([], dtype=np.int64)

        # Dense lookup used by the C kernel to map a physical slot number to
        # the selected-slot axis index in O(1), preserving selected_slots order.
        if len(selected_slots) == 0:
            slot_to_selected = np.array([], dtype=np.int64)
        else:
            max_slot = int(np.max(selected_slots))
            if max_slot < 0:
                raise ValueError('Slot numbers must be non-negative')
            slot_to_selected = np.full(max_slot + 1, -1, dtype=np.int64)
            for ii, slot in enumerate(selected_slots):
                slot = int(slot)
                if slot < 0:
                    raise ValueError('Slot numbers must be non-negative')
                slot_to_selected[slot] = ii

        turns = np.arange(
            int(start_at_turn), int(stop_at_turn), int(every_n_turns),
            dtype=np.int64)
        num_records = len(turns)

        if coasting:
            mode = 3
            num_selected_slots = 1
            num_slices_int = int(num_slices)
            z_min_edge = 0.0
            dzeta = 1.0 / num_slices_int
            data_shape = (num_records, num_selected_slots, num_slices_int)
            available_levels = ('beam', 'slice')
            default_level = 'slice'
        elif slice_mode:
            mode = 2
            num_selected_slots = len(selected_slots)
            num_slices_int = int(num_slices)
            zeta_range = tuple(float(vv) for vv in zeta_range)
            z_min_edge = zeta_range[0]
            dzeta = (zeta_range[1] - zeta_range[0]) / num_slices_int
            if not np.isfinite(dzeta) or dzeta <= 0:
                raise ValueError(
                    '`zeta_range` must be increasing with a finite '
                    'positive slice width')
            data_shape = (num_records, num_selected_slots, num_slices_int)
            available_levels = ('beam', 'bunch', 'slice')
            default_level = 'slice'
        elif bunch_mode:
            mode = 1
            num_selected_slots = len(selected_slots)
            num_slices_int = 1
            z_min_edge = (
                0.0 if bunch_spacing_zeta is None
                else -0.5 * float(bunch_spacing_zeta))
            dzeta = 0.0
            data_shape = (num_records, num_selected_slots)
            available_levels = ('beam', 'bunch')
            default_level = 'bunch'
        else:
            mode = 0
            num_selected_slots = 0
            num_slices_int = 0
            z_min_edge = 0.0
            dzeta = 0.0
            data_shape = (num_records,)
            available_levels = ('beam',)
            default_level = 'beam'

        flat_size = int(np.prod(data_shape, dtype=np.int64))
        moment_names = _moments_for_stats(stats)
        needed_fields = {_field_name_from_moment(name) for name in moment_names}

        data = {}
        for field in self._RAW_FIELDS:
            size = flat_size if field in needed_fields else 0
            data[field] = np.zeros(size)

        profile_config = _validate_profiles(profiles)
        profile_offsets = []
        profile_total_size = 0
        for config in profile_config.values():
            profile_offsets.append(profile_total_size)
            profile_total_size += flat_size * config['num_bins']
        profile_data = {
            'counts': np.zeros(profile_total_size),
            'offsets': np.asarray(profile_offsets, dtype=np.int64),
            'num_bins': np.asarray(
                [config['num_bins'] for config in profile_config.values()],
                dtype=np.int64),
            'coord_id': np.asarray(
                [_COORDS.index(coord) for coord in profile_config],
                dtype=np.int64),
            'min': np.asarray(
                [config['range'][0] for config in profile_config.values()],
                dtype=float),
            'bin_width': np.asarray(
                [(config['range'][1] - config['range'][0])
                 / config['num_bins']
                 for config in profile_config.values()],
                dtype=float),
        }

        super().__init__(
            start_at_turn=int(start_at_turn),
            stop_at_turn=int(stop_at_turn),
            every_n_turns=int(every_n_turns),
            _mode=mode,
            _num_records=num_records,
            _num_selected_slots=num_selected_slots,
            _num_slices=num_slices_int,
            _z_min_edge=z_min_edge,
            _dzeta=dzeta,
            _bunch_spacing_zeta=(
                0.0 if bunch_spacing_zeta is None
                else float(bunch_spacing_zeta)),
            _particle_id_start=particle_id_start,
            _particle_id_stop=particle_id_stop,
            _selected_slots=selected_slots,
            _filled_slots=filled_slots,
            _slot_to_selected=slot_to_selected,
            data=data,
            touched_records={'value': np.zeros(num_records, dtype=np.int64)},
            _profile_data=profile_data,
            **kwargs)

        self._stats_names = stats
        self._moment_names = moment_names
        self._data_shape = data_shape
        self._available_levels = available_levels
        self._default_level = default_level
        self._profile_coords = tuple(profile_config)
        self._output_file = output_file
        if self._output_file is not None:
            _initialize_output_file(self)

    @property
    def stats(self):
        """
        Requested public statistic names.
        """
        return self._stats_names

    @property
    def turns(self):
        """
        Machine turns corresponding to the first axis of recorded arrays.
        """
        turns = self._turn_range()
        return np.arange(turns.start, turns.stop, turns.step, dtype=np.int64)

    def _turn_range(self):
        return range(self.start_at_turn, self.stop_at_turn, self.every_n_turns)

    @property
    def selected_slots(self):
        """
        Physical bunch slots recorded by the monitor.
        """
        return _to_nparray(self._selected_slots).copy()

    @property
    def filled_slots(self):
        """
        Physical bunch slots considered filled in the monitor configuration.
        """
        return _to_nparray(self._filled_slots).copy()

    @property
    def coasting(self):
        """
        Whether the monitor uses full-turn periodic coasting slicing.
        """
        return int(self._mode) == 3

    @property
    def particle_id_range(self):
        """
        Inclusive-lower, exclusive-upper particle-id range, or None.
        """
        if int(self._particle_id_start) < 0:
            return None
        return (int(self._particle_id_start), int(self._particle_id_stop))

    @property
    def available_levels(self):
        """
        Aggregation levels available from the recorded primitive moments.
        """
        return self._available_levels

    @property
    def default_level(self):
        """
        Aggregation level returned by statistic attributes and default `get`.
        """
        return self._default_level

    @property
    def zeta_centers(self):
        """
        Longitudinal slice centers for each selected slot, or None.
        """
        if 'slice' not in self.available_levels:
            return None
        if self.coasting:
            return None
        base = (float(self._z_min_edge) + (np.arange(int(self._num_slices))
                + 0.5) * float(self._dzeta))
        spacing = float(self._bunch_spacing_zeta)
        return base[None, :] - self.selected_slots[:, None] * spacing

    def zeta_centers_unwrapped(self, *, line_length):
        """
        Return longitudinal centers unwrapped over logged turns.
        """
        line_length = float(line_length)
        centers = self._longitudinal_centers(line_length=line_length)
        turn_offsets = self.turns * line_length
        if self.coasting:
            return centers[None, :] - turn_offsets[:, None]
        if centers.ndim == 0:
            return centers - turn_offsets
        if centers.ndim == 1:
            return centers[None, :] - turn_offsets[:, None]
        return centers[None, :, :] - turn_offsets[:, None, None]

    def time_centers(self, *, line_length, beta0=None, energy_program=None):
        """
        Return time centers for the monitor's most detailed longitudinal grid.

        The time origin is local to the monitor; no flight-time offset from
        the start of the line is included. For coasting acquisition during a
        ramp, pass ``energy_program`` instead of ``beta0`` to convert the
        grid's reference-turn coordinates using the program's time map.
        The leading half-turn before t=0 uses the injection reference speed.
        """
        line_length = float(line_length)
        centers = self._longitudinal_centers(line_length=line_length)
        turn_offsets = self.turns * line_length
        if energy_program is not None:
            if not self.coasting:
                raise ValueError("`energy_program` requires coasting mode")
            reference_turns = (turn_offsets[:, None] - centers[None, :])/line_length
            return energy_program.get_t_s_at_turn(reference_turns)
        beta0 = float(beta0)
        if self.coasting:
            return ((turn_offsets[:, None] - centers[None, :])
                    / (beta0 * _C_LIGHT))
        if centers.ndim == 0:
            return (turn_offsets - centers) / (beta0 * _C_LIGHT)
        if centers.ndim == 1:
            return ((turn_offsets[:, None] - centers[None, :])
                    / (beta0 * _C_LIGHT))
        return ((turn_offsets[:, None, None] - centers[None, :, :])
                / (beta0 * _C_LIGHT))

    def __getattr__(self, attr):
        """
        Resolve requested statistic names as computed public attributes.
        """
        if '_stats_names' in self.__dict__ and attr in self._stats_names:
            return self.get(attr)
        return getattr(super(), attr)

    def to_dict(self, **kwargs):
        """
        Return the monitor configuration without logged data.
        """
        out = {
            '__class__': self.__class__.__name__,
            'start_at_turn': int(self.start_at_turn),
            'stop_at_turn': int(self.stop_at_turn),
            'every_n_turns': int(self.every_n_turns),
            'stats': list(self._stats_names),
        }
        if self.particle_id_range is not None:
            out['particle_id_range'] = self.particle_id_range
        if self.coasting:
            out['coasting'] = True
            out['num_slices'] = int(self._num_slices)

        if 'slice' in self.available_levels and not self.coasting:
            out['zeta_range'] = (
                float(self._z_min_edge),
                float(self._z_min_edge)
                + float(self._dzeta) * int(self._num_slices),
            )
            out['num_slices'] = int(self._num_slices)

        if 'bunch' in self.available_levels and not self.coasting:
            out['filled_slots'] = self.filled_slots.tolist()
            out['selected_slots'] = self.selected_slots.tolist()
            if float(self._bunch_spacing_zeta) > 0:
                out['bunch_spacing_zeta'] = float(self._bunch_spacing_zeta)

        if len(self._profile_coords) > 0:
            out['profiles'] = {
                coord: {
                    'range': tuple(float(vv)
                                   for vv in self.profile_bin_edges[coord][
                                       [0, -1]]),
                    'num_bins': int(self.profile_num_bins[coord]),
                }
                for coord in self._profile_coords
            }

        return out

    @property
    def profile_coordinates(self):
        """
        Coordinates for which weighted profiles are recorded.
        """
        return self._profile_coords

    @property
    def profile_num_bins(self):
        """
        Number of profile bins, keyed by coordinate.
        """
        num_bins = _to_nparray(self._profile_data.num_bins).astype(
            np.int64, copy=False)
        return {
            coord: int(num_bins[ii])
            for ii, coord in enumerate(self._profile_coords)
        }

    @property
    def profile_bin_edges(self):
        """
        Profile bin edges, keyed by coordinate.
        """
        mins = _to_nparray(self._profile_data.min)
        widths = _to_nparray(self._profile_data.bin_width)
        num_bins = _to_nparray(self._profile_data.num_bins).astype(
            np.int64, copy=False)
        return {
            coord: mins[ii] + widths[ii] * np.arange(num_bins[ii] + 1)
            for ii, coord in enumerate(self._profile_coords)
        }

    @property
    def profile_bin_centers(self):
        """
        Profile bin centers, keyed by coordinate.
        """
        edges = self.profile_bin_edges
        return {
            coord: 0.5 * (coord_edges[:-1] + coord_edges[1:])
            for coord, coord_edges in edges.items()
        }

    @property
    def profiles(self):
        """
        Weighted profile counts, keyed by coordinate.
        """
        return {
            coord: self._profile_counts(coord)
            for coord in self._profile_coords
        }

    def _validated_level(self, level, *, slot=None, slice_index=None):
        """
        Return a valid aggregation level and reject incompatible selectors.
        """
        if level is None:
            level = self.default_level
        elif level not in self.available_levels:
            raise ValueError(
                f'`level` must be one of {self.available_levels}, got '
                f'{level!r}')

        if level == 'beam':
            if slot is not None:
                raise ValueError('`slot` cannot be used with level="beam"')
            if slice_index is not None:
                raise ValueError(
                    '`slice_index` cannot be used with level="beam"')
        elif self.coasting and slot is not None:
            raise ValueError('`slot` cannot be used in coasting mode')
        elif level == 'bunch' and slice_index is not None:
            raise ValueError(
                '`slice_index` cannot be used with level="bunch"')
        return level

    def _normalized_slice_index(self, slice_index):
        """
        Return a non-negative slice index with NumPy-like negative indexing.
        """
        index = _as_int(slice_index, 'slice_index')
        if index < 0:
            index += int(self._num_slices)
        if index < 0 or index >= int(self._num_slices):
            raise ValueError(
                f'`slice_index`={index} is outside the recorded slice range')
        return index

    def _scalar_moment_indices(self, level, *, turn=None, slot=None,
                               slice_index=None):
        """
        Return internal moment-array indices for one selected bin.
        """
        if turn is None:
            if len(self.turns) != 1:
                raise ValueError(
                    '`turn` must be provided when more than one turn is '
                    'recorded')
            turn_index = 0
        else:
            turn_index = self.record_index(turn)
        indices = [turn_index]

        if level in ('bunch', 'slice'):
            if slot is None:
                if self.coasting or len(self.selected_slots) == 1:
                    slot_index = 0
                else:
                    raise ValueError(
                        '`slot` must be provided when more than one slot is '
                        'recorded')
            else:
                slot_index = self.slot_index(slot)
            indices.append(slot_index)

        if level == 'slice':
            if slice_index is None:
                if int(self._num_slices) != 1:
                    raise ValueError(
                        '`slice_index` must be provided when more than one '
                        'slice is recorded')
                slice_index = 0
            else:
                slice_index = self._normalized_slice_index(slice_index)
            indices.append(slice_index)

        return tuple(indices)

    def get(self, stat, *, level=None, turn=None, slot=None, slice_index=None,
            keepdims=False):
        """
        Return a recorded statistic with optional physical selectors.

        Parameters
        ----------
        stat : str
            Requested statistic name.
        level : {"beam", "bunch", "slice"}, optional
            Aggregation level. Defaults to the most detailed available level.
        turn : int or array_like, optional
            Machine turn or turns to select.
        slot : int or array_like, optional
            Physical selected slot or slots to select.
        slice_index : int, optional
            Slice index to select.
        keepdims : bool, optional
            Preserve axes selected by scalar selectors.
        """
        if stat not in self._stats_names:
            raise ValueError(f'Statistic `{stat}` is not recorded')

        level = self._validated_level(
            level, slot=slot, slice_index=slice_index)

        moments = self._moments_at_level(
            level, moment_names=_moments_for_stat(stat))
        out = self._compute_stat_from_moments(stat, moments, level=level)
        if self.coasting and level == 'slice':
            out = out[:, 0, :]

        # Convert physical selectors to array indices. Scalar selectors keep
        # a length-one axis until the final optional squeeze.
        if turn is None:
            turn_selector, turn_is_scalar = slice(None), False
        else:
            turn_selector, turn_is_scalar = _value_indices(
                self._turn_range(), turn, 'turn')
        out = self._apply_selector(out, turn_selector, axis=0)

        slot_is_scalar = False
        slice_is_scalar = False

        if level in ('bunch', 'slice') and not self.coasting:
            if slot is None:
                slot_selector = slice(None)
            else:
                slots = np.asarray(slot)
                slot_is_scalar = slots.ndim == 0
                if slot_is_scalar:
                    slot_selector = self.slot_index(slots.item())
                else:
                    # Read the selected slots once for the whole selection.
                    slot_selector, _ = _value_indices(
                        self.selected_slots, slots, 'slot')
            out = self._apply_selector(out, slot_selector, axis=1)

        if level == 'slice':
            if slice_index is None:
                slice_selector, slice_is_scalar = slice(None), False
            else:
                slice_selector = self._normalized_slice_index(slice_index)
                slice_is_scalar = True
            slice_axis = 1 if self.coasting else 2
            out = self._apply_selector(out, slice_selector, axis=slice_axis)

        if not keepdims:
            squeeze_axes = []
            if turn_is_scalar:
                squeeze_axes.append(0)
            if (slot_is_scalar and level in ('bunch', 'slice')
                    and not self.coasting):
                squeeze_axes.append(1)
            if slice_is_scalar:
                squeeze_axes.append(1 if self.coasting else 2)
            for axis in reversed(squeeze_axes):
                out = np.squeeze(out, axis=axis)

        return out

    def record_index(self, turn):
        """
        Return the recorded-array index corresponding to a machine turn.
        """
        return _value_index(self._turn_range(), turn, 'turn')

    def slot_index(self, slot):
        """
        Return the selected-slot axis index for a physical slot number.
        """
        slot = _as_int(slot, 'slot')
        lookup = self._slot_to_selected
        if 0 <= slot < len(lookup):
            # Transfer only the requested entry from device storage.
            index = int(_to_nparray(lookup[slot:slot + 1])[0])
            if index >= 0:
                return index
        raise ValueError(f'`slot`={slot} is not recorded')

    def slice_index(self, zeta, slot=None, line_length=None):
        """
        Return the slice index containing a longitudinal coordinate.
        """
        if 'slice' not in self.available_levels:
            raise ValueError('`zeta` can be mapped only for slice statistics')
        if self.coasting:
            if slot is not None:
                raise ValueError('`slot` cannot be used in coasting mode')
            if line_length is None:
                raise ValueError(
                    '`line_length` must be provided in coasting mode')
            line_length = float(line_length)
            relative_turn_fraction = -float(zeta) / line_length
            relative_turn_fraction -= np.floor(relative_turn_fraction + 0.5)
            index = int(np.floor(
                (relative_turn_fraction + 0.5) * int(self._num_slices)))
            if index == int(self._num_slices):
                index = 0
            return index
        if slot is None:
            if len(self.selected_slots) != 1:
                raise ValueError(
                    '`slot` must be provided when mapping `zeta` with '
                    'multiple selected slots')
            slot = int(self.selected_slots[0])
        self.slot_index(slot)
        zeta_local = float(zeta) + slot * float(self._bunch_spacing_zeta)
        index = int(np.floor((zeta_local - float(self._z_min_edge))
                             / float(self._dzeta)))
        if index < 0 or index >= int(self._num_slices):
            raise ValueError(f'`zeta`={zeta} is outside the monitored '
                             'zeta range')
        return index

    def optics_from_covariance(self, *, level=None, turn=None, slot=None,
                               slice_index=None, min_num_particles=1):
        """
        Return covariance-derived optics diagnostics for one selected bin.

        The monitor must have stored the full 6D covariance moment set, for
        example by requesting a coupled-emittance or covariance-optics
        statistic. The returned dictionary contains the selected covariance
        matrix, emittances, W matrix, Twiss parameters, dispersion, and status
        metadata. The internal dummy map used to define the normal form is not
        exposed.
        """
        self._check_full_covariance_moments_available()

        level = self._validated_level(
            level, slot=slot, slice_index=slice_index)
        indices = self._scalar_moment_indices(
            level, turn=turn, slot=slot, slice_index=slice_index)

        moments = self._moments_at_level(
            level, moment_names=_COVARIANCE_READOUT_MOMENTS)
        scalar_moments = {
            name: np.asarray(value)[indices]
            for name, value in moments.items()}
        sigma = self._covariance_matrix_from_moments(scalar_moments)
        num_particles = float(scalar_moments['num_particles'])
        if num_particles > 0:
            beta0_gamma0 = (
                float(scalar_moments['sum_beta0_gamma0']) / num_particles)
        else:
            beta0_gamma0 = np.nan

        return _covariance_optics_from_sigma(
            sigma=sigma,
            num_particles=num_particles,
            beta0_gamma0=beta0_gamma0,
            min_num_particles=min_num_particles)

    def save_to_file(self, output_file=None):
        """
        Append newly available records to an HDF5 output file.

        If ``output_file`` is provided, it becomes the monitor output file. The
        file is created if missing, or validated and appended to if it already
        exists. Only newly touched records are appended. Use
        :meth:`start_new_frame` to clear the in-memory frame and retarget the
        monitor to later turns.
        """
        _save_to_file(self, output_file=output_file)

    def clear(self):
        """
        Clear all recorded in-memory data, keeping the monitor configuration.

        Primitive moment arrays, profile counts, and touched-record flags are
        reset in place. The turn range and sampling stride are preserved, and
        the monitor can be reused with an existing tracker. This method is
        available in all modes, including coasting mode.

        Data already saved to an HDF5 output file is preserved. Use
        :meth:`start_new_frame` to also retarget the monitor to later turns.
        """
        self._reset_data()
        self._reset_touched_records()

    def start_new_frame(self, start_at_turn):
        """
        Clear data and retarget the same-size logged-turn frame.

        The number of records and ``every_n_turns`` are kept fixed. The new
        ``stop_at_turn`` is computed from the existing frame length.
        """
        if self.coasting:
            raise ValueError(
                '`start_new_frame` cannot be used in coasting mode')

        start_at_turn = _as_int(start_at_turn, 'start_at_turn')
        self.start_at_turn = start_at_turn
        self.stop_at_turn = (
            start_at_turn + int(self._num_records) * int(self.every_n_turns))
        self.clear()

    def _moments_at_level(self, level, *, moment_names=None):
        """
        Return primitive moments reduced to the requested aggregation level.

        If moment_names is None, return all recorded moments.
        """
        # Reshape the flat xobjects arrays to the monitor axes before any
        # requested reduction to coarser levels.
        if int(self._mode) == 0:
            data_shape = (int(self._num_records),)
        elif int(self._mode) == 1:
            data_shape = (
                int(self._num_records), int(self._num_selected_slots))
        else:
            data_shape = (
                int(self._num_records), int(self._num_selected_slots),
                int(self._num_slices))

        if moment_names is None:
            moment_names = self._moment_names
        moments = {}
        for name in moment_names:
            field = _field_name_from_moment(name)
            moments[name] = _to_nparray(
                getattr(self.data, field)).reshape(data_shape)

        if level == self.default_level:
            return moments

        # Coarser levels are obtained by summing primitive moments, then
        # computing the requested statistic from the reduced moments.
        out = {}
        for name, value in moments.items():
            if self.default_level == 'slice':
                if level == 'bunch':
                    out[name] = np.sum(value, axis=2)
                elif level == 'beam':
                    out[name] = np.sum(value, axis=(1, 2))
            elif self.default_level == 'bunch' and level == 'beam':
                out[name] = np.sum(value, axis=1)
            else:
                out[name] = value
        return out

    def _profile_counts(self, coord):
        """
        Return one public profile-count array.
        """
        if coord not in self._profile_coords:
            raise ValueError(f'Profile `{coord}` is not recorded')
        i_profile = self._profile_coords.index(coord)
        offsets = _to_nparray(self._profile_data.offsets).astype(
            np.int64, copy=False)
        num_bins = _to_nparray(self._profile_data.num_bins).astype(
            np.int64, copy=False)
        counts = _to_nparray(self._profile_data.counts)
        start = int(offsets[i_profile])
        stop = start + int(np.prod(self._data_shape)) * int(num_bins[i_profile])
        out = counts[start:stop].reshape((*self._data_shape,
                                          int(num_bins[i_profile])))
        if self.coasting:
            out = out[:, 0, :, :]
        return out

    def _compute_stat_from_moments(self, name, moments, level):
        """
        Compute one public statistic from primitive moments.
        """
        if name == 'num_particles':
            return moments['num_particles']
        if name in _PARTICLE_PROPERTY_SUM_STATS:
            return moments[name[4:]]
        if name in _COVARIANCE_OPTICS_STATS:
            return self._covariance_derived_stat_from_moments(name, moments)

        kind, rest = name.split('_', 1)
        if kind == 'mean':
            return self._mean_from_moments(rest, moments)
        if kind == 'sigma':
            var = self._cov_from_moments(rest, rest, moments)
            return np.sqrt(np.maximum(var, 0))
        if kind == 'cov':
            coord1, coord2 = _parse_coord_pair(rest)
            return self._cov_from_moments(coord1, coord2, moments)
        if kind in ('gemitt', 'nemitt'):
            if rest.endswith('_projected'):
                plane = rest.removesuffix('_projected')
                out = self._projected_gemitt_from_moments(plane, moments)
                if kind == 'nemitt':
                    weights = moments['num_particles']
                    beta0_gamma0 = np.zeros_like(weights, dtype=float)
                    np.divide(
                        moments['sum_beta0_gamma0'], weights, out=beta0_gamma0,
                        where=weights > 0)
                    out = out * beta0_gamma0
                return out
            return self._covariance_derived_stat_from_moments(name, moments)
        raise ValueError(f'Unsupported statistic `{name}`')

    def _mean_from_moments(self, coord, moments):
        """
        Compute a weighted coordinate mean from primitive moments.
        """
        weights = moments['num_particles']
        out = np.zeros_like(weights, dtype=float)
        np.divide(moments[coord], weights, out=out, where=weights > 0)
        return out

    def _cov_from_moments(self, coord1, coord2, moments):
        """
        Compute a weighted covariance from primitive moments.
        """
        weights = moments['num_particles']
        out = np.zeros_like(weights, dtype=float)
        mean_product = (
            self._mean_from_moments(coord1, moments)
            * self._mean_from_moments(coord2, moments))
        np.divide(moments[_moment_name(coord1, coord2)], weights, out=out,
                  where=weights > 0)
        out -= mean_product
        return out

    def _projected_gemitt_from_moments(self, plane, moments):
        """
        Compute projected geometric emittance for one phase-space plane.
        """
        if plane not in _PLANES:
            raise ValueError(f'Unknown projected emittance plane `{plane}`')
        coord, momentum = _PLANES[plane]
        determinant = (
            self._cov_from_moments(coord, coord, moments)
            * self._cov_from_moments(momentum, momentum, moments)
            - self._cov_from_moments(coord, momentum, moments) ** 2)
        return np.sqrt(np.maximum(determinant, 0))

    def _covariance_matrix_from_moments(self, moments):
        """
        Reconstruct covariance matrices over (x, px, y, py, zeta, pzeta).
        """
        shape = np.shape(moments['num_particles'])
        out = np.zeros((*shape, 6, 6), dtype=float)
        for ii, coord1 in enumerate(_CANONICAL_COORDS):
            for jj, coord2 in enumerate(_CANONICAL_COORDS[ii:], start=ii):
                cov = self._cov_from_moments(coord1, coord2, moments)
                out[..., ii, jj] = cov
                if jj != ii:
                    out[..., jj, ii] = cov
        return out

    def _covariance_derived_stat_from_moments(self, name, moments):
        """
        Compute a covariance-derived scalar statistic over all bins.
        """
        self._check_full_covariance_moments_available()

        weights = moments['num_particles']
        beta0_gamma0 = np.full_like(weights, np.nan, dtype=float)
        np.divide(moments['sum_beta0_gamma0'], weights, out=beta0_gamma0,
                  where=weights > 0)
        covariances = self._covariance_matrix_from_moments(moments)

        out = np.full_like(weights, np.nan, dtype=float)
        flat_out = out.reshape(-1)
        flat_weights = weights.reshape(-1)
        flat_beta0_gamma0 = beta0_gamma0.reshape(-1)
        flat_covariances = covariances.reshape((-1, 6, 6))
        for ii, (sigma, num_particles, beta_gamma) in enumerate(zip(
                flat_covariances, flat_weights, flat_beta0_gamma0)):
            result = _covariance_optics_from_sigma(
                sigma=sigma,
                num_particles=float(num_particles),
                beta0_gamma0=float(beta_gamma),
                min_num_particles=1)
            flat_out[ii] = result[name]
        return out

    def _check_full_covariance_moments_available(self):
        missing = [
            name for name in _FULL_COVARIANCE_MOMENTS
            if name not in self._moment_names]
        if missing:
            raise ValueError(
                'Full 6D covariance moments are not stored. Request a '
                'coupled-emittance stat such as `gemitt_x` or a '
                'covariance-optics stat such as `betx` when constructing '
                'the BeamStatsMonitor.')

    def _reset_data(self):
        """
        Clear all primitive moment arrays in the current frame.
        """
        data = self.data._xobject
        for field in self._RAW_FIELDS:
            array = getattr(data, field)
            # Avoid creating context-array views for empty allocations.
            if 0 in array._shape:
                continue
            array.to_nplike()[...] = 0.0
        self._profile_data.counts[...] = 0.0

    def _reset_touched_records(self):
        """
        Mark all records in the current frame as not touched.
        """
        self.touched_records.value[...] = 0

    def _num_touched_records(self):
        """
        Number of records to write, inferred from touched-record flags.
        """
        touched = np.nonzero(_to_nparray(self.touched_records.value))[0]
        if len(touched) > 0:
            return int(touched[-1]) + 1

        # Fallback for stale prebuilt kernels that do not yet set
        # touched_records. Regenerated/JIT kernels use the explicit flags above.
        weights = self._moments_at_level(self.default_level)['num_particles']
        if weights.ndim == 1:
            nonzero_records = np.nonzero(weights != 0)[0]
        else:
            axes = tuple(range(1, weights.ndim))
            nonzero_records = np.nonzero(np.any(weights != 0, axis=axes))[0]
        if len(nonzero_records) == 0:
            return 0
        return int(nonzero_records[-1]) + 1

    def _longitudinal_centers(self, *, line_length):
        """
        Return centers for the most detailed longitudinal grid.
        """
        if self.coasting:
            relative_turn_fraction = (
                (np.arange(int(self._num_slices)) + 0.5)
                / int(self._num_slices) - 0.5)
            return -relative_turn_fraction * float(line_length)
        if 'slice' in self.available_levels:
            return self.zeta_centers
        if 'bunch' in self.available_levels:
            return -self.selected_slots * float(self._bunch_spacing_zeta)
        return np.asarray(0.0)

    @staticmethod
    def _apply_selector(array, selector, axis):
        """
        Apply a scalar/list/slice selector to one array axis.
        """
        if isinstance(selector, slice):
            indices = [slice(None)] * array.ndim
            indices[axis] = selector
            return array[tuple(indices)]
        return np.take(array, np.atleast_1d(selector), axis=axis)


def _value_index(values, value, name):
    """
    Return the index of a scalar value in a range or one-dimensional array.
    """
    value = _as_int(value, name)
    if isinstance(values, range):
        # range.index resolves turns with integer arithmetic.
        try:
            return values.index(value)
        except ValueError:
            pass
    else:
        matches = np.nonzero(values == value)[0]
        if len(matches):
            return int(matches[0])
    raise ValueError(f'`{name}`={value} is not recorded')


def _value_indices(values, value, name):
    """
    Return indices for scalar or array-like physical selector values.
    """
    value_array = np.asarray(value)
    is_scalar = value_array.ndim == 0
    flat_values = value_array.reshape(-1)
    indices = np.array([
        _value_index(values, item, name) for item in flat_values],
        dtype=np.int64)
    return indices, is_scalar


def _as_int(value, name):
    """
    Convert a value to int while rejecting non-integral values.
    """
    value_as_int = int(value)
    if value_as_int != value:
        raise ValueError(f'`{name}` must be an integer')
    return value_as_int


def _expand_stats(stats):
    """
    Expand grouped public statistic aliases into scalar statistic names.
    """
    out = []
    for name in stats:
        out.extend(_STAT_ALIASES.get(name, (name,)))
    return tuple(out)


def _moments_for_stats(stats):
    """
    Return all moment names to allocate for the configured statistics.
    """
    # The total weight and weighted beta0*gamma0 are always recorded.
    moments = {'num_particles', 'sum_beta0_gamma0'}
    for name in stats:
        moments.update(_moments_for_stat(name))
    return tuple(sorted(moments))


def _moments_for_stat(name):
    """
    Return primitive moment names required by one public statistic.
    """
    if name == 'num_particles':
        return ('num_particles',)
    if name in _COVARIANCE_OPTICS_STATS:
        return _COVARIANCE_READOUT_MOMENTS
    if name.startswith('mean_'):
        coord = name[5:]
        _check_first_moment_coord(coord)
        return ('num_particles', coord)
    if name in _PARTICLE_PROPERTY_SUM_STATS:
        coord = name[4:]
        _check_first_moment_coord(coord)
        return (coord,)
    if name.startswith('sigma_'):
        coord = name[6:]
        return ('num_particles', coord, _moment_name(coord, coord))
    if name.startswith('cov_'):
        coord1, coord2 = _parse_coord_pair(name[4:])
        moment = _moment_name(coord1, coord2)
        if moment not in _SECOND_MOMENTS:
            raise ValueError(
                f'Unsupported covariance coordinate pair `{coord1}_'
                f'{coord2}`')
        return tuple(dict.fromkeys(('num_particles', coord1, coord2, moment)))
    if name.startswith('gemitt_') or name.startswith('nemitt_'):
        plane = name.split('_', 1)[1].removesuffix('_projected')
        if plane not in _PLANES:
            raise ValueError(f'Unknown emittance plane `{plane}`')
        if not name.endswith('_projected'):
            return _COVARIANCE_READOUT_MOMENTS
        coord, momentum = _PLANES[plane]
        moments = (
            'num_particles', coord, momentum,
            _moment_name(coord, coord),
            _moment_name(momentum, momentum),
            _moment_name(coord, momentum),
        )
        if name.startswith('nemitt_'):
            moments += ('sum_beta0_gamma0',)
        return moments
    raise ValueError(f'Unsupported statistic `{name}`')


def _check_coord(coord):
    """
    Validate a particle coordinate name.
    """
    if coord not in _COORDS:
        raise ValueError(f'Unknown coordinate `{coord}`')


def _check_first_moment_coord(coord):
    """
    Validate a particle quantity with a stored weighted sum.
    """
    if coord not in _FIRST_MOMENTS:
        raise ValueError(f'Unknown coordinate `{coord}`')


def _validate_particle_id_range(particle_id_range):
    """
    Return normalized particle-id filter bounds.
    """
    if particle_id_range is None:
        return -1, -1
    try:
        num_bounds = len(particle_id_range)
    except TypeError as exc:
        raise ValueError(
            '`particle_id_range` must contain two integer bounds') from exc
    if num_bounds != 2:
        raise ValueError(
            '`particle_id_range` must contain two integer bounds')
    start = _as_int(particle_id_range[0], 'particle_id_range[0]')
    stop = _as_int(particle_id_range[1], 'particle_id_range[1]')
    if start < 0:
        raise ValueError('`particle_id_range[0]` must be non-negative')
    if stop <= start:
        raise ValueError(
            '`particle_id_range[1]` must be larger than '
            '`particle_id_range[0]`')
    return start, stop


def _validate_profiles(profiles):
    """
    Validate profile configuration and return normalized metadata.
    """
    if profiles is None:
        return {}
    if not isinstance(profiles, dict):
        raise ValueError('`profiles` must be a dictionary')

    out = {}
    for coord, config in profiles.items():
        _check_coord(coord)
        if not isinstance(config, dict):
            raise ValueError(f'Profile `{coord}` must be configured by a dict')
        extra_keys = set(config) - {'range', 'num_bins'}
        if extra_keys:
            raise ValueError(
                f'Profile `{coord}` has unsupported keys: '
                f'{sorted(extra_keys)}')
        if 'range' not in config:
            raise ValueError(f'Profile `{coord}` is missing `range`')
        if 'num_bins' not in config:
            raise ValueError(f'Profile `{coord}` is missing `num_bins`')

        try:
            profile_range = tuple(float(vv) for vv in config['range'])
        except TypeError as exc:
            raise ValueError(
                f'Profile `{coord}` range must have two entries') from exc
        if len(profile_range) != 2:
            raise ValueError(
                f'Profile `{coord}` range must have two entries')
        num_bins = _as_int(config['num_bins'], f'profiles[{coord}].num_bins')
        if num_bins <= 0:
            raise ValueError(f'Profile `{coord}` num_bins must be positive')
        width = (profile_range[1] - profile_range[0]) / num_bins
        if not np.isfinite(width) or width <= 0:
            raise ValueError(
                f'Profile `{coord}` range must be increasing with a finite '
                'positive bin width')

        out[coord] = {
            'range': profile_range,
            'num_bins': num_bins,
        }
    return out


def _profile_coords_from_ids(coord_ids):
    """
    Return profile coordinate names from stored coordinate IDs.
    """
    return tuple(_COORDS[int(coord_id)] for coord_id in coord_ids)


def _parse_coord_pair(name):
    """
    Parse and validate a coordinate-pair name.
    """
    parts = name.split('_')
    if len(parts) != 2:
        raise ValueError(f'Invalid coordinate pair `{name}`')
    coord1, coord2 = parts
    _check_coord(coord1)
    _check_coord(coord2)
    return coord1, coord2


def _moment_name(coord1, coord2):
    """
    Return the canonical primitive second-moment name for two coordinates.
    """
    _check_coord(coord1)
    _check_coord(coord2)
    i1 = _COORDS.index(coord1)
    i2 = _COORDS.index(coord2)
    if i1 <= i2:
        return f'{coord1}_{coord2}'
    return f'{coord2}_{coord1}'


def _field_name_from_moment(name):
    """
    Return the record field name used to store a primitive moment.
    """
    if name in ('num_particles', 'sum_beta0_gamma0'):
        return name
    if name in _FIRST_MOMENTS or name in _SECOND_MOMENTS:
        return f'sum_{name}'
    raise ValueError(f'Unknown moment `{name}`')


def _to_nparray(array):
    """
    Convert context or xobjects arrays to a NumPy array.
    """
    if hasattr(array, 'to_nparray'):
        return array.to_nparray()
    if hasattr(array, 'get'):
        return array.get()
    return np.asarray(array)
