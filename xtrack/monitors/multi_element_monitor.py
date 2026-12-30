from __future__ import annotations

from typing import Sequence
from operator import index

from madng_tpsa import ffi, Descriptor, TpsaMap
import numpy as np

import xtrack as xt
import xobjects as xo
from xtrack.tpsa.particles import COORDS

# A monomial is the per-variable orders, a tuple once parsed. A request is
# several of them, or the ones wanted per output coordinate.
Monomial = Sequence[int]
MonomialRequest = (list[Monomial] | np.ndarray
                   | dict[str, Monomial | list[Monomial]])


def _parse_monomials(monomials: MonomialRequest,
                     descriptor: Descriptor, order: int | None = None) -> list[tuple]:
    """Expand the requested monomials into a list of tuples.

    Each requested coefficient becomes one recording `(coord, monomial,
    coefficient_index)`, where `coefficient_index` describes the flat index of the
    coefficient in the descriptor. C reads it with `mad_tpsa_geti`.
    `monomials` is several monomials, recorded for all six output coordinates,
    or a `{coord: monomial}` / `{coord: monomials}` mapping.
    """
    if descriptor is None:
        raise ValueError("A TPSA descriptor is required to record coefficients")
    if isinstance(monomials, dict):
        requested = list(monomials.items())
    else:
        requested = [(coord, monomials) for coord in COORDS]

    # list of (coord, monomial, coefficient_index) tuples
    recordings = []
    seen = set()
    index_cache = {}
    for coord, coord_monomials in requested:
        if coord not in COORDS:
            raise ValueError(
                f'{coord!r} is not an output coordinate, expected one '
                f'of {list(COORDS)}')
        rows = np.asarray(coord_monomials)
        rows = rows.reshape(1, -1) if rows.ndim == 1 else rows
        if rows.ndim != 2 or rows.shape[0] == 0:
            raise ValueError("Expected a non-empty sequence of monomials")
        if rows.shape[1] != descriptor.monomial_length:
            raise ValueError(
                f'Invalid monomial {tuple(rows[0].tolist())}: expected length '
                f'{descriptor.monomial_length} (6 vars + '
                f'{descriptor.num_params} params)')
        if rows.dtype.kind not in "iu" or np.any(rows < 0):
            raise ValueError("Monomial exponents must be non-negative integers")
        if order is not None and np.any(rows.sum(axis=1) > order):
            raise ValueError("Monomial beyond the order of the tracked map")
        key = tuple(map(tuple, rows.tolist()))
        if key not in index_cache:
            index_cache[key] = descriptor.monomial_index(rows).tolist()
        for monomial, index in zip(key, index_cache[key], strict=True):
            if (coord, monomial) in seen:
                raise ValueError(
                    f'Monomial {monomial} requested twice for {coord!r}')
            seen.add((coord, monomial))
            recordings.append((coord, monomial, index))
    if not recordings:
        raise ValueError('No monomials to record')
    return recordings


class MultiElementMonitor(xt.BeamElement):
    _xofields = {
        'start_at_turn': xo.Int64,
        'stop_at_turn': xo.Int64,
        'part_id_start': xo.Int64,
        'part_id_end': xo.Int64,
        'at_element_mapping': xo.Int64[:],
        'data': xo.Float64[:, :, :, :], # turns, particles, coordinate, location
        # Addresses of the tpsa_t the full maps are copied into, empty in
        # scalar tracking. Kept alive by `_map_series`.
        'tpsa_addresses': xo.UInt64[:, :, :], # turns, location, coordinate
        # Selected map coefficients instead of full maps, one slot per
        # recorded (coord, monomial) pair.
        'monomial_indices': xo.Int64[:],  # descriptor coefficient index per slot
        'run_lengths': xo.Int64[:],       # consecutive native indices per run
        'coord_indices': xo.Int64[:],     # output coordinate index per slot
        'coefficients': xo.Float64[:, :, :], # turns, location, slot
        'record_pzeta': xo.Int64,  # guard for 8+-coordinate data buffers
        'record_beta0': xo.Int64,  # local reference beta0 for TPSA optics
    }

    behaves_like_drift = True
    has_backtrack = True
    allow_loss_refinement = True

    _extra_c_sources = [
        '#include "xtrack/monitors/multi_element_monitor.h"',
    ]

    # Preserve legacy scalar-monitor coordinates and add canonical pzeta at 7.
    _data_coord_name_to_index = {'x': 0, 'px': 1, 'y': 2, 'py': 3,
                                 'zeta': 4, 'delta': 5, 's': 6,
                                 'pzeta': 7, 'beta0': 8}
    _tpsa_coord_name_to_index = {
        name: ii for ii, name in enumerate(COORDS)
    }

    def __init__(self, start_at_turn, stop_at_turn,
                 part_id_start, part_id_end,
                 at_element_mapping,
                 data,
                 obs_names,
                 tpsa_addresses=(0, 0, 0),
                 monomials: MonomialRequest | None = None,
                 descriptor: Descriptor | None = None,
                 truncation_order: int | None = None,
                 **kwargs):
        """Records coordinates at the observed locations, as well as
        the TPSA maps when tracking TPSAs.

        `tpsa_addresses` are where the full maps are copied, see
        `build_tpsa_addresses`. Give `monomials` and the TPSA `descriptor`
        instead to record only selected map coefficients, read back with
        `coefficient`. The two are exclusive, `monomials` allocates no series.
        """

        if descriptor is not None and truncation_order is None:
            truncation_order = descriptor.order
        recordings = ([] if monomials is None
                       else _parse_monomials(monomials, descriptor, truncation_order))
        if recordings and np.prod(tpsa_addresses if isinstance(tpsa_addresses, tuple)
                                  else tpsa_addresses.shape):
            raise ValueError("Full maps and selected coefficients are mutually exclusive")
        # Preserve public slot order. Only merge slots that are already
        # consecutive in memory and in the same native series.
        runs = []
        for coord, _, index in recordings:
            if runs and runs[-1][0] == coord and runs[-1][1] + runs[-1][2] == index:
                runs[-1][2] += 1
            else:
                runs.append([coord, index, 1])
        run_lengths = np.zeros(len(recordings), dtype=np.int64)
        slot = 0
        for _, _, length in runs:
            run_lengths[slot] = length
            slot += length
        ncoords = data[2] if isinstance(data, tuple) else data.shape[2]
        if ncoords not in (7, 8, 9):
            raise ValueError("MultiElementMonitor data needs 7, 8, or 9 coordinates")
        num_turns = stop_at_turn - start_at_turn
        super().__init__(start_at_turn=start_at_turn,
                         stop_at_turn=stop_at_turn,
                         part_id_start=part_id_start,
                         part_id_end=part_id_end,
                         at_element_mapping=at_element_mapping,
                         data=data,
                         tpsa_addresses=tpsa_addresses,
                         record_pzeta=int(ncoords >= 8),
                         record_beta0=int(ncoords == 9),
                         monomial_indices=np.array(
                             [index for _, _, index in recordings], dtype=np.int64),
                         run_lengths=run_lengths,
                         coord_indices=np.array(
                             [self._tpsa_coord_name_to_index[coord]
                              for coord, _, _ in recordings], dtype=np.int64),
                         coefficients=(num_turns, len(obs_names), len(recordings)),
                         **kwargs)
        self.obs_names = obs_names
        self._descriptor = descriptor
        self._truncation_order = truncation_order
        self._map_wrappers = {}
        self._optics_slot_plans = {}
        self._name_to_index = {
            name: idx for idx, name in enumerate(self.obs_names)
        }
        self._map_series = None  # filled by a ParticlesTpsa track

        # `(coord, monomial)` per slot, and the reverse lookup
        self.recorded_monomials = None if monomials is None else [
            (coord, monomial) for coord, monomial, _ in recordings]
        self._slot_index = {
            (coord, monomial): slot
            for slot, (coord, monomial, _) in enumerate(recordings)}

    def __len__(self):
        return len(self.obs_names)

    def _obs_index(self, obs_name):
        if isinstance(obs_name, str):
            try:
                return self._name_to_index[obs_name]
            except KeyError:
                raise KeyError(f'{obs_name!r} is not a recorded location') from None
        obs_index = index(obs_name)
        if not -len(self) <= obs_index < len(self):
            raise IndexError("Observation index out of range")
        return obs_index % len(self)

    def _turn_index(self, turn):
        """Array index of an absolute turn number."""
        if not self.start_at_turn <= turn < self.stop_at_turn:
            raise IndexError(
                f'turn {turn} not recorded, this monitor covers turns '
                f'[{self.start_at_turn}, {self.stop_at_turn})')
        return turn - self.start_at_turn

    def coefficient(self, coord: str | int, monomial: Monomial,
                    obs_name: str | int | None = None, turn: int | None = None):
        """Recorded coefficient of `monomial` in the `coord` series.

        Axes `(turns, locations)`, each dropped when `turn` or `obs_name` selects
        one. `turn` is an absolute turn number.
        """
        if self.recorded_monomials is None:
            raise AttributeError(
                'No coefficients recorded, this monitor holds full TPSA maps')
        if not isinstance(coord, str):
            coord = COORDS[coord]
        monomial = tuple(index(order) for order in monomial)
        try:
            slot = self._slot_index[coord, monomial]
        except KeyError:
            raise KeyError(f'Monomial {monomial} was not recorded '
                           f'for {coord!r}') from None

        turn_index = slice(None) if turn is None else self._turn_index(turn)
        obs_index = slice(None) if obs_name is None else self._obs_index(obs_name)
        return np.asarray(self.coefficients)[turn_index, obs_index, slot]

    def _recorded_maps(self, turn=None):
        if self._map_series is None:
            raise AttributeError(
                'No TPSA maps recorded, this monitor only holds doubles')
        if turn is None:
            turn = self.start_at_turn
        return self._map_series[self._turn_index(turn)]

    def map_at(self, obs_name, turn=None):
        """The full TPSA map recorded at a location, sharing the series."""
        maps = self._recorded_maps(turn)
        key = (self._turn_index(self.start_at_turn if turn is None else turn),
               self._obs_index(obs_name))
        if key not in self._map_wrappers:
            self._map_wrappers[key] = TpsaMap(maps[key[1]], copy=False)
        return self._map_wrappers[key]

    def coefficient_block(self, coord, monomials, obs_name, turn=None):
        """Independent array of requested coefficients at one location and turn."""
        if self.recorded_monomials is None:
            raise AttributeError("No selected coefficients recorded")
        if not isinstance(coord, str):
            coord = COORDS[coord]
        slots = [self._slot_index[coord, tuple(index(order) for order in mono)]
                 for mono in monomials]
        turn = self.start_at_turn if turn is None else turn
        return np.asarray(self.coefficients)[
            self._turn_index(turn), self._obs_index(obs_name), slots]

    def optics_at(self, obs_name, turn=None, *, quantities=None):
        """Twiss observables of a recorded map, with the beta0 recorded there."""
        from xtrack.tpsa.optics import TpsaOptics
        if not self.record_beta0:
            raise AttributeError("No beta0 recorded for TPSA optics")
        beta0 = float(np.asarray(self.get(
            'beta0', obs_name, turn=self.start_at_turn if turn is None else turn)).reshape(-1)[0])
        if self.recorded_monomials is None:
            return TpsaOptics(self.map_at(obs_name, turn=turn), beta0=beta0,
                              quantities=quantities)
        from xtrack.tpsa.optics import _optics_entries
        names = TpsaOptics._NAMES if quantities is None else tuple(quantities)
        descriptor = self._descriptor
        nv, np_ = descriptor.num_vars, descriptor.num_params
        if names not in self._optics_slot_plans:
            eye = np.eye(nv + np_, dtype=int)
            entries = _optics_entries(names)
            linear = {(i, j): self._slot_index[COORDS[i], tuple(eye[j])]
                      for i, j in entries}
            mixed_slots = {}
            if np_ and self._truncation_order >= 2:
                mixed_slots = {
                    (i, j): [self._slot_index[COORDS[i], tuple(row)]
                             for row in eye[nv:] + eye[j]]
                    for i, j in entries
                }
            dispersion = any(n in ("dx", "dpx", "dy", "dpy") for n in names)
            pzeta_slots = ([self._slot_index["pzeta", tuple(row)]
                            for row in eye[nv:]] if dispersion else [])
            self._optics_slot_plans[names] = linear, mixed_slots, dispersion, pzeta_slots
        linear, mixed_slots, dispersion, pzeta_slots = self._optics_slot_plans[names]
        turn = self.start_at_turn if turn is None else turn
        values = np.asarray(self.coefficients)[self._turn_index(turn),
                                               self._obs_index(obs_name)]
        jacobian = np.zeros((nv, nv))
        for (i, j), slot in linear.items():
            jacobian[i, j] = values[slot]
        mixed = {key: values[slots] for key, slots in mixed_slots.items()}
        pzeta = (float(np.asarray(self.get("pzeta", obs_name, turn=turn)).reshape(-1)[0])
                 if dispersion else 0.)
        pzeta_grad = values[pzeta_slots] if dispersion else np.zeros(np_)
        return TpsaOptics.from_coefficients(
            jacobian, mixed, pzeta, pzeta_grad, beta0, descriptor.param_names,
            self._truncation_order, names)

    def map_jacobian(self, turn=None):
        """Recorded transfer matrices, one per location, `(num_locations, 6, 6)`."""
        return np.array([[series.grad() for series in location]
                         for location in self._recorded_maps(turn)])

    def __repr__(self):
        obs_names_print = (self.obs_names if len(self.obs_names) < 5
                           else list(self.obs_names[:5]) + ['...'])
        obs_names_str = ', '.join(obs_names_print)
        if self.recorded_monomials is None:
            recorded = ''
        else:
            recorded = f', monomials={len(self.recorded_monomials)}'
        return (f'MultiElementMonitor('
                f'obs_names=[{obs_names_str}]{recorded})')

    @staticmethod
    def build_tpsa_addresses(descriptor: Descriptor,
                             num_locations: int, num_turns: int,
                             truncation_order: int | None = None):
        """Preallocated series for the full TPSA maps, and the addresses C writes to.

        ``data`` holds doubles, so a map passing through leaves only its constant part
        behind. These series take the whole polynomial instead (``mad_tpsa_copy`` in the
        C loop), so one pass yields a complete map at every location.

        Returns ``(series, addresses)`` with ``series[turn][location][coordinate]``.
        ``addresses`` are raw ``tpsa_t*``, so the series have to outlive the track.
        """
        series = [
            [[descriptor.zero(order=truncation_order) for _ in COORDS] for _ in range(num_locations)]
            for _ in range(num_turns)
        ]
        addresses = np.array(
            [
                int(ffi.cast("uintptr_t", one_series.ptr))
                for turn in series
                for location in turn
                for one_series in location
            ],
            dtype=np.uint64,
        ).reshape(num_turns, num_locations, len(COORDS))
        return series, addresses

    def get(self, coordinate, obs_name=None, particle_id=None, turn=None):
        coord_index = self._data_coord_name_to_index[coordinate]
        if coord_index >= self.data.shape[2]:
            raise KeyError(f"Coordinate {coordinate!r} not recorded in this monitor")

        if obs_name is None:
            obs_index = slice(None)
        else:
            obs_index = self._obs_index(obs_name)

        if particle_id is not None:
            if not self.part_id_start <= particle_id < self.part_id_end:
                raise IndexError("Particle ID is outside the recorded range")
            particle_index = particle_id - self.part_id_start
        else:
            particle_index = slice(None)

        if turn is not None:
            turn_index = self._turn_index(turn)
        else:
            turn_index = slice(None)

        return self.data[turn_index, particle_index, coord_index, obs_index]
