import numpy as np
from scipy.constants import c as clight
import xobjects as xo

from .base_element import BeamElement

COAST_STATE_RANGE_START= 1000000
DEFAULT_FRAME_RELATIVE_LENGTH = 0.9

class SyncTime(BeamElement):

    _xofields = {
        "id": xo.Int64,
        "frame_relative_length": xo.Float64,
        "circumference": xo.Float64,
        "at_start": xo.Int64,
        "at_end": xo.Int64,
    }

    iscollective = True
    # Use our Python track() below instead of generating C tracking kernels.
    allow_track = False
    allow_rot_and_shift = False
    _controller = None

    def __init__(self, circumference, id, frame_relative_length=None,
                 at_start=False, at_end=False, **kwargs):

        if frame_relative_length is None:
            frame_relative_length = DEFAULT_FRAME_RELATIVE_LENGTH
        assert id > COAST_STATE_RANGE_START
        
        super().__init__(
            circumference=circumference,
            id=id,
            frame_relative_length=frame_relative_length,
            at_start=int(at_start),
            at_end=int(at_end),
            **kwargs,
        )

    def copy(self, **kwargs):
        out = super().copy(**kwargs)
        out._controller = None  # The copied line binds its own controller.
        return out

    def track(self, particles):
        if self._controller is None:
            raise ValueError('SyncTime must be attached to a line with a built tracker')
        if self.at_start:
            self._controller.start_turn(particles)
        lower, upper = self._controller.windows[self.id]
        particles.state[particles.state == -self.id] = 1
        particles.reorganize()
        active = particles.state > 0
        # Compare local offsets, not large absolute times.
        arrival = (particles.s - particles.zeta) / (particles.beta0 * clight)
        # Allow roundoff at a shared boundary (e.g. s=C and next frame s=0).
        tol = 32 * np.finfo(float).eps * max(
            abs(lower), abs(upper), particles.t_sim)
        if (active & (arrival < lower - tol)).any():
            raise ValueError('Some particles move faster than the time window')
        particles.state[active & (arrival >= upper)] = -self.id
        if self.at_end:
            # All waiting particles are now known, including those paused here.
            # Shift them before the tracker advances the shared frame clock.
            self._controller.shift_waiting_particles(particles)


def install_sync_time_at_collective_elements(
        line, frame_relative_length=None, with_progress=True, *,
        at_element_names=()):
    """Install time-window boundaries at the ends of the line and at elements.

    Synchronize before collective elements, RF cavities (including their thin
    and thick RF-bearing slices), and any specified ``at_element_names``.
    The common clock is ``Particles.time_s``; ``num_turns``
    counts frames, while each particle's ``at_turn`` counts revolutions.
    Enable ``line.enable_time_dependent_vars`` to drive ramp/RF expressions
    with this clock.

    ``frame_relative_length`` is the fraction of a reference revolution per
    frame (default 0.9). It must make the window faster than all particles.
    During an EnergyProgram, boundaries follow its reference-turn/time map,
    keeping adjacent windows contiguous even as their durations change.
    Frame-clock tracking currently requires complete frames (no partial-line
    tracking). Install after constructing/slicing the lattice.
    """

    line._frozen_check()
    if any(isinstance(ee, SyncTime) for ee in line._elements):
        raise ValueError('SyncTime elements are already installed')
    at_element_names = set(at_element_names)
    missing = at_element_names - set(line.element_names)
    if missing:
        raise ValueError(f'Unknown synchronization elements: {sorted(missing)}')

    circumference = line.get_length()

    ltab = line.get_table()
    selected = ltab.iscollective | np.isin(ltab.name, list(at_element_names))
    selected |= np.isin(ltab.element_type, ['Cavity', 'CrabCavity',
                                          'ThickSliceCavity', 'ThinSliceCavity',
                                          'ThickSliceCrabCavity', 'ThinSliceCrabCavity',
                                          'MagnetOverlappedCavity', 'FieldExpansionCavity',
                                          'ThickSliceMagnetOverlappedCavity',
                                          'ThinSliceMagnetOverlappedCavity',
                                          'ThickSliceFieldExpansionCavity'])
    tab_collective = ltab.rows[selected]

    env = line.env
    places = []

    env.elements["synctime_start"] = SyncTime(circumference=circumference,
        frame_relative_length=frame_relative_length,
        id=COAST_STATE_RANGE_START + len(tab_collective)+1,
        at_start=True,
    )
    places.append(env.place('synctime_start', at=f'{ltab.name[0]}@start'))

    for ii, nn in enumerate(tab_collective.name):
        name = f"synctime_{ii}"
        env.elements[name] = SyncTime(
            circumference=circumference,
            frame_relative_length=frame_relative_length,
            id=COAST_STATE_RANGE_START + ii + 1,
        )
        places.append(env.place(name, at=f'{nn}@start'))

    env.elements["synctime_end"] = SyncTime(circumference=circumference,
        frame_relative_length=frame_relative_length,
        id=COAST_STATE_RANGE_START + len(tab_collective)+2,
        at_end=True,
    )
    assert ltab.name[-1] == '_end_point'
    places.append(env.place('synctime_end', at=f'{ltab.name[-2]}@end'))

    line.insert(places, with_progress=with_progress)


def prepare_particles_for_sync_time(particles, line):
    """Kept for compatibility; SyncTime now handles initial waiting automatically."""
    pass


class _SyncTimeController:
    """Frame geometry/controller; persistent clock state lives on Particles."""

    def __init__(self, line, tracker_data):
        self.line = line
        # The cached table retains the original element types, whereas the
        # kernel's element list replaces collective elements with drifts.
        table = tracker_data._line_table
        indices = np.flatnonzero(table.element_type[:-1] == 'SyncTime')
        self.elements = [(line._element_dict[line.element_names[ii]], table.s[ii])
                         for ii in indices]
        if (len(self.elements) < 2
                or indices[0] != 0
                or not self.elements[0][0].at_start
                or indices[-1] != len(line.element_names) - 1
                or not self.elements[-1][0].at_end):
            raise ValueError('Frame-clock SyncTime must bracket the complete line')
        if (any(ee.at_start for ee, _ in self.elements[1:])
                or any(ee.at_end for ee, _ in self.elements[:-1])):
            raise ValueError('Only the first SyncTime can have at_start=True, '
                             'and only the last can have at_end=True')
        self.circumference = tracker_data.line_length
        self.fraction = self.elements[0][0].frame_relative_length
        if not 0 < self.fraction <= 1:
            raise ValueError('frame_relative_length must be in (0, 1]')
        self.ids = [ee.id for ee, _ in self.elements]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError('SyncTime ids must be unique')
        if any(ee.frame_relative_length != self.fraction
               or ee.circumference != self.circumference
               for ee, _ in self.elements):
            raise ValueError('SyncTime elements must use the same frame geometry')
        # Each SyncTime instance belongs to one line's controller. Rebuilding
        # that line replaces the binding; line/element copies start unbound.
        for ee, _ in self.elements:
            if (ee._controller is not None and ee._controller.line is not line
                    and ee._controller.line._has_valid_tracker()):
                raise ValueError('SyncTime elements cannot be shared by active trackers; '
                                 'copy the elements or discard the other tracker first')
        for ee, _ in self.elements:
            ee._controller = self

    def surviving_mask(self, particles):
        mask = particles.state > 0
        for id_ in self.ids:
            mask |= particles.state == -id_
        return mask

    def start_turn(self, particles):
        if isinstance(particles._context, xo.ContextPyopencl):
            raise ValueError('SyncTime does not work with ContextPyopencl')
        if particles.lost_particles_are_hidden:
            raise ValueError('SyncTime needs access to waiting particles; unhide them first')

        time = particles.time_s
        program = self.line.energy_program
        if program is None or not self.line.enable_time_dependent_vars:
            beta0 = particles._xobject.beta0[0]
            period = self.circumference / (beta0 * clight)
            def time_at_offset(offset):
                return offset * period
        else:
            turn = particles.reference_turns
            def time_at_offset(offset):
                return ((program.get_t_s_at_turn(turn + offset) - time)
                        - particles.time_s_error)

        # At position s, frame edges are separated by fraction reference turns.
        # Using the SAME time map for both edges ensures exact adjacency in
        # successive frames and across s=C -> s=0 during an accelerating ramp.
        boundaries = [(ee,
                       time_at_offset(self.fraction * (ss / self.circumference - .5)),
                       time_at_offset(self.fraction * (ss / self.circumference + .5)))
                      for ee, ss in self.elements]
        particles.t_sim = time_at_offset(self.fraction)
        self.windows = {ee.id: (lower, upper)
                        for ee, lower, upper in boundaries}

    def shift_waiting_particles(self, particles):
        # Paused particles do not execute the kernel's end-turn actions and
        # keep their s. Compensate only for the common clock advance here;
        # active particles receive the clock and s-reset corrections in C.
        mask = self.surviving_mask(particles) & (particles.state < 0)
        particles.zeta[mask] += particles.beta0[mask] * clight * particles.t_sim
