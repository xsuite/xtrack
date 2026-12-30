"""ActionTpsaTrack: a native-GTPSA match action (sibling of ActionTwissMadngTPSA).

One parametric ``line.track`` per merit evaluation yields both the target values and the
analytic Jacobian d(target)/d(knob), read off the tracked map's optics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence
if TYPE_CHECKING:
    from madng_tpsa._typing import Scalar

import numpy as np

from madng_tpsa import Descriptor, lib
import xtrack as xt

from .optics import TpsaOptics, _optics_entries
from .knobs import KnobParameters, _scalar_value
from .particles import ParticlesTpsa, COORDS
from ..match import Action, TargetRelPhaseAdvance
from ..twiss.twiss_init import _6d_w_matrix

# Optics quantities served by TpsaOptics, orbit quantities by the map's param_jacobian.
_OPTICS_QTYS = ("betx", "bety", "alfx", "alfy", "mux", "muy", "dx", "dpx", "dy", "dpy")
# Preserve the public delta target, but keep pzeta as the canonical map component.
_ORBIT_QTYS = (*COORDS, "delta")
_PHASE_QTYS = ("mux", "muy")


class ActionTpsaTrack(Action):
    """Match action for the GTPSA backend.

    ``vary_names`` are held as parametric maps (``KnobParameters``). The dependencies are
    resolved by propagating through xdeps into the element strengths. The map is tracked once through
    the range, recording only the coefficients needed by the targets.
    Values come from ``TpsaOptics``, from which the Jacobian is read.
    This propagates a fixed initial orbit and W-matrix from the reference Twiss
    solution, not a new periodic closed orbit or periodic W-matrix at each
    knob value. The Jacobian differentiates this fixed-initial-condition problem.

    ``affine=True`` is an explicit opt-in: all driven strengths must be affine
    in the varied knobs, with fixed coefficients throughout the match.

    Optics targets and phase-advance targets are both supported.
    Caveat for the phase-advances: the map Jacobian yields only the fractional betatron phase (``atan2``).
    The continuous phase advance is recovered by unwrapping against the reference twiss ``init``, which is
    exact whenever the phase stays within half a unit of the reference.
    Whenever this is not the case, the offset is an integer.
    The knob gradient is exact regardless (the integer offset is knob-independent).

    The element fields hold TPSA handles for the whole match. Call ``teardown()`` to put
    plain doubles back.

    The matching line must initially contain no independently TPSA-enabled
    elements; the knob manager otherwise cannot safely restore their state.
    """

    def __init__(self, line, vary_names, targets=(), tw_kwargs=None, truncation_order=2,
                 *, affine=False, **kwargs):
        self.line = line
        self.vary_names = list(vary_names)
        self.targets = list(targets)
        self.truncation_order = truncation_order
        self.affine = bool(affine)
        self._seeds = {}
        self._working_maps = {}
        self._seed_phases = {}
        self._monitors = {}
        self._monitor_requests = {}
        self._param_monomials = {}
        # The value-only map carries no parameters and can be one order less
        # as derivatives are not required.
        self.plain_order = max(1, truncation_order - 1)
        self.tw_kwargs = dict(tw_kwargs or {})
        self.tw_kwargs.update(kwargs)
        self.optics_target_locations = None   # all observed locations (ordered, unique)
        self._col_names = None                # result-table columns to fill
        self._target_meta = None              # per-target ('located'|'phase', ...)
        self._already_prepared = False
        self._init = None
        self._seed_name = None
        self._knobs = None
        self._monitor = None
        self._last_res = None
        # A merit evaluation only needs the values,
        # knob columns are needed at Jacobian points. The solver says which through the _build_parametric flag.
        self._build_parametric = True
        self._last_parametric = None
        self._plain_descriptor = None

    def set_build_parametric(self, flag):
        """Solver hint: parametric map (Jacobian point) or value-only (line search)."""
        self._build_parametric = bool(flag)

    def prepare(self, force=False):
        if self._already_prepared and force:
            self.teardown()
        if self._already_prepared:
            return

        init = self.tw_kwargs.get("init", None)
        if init is None:
            tw_kw = {k: v for k, v in self.tw_kwargs.items() if k != "init"}
            init = self.line.twiss(**tw_kw)
        self._init = init
        self._seed_name = self.tw_kwargs.get("start", None) or init.name[0]

        # Classify targets, collect observed locations + result columns.
        locs, cols, meta = [], set(), []

        def add_loc(loc):
            if loc not in locs:
                locs.append(loc)

        for target in self.targets:
            if isinstance(target, TargetRelPhaseAdvance):
                var = target.var
                if var not in _PHASE_QTYS:
                    raise ValueError(f"phase-advance quantity {var!r} not supported")
                start = self._seed_name if target.start == "__ele_start__" else target.start
                end = (self.tw_kwargs.get("end") or init.name[-1]) \
                    if target.end == "__ele_stop__" else target.end
                add_loc(start)
                add_loc(end)
                cols.add(var)
                meta.append(("phase", var, start, end))
            elif isinstance(target.tar, tuple):
                qty, loc = target.tar
                if qty not in _OPTICS_QTYS and qty not in _ORBIT_QTYS:
                    raise ValueError(f"target quantity {qty!r} not supported")
                add_loc(loc)
                cols.add(qty)
                meta.append(("located", qty, loc))
            else:
                raise NotImplementedError(f"unsupported target {target!r}")

        # Phase unwrapping uses an explicit seed normalising matrix, not a
        # potentially remapped monitor sample at the end of a turn.
        self.optics_target_locations = locs
        self._col_names = cols
        self._target_meta = meta

        # Track right up to the requested end. The final map is available
        # directly from the tracked particle, so do NOT observe an endpoint
        # by running one extra element or replacing it with names[-1].
        names = list(self.line.element_names)
        end = self.tw_kwargs.get("end")
        self._start_idx = names.index(self._seed_name)
        self._end_idx = names.index(end) if end is not None else len(names)
        self._wrap = self._end_idx <= self._start_idx
        self._track_stop = end
        self._full_ring = end is None and self.tw_kwargs.get("start") is None
        self._final_loc = end if end is not None else (
            self._seed_name if self._full_ring else None)
        self._obs_turn = {}
        for loc in self.optics_target_locations:
            idx = names.index(loc)
            self._obs_turn[loc] = int(self._wrap and idx < self._start_idx)

        # One descriptor for the whole match: the line variables, the element fields the
        # expressions reach, the tracked map and the recorded maps all live in it.
        # Parameter k+1 is vary_names[k], which is what makes TpsaOptics.gradient() come
        # out in vary order.
        self._descriptor = Descriptor(
            var_names=COORDS,
            order=self.truncation_order,
            param_names=list(self.vary_names),
            param_order=1
        )
        # The value-only map carries no parameters and only plain_order, which is what
        # makes it cheap.
        self._plain_descriptor = Descriptor(
            var_names=COORDS,
            order=self.plain_order
        )
        self._knobs = KnobParameters(self.line, self._descriptor, affine=self.affine)
        self._already_prepared = True

    def teardown(self):
        """Put plain doubles back in the line variables and the fields they drive."""
        if self._knobs is not None:
            self._knobs.teardown()
            self._knobs = None
        self._seeds.clear()
        self._working_maps.clear()
        self._seed_phases.clear()
        self._monitors.clear()
        self._monitor_requests.clear()
        self._param_monomials.clear()
        self._monitor = None
        self._last_res = None
        self._last_parametric = None
        self._already_prepared = False

    def cleanup(self):
        """Drop the kept knob series, called by ``OptimizeLine.solve`` at the end."""
        self.teardown()

    def _seed_map(self, parametric=True):
        """Seed the actual canonical W matrix, including linear coupling."""
        init = self._init
        pref = self.line.particle_ref

        def at(qty):
            return float(init[qty, self._seed_name])

        m = ParticlesTpsa(
            truncation_order=self.truncation_order if parametric else self.plain_order,
            descriptor=self._descriptor if parametric else self._plain_descriptor,
            mass0=float(pref.mass0), q0=float(pref.q0), p0c=float(pref.p0c[0]),
            x=at("x"), px=at("px"), y=at("y"), py=at("py"),
            zeta=at("zeta"), pzeta=at("pzeta")
        )
        try:
            W = np.asarray(init["W_matrix", self._seed_name], dtype=float)
        except (KeyError, AttributeError):
            # Older Twiss results may not carry W. The fallback is explicitly
            # uncoupled and scaled from delta-dispersion to canonical pzeta.
            W = _6d_w_matrix(
                at("betx"), at("bety"), at("alfx"), at("alfy"), 1.0,
                at("dx"), at("dpx"), at("dy"), at("dpy"),
            )
            W[:4, 5] *= (1 + m.pzeta.const_part * m.beta0**2) / (1 + m.delta.const_part)
        set_jacobian(m, W)
        return m

    def _reset_seed_map(self, parametric):
        """Restore every native polynomial and scalar field of the reusable map."""
        if parametric not in self._seeds:
            seed = self._seed_map(parametric)
            self._seeds[parametric] = seed
            self._working_maps[parametric] = seed.copy()
        seed = self._seeds[parametric]
        m = self._working_maps[parametric]
        for source, target in zip(seed.components, m.components, strict=True):
            lib.mad_tpsa_copy(source.ptr, target.ptr)
        for name, source in seed._extra_coords.items():
            lib.mad_tpsa_copy(source.ptr, m._extra_coords[name].ptr)
        pointer_fields = set(COORDS) | set(seed._extra_coords)
        for name in seed._fields:
            if name not in pointer_fields:
                setattr(m._xobject, name, getattr(seed._xobject, name))
        return m

    def _monitor_request(self, descriptor):
        """Only the first-order and mixed coefficients needed by the result table."""
        if descriptor not in self._monitor_requests:
            nv, np_ = descriptor.num_vars, descriptor.num_params
            eye = np.eye(nv + np_, dtype=int)
            requested = {}
            def add(i, rows):
                requested.setdefault(COORDS[i], set()).update(map(tuple, rows))
            names = self._col_names & set(_OPTICS_QTYS)
            for i, j in _optics_entries(names):
                add(i, [eye[j]])
                if np_ and self.truncation_order >= 2:
                    add(i, eye[nv:] + eye[j])
            for qty in self._col_names & set(_ORBIT_QTYS):
                if np_:
                    add(COORDS.index("pzeta" if qty == "delta" else qty), eye[nv:])
            if np_ and names & {"dx", "dpx", "dy", "dpy"}:
                add(5, eye[nv:])
            # Orbit-only, value-only tracking needs just the monitor's scalar
            # buffer. A single constant slot opts out of full-map recording.
            if not requested:
                requested["x"] = {(0,) * (nv + np_)}
            result = {}
            for coord, rows in requested.items():
                rows = np.asarray(sorted(rows), dtype=int)
                indices = descriptor.monomial_index(rows)
                result[coord] = rows[np.argsort(indices)]
            self._monitor_requests[descriptor] = result
            self._param_monomials[descriptor] = eye[nv:]
        return self._monitor_requests[descriptor]

    def run(self):
        if not self._already_prepared:
            self.prepare()

        # Rewrite the driven fields every call: the optimizer also writes line.vars
        # directly (reload, clipping), so their current contents are unknown.
        # Parametric needs the knob parameters, value-only needs plain doubles.
        parametric = self._build_parametric
        values = [_scalar_value(self.line[n]) for n in self.vary_names]
        self._last_parametric = None
        self._last_res = None
        try:
            if parametric:
                self._knobs.apply(values)
            else:
                self._knobs.apply_doubles(values)
            m = self._reset_seed_map(parametric)
            phase_names = self._col_names & set(_PHASE_QTYS)
            if phase_names and not self._seed_phases:
                jacobian = m.linear_coefficients
                for name in phase_names:
                    i = 0 if name == "mux" else 2
                    self._seed_phases[name] = np.arctan2(
                        jacobian[i, i + 1], jacobian[i, i]) / (2 * np.pi)
            # The endpoint is returned by the tracked map. All other locations
            # are observed at their true element, not aliased to the last element.
            obs = [loc for loc in self.optics_target_locations
                   if loc != self._final_loc]
            monitor = self._monitors.get(parametric)
            monitor_kwargs = {}
            if obs:
                monitor_kwargs["multi_element_monitor_at"] = (
                    monitor if monitor is not None else obs)
                if monitor is None:
                    monitor_kwargs["monitor_monomials"] = self._monitor_request(m.descriptor)
            self.line.track(
                m,
                ele_start=self.tw_kwargs.get("start", 0),
                ele_stop=self._track_stop,
                **monitor_kwargs,
            )
            self._monitor = self.line.tracker.record_multi_element_last_track
            if self._monitor is not None:
                self._monitors[parametric] = self._monitor
            optics_names = self._col_names & set(_OPTICS_QTYS)
            orbit_names = self._col_names & set(_ORBIT_QTYS)
            orbit_coords = {"pzeta" if qty == "delta" else qty for qty in orbit_names}
            self._beta0 = {}
            self._optics = {}
            self._orbit_values = {}
            self._orbit_gradients = {}
            for loc in self.optics_target_locations:
                if loc == self._final_loc:
                    self._beta0[loc] = float(m.beta0)
                    self._orbit_values[loc] = {c: float(m[c].const_part)
                                               for c in orbit_coords}
                    if parametric:
                        self._orbit_gradients[loc] = {
                            c: m[c].linear_param_coefficients for c in orbit_coords}
                    if optics_names:
                        self._optics[loc] = TpsaOptics(
                            m, beta0=self._beta0[loc], quantities=optics_names)
                else:
                    turn = self._monitor.start_at_turn + self._obs_turn[loc]
                    def recorded(coord):
                        return float(np.asarray(self._monitor.get(
                            coord, loc, turn=turn)).reshape(-1)[0])
                    self._beta0[loc] = recorded("beta0")
                    self._orbit_values[loc] = {c: recorded(c) for c in orbit_coords}
                    if parametric:
                        self._orbit_gradients[loc] = {
                            c: self._monitor.coefficient_block(
                                c, self._param_monomials[m.descriptor], loc, turn)
                            for c in orbit_coords}
                    if optics_names:
                        self._optics[loc] = self._monitor.optics_at(
                            loc, turn=turn, quantities=optics_names)
            self._phase_cont = self._continuous_phases()

            # Result table: fill every requested column at every observed location.
            cols: dict[str, Any] = {"name": np.array(self.optics_target_locations, dtype=object)}
            for c in self._col_names:
                cols[c] = np.array([self._value(loc, c) for loc in self.optics_target_locations])
            res = xt.TwissTable(data=cols)
            # xdeps reads the line variables after every action evaluation.
            if parametric:
                self._knobs.apply_doubles(values)
        except Exception:
            # A failed affine setup can leave partially enabled elements or
            # float/parameter knobs mixed. Discard the cache and restore doubles.
            self._knobs._drop_parameters(values)
            self._knobs.teardown()
            raise
        self._last_parametric = parametric
        self._last_res = res
        return res

    def _continuous_phases(self):
        """mux/muy per observed location, unwrapped vs the reference twiss (phase from
        the seed). ``cont[var][loc]`` compares as ``cont[end] - cont[start]``."""
        cont = {}
        for var in (self._col_names & set(_PHASE_QTYS)):
            phi0 = self._seed_phases[var]
            mu_ref0 = float(self._init[var, self._seed_name])
            d = {}
            for loc in self.optics_target_locations:
                frac_adv = getattr(self._optics[loc], var) - phi0
                ref_adv = float(self._init[var, loc]) - mu_ref0
                d[loc] = frac_adv + round(ref_adv - frac_adv)
            cont[var] = d
        return cont

    def _value(self, loc, qty):
        if qty in _PHASE_QTYS:
            return self._phase_cont[qty][loc]
        if qty == 'delta':
            pzeta = self._orbit_values[loc]["pzeta"]
            beta0 = self._beta0[loc]
            return np.sqrt(1 + 2 * pzeta + beta0**2 * pzeta**2) - 1
        if qty in COORDS:
            return self._orbit_values[loc][qty]
        return getattr(self._optics[loc], qty)

    def acquire_jacobian(self):
        """(n_targets, n_vary) analytic d(target)/d(knob) from the last tracked map.
            If the last map was value-only, re-track to get a parametric one."""
        if not self._last_parametric:
            self._build_parametric = True    # last map was value-only: re-track
            self.run()
        jac = np.zeros((len(self.targets), len(self.vary_names)))
        for i, meta in enumerate(self._target_meta):
            if meta[0] == "phase":
                _, var, start, end = meta
                # The seed W-matrix is fixed during one match evaluation.
                start_grad = (np.zeros(len(self.vary_names)) if start == self._seed_name
                              else self._optics[start].gradient(var))
                jac[i, :] = self._optics[end].gradient(var) - start_grad
            else:
                _, qty, loc = meta
                if qty == 'delta':
                    pzeta = self._orbit_values[loc]["pzeta"]
                    beta0 = self._beta0[loc]
                    delta = self._value(loc, 'delta')
                    ddelta_dpzeta = (1 + beta0**2 * pzeta) / (1 + delta)
                    jac[i, :] = (ddelta_dpzeta *
                        self._orbit_gradients[loc]["pzeta"])
                elif qty in COORDS:
                    jac[i, :] = self._orbit_gradients[loc][qty]
                else:
                    jac[i, :] = self._optics[loc].gradient(qty)
        return jac


def set_jacobian(part: ParticlesTpsa, jacobian: Sequence[Sequence[Scalar]] | np.ndarray) -> None:
    """Replace all first-order coefficients for descriptor variables."""
    matrix = np.asarray(jacobian)
    expected_shape = (len(part), part.num_vars)
    if matrix.shape != expected_shape:
        err_mess = f'Jacobian must have shape {expected_shape}, got {matrix.shape}'
        raise ValueError(err_mess)
    if not part.is_complex and np.any(np.imag(matrix) != 0):
        err_mess = 'Cannot assign complex coefficients to a real map'
        raise TypeError(err_mess)
    part.linear_coefficients = matrix


def set_param_jacobian(part: ParticlesTpsa, jacobian: Sequence[Sequence[Scalar]] | np.ndarray) -> None:
    """Replace all first-order coefficients for descriptor parameters."""
    matrix = np.asarray(jacobian)
    expected_shape = (len(part), part.num_params)
    if matrix.shape != expected_shape:
        err_mess = f'Parameter Jacobian must have shape {expected_shape}, got {matrix.shape}'
        raise ValueError(err_mess)
    if not part.is_complex and np.any(np.imag(matrix) != 0):
        err_mess = 'Cannot assign complex coefficients to a real map'
        raise TypeError(err_mess)
    part.linear_param_coefficients = matrix
