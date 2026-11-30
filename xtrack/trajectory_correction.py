import numpy as np
from scipy.optimize import lsq_linear
import xtrack as xt

import logging
from warnings import warn

from .general import _print, DEPRECATION_INFO_PREP_1_0
logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())

def _get_correction(x_iter, response_matrix, n_micado=None, rcond=None,
                        n_singular_values=None, corrector_limits=None):

    if isinstance(response_matrix, (list, tuple)):
        assert len(response_matrix) == 3 # U, S, Vt
        U, S, Vh = response_matrix
        if n_singular_values is not None:
            U = U[:, :n_singular_values]
            S = S[:n_singular_values]
            Vh = Vh[:n_singular_values, :]
        # The full matrix is only needed for MICADO and for bounded solutions
        if n_micado is not None or corrector_limits is not None:
            response_matrix = (U * S) @ Vh
        else:
            response_matrix = None
        n_hcorrectors = Vh.shape[1]
    else:
        assert n_singular_values is None
        U = None
        S = None
        Vh = None
        n_hcorrectors = response_matrix.shape[1]

    if n_micado is not None:
        used_correctors = []

        for i_micado in range(n_micado):

            residuals = []
            for i_corr in range(n_hcorrectors):
                if i_corr in used_correctors:
                    residuals.append(np.nan)
                    continue
                mask_corr = np.zeros(n_hcorrectors, dtype=bool)
                mask_corr[i_corr] = True
                for i_used in used_correctors:
                    mask_corr[i_used] = True

                # Compute the correction with least squares
                if corrector_limits is None:
                    _, residual_x, rank_x, sval_x = np.linalg.lstsq(
                                response_matrix[:, mask_corr], -x_iter, rcond=rcond)
                else:
                    # Apply limits only to the active correctors
                    active_limits = (corrector_limits[0][mask_corr], corrector_limits[1][mask_corr])
                    result = lsq_linear(response_matrix[:, mask_corr], -x_iter, 
                                      bounds=active_limits)
                    if not result.success:
                        logger.warning(f'Bounded Least Squares warning: {result.message}')
                    residual_x = np.array([result.cost])
                residuals.append(residual_x[0])
            used_correctors.append(np.nanargmin(residuals))

        mask_corr = np.zeros(n_hcorrectors, dtype=bool)
        mask_corr[used_correctors] = True
    else:
        mask_corr = np.ones(n_hcorrectors, dtype=bool)
        mask_corr[:] = True

    # Compute the correction with least squares
    if mask_corr.all() and S is not None and corrector_limits is None:
        # Can reuse the SVD decomposition only for unbounded case
        S_inv = np.zeros_like(S)
        S_inv[S > 0] = 1 / S[S > 0]
        if rcond is not None:
            S_inv[S < rcond * S[0]] = 0
        correction_masked = Vh.T.conj() @ (S_inv * (U.T.conj() @ (-x_iter)))
    else:
        if corrector_limits is None:
            correction_masked, residual_x, rank_x, sval_x = np.linalg.lstsq(
                        response_matrix[:, mask_corr], -x_iter, rcond=rcond)
        else:
            # Apply limits only to the active correctors
            active_limits = (corrector_limits[0][mask_corr], corrector_limits[1][mask_corr])
            result = lsq_linear(response_matrix[:, mask_corr], -x_iter, 
                              bounds=active_limits)
            if not result.success:
                logger.warning(f'Bounded Least Squares warning: {result.message}')
            correction_masked = result.x

    correction_x = np.zeros(n_hcorrectors)
    correction_x[mask_corr] = correction_masked

    return correction_x


def _rms(position):
    return np.sqrt(np.mean(np.square(position)))


def _monitor_reading(readings, name, plane):
    # A dict keyed by monitor name, or a table with name, x and y columns
    if isinstance(readings, dict):
        return readings[name][plane]
    return readings[plane, name]


def _build_response_matrix(tw, monitor_names, corrector_names,
                           mode='closed', plane=None):

    assert mode in ['closed', 'open']
    assert plane in ['x', 'y']

    # Build response matrix
    indices_monitors = tw.rows.indices[monitor_names]
    indices_correctors = tw.rows.indices[corrector_names]
    bet_monitors = tw['bet' + plane][indices_monitors]
    bet_correctors = tw['bet' + plane][indices_correctors]

    mu_monitor = tw['mu' + plane][indices_monitors]
    mux_correctors = tw['mu' + plane][indices_correctors]

    n_monitors = len(monitor_names)
    n_correctors = len(corrector_names)

    bet_prod = np.atleast_2d(bet_monitors).T @ np.atleast_2d(bet_correctors)
    mu_diff = (np.tile(mu_monitor, (n_correctors, 1)).T
                        - np.tile(mux_correctors, (n_monitors, 1)))

    if mode == 'open':
        # Wille eq. 3.164
        mu_diff[mu_diff < 0] = 0 # use only correctors upstream of the monitor
        response_matrix = (np.sqrt(bet_prod) * np.sin(2*np.pi*np.abs(mu_diff)))
    elif mode == 'closed':
        # Slide 28
        # https://indico.cern.ch/event/1328128/contributions/5589794/attachments/2786478/4858384/linearimperfections_2024.pdf
        tune = tw['q' + plane]
        response_matrix = (np.sqrt(bet_prod) / 2 / np.sin(np.pi * tune)
                             * np.cos(np.pi * tune - 2*np.pi*np.abs(mu_diff)))

    return response_matrix


class OrbitCorrectionSinglePlane:

    def __init__(self, line, plane, monitor_names, corrector_names,
                 start=None, end=None, twiss_table=None, n_micado=None,
                 n_singular_values=None, rcond=None, corrector_limits=None,
                 x_init=0, px_init=0, y_init=0, py_init=0, zeta_init=0, delta_init=0,
                 monitor_alignment=None, method=None, target_trajectory=None):

        assert plane in ['x', 'y']

        self.x_init = x_init
        self.px_init = px_init
        self.y_init = y_init
        self.py_init = py_init
        self.zeta_init = zeta_init
        self.delta_init = delta_init

        self.twiss_table = twiss_table
        self.method = method
        if twiss_table is not None:
            assert twiss_table.reference_frame == 'proper', (
                'Twiss table must be in the proper frame (`reverse` not supported)')

        if start is None:
            assert end is None
            self.mode = 'closed'
            if self.twiss_table is None:
                self.twiss_table = line.twiss(method=method or '4d', reverse=False)
        else:
            assert end is not None
            self.mode = 'open'
            if self.twiss_table is None:
                # Initialized with betx=1, bety=1 (use W_matrix to avoid compilation)
                self.twiss_table = line.twiss(method=method or '4d', start=start, end=end,
                    init=xt.TwissInit(W_matrix=np.eye(6),
                                      particle_on_co=line.build_particles(
                                          x=self.x_init, y=self.y_init,
                                          px=self.px_init, py=self.py_init,
                                          zeta=self.zeta_init, delta=self.delta_init,
                                      ),
                                      element_name=start),
                                      reverse=False)

        if corrector_names is None:
            corr_names_from_line = getattr(line, f'steering_correctors_{plane}')
            assert corr_names_from_line is not None, (
                f'No steering correctors found for plane {plane}')
            if start is not None:
                corrector_names = [nn for nn in corr_names_from_line
                                   if nn in self.twiss_table.name]
            else:
                corrector_names = corr_names_from_line

        if monitor_names is None:
            monitor_names = getattr(line, f'steering_monitors_{plane}')
            assert monitor_names is not None, (
                f'No monitors found for plane {plane}')
            if start is not None:
                monitor_names = [nn for nn in monitor_names
                                 if nn in self.twiss_table.name]
            else:
                monitor_names = monitor_names

        assert len(monitor_names) > 0
        assert len(corrector_names) > 0

        if corrector_limits is None:
            corrector_limits = getattr(line, f'corrector_limits_{plane}')

        if corrector_limits is not None:
            assert isinstance(corrector_limits, tuple)
            assert len(corrector_limits) == 2

            if isinstance(corrector_limits[0], (int, float)):
                corrector_limits = (
                    np.ones(len(corrector_names)) * corrector_limits[0],
                    np.ones(len(corrector_names)) * corrector_limits[1]
                )

            elif isinstance(corrector_limits[0], (list, tuple)):
                corrector_limits = (
                    np.array(corrector_limits[0]),
                    np.array(corrector_limits[1])
                )

            assert len(corrector_limits) == 2
            assert len(corrector_limits[0]) == len(corrector_limits[1])
            assert len(corrector_limits[0]) == len(corrector_names)

        self.line = line
        self.plane = plane
        self.monitor_names = list(monitor_names)
        self.corrector_names = list(corrector_names)
        self.start = start
        self.end = end
        self.n_micado = n_micado
        self.rcond = rcond
        self.n_singular_values = n_singular_values
        self.corrector_limits = corrector_limits

        self.response_matrix = _build_response_matrix(plane=self.plane,
            tw=self.twiss_table, monitor_names=self.monitor_names,
            corrector_names=self.corrector_names, mode=self.mode)

        U, S , Vt = np.linalg.svd(self.response_matrix, full_matrices=False)
        self.singular_values = S
        self.singular_vectors_out = U
        self.singular_vectors_in = Vt

        tw_table_local = self.twiss_table.rows[start:end]

        self._indices_monitor = tw_table_local.rows.indices[self.monitor_names]
        self._indices_correctors = tw_table_local.rows.indices[self.corrector_names]
        self.s_correctors = tw_table_local.s[self._indices_correctors]
        self.s_monitors = tw_table_local.s[self._indices_monitor]

        self.shift_x_monitors = 0*self.s_monitors
        self.shift_y_monitors = 0*self.s_monitors
        self.rot_s_rad_monitors = 0*self.s_monitors

        self.monitor_alignment = monitor_alignment
        if monitor_alignment is not None:
            unknown = set(monitor_alignment) - set(line.element_names)
            if unknown:
                raise ValueError('`monitor_alignment` contains names that are '
                                 f'not elements of the line: {sorted(unknown)}')
            for nn, alignment in monitor_alignment.items():
                for kk in alignment.keys():
                    assert kk in ['shift_x', 'shift_y', 'rot_s_rad']
                if nn in self.monitor_names:
                    i_monitor = self.monitor_names.index(str(nn))
                    self.shift_x_monitors[i_monitor] = alignment.get('shift_x', 0)
                    self.shift_y_monitors[i_monitor] = alignment.get('shift_y', 0)
                    self.rot_s_rad_monitors[i_monitor] = alignment.get('rot_s_rad', 0)

        self.set_target_trajectory(target_trajectory)

        self._add_correction_knobs()

    def set_target_trajectory(self, target_trajectory):
        '''
        Set the monitor readings to steer to (see `TrajectoryCorrection`).
        '''
        self.target_trajectory = target_trajectory
        self.target_trajectory_monitors = 0*self.s_monitors
        if target_trajectory is None:
            return
        if isinstance(target_trajectory, dict):
            unknown = set(target_trajectory) - set(self.line.element_names)
            if unknown:
                raise ValueError('`target_trajectory` contains names that are '
                                 f'not elements of the line: {sorted(unknown)}')
            for reading in target_trajectory.values():
                for kk in reading.keys():
                    assert kk in ['x', 'y']
        for i_monitor, nn in enumerate(self.monitor_names):
            try:
                self.target_trajectory_monitors[i_monitor] = _monitor_reading(
                    target_trajectory, nn, self.plane)
            except (KeyError, NameError):
                continue  # Unlisted monitors and planes are steered to zero

    def correct(self, n_iter='auto', n_micado=None, n_singular_values=None,
                rcond=None, stop_iter_factor=0.1, verbose=True, _tw_orbit=None,
                corrector_limits=None, readings=None):

        if _tw_orbit is not None and n_iter !=1:
            raise ValueError('`_tw_orbit` can only be used with `n_iter=1`')

        if readings is not None:
            if n_iter not in ('auto', 1):
                raise ValueError('`readings` are out of date once a correction is '
                                 'applied: measure again to iterate')
            n_iter = 1
            readings = np.asarray(readings, dtype=float)
            if (readings.shape != (len(self.monitor_names),)
                    or not np.isfinite(readings).all()):
                raise ValueError('`readings` must be finite, one per monitor, '
                                 'in the order of `monitor_names`')

        assert n_iter == 'auto' or np.isscalar(n_iter)
        if n_iter == 'auto':
            assert stop_iter_factor > 0
            assert stop_iter_factor < 1

        pos_rms_prev = 0
        relative_limits = corrector_limits

        i_iter = 0
        while True:
            try:
                position = (readings - self.target_trajectory_monitors
                            if readings is not None
                            else self._measure_position(tw_orbit=_tw_orbit))
            except xt.twiss.ClosedOrbitSearchError:
                raise RuntimeError('Closed orbit not found. '
                    'Please use the `thread(...)` method to obtain a first guess, '
                    'then call the `correct(...)` method again.')
            self._position_before_iter = position
            if i_iter == 0:
                self._position_before = position
            if verbose:
                _print(
                    f'Trajectory correction - iter {i_iter}, rms: {_rms(position)}')

            if n_iter == 'auto':
                if i_iter > 0 and _rms(position) > (1. - stop_iter_factor) * pos_rms_prev:
                    break
                pos_rms_prev = _rms(position)

            correction = self._get_correction(position=position,
                                    n_micado=n_micado, rcond=rcond,
                                    n_singular_values=n_singular_values,
                                    corrector_limits=relative_limits)
            self._apply_correction(correction)

            i_iter += 1
            if n_iter != 'auto' and i_iter >= n_iter:
                break

            if corrector_limits is not None:
                current_correction = self.get_kick_values()
                relative_limits = (corrector_limits[0] - current_correction,
                                         corrector_limits[1] - current_correction)

        if _tw_orbit is None and readings is None:
            position = self._measure_position()
            self._position_after = position
            if verbose:
                _print(
                    f'Trajectory correction - iter {i_iter}, rms: {_rms(position)}')
        else:
            self._position_after = None

    def _get_tw_orbit(self, delta0=None):
        if self.method == '6d' and delta0 is not None:
            raise ValueError('delta0 cannot be provided for method="6d"')

        if self.mode == 'open':
            # Initialized with betx=1, bety=1 (use W_matrix to avoid compilation)
            twinit = xt.TwissInit(W_matrix=np.eye(6),
                            particle_on_co=self.line.build_particles(
                                          x=self.x_init, y=self.y_init,
                                            px=self.px_init, py=self.py_init,
                                            zeta=self.zeta_init, delta=self.delta_init),
                            element_name=self.start)
        else:
            twinit = None
        method = self.method
        if method is None and delta0 is not None:
            method = '4d'
        tw_orbit = self.line.twiss(only_orbit=True, start=self.start, end=self.end,
                                   init=twinit, reverse=False, delta0=delta0,
                                   method=method)
        return tw_orbit

    def _measure_position(self, tw_orbit=None):

        if tw_orbit is None:
            tw_orbit = self._get_tw_orbit()

        x_twiss_at_monitor = tw_orbit['x'][self._indices_monitor]
        y_twiss_at_monitor = tw_orbit['y'][self._indices_monitor]

        x_shifted = x_twiss_at_monitor - self.shift_x_monitors
        y_shifted = y_twiss_at_monitor - self.shift_y_monitors

        x_local = x_shifted * np.cos(self.rot_s_rad_monitors) + y_shifted * np.sin(self.rot_s_rad_monitors)
        y_local = -x_shifted * np.sin(self.rot_s_rad_monitors) + y_shifted * np.cos(self.rot_s_rad_monitors)

        position = {'x': x_local, 'y': y_local}[self.plane]

        return position - self.target_trajectory_monitors

    def _get_correction(self, position, n_micado=None,
                            n_singular_values=None, rcond=None, corrector_limits=None):

        if rcond is None:
            rcond = self.rcond

        if n_singular_values is None:
            n_singular_values = self.n_singular_values

        if n_micado is None:
            n_micado = self.n_micado


        correction = _get_correction(position,
            response_matrix=(self.singular_vectors_out, self.singular_values, self.singular_vectors_in),
            n_micado=n_micado,
            rcond=rcond, n_singular_values=n_singular_values, corrector_limits=corrector_limits)

        return correction

    def _add_correction_knobs(self):

        self.correction_knobs = []
        for nn_kick in self.corrector_names:
            corr_knob_name = f'orbit_corr_{nn_kick}_{self.plane}'
            assert hasattr(self.line[nn_kick], 'knl')
            assert hasattr(self.line[nn_kick], 'ksl')

            if corr_knob_name not in self.line.vars:
                self.line.vars[corr_knob_name] = 0

            if self.plane == 'x':
                if (self.line.ref.elements[nn_kick].knl[0]._expr is None or
                    (self.line.vars[corr_knob_name]
                    not in self.line.ref.elements[nn_kick].knl[0]._expr._get_dependencies())):
                    if self.line.ref.elements[nn_kick].knl[0]._expr is not None:
                        self.line.ref.elements[nn_kick].knl[0] -= ( # knl[0] is -kick
                            self.line.vars[f'orbit_corr_{nn_kick}_x'])
                    else:
                        # Workaround for https://github.com/xsuite/xsuite/issues/501
                        val = self.line.ref.elements[nn_kick].knl[0]._value
                        if hasattr(val, 'get'):
                            val = val.get()
                        self.line.ref.elements[nn_kick].knl[0] = val - (
                            self.line.vars[f'orbit_corr_{nn_kick}_x'])
            elif self.plane == 'y':
                if (self.line.ref.elements[nn_kick].ksl[0]._expr is None or
                    (self.line.vars[corr_knob_name]
                    not in self.line.ref.elements[nn_kick].ksl[0]._expr._get_dependencies())):
                    if  self.line.ref.elements[nn_kick].ksl[0]._expr is not None:
                        self.line.ref.elements[nn_kick].ksl[0] += ( # ksl[0] is +kick
                            self.line.vars[f'orbit_corr_{nn_kick}_y'])
                    else:
                        # Workaround for https://github.com/xsuite/xsuite/issues/501
                        val = self.line.ref.elements[nn_kick].ksl[0]._value
                        if hasattr(val, 'get'):
                            val = val.get()
                        self.line.ref.elements[nn_kick].ksl[0] = val + (
                            self.line.vars[f'orbit_corr_{nn_kick}_y'])

            self.correction_knobs.append(corr_knob_name)

    def _apply_correction(self, correction=None):

        if correction is None:
            correction = self.correction

        for nn_knob, kick in zip(self.correction_knobs, correction):
            self.line.vars[nn_knob] += kick

    def get_kick_values(self):
        return np.array([self.line[nn_knob] for nn_knob in self.correction_knobs])

    def clear_correction_knobs(self):
        for nn_knob in self.correction_knobs:
            self.line.vars[nn_knob] = 0

class TrajectoryCorrection:
    '''
    Closed-orbit or transfer-line trajectory correction.

    This object stores the response-matrix correction setup used by
    :meth:`xtrack.Line.correct_trajectory`. It can be used to inspect and
    customize the correction before applying it.

    Examples
    --------

    .. code-block:: python

        correction = line.correct_trajectory(run=False)
        correction.correct(n_singular_values=20)
    '''

    def __init__(self, line,
                 start=None, end=None, twiss_table=None,
                 monitor_names_x=None, corrector_names_x=None,
                 monitor_names_y=None, corrector_names_y=None,
                 monitor_alignment=None,
                 x_init=0, px_init=0, y_init=0, py_init=0, zeta_init=0, delta_init=0,
                 n_micado=None, n_singular_values=None, rcond=None,
                 corrector_limits_x=None, corrector_limits_y=None, method=None,
                 target_trajectory=None):

        '''
        Build a trajectory correction from a linearized response matrix.

        Parameters
        ----------

        line : xtrack.Line
            Line object on which the trajectory correction is performed.
        start : str
            Start of the line range in which the correction is performed.
            If `start` is provided `end` must also be provided.
            If `start` is None, the correction is performed on the periodic
            solution (closed orbit).
        end : str
            End of the line range in which the correction is performed.
            If `end` is provided `start` must also be provided.
            If `start` is None, the correction is performed on the periodic
            solution (closed orbit).
        twiss_table : TwissTable
            Twiss table used to compute the response matrix for the correction.
            If None, the twiss table is computed from the line.
        method : {'4d', '5d', '6d'}, optional
            Twiss method used for response optics and orbit measurements.
            With None, response optics use 4D and orbit measurements use the
            line's Twiss default.
        monitor_names_x : list of str
            List of elements used as monitors in the horizontal plane.
        corrector_names_x : list of str
            List of elements used as correctors in the horizontal plane. They
            must have `knl` and `ksl` attributes.
        monitor_names_y : list of str
            List of elements used as monitors in the vertical plane.
        corrector_names_y : list of str
            List of elements used as correctors in the vertical plane. They
            must have `knl` and `ksl` attributes.
        monitor_alignment : dict or None
            Monitor alignment keyed by monitor name, e.g.
            ``{'bpm.1': {'shift_x': 1e-4, 'rot_s_rad': 1e-3}}``. Names must
            be elements of the line.
        target_trajectory : dict or Table or None
            Monitor readings to steer to instead of zero, keyed by monitor
            name, e.g. ``{'bpm.1': {'x': 1e-4, 'y': -2e-5}}``, or a table with
            `name`, `x` and `y` columns, such as offsets from beam-based
            alignment. Unlisted monitors and planes are steered to zero.
        x_init, px_init, y_init, py_init, zeta_init, delta_init : float
            Initial trajectory coordinates used when correcting a line range.
        n_micado : int
            If `n_micado` is not None, the MICADO algorithm is used for the
            correction. In that case, the number of correctors to be used is
            given by `n_micado`.
        n_singular_values : int
            Number of singular values used for the correction.
        rcond : float
            Cutoff for small singular values (relative to the largest singular
            value). Singular values smaller than `rcond` are considered zero.
        corrector_limits_x : tuple of array-like or None
            Limits for the horizontal corrector strengths. If not None, it should be a tuple
            of two arrays (lower_limits, upper_limits) with the same length as
            the number of horizontal correctors. If None, no limits are applied.
        corrector_limits_y : tuple of array-like or None
            Limits for the vertical corrector strengths. If not None, it should be a tuple
            of two arrays (lower_limits, upper_limits) with the same length as
            the number of vertical correctors. If None, no limits are applied.

        Examples
        --------

        .. code-block:: python

            correction = xt.TrajectoryCorrection(
                line=line,
                monitor_names_x=bpms_x,
                corrector_names_x=correctors_x,
                monitor_names_y=bpms_y,
                corrector_names_y=correctors_y)
            correction.correct()
        '''

        if isinstance(rcond, (tuple, list)):
            rcond_x, rcond_y = rcond
        else:
            rcond_x, rcond_y = rcond, rcond

        if isinstance(n_singular_values, (tuple, list)):
            n_singular_values_x, n_singular_values_y = n_singular_values
        else:
            n_singular_values_x, n_singular_values_y = n_singular_values, n_singular_values

        if isinstance(n_micado, (tuple, list)):
            n_micado_x, n_micado_y = n_micado
        else:
            n_micado_x, n_micado_y = n_micado, n_micado

        self.x_init = x_init
        self.px_init = px_init
        self.y_init = y_init
        self.py_init = py_init
        self.zeta_init = zeta_init
        self.delta_init = delta_init

        self.monitor_alignment = monitor_alignment
        self.target_trajectory = target_trajectory

        if (monitor_names_x is not None or corrector_names_x is not None
            or line.steering_correctors_x is not None
            or line.steering_monitors_x is not None):
            self.x_correction = OrbitCorrectionSinglePlane(
                line=line, plane='x', monitor_names=monitor_names_x,
                corrector_names=corrector_names_x, start=start, end=end,
                twiss_table=twiss_table, n_micado=n_micado_x,
                n_singular_values=n_singular_values_x, rcond=rcond_x,
                corrector_limits=corrector_limits_x,
                x_init=x_init, px_init=px_init, y_init=y_init, py_init=py_init,
                zeta_init=zeta_init, delta_init=delta_init,
                monitor_alignment=monitor_alignment,
                target_trajectory=target_trajectory, method=method)
        else:
            self.x_correction = None

        if (monitor_names_y is not None or corrector_names_y is not None
           or line.steering_correctors_y is not None
           or line.steering_monitors_y is not None):
            self.y_correction = OrbitCorrectionSinglePlane(
                line=line, plane='y', monitor_names=monitor_names_y,
                corrector_names=corrector_names_y, start=start, end=end,
                twiss_table=twiss_table, n_micado=n_micado_y,
                n_singular_values=n_singular_values_y, rcond=rcond_y,
                corrector_limits=corrector_limits_y,
                x_init=x_init, px_init=px_init, y_init=y_init, py_init=py_init,
                zeta_init=zeta_init, delta_init=delta_init,
                monitor_alignment=monitor_alignment,
                target_trajectory=target_trajectory, method=method)
        else:
            self.y_correction = None

    def correct(self, planes=None, n_micado=None, n_singular_values=None,
                rcond=None, n_iter='auto', verbose=True, stop_iter_factor=0.1,
                tol_position_rms=1e-10, delta0=None, readings=None,
                tol_position_std=None):

        '''
        Correct the trajectory in the horizontal and/or vertical plane.

        By default the positions at the monitors are computed from Twiss of
        the line. With `readings`, measured positions are used instead, for
        example BPM records from tracking.

        Parameters
        ----------
        planes : str
            Plane(s) in which the correction is performed. Possible values are
            'x', 'y', 'xy'.
        n_micado : int or tuple of int
            If `n_micado` is not None, the MICADO algorithm is used for the
            correction. In that case, the number of correctors to be used is
            given by `n_micado`.
        n_singular_values : int or tuple of int
            Number of singular values used for the correction.
        rcond : float or tuple of float
            Cutoff for small singular values (relative to the largest singular
            value). Singular values smaller than `rcond` are considered zero.
        n_iter : int or 'auto'
            Number of iterations for the correction. If 'auto', the correction
            stops when the rms of the position does not decrease by more than
            `stop_iter_factor` with respect to the previous iteration.
        verbose : bool
            If True, print the rms of the position at each iteration.
        stop_iter_factor : float
            If `n_iter` is 'auto', the correction stops when the rms of the
            position does not decrease by more than `stop_iter_factor` with
            respect to the previous iteration.
        tol_position_rms : float
            Stop the automatic iteration when the rms position is below this
            value.
        delta0 : float or None
            Closed-orbit momentum deviation used when recomputing the orbit
            during iterative correction. Cannot be supplied with method='6d'.
        readings : dict or Table, optional
            Measured monitor readings keyed by monitor name, e.g.
            ``{'bpm.1': {'x': 1e-4, 'y': -2e-5}}``, or a table with `name`,
            `x` and `y` columns. One step is applied, as the readings are out
            of date after it.
        tol_position_std : float
            Deprecated, use `tol_position_rms`.

        Examples
        --------

        .. code-block:: python

            correction = line.correct_trajectory(run=False)
            correction.correct(planes='xy', n_singular_values=20)
        '''

        if tol_position_std is not None:
            warn('`tol_position_std` is deprecated and will be removed in a '
                 'future version. The automatic iteration stops on the rms of '
                 'the positions, which includes an offset common to all '
                 'monitors. Please use `tol_position_rms` instead.'
                 + DEPRECATION_INFO_PREP_1_0, FutureWarning)
            tol_position_rms = tol_position_std

        assert n_iter == 'auto' or np.isscalar(n_iter)
        if n_iter == 'auto':
            assert stop_iter_factor > 0
            assert stop_iter_factor < 1

        if isinstance(rcond, (tuple, list)):
            rcond_x, rcond_y = rcond
        else:
            rcond_x, rcond_y = rcond, rcond

        if isinstance(n_singular_values, (tuple, list)):
            n_singular_values_x, n_singular_values_y = n_singular_values
        else:
            n_singular_values_x, n_singular_values_y = n_singular_values, n_singular_values

        if isinstance(n_micado, (tuple, list)):
            n_micado_x, n_micado_y = n_micado
        else:
            n_micado_x, n_micado_y = n_micado, n_micado

        if planes is None:
            planes = 'xy'
        assert planes in ['x', 'y', 'xy']

        if readings is not None:
            if n_iter not in ('auto', 1):
                raise ValueError('`readings` are out of date once a correction is '
                                 'applied: measure again to iterate')
            if delta0 is not None:
                raise ValueError('`delta0` cannot be used with `readings`, which '
                                 'include the momentum offset of the beam')
            # Per-plane arrays in the monitor order of each correction
            by_plane = {}
            for plane in planes:
                correction = getattr(self, f'{plane}_correction')
                if correction is None:
                    continue
                values = []
                for nn in correction.monitor_names:
                    try:
                        values.append(_monitor_reading(readings, nn, plane))
                    except (KeyError, NameError):
                        raise ValueError(f'No reading in plane {plane} for '
                                         f'monitor {nn}') from None
                by_plane[plane] = np.array(values, dtype=float)
            readings = by_plane

        i_iter = 0
        stop_x = self.x_correction is None or 'x' not in planes
        stop_y = self.y_correction is None or 'y' not in planes

        if stop_x and stop_y:
            return

        if self.x_correction is not None:
            a_correction = self.x_correction
        if self.y_correction is not None:
            a_correction = self.y_correction

        if readings is None:
            tw_orbit = a_correction._get_tw_orbit(delta0=delta0)
        else:
            tw_orbit = None

        while True:

            # Bound the total kicks, including corrections from previous calls.
            if self.x_correction is not None and 'x' in planes:
                relative_limits_x = self.x_correction.corrector_limits
                if relative_limits_x is not None:
                    kicks_x = self.x_correction.get_kick_values()
                    relative_limits_x = (relative_limits_x[0] - kicks_x,
                                         relative_limits_x[1] - kicks_x)
                self.x_correction.correct(n_micado=n_micado_x,
                            n_singular_values=n_singular_values_x,
                            rcond=rcond_x, verbose=False, n_iter=1,
                            _tw_orbit=tw_orbit,
                            corrector_limits=relative_limits_x,
                            readings=None if readings is None else readings['x'])

            if self.y_correction is not None and 'y' in planes:
                relative_limits_y = self.y_correction.corrector_limits
                if relative_limits_y is not None:
                    kicks_y = self.y_correction.get_kick_values()
                    relative_limits_y = (relative_limits_y[0] - kicks_y,
                                         relative_limits_y[1] - kicks_y)
                self.y_correction.correct(n_micado=n_micado_y,
                            n_singular_values=n_singular_values_y,
                            rcond=rcond_y, verbose=False, n_iter=1,
                            _tw_orbit=tw_orbit,
                            corrector_limits=relative_limits_y,
                            readings=None if readings is None else readings['y'])

            if readings is not None:
                if verbose:
                    _print('Correction from readings, rms: ' + ', '.join(
                        f'{plane} {_rms(correction._position_before):.2e}'
                        for plane, correction in (('x', self.x_correction),
                                                  ('y', self.y_correction))
                        if correction is not None and plane in planes))
                break

            tw_orbit_prev = tw_orbit
            tw_orbit = a_correction._get_tw_orbit(delta0=delta0)

            if n_iter == 'auto' and self.x_correction is not None and 'x' in planes:
                new_position = self.x_correction._measure_position(tw_orbit)
                old_position = self.x_correction._measure_position(tw_orbit_prev)
                stop_x = (_rms(new_position) < tol_position_rms or
                    _rms(new_position) > (1. - stop_iter_factor) * _rms(old_position))

            if n_iter == 'auto' and self.y_correction is not None and 'y' in planes:
                new_position = self.y_correction._measure_position(tw_orbit)
                old_position = self.y_correction._measure_position(tw_orbit_prev)
                stop_y = (_rms(new_position) < tol_position_rms or
                    _rms(new_position) > (1. - stop_iter_factor) * _rms(old_position))

            if verbose:
                str_2print = f'Iteration {i_iter}, '
                if self.x_correction is not None and 'x' in planes:
                    new_position = self.x_correction._measure_position(tw_orbit)
                    old_position = self.x_correction._measure_position(tw_orbit_prev)
                    str_2print += (f'x_rms: {_rms(old_position):.2e}'
                        f' -> {_rms(new_position):.2e}, ')
                if self.y_correction is not None and 'y' in planes:
                    new_position = self.y_correction._measure_position(tw_orbit)
                    old_position = self.y_correction._measure_position(tw_orbit_prev)
                    str_2print += (f'y_rms: {_rms(old_position):.2e}'
                        f' -> {_rms(new_position):.2e}')
                _print(str_2print)
            if stop_x and stop_y:
                break
            i_iter += 1
            if n_iter != 'auto' and i_iter >= n_iter:
                break

    def thread(self, ds_thread=None, rcond_short=None, rcond_long=None):

        '''
        Thread the trajectory along the line. The correction is performed in
        portions of length `ds_thread`. For each portion the correction is
        first performed only on the newly added part, then on the whole portion up
        to the end of the newly added part.

        Parameters
        ----------
        ds_thread : float
            Length of the portion added at each iteration.
        rcond_short : float or tuple of float
            Cutoff for small singular values used for the correction of the
            newly added part. Currently has no effect, as this step is
            disabled.
        rcond_long : float or tuple of float
            Cutoff for small singular values (relative to the largest singular
            value) used for the correction of the whole portion up to the end
            of the newly added part.

        Returns
        -------
        threader : object
            Object containing the threaded correction setup.

        Examples
        --------

        .. code-block:: python

            correction = line.correct_trajectory(run=False)
            threader = correction.thread(ds_thread=500)
        '''

        if rcond_short is not None:
            warn('`rcond_short` has no effect: the correction of only the newly '
                 'added part is currently disabled.')

        if self.start is not None or self.end is not None:
            raise NotImplementedError('Thread not implemented for line portions')

        threader = _thread(line=self.line, ds_thread=ds_thread, twiss_table=self.twiss_table,
                rcond_short=rcond_short, rcond_long=rcond_long,
                monitor_names_x=self.x_correction.monitor_names,
                monitor_names_y=self.y_correction.monitor_names,
                corrector_names_x=self.x_correction.corrector_names,
                corrector_names_y=self.y_correction.corrector_names,
                monitor_alignment=self.monitor_alignment,
                target_trajectory=self.target_trajectory)
        return threader

    def set_target_trajectory(self, target_trajectory):
        '''
        Replace the monitor readings to steer to, for example after a new
        beam-based alignment (see the `target_trajectory` argument).
        '''
        self.target_trajectory = target_trajectory
        for correction in (self.x_correction, self.y_correction):
            if correction is not None:
                correction.set_target_trajectory(target_trajectory)

    def clear_correction_knobs(self):

        '''
        Set all correction knobs to zero. Erases all applied corrections.

        Examples
        --------

        .. code-block:: python

            correction = line.correct_trajectory(run=False)
            correction.correct(n_singular_values=20)
            correction.clear_correction_knobs()
        '''

        if self.x_correction is not None:
            self.x_correction.clear_correction_knobs()
        if self.y_correction is not None:
            self.y_correction.clear_correction_knobs()

    @property
    def start(self):
        '''
        Start element of the corrected line range.

        If the correction is configured for a periodic closed orbit, this is
        None.

        Examples
        --------

        .. code-block:: python

            correction = line.correct_trajectory(
                run=False, start='mq.33l8.b1', end='mq.23l8.b1')
            correction.start
        '''
        if self.x_correction is not None:
            x_start = self.x_correction.start
        else:
            x_start = None
        if self.y_correction is not None:
            y_start = self.y_correction.start
        else:
            y_start = None

        if x_start is None:
            return y_start
        if y_start is None:
            return x_start
        if x_start is not None and y_start is not None:
            assert x_start == y_start
            return x_start

    @property
    def end(self):
        '''
        End element of the corrected line range.

        If the correction is configured for a periodic closed orbit, this is
        None.

        Examples
        --------

        .. code-block:: python

            correction = line.correct_trajectory(
                run=False, start='mq.33l8.b1', end='mq.23l8.b1')
            correction.end
        '''
        if self.x_correction is not None:
            x_end = self.x_correction.end
        else:
            x_end = None
        if self.y_correction is not None:
            y_end = self.y_correction.end
        else:
            y_end = None

        if x_end is None:
            return y_end
        if y_end is None:
            return x_end
        if x_end is not None and y_end is not None:
            assert x_end == y_end
            return x_end
    @property
    def line(self):
        '''
        Line on which the correction is configured.

        Examples
        --------

        .. code-block:: python

            correction = line.correct_trajectory(run=False)
            correction.line is line
        '''
        if self.x_correction is not None:
            return self.x_correction.line
        if self.y_correction is not None:
            return self.y_correction.line

    @property
    def twiss_table(self):
        '''
        Twiss table used to build the response matrix.

        Examples
        --------

        .. code-block:: python

            tw = line.twiss()
            correction = line.correct_trajectory(run=False, twiss_table=tw)
            correction.twiss_table is tw
        '''
        if self.x_correction is not None:
            return self.x_correction.twiss_table
        if self.y_correction is not None:
            return self.y_correction.twiss_table

def _thread(line, ds_thread, twiss_table=None, rcond_short = None, rcond_long = None,
            monitor_names_x=None, monitor_names_y=None,
            corrector_names_x=None, corrector_names_y=None,
            x_init=0, px_init=0, y_init=0, py_init=0, zeta_init=0, delta_init=0,
            monitor_alignment=None, target_trajectory=None,
            verbose=True):

    assert ds_thread is not None

    # rcond_short is not used anymore, see commented code below

    tt = line.get_table()
    line_length = tt.s[-1]

    if monitor_names_x is None:
        monitor_names_x = line.steering_monitors_x

    if monitor_names_y is None:
        monitor_names_y = line.steering_monitors_y

    if corrector_names_x is None:
        corrector_names_x = line.steering_correctors_x

    if corrector_names_y is None:
        corrector_names_y = line.steering_correctors_y

    i_win = 0
    end_loop = False
    s_corr_end = ds_thread
    while not end_loop:

        if s_corr_end > line_length:
            s_corr_end = line_length
            end_loop = True

        # ----- The following was used to correct only the newly added part
        # ----- It is not used anymore, as it was observed not to help
        # ----- We keep it in case it is needed in the future
        # Correct only the newly added portion
        # tt_new_part = tt.rows[s_corr_end-ds_thread:s_corr_end:'s']
        #
        # Get initial conditions for the new added portion
        # if i_win == 0:
        #     this_x_init = x_init
        #     this_y_init = y_init
        #     this_px_init = px_init
        #     this_py_init = py_init
        #     this_zeta_init = zeta_init
        #     this_delta_init = delta_init
        # else:
        #     # Initialized with betx=1, bety=1 (use W_matrix to avoid compilation)
        #     name_start = tt_new_part.name[0]
        #     tw_to_start = line.twiss4d(
        #         start=line.element_names[0], end=tt_new_part.name[0],
        #             init=xt.TwissInit(W_matrix=np.eye(6),
        #                                 particle_on_co=line.build_particles(
        #                                     x=x_init, y=y_init,
        #                                     px=px_init, py=py_init,
        #                                     zeta=zeta_init, delta=delta_init),
        #                                 element_name=line.element_names[0]),
        #                                 reverse=False)

        #     this_x_init = tw_to_start['x', name_start]
        #     this_y_init = tw_to_start['y', name_start]
        #     this_px_init = tw_to_start['px', name_start]
        #     this_py_init = tw_to_start['py', name_start]
        #     this_zeta_init = tw_to_start['zeta', name_start]
        #     this_delta_init = tw_to_start['delta', name_start]

        # ocorr_only_added_part = TrajectoryCorrection(
        #     line=line, start=tt_new_part.name[0], end=tt_new_part.name[-1],
        #     twiss_table=twiss_table,
        #     monitor_names_x=[nn for nn in monitor_names_x if nn in tt_new_part.name],
        #     monitor_names_y=[nn for nn in monitor_names_y if nn in tt_new_part.name],
        #     corrector_names_x=[nn for nn in corrector_names_x if nn in tt_new_part.name],
        #     corrector_names_y=[nn for nn in corrector_names_y if nn in tt_new_part.name],
        #     x_init=this_x_init, px_init=this_px_init,
        #     y_init=this_y_init, py_init=this_py_init,
        #     zeta_init=this_zeta_init, delta_init=this_delta_init,
        #     monitor_alignment=monitor_alignment
        # )
        # ocorr_only_added_part.correct(rcond=rcond_short, n_iter=1, verbose=False)

        # if verbose:
        #     ocprint = ocorr_only_added_part
        #     tw_orbit_print = ocprint.x_correction._get_tw_orbit()
        #     x_meas_print = ocprint.x_correction._measure_position(tw_orbit_print)
        #     y_meas_print = ocprint.y_correction._measure_position(tw_orbit_print)
        #     str_2print = f'Stop at s={s_corr_end}, '
        #     str_2print += 'local rms  = ['
        #     str_2print += (f'x: {_rms(ocprint.x_correction._position_before):.2e}'
        #         f' -> {_rms(x_meas_print):.2e}, ')
        #     str_2print += (f'y: {_rms(ocprint.y_correction._position_before):.2e}'
        #         f' -> {_rms(y_meas_print):.2e}]')
        #     print(str_2print)

        # Correct from start of line to end of newly added portion
        tt_part = tt.rows[0:s_corr_end:'s']
        ocorr = TrajectoryCorrection(
            twiss_table=twiss_table,
            line=line, start=tt_part.name[0], end=tt_part.name[-1],
            monitor_names_x=[nn for nn in monitor_names_x if nn in tt_part.name],
            monitor_names_y=[nn for nn in monitor_names_y if nn in tt_part.name],
            corrector_names_x=[nn for nn in corrector_names_x if nn in tt_part.name],
            corrector_names_y=[nn for nn in corrector_names_y if nn in tt_part.name],
            x_init=x_init, px_init=px_init, y_init=y_init, py_init=py_init,
            zeta_init=zeta_init, delta_init=delta_init,
            monitor_alignment=monitor_alignment,
            target_trajectory=target_trajectory,
        )
        ocorr.correct(rcond=rcond_long, n_iter=1, verbose=False)

        if verbose:
            ocprint = ocorr
            tw_orbit_print = ocprint.x_correction._get_tw_orbit()
            x_meas_print = ocprint.x_correction._measure_position(tw_orbit_print)
            y_meas_print = ocprint.y_correction._measure_position(tw_orbit_print)
            str_2print = f'Stop at s={s_corr_end}, '
            str_2print += 'global rms = ['
            str_2print += (f'x: {_rms(ocprint.x_correction._position_before_iter):.2e}'
                f' -> {_rms(x_meas_print):.2e}, ')
            str_2print += (f'y: {_rms(ocprint.y_correction._position_before_iter):.2e}'
                f' -> {_rms(y_meas_print):.2e}]')
            _print(str_2print)

        s_corr_end += ds_thread
        i_win += 1

    return ocorr
