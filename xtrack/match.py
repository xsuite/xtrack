import numpy as np
from warnings import warn

from .twiss import VARS_FOR_TWISS_INIT_GENERATION
from .general import _print, _LOC, DEPRECATION_INFO_PREP_1_0
import xtrack as xt
import xdeps as xd

XTRACK_DEFAULT_TOL = 1e-9
XTRACK_DEFAULT_SIGMA_REL = 0.01

XTRACK_DEFAULT_WEIGHTS = {
    # For quantities not specified here the default weight is 1
    'x': 10,
    'px': 100,
    'y': 10,
    'py': 100,
    'zeta': 10,
    'delta': 100,
    'pzeta': 100,
    'ptau': 100,
    'alfx': 10.,
    'alfy': 10.,
    'alfa11_ng': 10.,
    'alfa22_ng': 10.,
    'mux': 10.,
    'muy': 10.,
    'mu1_ng': 10.,
    'mu2_ng': 10.,
    'qx': 10.,
    'qy': 10.,
    'dx' : 10.,
    'dpx': 100.,
    'dx_ng' : 10.,
    'dpx_ng': 100.,
    'dy' : 10.,
    'dpy': 100.,
    'dy_ng' : 10.,
    'dpy_ng': 100.,
    't_ng': 10.,
    'pt_ng': 100.,
}

ALLOWED_TARGET_KWARGS= ['x', 'px', 'y', 'py', 'zeta', 'delta', 'pzeta', 'ptau',
                        'betx', 'bety', 'alfx', 'alfy', 'gamx', 'gamy',
                        'mux', 'muy', 'dx', 'dpx', 'dy', 'dpy',
                        'qx', 'qy', 'dqx', 'dqy',
                        'ax_chrom', 'bx_chrom', 'ay_chrom', 'by_chrom',
                        'wx_chrom', 'wy_chrom',
                        'ddqx', 'ddqy', 'ddx', 'ddpx', 'ddy', 'ddpy',
                        'betx1', 'bety1', 'betx2', 'bety2',
                        'alfx1', 'alfy1', 'alfx2', 'alfy2',
                        'gamx1', 'gamy1', 'gamx2', 'gamy2',
                        'eq_gemitt_x', 'eq_gemitt_y', 'eq_gemitt_zeta',
                        'eq_nemitt_x', 'eq_nemitt_y', 'eq_nemitt_zeta',
                        'spin_x', 'spin_y', 'spin_z',
                        'c_minus_re_0', 'c_minus_im_0',
                        'c_minus_re', 'c_minus_im',
                        'beta11_ng', 'beta22_ng', 'alfa11_ng', 'alfa22_ng',
                        'dx_ng', 'dpx_ng', 'dy_ng', 'dpy_ng',
                        'x_ng', 'px_ng', 'y_ng', 'py_ng', 't_ng', 'pt_ng',
                        'rad_int_i1x', 'rad_int_i1y', 'rad_int_i2', 'rad_int_i3', 'rad_int_i4',
                        'rad_int_i4x', 'rad_int_i4y', 'rad_int_i5x', 'rad_int_i5y',
                        'rad_int_i1x_integrand', 'rad_int_i1y_integrand', 'rad_int_i2_integrand',
                        'rad_int_i3_integrand', 'rad_int_i4_integrand', 'rad_int_i4x_integrand',
                        'rad_int_i4y_integrand', 'rad_int_i5x_integrand', 'rad_int_i5y_integrand',
                        'rad_int_curly_hx', 'rad_int_curly_hy',
                        'rad_int_eq_gemitt_x', 'rad_int_eq_gemitt_y',
                        'rad_int_energy_loss', 'rad_int_sigma_delta',
                        'rad_int_damping_constant_x_s', 'rad_int_damping_constant_y_s',
                        'rad_int_damping_constant_zeta_s',
]


# Alternative transition functions
# def _transition_sigmoid_integral(x):
#     x_shift = x - 3
#     if x_shift > 10:
#         return x_shift
#     else:
#         return np.log(1 + np.exp(x_shift))

# def _transition_sin(x):
#     if x < 0:
#         return 0
#     if x < 1.:
#         return 2 /np.pi - 2 /np.pi * np.cos(np.pi * x / 2)
#     else:
#         return x + 2 / np.pi - 1

def _poly(x):
     return 3 * x**3 - 2 * x**4

def _transition_poly(x):
    x_cut = 1/16 + np.sqrt(33)/16
    return _poly(np.clip(x, 0., x_cut)) + np.maximum(x - x_cut, 0.)


def _format_bound(bound):
    if xd.refs.is_ref(bound):
        bound = bound._value
    if np.ndim(bound) == 0:
        return f'{bound:.4g}'
    return np.array2string(np.asarray(bound), precision=4, threshold=6)


class GreaterThan:

    _transition = staticmethod(_transition_poly)

    def __init__(self, lower, mode='step', sigma=None,
                 sigma_rel=XTRACK_DEFAULT_SIGMA_REL):
        assert mode in ['step', 'smooth']
        self.lower = lower
        self._value = 0.
        self.mode=mode
        if mode == 'smooth':
            assert sigma is not None or sigma_rel is not None
            if sigma is not None:
                assert sigma_rel is None
                self.sigma = sigma
            else:
                assert sigma_rel is not None
                lower_val = self.lower
                if xd.refs.is_ref(self.lower):
                    lower_val = self.lower._value
                self.sigma = np.abs(lower_val) * sigma_rel

    def auxtarget(self, res):
        '''Transformation applied to target value to obtain the corresponding
        cost function.
        '''
        if xd.refs.is_ref(self.lower):
            lower_val = self.lower._value
        else:
            lower_val = self.lower
        if self.mode == 'step':
            return np.minimum(res - lower_val, 0.)
        elif self.mode == 'smooth':
            return self.sigma * self._transition((lower_val - res) / self.sigma)
        elif self.mode == 'auxvar':
            raise NotImplementedError # experimental
            return res - lower_val - self.vary.container[self.vary.name]**2
        else:
            raise ValueError(f'Unknown mode {self.mode}')

    def __repr__(self):
        return f'GreaterThan({_format_bound(self.lower)})'

    # Part of the `auxvar` experimental code
    # def _set_value(self, val, target):
    #     self.lower = val
    #     aux_vary_container = self.vary.container
    #     aux_vary_container[self.vary.name] = 0
    #     val = target.runeval()
    #     if val > 0:
    #         aux_vary_container[self.vary.name] = np.sqrt(val)
    # def gen_vary(self, container):
    #     self.vary = _gen_vary(container)
    #     return self.vary

class LessThan:

    _transition = staticmethod(_transition_poly)

    def __init__(self, upper, mode='step', sigma=None,
                 sigma_rel=XTRACK_DEFAULT_SIGMA_REL):
        assert mode in ['step', 'smooth']
        self.upper = upper
        self._value = 0.
        self.mode=mode
        if mode == 'smooth':
            assert sigma is not None or sigma_rel is not None
            if sigma is not None:
                assert sigma_rel is None
                self.sigma = sigma
            else:
                assert sigma_rel is not None
                upper_val = self.upper
                if xd.refs.is_ref(self.upper):
                    upper_val = self.upper._value
                self.sigma = np.abs(upper_val) * sigma_rel

    def auxtarget(self, res):
        if xd.refs.is_ref(self.upper):
            upper_val = self.upper._value
        else:
            upper_val = self.upper
        if self.mode == 'step':
            return np.minimum(upper_val - res, 0.)
        elif self.mode == 'smooth':
            return self.sigma * self._transition((res - upper_val) / self.sigma)
        elif self.mode == 'auxvar':
            raise NotImplementedError # experimental
            return upper_val - res - self.vary.container[self.vary.name]**2
        else:
            raise ValueError(f'Unknown mode {self.mode}')

    def __repr__(self):
        return f'LessThan({_format_bound(self.upper)})'

# part of the `auxvar` experimental code
# def _gen_vary(container):
#     for ii in range(10000):
#         if f'auxvar_{ii}' not in container:
#             vv = f'auxvar_{ii}'
#             break
#     else:
#         raise RuntimeError('Too many auxvary variables')
#     container[vv] = 0
#     return xt.Vary(name=vv, container=container, step=1e-3)


class Target(xd.Target):

    def __init__(self, tar=None, value=None, at=None, tol=None, weight=None, scale=None,
                 line=None, action=None, tag=None, optimize_log=False,
                 labels=None, **kwargs):

        """
        Target object for matching. Usage examples:

        .. code-block:: python

            Target('betx', 0.15, at='ip1', tol=1e-3)
            Target(betx=0.15, at='ip1', tol=1e-3)
            Target('betx', LessThan(0.15), at='ip1', tol=1e-3)
            Target('betx', GreaterThan(0.15), at='ip1', tol=1e-3)
            Target('betx', [0.15, 0.20], at=['ip1', 'ip5'], tol=1e-3)
            Target(lambda tw: tw.dx[i_bpm], 0., tol=1e-4, tag='bpm_dx')


        Parameters
        ----------
        tar : str or callable
            Name of the quantity to be matched or callable computing the
            quantity to be matched from the output of the action (by default the
            action is the Twiss action). Basic targets can also be specified
            using keyword arguments.
        value : float, array-like, GreaterThan, LessThan or xtrack.TwissTable
            Value to be matched. Inequality constraints can also be specified.
            If a TwissTable is specified, the value is obtained from the
            table using the specified tar and at.
        at : str or sequence of str, optional
            Element name or ordered names for one vector target. A callable
            can also return a vector directly. For vector targets, value,
            tol and weight may be scalars or arrays of the same length.
        tol : float or array-like, optional
            Tolerance below which each component must lie.
        weight : float or array-like, optional
            Multipliers of the residual components in the cost function.
        labels : sequence of str, optional
            Component labels for a vector callable. A list of names in
            ``at`` supplies the labels automatically.
        line : Line, optional
            Line in which the quantity is defined. Needs to be specified if the
            match involves multiple lines.
        action : Action, optional
            Action used to compute the quantity to be matched. By default the
            action is the Twiss action.
        tag : str, optional
            Tag associated to the target. If not specified, the tag is built
            from ``line``, ``at`` and ``tar``.
        optimize_log : bool, optional
            If True, the logarithm of the quantity is used in the cost function
            instead of the quantity itself. Default is False.
        """


        if scale is not None:
            warn('`scale` is deprecated. Use `weight` instead.'
                 + DEPRECATION_INFO_PREP_1_0, FutureWarning, stacklevel=2)

        for kk in kwargs:
            assert kk in ALLOWED_TARGET_KWARGS, (
                f'Unknown keyword argument {kk}. '
                f'Allowed keywords are {ALLOWED_TARGET_KWARGS}')

        if len(kwargs) > 1:
            raise ValueError(f'{list(kwargs.keys())} cannot be specified '
                                'together in a single Target. Please use '
                                'multiple Targets or a TargetSet.')

        if len(kwargs) == 1:
            tar = list(kwargs.keys())[0]
            value = list(kwargs.values())[0]

        if isinstance(at, (list, np.ndarray)) or (
                isinstance(at, tuple) and all(isinstance(s, str) for s in at)):
            if labels is not None:
                raise ValueError('A vector of locations already defines the labels')
            at = list(at)
            labels = at
        if at is not None:
            xdtar = (tar, at)
        else:
            xdtar = tar

        self._freeze_value = None

        if tag is None:
            tag_parts = []
            if line is not None:
                tag_parts.append(line)
            if at is not None and not isinstance(at, list):
                tag_parts.append(str(at))
            if isinstance(tar, str):
                tag_parts.append(tar)
            tag = '_'.join(tag_parts)

        xd.Target.__init__(self, tar=xdtar, value=value, tol=tol,
                            weight=weight, scale=scale, action=action, tag=tag,
                            optimize_log=optimize_log)
        if labels is not None:
            self.labels = tuple(map(str, labels))
        self.line = line

    def __repr__(self):
        out = xd.Target.__repr__(self)
        if self.line is not None:
            lname = self.line
        elif hasattr(self.action, 'line') and hasattr(self.action.line , 'name'):
            lname = self.action.line.name
        else:
            lname = None
        if lname is not None:
            out = out.replace('Target(', f'Target(line={lname}, ')
        return out

    def eval(self, data):
        res = data[self.action]
        if self.line is not None:
            res = res[self.line]
        if callable(self.tar):
            out = self.tar(res)
        else:
            out = res[self.tar]

        if self._freeze_value is not None:
            return out

        return out

    def transform(self, val):
        # References synthesize arbitrary attributes; they are not inequalities.
        if not xd.refs.is_ref(self.value) and hasattr(self.value, 'auxtarget'):
            return self.value.auxtarget(val)
        else:
            return val

    @property
    def value(self):
        if self._freeze_value is not None:
            return self._freeze_value
        else:
            return self._user_value

    @value.setter
    def value(self, val):
        self._user_value = val

    def freeze(self):
        self._freeze_value = True # to bypass inequality logic
        self._freeze_value = self.runeval()
        if isinstance(self._freeze_value, np.ndarray):
            self._freeze_value = self._freeze_value.copy()

    def unfreeze(self):
        self._freeze_value = None

class TargetSet(xd.TargetList):

    def __init__(self, tars=None, value=None, at=None, tol=None, weight=None,
                 scale=None, line=None, action=None, tag=None, optimize_log=False,
                 **kwargs):

        """
        TargetSet object for matching, specifying a set of targets to be matched.

        Examples:

        .. code-block:: python
                TargetSet(['betx', 'bety'], 0.15, at='ip1', tol=1e-3)
                TargetSet(betx=0.15, bety=0.2, at='ip1', tol=1e-3)

        Parameters
        ----------
        tars : list, optional
            List of quantities to be matched. Basic targets can also be
            specified using keyword arguments.
        value : float, array-like, GreaterThan, LessThan or xtrack.TwissTable
            Reference for each quantity, with the same semantics as Target.
        at : str or sequence of str, optional
            An ordered sequence creates one vector target per quantity.
        tol : float or array-like, optional
            Tolerance below which each component must lie.
        weight : float or array-like, optional
            Multipliers of the residual components in the cost function.
        line : Line, optional
            Line in which the quantity is defined. Needs to be specified if the
            match involves multiple lines.
        action : Action, optional
            Action used to compute the quantity to be matched. By default the
            action is the Twiss action.
        tag : str, optional
            Tag associated to the targets. If not specified, the tag of each
            target is built from ``line``, ``at`` and its quantity name.
        optimize_log : bool, optional
            If True, the logarithm of the quantity is used in the cost function
            instead of the quantity itself. Default is False.
        """

        if scale is not None:
            warn('`scale` is deprecated. Use `weight` instead.'
                 + DEPRECATION_INFO_PREP_1_0, FutureWarning, stacklevel=2)
            if weight is not None:
                raise ValueError("Cannot specify both `weight` and `scale` for a target.")
            weight = scale
            scale = None

        if tars is not None and not isinstance(tars, (list, tuple)):
            tars = [tars]

        common_kwargs = locals().copy()
        common_kwargs.pop('self')
        common_kwargs.pop('kwargs')
        common_kwargs.pop('tars')
        common_kwargs.pop('value')

        vnames = []
        vvalues = []
        for kk in ALLOWED_TARGET_KWARGS:
            if kk in kwargs:
                vnames.append(kk)
                vvalues.append(kwargs[kk])
                kwargs.pop(kk)

        self.targets = []
        if tars is not None:
            self.targets += [Target(tt, value=value, **common_kwargs) for tt in tars]
        self.targets += [
            Target(tar=tar, value=val, **common_kwargs) for tar, val in zip(vnames, vvalues)]
        if len(self.targets) == 0:
            raise ValueError('No targets specified')

TargetList = TargetSet # for backward compatibility

class Vary(xd.Vary):

    def __init__(self, name, container=None, limits=None, step=None, weight=None,
                 max_step=None, active=True, tag=''):
        """
        Vary object for matching.

        Parameters
        ----------
        name : str
            Name of the variable to be varied.
        container : dict, optional
            Container in which the variable is defined. If not specified,
            line.vars is used.
        limits : tuple or None, optional
            Limits in which the variable is allowed to vary. Default is None.
        step : float, optional
            Step size used to compute the derivative of the cost function
            with respect to the variable.
        weight : float, optional
            Weight used for this vary in the cost function.
        max_step : float, optional
            Maximum allowed change in the variable per iteration.
        active : bool, optional
            Whether the variable is active in the optimization. Default is True.
        tag : str, optional
            Tag associated to the variable. Default is ''.

        """

        xd.Vary.__init__(self, name=name, container=container, limits=limits,
                         step=step, weight=weight, max_step=max_step, tag=tag,
                         active=active)

class VaryList(xd.VaryList):

    def __init__(self, vars, container=None, limits=None, step=None, weight=None,
                 max_step=None, active=True, tag=''):
        """
        VaryList object for matching specifying a list of variables to be varied.

        Parameters
        ----------
        vars : list
            List of variables to be varied.
        container : dict, optional
            Container in which the variables are defined. If not specified,
            line.vars is used.
        limits : tuple or None, optional
            Limits in which the variables are allowed to vary. Default is None.
        step : float, optional
            Step size used to compute the derivative of the cost function
            with respect to the variables.
        weight : float, optional
            Weight used for these variables in the cost function.
        max_step : float, optional
            Maximum allowed change in the variables per iteration.
        active : bool, optional
            Whether the variables are active in the optimization. Default is True.
        tag : str, optional
            Tag associated to the variables. Default is ''.
        """

        kwargs = dict(container=container, limits=limits, step=step,
                      weight=weight, max_step=max_step, active=active, tag=tag)
        self.vary_objects = [Vary(vv, **kwargs) for vv in vars]

class TargetInequality(Target):

    def __init__(self, tar, ineq_sign, rhs, at=None, tol=None, scale=None,
                 line=None, weight=None, tag=''):

        raise NotImplementedError('TargetInequality is no longer supported. '
            'Please use Target with `GreaterThan` `LessThan` instead. '
            'For example, instead of '
            'TargetInequality("x", "<", 0.1, at="ip1") '
            'use '
            'Target("x", LessThan(0.1), at="ip1")')

class TargetRelPhaseAdvance(Target):

    def __init__(self, tar, value, end=None, start=None, tag='',  **kwargs):

        """
        Target object for matching the relative phase advance between two
        elements in a line computed as mu(end) - mu(start).

        Parameters
        ----------
        tar : str
            Phase advance to be matched. Can be 'mux', 'muy', 'mu1_ng' or
            'mu2_ng'.
        value : float or GreaterThan or LessThan or TwissTable
            Value to be matched. Inequality constraints can also be specified.
            If a TwissTable is specified, the target is obtained from the table
            using the specified tar and at.
        end : str, optional
            Final element at which the phase advance is evaluated. Default is the
            last element of the selected twiss range.
        start : str, optional
            Initial element at which the phase advance is evaluated. Default is the
            first element of the selected twiss range.
        tol : float, optional
            Tolerance below which the target is considered to be met.
        weight : float, optional
            Weight used for this target in the cost function.
        line : Line, optional
            Line in which the phase advance is defined. Needs to be specified if the
            match involves multiple lines.
        tag : str, optional
            Tag associated to the target. Default is ''.
        """

        Target.__init__(self, tar=self.compute, value=value, tag=tag, **kwargs)

        assert tar in ['mux', 'muy', 'mu1_ng', 'mu2_ng'], (
            'Only mux, muy, mu1_ng and mu2_ng are supported')
        self.var = tar
        if end is None:
            end = '__ele_stop__'
        if start is None:
            start = '__ele_start__'
        self.end = end
        self.start = start

    def __repr__(self):
        return f'TargetPhaseAdv({self.var}({self.end} - {self.start}), val={self.value}, tol={self.tol}, weight={self.weight})'

    def compute(self, tw):
        if self.end == '__ele_stop__':
            mu_1 = tw[self.var, -1]
        else:
            mu_1 = tw[self.var, self.end]

        if self.start == '__ele_start__':
            mu_0 = tw[self.var, 0]
        else:
            mu_0 = tw[self.var, self.start]

        return mu_1 - mu_0

class TargetRmatrixTerm(Target):

    def __init__(self, tar, value, start=None, end=None, tag='',  **kwargs):

        """
        Target object for matching terms of the R-matrix between two
        elements in a line.

        Parameters
        ----------
        tar : str
            Term to be matched. Can be "r11", "r12", "r21", "r22", etc
        value : float or GreaterThan or LessThan or TwissTable
            Value to be matched. Inequality constraints can also be specified.
            If a TwissTable is specified, the target is obtained from the table
            using the specified tar and at.
        start : str
            First element of the range for which the R-matrix is computed.
        end : str
            End element of the range for which the R-matrix is computed.
        tol : float, optional
            Tolerance below which the target is considered to be met.
        weight : float, optional
            Weight used for this target in the cost function.
        line : Line, optional
            Line in which the R matrix is calculated. Needs to be specified if the
            match involves multiple lines.
        tag : str, optional
            Tag associated to the target. Default is ''.
        """

        assert isinstance(tar, str), 'Only strings are supported for tar'
        assert len(tar) == 3, (
            'Only terms of the R-matrix in the form "r11", "r12", "r21", "r22", etc'
            ' are supported')

        Target.__init__(self, tar=self.compute, value=value, tag=tag, **kwargs)

        self.term = tar
        if end is None:
            raise NotImplementedError('end cannot be None')
            end = '__ele_stop__'
        if start is None:
            raise NotImplementedError('start cannot be None')
            start = '__ele_start__'
        self.end = end
        self.start = start

    def __repr__(self):
        return f'{self.term}({self.start}, {self.end}, val={self.value}, tol={self.tol}, weight={self.weight})'

    def compute(self, tw):

        assert isinstance(self.term, str), 'Only strings are supported for tar'
        assert len(self.term) == 3, (
            'Only terms of the R-matrix in the form "r11", "r12", "r21", "r22", etc'
            ' are supported')

        if hasattr(tw._data, 'attrs') and self.tag in tw._data.attrs:
            return tw._data.attrs[self.tag]

        if self.start is xt.START:
            self.start = tw.name[0]

        if self.end is xt.END:
            self.end = '_end_point'

        rmat = tw.get_R_matrix(self.start, self.end)

        ii = int(self.term[1]) - 1
        jj = int(self.term[2]) - 1

        assert ii >= 0 and ii < 6, 'Invalid R-matrix term'
        assert jj >= 0 and jj < 6, 'Invalid R-matrix term'

        return rmat[ii, jj]

class TargetRmatrix(TargetSet):

    def __init__(self, tars=None, value=None,start=None, end=None,
        r11=None, r12=None, r13=None, r14=None, r15=None, r16=None,
        r21=None, r22=None, r23=None, r24=None, r25=None, r26=None,
        r31=None, r32=None, r33=None, r34=None, r35=None, r36=None,
        r41=None, r42=None, r43=None, r44=None, r45=None, r46=None,
        r51=None, r52=None, r53=None, r54=None, r55=None, r56=None,
        r61=None, r62=None, r63=None, r64=None, r65=None, r66=None,
        **kwargs):

        if tars is not None:
            raise NotImplementedError
        if value is not None:
            raise NotImplementedError

        tag = kwargs.pop('tag', None)

        r_elems = {
            'r11': r11, 'r12': r12, 'r13': r13, 'r14': r14, 'r15': r15, 'r16': r16,
            'r21': r21, 'r22': r22, 'r23': r23, 'r24': r24, 'r25': r25, 'r26': r26,
            'r31': r31, 'r32': r32, 'r33': r33, 'r34': r34, 'r35': r35, 'r36': r36,
            'r41': r41, 'r42': r42, 'r43': r43, 'r44': r44, 'r45': r45, 'r46': r46,
            'r51': r51, 'r52': r52, 'r53': r53, 'r54': r54, 'r55': r55, 'r56': r56,
            'r61': r61, 'r62': r62, 'r63': r63, 'r64': r64, 'r65': r65, 'r66': r66,
        }

        tol = kwargs.pop('tol', None)

        self.targets = []
        for kk, vv in r_elems.items():
            thistol = tol
            if thistol is not None:
                if kk[1] in ['2', '4']:
                    thistol *= 1e-2
                if kk[2] in ['2', '4']:
                    thistol *= 1e+2
            if vv is not None:
                if tag is not None:
                    this_tag = tag
                else:
                    this_tag = kk
                self.targets.append(TargetRmatrixTerm(kk, vv, start=start, end=end,
                                                      tol=thistol, tag=this_tag,
                                                      **kwargs))


def match_line(line, vary, targets, solve=True, assert_within_tol=True,
                  compensate_radiation_energy_loss=False,
                  solver_options={}, allow_twiss_failure=True,
                  restore_if_fail=True, verbose=False,
                  n_steps_max=20, default_tol=None,
                  solver=None, check_limits=True,
                  name="",
                  **kwargs):

    opt = OptimizeLine(line, vary, targets,
                        assert_within_tol=assert_within_tol,
                        compensate_radiation_energy_loss=compensate_radiation_energy_loss,
                        solver_options=solver_options,
                        allow_twiss_failure=allow_twiss_failure,
                        restore_if_fail=restore_if_fail, verbose=verbose,
                        n_steps_max=n_steps_max, default_tol=default_tol,
                        solver=solver, check_limits=check_limits,
                        name=name,
                        **kwargs)

    if solve:
        opt.solve()

    return opt


class Action(xd.Action):

    _target_class = Target

    def __init__(self, callable, **kwargs):
        self.callable = callable
        self.kwargs = kwargs

    def run(self, allow_failure=False):
        return self.callable(**self.kwargs)

    def __call__(self, **kwargs):
        return self.run(**kwargs)

class ActionTwiss(xd.Action):

    def __init__(self, line, allow_twiss_failure=False,
                 compensate_radiation_energy_loss=False,
                 **kwargs):
        self.line = line
        self.kwargs = kwargs
        self.allow_twiss_failure = allow_twiss_failure
        self.compensate_radiation_energy_loss = compensate_radiation_energy_loss
        self._already_prepared = False

    def prepare(self, force=False):

        if self._already_prepared and not force:
            return

        line = self.line
        kwargs = self.kwargs

        ismultiline = isinstance(line, (xt.Multiline, xt.Environment, xt.MultilineLegacy))

        # Forbid specifying init through kwargs for Multiline
        if ismultiline:
            for kk in VARS_FOR_TWISS_INIT_GENERATION:
                if kk in kwargs:
                    raise ValueError(
                        f'`{kk}` cannot be specified for a Multiline match. '
                        f'Please provide a TwissInit object for each line instead.')

        # Handle init from table
        if ismultiline:

            line_names = kwargs.get('lines', line.line_names)
            none_list = [None] * len(line_names)
            twinit_list = kwargs.get('init', none_list)
            ele_start_list = kwargs.get('start', none_list)
            ele_stop_list = kwargs.get('end', none_list)

            assert isinstance(twinit_list, list)
            assert isinstance(ele_start_list, list)
            assert isinstance(ele_stop_list, list)

            for ii, twinit in enumerate(twinit_list):
                if isinstance(twinit, xt.MultiTwiss):
                    twinit_list[ii] = twinit[line_names[ii]]
        else:
            twinit_list = [kwargs.get('init', None)]
            ele_start_list = [kwargs.get('start', None)]
            ele_stop_list = [kwargs.get('end', None)]

            for ii, twinit in enumerate(twinit_list):
                if isinstance(twinit, xt.TwissInit):
                    twinit_list[ii] = twinit.copy()
                elif isinstance(twinit, str):
                    assert twinit == 'periodic' or twinit == 'periodic_symmetric'

        if ismultiline:
            kwargs['init'] = twinit_list
            kwargs['_keep_initial_particles'] = len(line_names) * [True]
        else:
            kwargs['init'] = twinit_list[0]
            kwargs['_keep_initial_particles'] = True

        tw0 = line.twiss(**kwargs)
        self._tw0 = tw0

        if ismultiline:
            kwargs['_initial_particles'] = len(line_names) * [None]
            for ii, llnn in enumerate(line_names):
                self.kwargs['init'][ii] = tw0[llnn].completed_init
                if not tw0[llnn].periodic:
                    kwargs['_initial_particles'][ii] = tw0[llnn]._data.get('_initial_particles', None)
        else:
            self.kwargs['init'] = tw0.completed_init
            for kk in VARS_FOR_TWISS_INIT_GENERATION:
                kwargs.pop(kk, None)
            if not(tw0.periodic):
                kwargs['_initial_particles'] = tw0._data.get(
                                        '_initial_particles', None)

        self.kwargs = kwargs

        self._already_prepared = True

    def run(self, allow_failure=True):
        if self.compensate_radiation_energy_loss:
            if isinstance(self.line, (xt.Multiline, xt.Environment, xt.MultilineLegacy)):
                raise NotImplementedError(
                    'Radiation energy loss compensation is not yet supported'
                    ' for Multiline')
            self.line.compensate_radiation_energy_loss(verbose=False)
        if not self.allow_twiss_failure or not allow_failure:
            out = self.line.twiss(**self.kwargs)
        else:
            try:
                out = self.line.twiss(**self.kwargs)
            except Exception as ee:
                if allow_failure:
                    return 'failed'
                else:
                    raise ee
        out.line = self.line
        return out

class MeritFunctionLine(xd.MeritFunctionForMatch):
    def __init__(
            self,
            merit_function_match,
            use_tpsa=False,
    ):

        # Preserve Xdeps' initial evaluation and target layout without
        # evaluating any actions again.
        self.__dict__.update(vars(merit_function_match))
        self.use_tpsa = use_tpsa
        if use_tpsa and any(isinstance(r, slice) for r in getattr(self, '_target_rows', ())):
            raise NotImplementedError('TPSA matching requires scalar targets')

    def get_jacobian(self, x=None, f0=None):
        if self.use_tpsa:
            return self.get_jacobian_tpsa(x)
        else:
            return super().get_jacobian(x, f0=f0)

    def set_jacobian_flag(self, flag):
        """Solver hint: the upcoming eval is a Jacobian point (build the parametric map)
        or a value-only line-search eval (build the cheap map). Harmless for non-TPSA."""
        if not self.use_tpsa:
            return
        for a in self.actions:
            if hasattr(a, "set_build_parametric"):
                a.set_build_parametric(flag)

    def get_jacobian_tpsa(self, x=None):
        # Either TPSA action (MAD-NG or native GTPSA) exposes acquire_jacobian().
        action = None
        for a in self.actions:
            if hasattr(a, 'acquire_jacobian'):
                action = a
                break
        if action is None:
            raise RuntimeError('No TPSA action (with acquire_jacobian) found in actions '
                               'for TPSA jacobian computation')

        # acquire_jacobian() reads the Jacobian as the linear part of the
        # differential-algebra map from the last MAD-NG track.
        # Re-track only if different point requested, to avoid redundant MAD-NG calls: self(x) re-tracks at x
        if x is not None and not np.allclose(x, self._get_x(), rtol=1e-12, atol=0):
            self(x)

        jacobian = action.acquire_jacobian()

        for i, tar in enumerate(self.targets):
            jacobian[i] *= tar.weight

        return jacobian

class OptimizeLine(xd.Optimize):

    def __init__(self, line, vary, targets, assert_within_tol=True,
                    compensate_radiation_energy_loss=False,
                    solver_options={}, allow_twiss_failure=True,
                    restore_if_fail=True, verbose=False,
                    n_steps_max=20, default_tol=None,
                    solver=None, check_limits=True,
                    action_twiss=None, action_twiss_tpsa=None,
                    use_tpsa=False, tpsa_backend='madng', name="",
                    action_results=None,
                    show_call_counter=True,
                    **kwargs):

        if hasattr(targets, 'values'): # dict like
            targets = list(targets.values())

        if not isinstance(targets, (list, tuple)):
            targets = [targets]

        # Flatten targets and assign tags for TargetRMatrixTerms if multiple
        targets_flatten = []
        start_end_tuple_set = list()
        rmat_index = 0
        if any(isinstance(tt, (TargetRmatrixTerm, TargetRmatrix)) for tt in targets):
            for tt in targets:
                if isinstance(tt, TargetRmatrixTerm):
                    if (tt.start, tt.end) in start_end_tuple_set:
                        rmat_index = start_end_tuple_set.index((tt.start, tt.end))
                    else:
                        rmat_index = len(start_end_tuple_set)
                        start_end_tuple_set.append((tt.start, tt.end))
                    tt.rtag = f'{rmat_index}_{tt.term}'
                elif isinstance(tt, TargetRmatrix):
                    if (tt.targets[0].start, tt.targets[0].end) in start_end_tuple_set:
                        rmat_index = start_end_tuple_set.index((tt.targets[0].start, tt.targets[0].end))
                    else:
                        rmat_index = len(start_end_tuple_set)
                        start_end_tuple_set.append((tt.targets[0].start, tt.targets[0].end))
                    for sub_tt in tt.targets:
                        sub_tt.rtag = f'{rmat_index}_{sub_tt.term}'

        for tt in targets:
            if isinstance(tt, xd.TargetList):
                for tt1 in tt.targets:
                    targets_flatten.append(tt1.copy())
            else:
                targets_flatten.append(tt.copy())

        aux_vary = []

        # part of the `auxvar` experimental code
        # if isinstance(tt.value, (GreaterThan, LessThan)):
        #     if tt.value.mode == 'auxvar':
        #         aux_vary.append(tt.value.gen_vary(aux_vary_container))
        #         aux_vary_container[aux_vary[-1].name] = 0
        #         val = tt.runeval()
        #         if val > 0:
        #             aux_vary_container[aux_vary[-1].name] = np.sqrt(val)

        if not isinstance(vary, (list, tuple)):
            vary = [vary]

        if use_tpsa and any(getattr(t, 'labels', None) is not None for t in targets_flatten):
            raise NotImplementedError('TPSA matching requires scalar targets')

        vary = list(vary) + aux_vary

        vary_flatten = _flatten_vary(vary)
        _complete_vary_with_info_from_line(vary_flatten, line)

        for tt in targets_flatten:

            # Handle action
            if tt.action is None:
                if use_tpsa:
                    if action_twiss_tpsa is None:
                        if tpsa_backend == 'madng_tpsa':
                            from .tpsa.match_action import ActionTpsaTrack

                            action_twiss_tpsa = ActionTpsaTrack(
                                line,
                                [v.name for v in vary_flatten],
                                targets_flatten,
                                **kwargs,
                            )
                        elif tpsa_backend == 'madng':
                            from .madng_interface import ActionTwissMadngTPSA

                            action_twiss_tpsa = ActionTwissMadngTPSA(
                                line,
                                [v.name for v in vary_flatten],
                                targets_flatten,
                                {},
                                sum_rmat_tar=len(start_end_tuple_set),
                                **kwargs,
                            )
                        else:
                            raise ValueError(
                                f"unknown tpsa_backend {tpsa_backend!r}; "
                                f"use 'madng' or 'madng_tpsa'")
                        action_twiss_tpsa.prepare()
                    tt.action = action_twiss_tpsa
                else:
                    if action_twiss is None:
                        action_twiss = ActionTwiss(
                            line, allow_twiss_failure=allow_twiss_failure,
                            compensate_radiation_energy_loss=compensate_radiation_energy_loss,
                            **kwargs)
                        action_twiss.prepare()
                    tt.action = action_twiss

            # Handle at
            if isinstance(tt.tar, tuple):
                tt_name = tt.tar[0] # `at` is present
                tt_at = tt.tar[1]
            else:
                tt_name = tt.tar
                tt_at = None
            if tt_at is not None and isinstance(tt_at, _LOC):
                assert isinstance(tt.action, ActionTwiss)
                tt.action.prepare() # does nothing if already prepared
                tw0 = tt.action._tw0[tt.line] if tt.line else tt.action._tw0
                this_line = tt.action.line[tt.line] if tt.line else tt.action.line
                if isinstance(tt_at, _LOC):
                    tt_at= tw0['name', {'START':0, 'END':-1}[tt_at.name]]
                    # If _end_point is preceded by a marker, use the marker
                    if tt_at == '_end_point' and len(tw0.name) > 1:
                        nn_prev = tw0['name', -2]
                        nn_env_prev = tw0['env_name', -2]
                        if isinstance(this_line[nn_env_prev], xt.Marker):
                            tt_at= nn_prev
                tt.tar = (tt_name, tt_at)

            # Handle value
            if isinstance(tt.value, xt.MultiTwiss):
                tt.value = tt.value[tt.line]
            if isinstance(tt.value, xt.TwissTable):
                # The reference and the action may have different end points.
                if tt_at == '_end_point' or (
                        isinstance(tt_at, list) and '_end_point' in tt_at):
                    raise ValueError('TwissTable target value cannot be used with at=_end_point')
                tt.value = tt.tar(tt.value) if callable(tt.tar) else tt.value[tt.tar]

            # Handle weight
            if tt.weight is None:
                tt.weight = XTRACK_DEFAULT_WEIGHTS.get(tt_name, 1.)
            if tt.tol is None:
                if default_tol is None:
                    tt.tol = XTRACK_DEFAULT_TOL
                elif isinstance(default_tol, dict):
                    tt.tol = default_tol.get(tt_name,
                                        default_tol.get(None, XTRACK_DEFAULT_TOL))
                else:
                    tt.tol = default_tol


        xd.Optimize.__init__(self,
                        vary=vary_flatten, targets=targets_flatten, solver=solver,
                        verbose=verbose, assert_within_tol=assert_within_tol,
                        solver_options=solver_options,
                        n_steps_max=n_steps_max,
                        restore_if_fail=restore_if_fail,
                        check_limits=check_limits,
                        name=name,
                        action_results=action_results,
                        show_call_counter=show_call_counter,
                        _printer=_print)

        _err = MeritFunctionLine(self._err, use_tpsa=use_tpsa)
        self.line = line
        self.action_twiss = action_twiss
        self.default_tol = default_tol
        self._err = _err

    def clone(self, add_targets=None, add_vary=None,
              remove_targets=None, remove_vary=None,
              name=None):

        if hasattr(add_targets, 'copy'):
            add_targets = add_targets.copy()

        if hasattr(add_vary, 'copy'):
            add_vary = add_vary.copy()

        if hasattr(add_targets, 'values'): # dict like
            add_targets = list(add_targets.values())

        if hasattr(add_vary, 'values'): # dict like
            add_vary = list(add_vary.values())

        if name is None:
            name = self.name

        assert remove_targets in [None, True, False]
        assert remove_vary in [None, True, False]

        targets = list(self.targets.copy())
        if remove_targets:
            targets = []
        if add_targets is not None:
            if not isinstance(add_targets, (list, tuple)):
                add_targets = [add_targets]
            targets.extend(add_targets)

        vary = list(self.vary.copy())
        if remove_vary:
            vary = []
        if add_vary is not None:
            if not isinstance(add_vary, (list, tuple)):
                add_vary = [add_vary]
            vary.extend(add_vary)

        out = self.__class__(
            line = self.line,
            vary=vary,
            targets=targets,
            default_tol=self.default_tol,
            restore_if_fail=self.restore_if_fail,
            verbose=self._err.verbose,
            assert_within_tol=self.assert_within_tol,
            n_steps_max=self.n_steps_max,
            check_limits=self.check_limits,
            action_twiss=self.action_twiss,
            name=name,
        )
        out.rcond = self.rcond
        return out

    def plot(self, *args, **kwargs):
        return self.action_twiss.run().plot(*args, **kwargs)

    def step(
        self,
        n_steps=1,
        take_best=True,
        enable_target=None,
        enable_vary=None,
        enable_vary_name=None,
        disable_target=None,
        disable_vary=None,
        disable_vary_name=None,
        rcond=None,
        sing_val_cutoff=None,
        verbose=None,
        broyden=False,
        cleanup_madng_tpsa=False,
        action_results=None,
    ):
        super().step(n_steps, take_best, enable_target, enable_vary, enable_vary_name, disable_target,
                     disable_vary, disable_vary_name, rcond, sing_val_cutoff, verbose, broyden,
                     action_results=action_results)

        if cleanup_madng_tpsa and self._err.use_tpsa:
            for a in self.actions:
                if hasattr(a, "cleanup"):
                    a.cleanup()
                    break

    def solve(self, n_steps=None, verbose=None, take_best=True, rcond=None, sing_val_cutoff=None,
              broyden=False, cleanup_madng_tpsa=True, action_results=None):
        super().solve(n_steps, verbose, take_best, rcond, sing_val_cutoff, broyden,
                      action_results=action_results)

        if cleanup_madng_tpsa and self._err.use_tpsa:
            for a in self.actions:
                if hasattr(a, "cleanup"):
                    a.cleanup()
                    break

def _flatten_vary(vary):
    vary_flatten = []
    for vv in vary:
        if isinstance(vv, xd.VaryList):
            for vv1 in vv.vary_objects:
                vary_flatten.append(vv1)
        else:
            vary_flatten.append(vv)
    return vary_flatten

def _complete_vary_with_info_from_line(vary, line):
    for vv in vary:
        if vv.container is None:
            vv.container = line.vars
            vv._complete_limits_and_step_from_defaults()

def closed_orbit_correction(line, line_co_ref, correction_config,
                            solver=None, verbose=False, restore_if_fail=True):

    opts = {}
    for corr_name, corr in correction_config.items():
        _print('Correcting', corr_name)
        with xt.line._temp_knobs(line, corr['ref_with_knobs']):
            tw_ref = line_co_ref.twiss(method='4d', zeta0=0, delta0=0)
        vary = [xt.Vary(vv, step=1e-9) for vv in corr['vary']]
        targets = []
        for tt in corr['targets']:
            assert isinstance(tt, str), 'For now only strings are supported for targets'
            for kk in ['x', 'px', 'y', 'py']:
                targets.append(xt.Target(kk, at=tt, value=tw_ref[kk, tt], tol=1e-9))

        assert isinstance(corr['start'], str)

        if not line._has_valid_tracker():
            line.build_tracker()

        opt = line.match(
            solve=False,
            solver=solver,
            verbose=verbose,
            restore_if_fail=restore_if_fail,
            vary=vary,
            targets=targets,
            init=xt.TwissInit(
                line=line,
                element_name=corr['start'],
                x=tw_ref['x', corr['start']],
                px=tw_ref['px', corr['start']],
                y=tw_ref['y', corr['start']],
                py=tw_ref['py', corr['start']],
                zeta=tw_ref['zeta', corr['start']],
                delta=tw_ref['delta', corr['start']],
            ),
            start=corr['start'], end=corr['end'])
        opt.solve()
        opts[corr_name] = opt
        _print()
    return opts

def match_knob_line(line, knob_name, vary, targets, knob_value_start,
                    knob_value_end, run=True, **kwargs):

    knob_opt = KnobOptimizer(line, knob_name, vary, targets,
                    knob_value_start, knob_value_end,
                    **kwargs)
    if run:
        knob_opt.solve()
        knob_opt.generate_knob()
    return knob_opt

class KnobOptimizer:
    """
    Optimizer used by :meth:`xtrack.Line.match_knob`.

    The object drives the optimization of the auxiliary variables used to build
    a new knob. It provides the same methods as :class:`xdeps.Optimize`,
    so methods such as :meth:`xdeps.Optimize.solve`,
    :meth:`xdeps.Optimize.target_status`, :meth:`xdeps.Optimize.vary_status`,
    :meth:`xdeps.Optimize.log` and :meth:`xdeps.Optimize.reload` can be used
    directly on the :class:`KnobOptimizer <xtrack.match.KnobOptimizer>`
    instance.

    After solving, call
    :meth:`generate_knob <xtrack.match.KnobOptimizer.generate_knob>` to define
    the linear knob.

    Attributes
    ----------
    line : xtrack.Line
        Line on which the knob is defined.
    knob_name : str
        Name of the knob to be generated.
    knob_value_start : float
        Knob value corresponding to the line state before matching.
    knob_value_end : float
        Knob value corresponding to the matched line state.
    opt : xdeps.Optimize
        Optimizer used to match the auxiliary variables.
    """

    def __init__(self, line, knob_name, vary, targets,
                    knob_value_start, knob_value_end,
                    **kwargs):
        """
        Create a knob optimizer.

        Parameters
        ----------
        line : xtrack.Line
            Line on which the knob will be defined.
        knob_name : str
            Name of the knob to be generated.
        vary : Vary or list of Vary
            Existing variables used to match the requested targets.
        targets : Target or list of Target
            Targets to be matched when the knob is set to
            ``knob_value_end``.
        knob_value_start : float
            Knob value corresponding to the line state before matching.
        knob_value_end : float
            Knob value corresponding to the matched line state.
        **kwargs
            Additional arguments passed to :meth:`xtrack.Line.match`.

        Examples
        --------
        .. code-block:: python

            import xpart as xp
            import xtrack as xt
            from xtrack.match import KnobOptimizer

            env = xt.Environment()
            env['kqf'] = 0.20
            env['kqd'] = -0.20
            env.new('qf', xt.Multipole, knl=[0, 'kqf'], length=0.1)
            env.new('qd', xt.Multipole, knl=[0, 'kqd'], length=0.1)
            env.new('dr', xt.Drift, length=1.0)

            line = env.new_line(components=['dr', 'qf', 'dr', 'qd'] * 8)
            line.particle_ref = xp.Particles(
                p0c=7e9, mass0=xp.PROTON_MASS_EV)
            line.build_tracker()
            tw0 = line.twiss(method='4d')

            opt = KnobOptimizer(
                line=line,
                knob_name='qx_knob',
                knob_value_start=tw0.qx,
                knob_value_end=tw0.qx + 1e-3,
                vary=xt.Vary('kqf', step=1e-6),
                targets=xt.Target('qx', tw0.qx + 1e-3, tol=1e-6),
                method='4d',
                verbose=False)
            opt.solve()
            opt.generate_knob()
        """

        if not isinstance (vary, (list, tuple)):
            vary = [vary]

        vary_flatten = _flatten_vary(vary)
        _complete_vary_with_info_from_line(vary_flatten, line)

        vary_aux = []
        for vv in vary_flatten:
            aux_name = vv.name + '_from_' + knob_name
            if (aux_name in line.vars
                and line.vars[vv.name]._expr is not None
                and (line.vars[aux_name] in
                         line.vars[vv.name]._expr._get_dependencies())):
                # reset existing term in expression
                line.vars[aux_name] = 0
            else:
                # create new term in expression
                line.vars[aux_name] = 0
                line.vars[vv.name] += line.vars[aux_name]

            vv_aux = vv.__dict__.copy()
            vv_aux['name'] = aux_name
            vary_aux.append(xt.Vary(**vv_aux))

        opt = line.match(vary=vary_aux, targets = targets, solve=False, **kwargs)

        object.__setattr__(self, 'opt', opt)
        self.line = line
        self.knob_name = knob_name
        self.knob_value_start = knob_value_start
        self.knob_value_end = knob_value_end

    def __getattr__(self, attr):
        return getattr(self.opt, attr)

    def __setattr__(self, attr, value):
        if hasattr(self.opt, attr):
            setattr(self.opt, attr, value)
        else:
            object.__setattr__(self, attr, value)

    def __dir__(self):
        return object.__dir__(self) + dir(self.opt)

    def generate_knob(self):
        """
        Generate the knob expression from the matched auxiliary variables.

        The generated knob is linear between ``knob_value_start`` and
        ``knob_value_end``. The line variables listed in ``vary`` receive an
        added expression term controlled by ``knob_name``.
        """
        self.line.vars[self.knob_name] = self.knob_value_end
        for vv in self.vary:
            var_value = self.line.vars[vv.name]._value
            self.line.vars[vv.name] = (
                var_value / (self.knob_value_end - self.knob_value_start)
                * (self.line.vars[self.knob_name]))
            if self.knob_value_start != 0:
                self.line.vars[vv.name] -= (
                    var_value / (self.knob_value_end - self.knob_value_start)
                    * self.knob_value_start)

        self.line.vars[self.knob_name] = self.knob_value_start

        _print('Generated knob: ', self.knob_name, '                      ')

def opt_from_callable(function, x0, steps, tar, tols):

    '''Optimize a generic callable'''

    opt = xd.Optimize.from_callable(
        function, x0, tar, steps=steps, tols=tols,
        show_call_counter=False, _printer=_print)
    return opt
