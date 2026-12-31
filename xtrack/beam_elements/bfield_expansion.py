# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import xobjects as xo

from ..base_element import BeamElement
from ._common import _for_docstring_alignment, SynchrotronRadiationRecord
from ..random import RandomUniformAccurate, RandomExponential

_INTEGRATORS = ('rk4', 'boris')  # Indices are stored in the Xobject.
_FIELD_VALUE_NAMES = (
    'phi',
    'Bx', 'By', 'Bs',
    'Ax', 'Ay', 'As',
    'dAx_dx', 'dAx_dy', 'dAx_ds',
    'dAs_dx', 'dAs_dy', 'dAs_ds',
)
_FIELD_VALUE_DTYPE = np.dtype([
    (name, np.float64) for name in _FIELD_VALUE_NAMES
])
_SCALAR_STRENGTHS = tuple(f'k{i}{skew}' for skew in ('', 's') for i in range(4))


def _scalar_strength_property(name):
    def get(self):
        return getattr(self, '_' + name)

    def set(self, value):
        setattr(self, '_' + name, value)
        self._update_expansion()

    return property(get, set)


def _bfield_expansion_get_field(element, x, y, s_local):
    """Run a field-expansion evaluation kernel on broadcast input arrays."""
    context = element._context

    def _to_numpy(value):
        if isinstance(value, context.nplike_array_type):
            value = context.nparray_from_context_array(value)
        return np.asarray(value, dtype=np.float64)

    x_arr, y_arr, s_arr = np.broadcast_arrays(
        _to_numpy(x), _to_numpy(y), _to_numpy(s_local) + element.s_start)
    output_shape = x_arr.shape
    n_points = x_arr.size

    if not element.straight and np.any(1.0 + element.h * x_arr == 0.0):
        raise ValueError("x contains a point on the singular curved coordinate axis")

    field_values = context.zeros(
        n_points * len(_FIELD_VALUE_NAMES), dtype=np.float64)

    if n_points:
        x_context = context.nparray_to_context_array(
            np.ascontiguousarray(x_arr).reshape(-1))
        y_context = context.nparray_to_context_array(
            np.ascontiguousarray(y_arr).reshape(-1))
        s_context = context.nparray_to_context_array(
            np.ascontiguousarray(s_arr).reshape(-1))

        element.compile_kernels(only_if_needed=True)
        kernel = context.kernels[element._field_evaluation_kernel_name]
        kernel(
            el=element,
            x=x_context,
            y=y_context,
            s=s_context,
            n_points=n_points,
            field_values=field_values,
        )

    field_values = context.nparray_from_context_array(field_values)
    return np.asarray(field_values).view(_FIELD_VALUE_DTYPE).reshape(output_shape)


class _BFieldExpansionArray(np.lib.mixins.NDArrayOperatorsMixin):
    """Fixed-shape coefficient view with controlled writes, including slices.

    NumPy conversions are detached copies: writable buffer views would bypass
    the expansion-cache update. All writes through this view notify the element.
    """

    def __init__(self, element, name, indices=None, readonly=False):
        self._element = element
        self._name = name
        shape = getattr(element, '_' + name).shape
        self._indices = (np.arange(np.prod(shape)).reshape(shape)
                         if indices is None else indices)
        self._readonly = readonly
        self._inplace_result = False

    @property
    def shape(self):
        return self._indices.shape

    @property
    def size(self):
        return self._indices.size

    @property
    def ndim(self):
        return self._indices.ndim

    @property
    def dtype(self):
        return np.dtype(np.float64)

    def __len__(self):
        return len(self._indices)

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __array__(self, dtype=None, copy=None):
        values = self._element._context.nparray_from_context_array(
            getattr(self._element, '_' + self._name))
        return np.array(values.ravel()[self._indices], dtype=dtype, copy=True)

    def __repr__(self):
        return repr(np.asarray(self))

    def __getitem__(self, index):
        indices = self._indices[index]
        if np.isscalar(indices):
            return np.asarray(self)[index]
        return type(self)(self._element, self._name, indices, self._readonly)

    def __setitem__(self, index, value):
        if self._readonly:
            raise ValueError(f'{self._name} is read-only')
        self._element._set_coefficients(self._name, self._indices[index], value)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        outputs = kwargs.get('out', ())
        targets = outputs if method != 'at' else inputs[:1]
        for target in targets:
            if isinstance(target, type(self)) and target._readonly:
                raise ValueError(f'{target._name} is read-only')
        arrays = tuple(np.asarray(v) if isinstance(v, type(self)) else v
                       for v in inputs)
        if outputs:
            kwargs['out'] = tuple(np.asarray(v) if isinstance(v, type(self)) else v
                                  for v in outputs)
        result = getattr(ufunc, method)(*arrays, **kwargs)
        if method == 'at' and isinstance(inputs[0], type(self)):
            inputs[0][...] = arrays[0]
        for original, updated in zip(outputs, kwargs.get('out', ())):
            if isinstance(original, type(self)):
                original[...] = updated
                original._inplace_result = True
        if outputs:
            results = result if ufunc.nout > 1 else (result,)
            results = tuple(original if original is not None else value
                            for original, value in zip(outputs, results))
            return results[0] if ufunc.nout == 1 else results
        return result

    def copy(self):
        return np.asarray(self)

    def _to_dict(self):
        return self.copy()

    def tolist(self):
        return self.copy().tolist()

    def reshape(self, *shape):
        return type(self)(self._element, self._name,
                          self._indices.reshape(*shape), self._readonly)

    def fill(self, value):
        self[...] = value


class _BFieldExpansionGeometry:
    _geometry_rename = {
        'length': '_length',
        'h': '_h',
        'straight': '_straight',
        'angle': '_angle',
        's_start': '_s_start',
        'num_phi': '_num_phi',
        'num_integration_steps': '_num_integration_steps',
        'integrator': '_integrator',
        'na': '_na',
        'nb': '_nb',
        'deg': '_deg',
        'knc': '_knc',
        'ksc': '_ksc',
        'ksolc': '_ksolc',
        'scale_polynomial': '_scale_polynomial',
        'knl': '_knl',
        'ksl': '_ksl',
        'ksoll': '_ksoll',
        **{name: '_' + name for name in _SCALAR_STRENGTHS},
    }

    k0 = _scalar_strength_property('k0')
    k1 = _scalar_strength_property('k1')
    k2 = _scalar_strength_property('k2')
    k3 = _scalar_strength_property('k3')
    k0s = _scalar_strength_property('k0s')
    k1s = _scalar_strength_property('k1s')
    k2s = _scalar_strength_property('k2s')
    k3s = _scalar_strength_property('k3s')

    @property
    def na(self):
        return self._na

    @property
    def nb(self):
        return self._nb

    @property
    def deg(self):
        return self._deg

    @property
    def order(self):
        """Highest polynomial multipole order, fixed by knc/ksc row counts.

        The independent scalar and integrated hard-edge strengths can include
        higher orders; their capacity is also reserved at construction.
        """
        return max(self.na, self.nb) - 1

    @staticmethod
    def _normalize_array_input(name, values):
        # Keep expression objects intact when called by Environment before
        # parsing. Each matrix has its own width; only ragged rows need padding.
        if name not in ('ksc', 'knc', 'ksolc', 'knl', 'ksl'):
            return values
        if values is None:
            values = []
        if name not in ('ksc', 'knc'):
            return values
        rows = np.asarray(values, dtype=object)
        if rows.ndim == 2:
            return rows if rows.size else np.zeros((0, 1))
        if rows.ndim == 1:
            if not rows.size:
                # Xobjects needs a nonzero inner dimension for array strides.
                # Zero rows still allocate no coefficient values.
                return np.zeros((0, 1))
            if all(np.ndim(row) == 1 for row in rows):
                width = max(map(len, rows))
                if not width:
                    return np.zeros((0, 1))
                normalized = np.zeros((len(rows), width), dtype=object)
                for i, row in enumerate(rows):
                    normalized[i, :len(row)] = row
                return normalized
        raise ValueError(f'{name} must be a two-dimensional array or a list of rows')

    @classmethod
    def _coefficient_arrays(cls, ksc, knc, ksolc, knl, ksl):
        transverse = [np.asarray(cls._normalize_array_input(name, values),
                                 dtype=np.float64)
                      for name, values in [('ksc', ksc), ('knc', knc)]]

        vectors = []
        for name, values in [('ksolc', ksolc), ('knl', knl), ('ksl', ksl)]:
            values = [] if values is None else values
            values = np.asarray(values, dtype=np.float64)
            if values.ndim != 1:
                raise ValueError(f'{name} must be a one-dimensional array')
            vectors.append(values)
        return (*transverse, *vectors)

    @staticmethod
    def _resolve_num_phi(num_phi, ksc_shape, knc_shape, nsol, nnl, nsl, straight):
        if isinstance(num_phi, str) and num_phi == 'auto':
            # For a seed x**m*s**d in phi_p (p=0 or 1), the straight
            # recurrence -(d_x**2 + d_s**2) terminates at
            # phi_{p + 2*(m//2 + d//2)}. Keep one more y power for Ax/As.
            # Use allocated shapes, not nonzero entries, so subsequent
            # coefficient updates and deferred expressions remain covered.
            na, width_a = ksc_shape
            nb, width_b = knc_shape
            phi_even = 2 * (na // 2 + (width_a - 1) // 2) if na else 0
            phi_odd = 1 + 2 * ((nb - 1) // 2 + (width_b - 1) // 2) if nb else 0
            phi_even = max(phi_even, 2 * (nsl // 2))
            phi_odd = max(phi_odd, 1 + 2 * ((nnl - 1) // 2) if nnl else 0)
            # Only the solenoid profile needs an extra potential degree.
            num_phi = max(phi_even, phi_odd, 2 * (nsol // 2)) + 1
            # Independent k0..k3 and k0s..k3s must remain writable even if
            # the supplied profiles have fewer rows. Their degree is zero.
            num_phi = max(num_phi, 5)
            if not straight:
                # D_h = D_0 + h*(d_x - 2*x*d_s**2) + O(h**2).
                # One insertion of the linear-h operator permits at most
                # one extra recurrence step, i.e. two extra powers of y.
                num_phi += 2
        if not isinstance(num_phi, (int, np.integer)) or num_phi < 0:
            raise ValueError("num_phi must be 'auto' or a nonnegative integer")
        return int(num_phi)

    @property
    def num_phi(self):
        """Resolved expansion order, fixed by the allocated coefficient cache."""
        return self._num_phi

    @num_phi.setter
    def num_phi(self, value):
        value = self._resolve_num_phi(
            value, self.ksc.shape, self.knc.shape, len(self.ksolc),
            len(self.knl), len(self.ksl), self.straight)
        # Environment.new writes constructor arguments back to the element.
        # Accept the same order (including 'auto'), but do not invalidate
        # the allocated cache or references from existing slices.
        if value != self._num_phi:
            raise ValueError('num_phi is fixed at construction; create a new '
                             'BFieldExpansion to change the expansion order')

    @property
    def knc(self):
        return _BFieldExpansionArray(self, 'knc')

    @knc.setter
    def knc(self, value):
        self._check_inplace_result('knc', value)

    @property
    def ksc(self):
        return _BFieldExpansionArray(self, 'ksc')

    @ksc.setter
    def ksc(self, value):
        self._check_inplace_result('ksc', value)

    @property
    def ksolc(self):
        return _BFieldExpansionArray(self, 'ksolc')

    @ksolc.setter
    def ksolc(self, value):
        self._check_inplace_result('ksolc', value)

    @property
    def scale_polynomial(self):
        """Multiplier for the knc, ksc and ksolc profiles only."""
        return self._scale_polynomial

    @scale_polynomial.setter
    def scale_polynomial(self, value):
        self._scale_polynomial = value
        self._update_expansion()

    def _check_inplace_result(self, name, value):
        # Python assigns the result of e.g. element.knc *= 2 back to the
        # property. Accept that write-back, but never replace an array.
        if (isinstance(value, _BFieldExpansionArray)
                and value._element is self and value._name == name
                and value._inplace_result):
            value._inplace_result = False
            return
        raise AttributeError(f'{name} cannot be reassigned; update {name}[...] instead')

    @property
    def knl(self):
        # These views contain user inputs, not the integrated profile totals.
        # Controlled writes keep the combined field cache up to date.
        return _BFieldExpansionArray(self, 'knl')

    @knl.setter
    def knl(self, value):
        self._set_hard_edge_strengths('knl', value)

    @property
    def ksl(self):
        return _BFieldExpansionArray(self, 'ksl')

    @ksl.setter
    def ksl(self, value):
        self._set_hard_edge_strengths('ksl', value)

    def _set_hard_edge_strengths(self, name, value):
        if (isinstance(value, _BFieldExpansionArray)
                and value._element is self and value._name == name
                and value._inplace_result):
            self._check_inplace_result(name, value)
            return
        values = np.asarray(value, dtype=float)
        shape = getattr(self, '_' + name).shape
        if values.shape != shape:
            raise ValueError(f'{name} must retain its allocated shape {shape}')
        getattr(self, name)[:] = values

    @property
    def ksoll(self):
        return _BFieldExpansionArray(self, 'ksoll', readonly=True)

    def _set_coefficients(self, name, index, value):
        # Environment.new writes an explicit [] back to an empty slice of
        # the newly allocated array, which can now have multiple columns.
        if np.size(index) == 0 and np.size(value) == 0:
            return
        raw = getattr(self, '_' + name)
        coefficients = self._context.nparray_from_context_array(raw).copy()
        coefficients.ravel()[index] = value
        if name in ('knl', 'ksl') and self.length == 0 and np.any(coefficients):
            raise ValueError('Nonzero knl/ksl require a nonzero length')
        raw[:] = self._context.nparray_to_context_array(coefficients)
        self._update_expansion()

    def _update_expansion(self):
        # Both construction kernels accumulate seed coefficients.
        self._c[:] = 0
        self.compute_potential_coefficients(el=self)
        self._update_integrated_strengths()

    def _update_integrated_strengths(self):
        integrated = self._integrate_coefficients('ksolc', self.s_start, self.length)
        self._ksoll[:] = self._context.nparray_to_context_array(integrated)

    def get_total_knl_ksl(self):
        """Return the integrated scaled profiles plus the hard-edge strengths.

        Profiles are integrated from s_start to s_start + length. The
        returned NumPy arrays are detached from the element, padded to
        the same length (at least four entries), and use the usual Xtrack
        integrated-multipole convention.
        """
        return self._get_total_knl_ksl(self.s_start, self.length, weight=1.)

    def _get_total_knl_ksl(self, s_start, length, weight):
        size = max(4, self.nb, self.na, len(self.knl), len(self.ksl))
        totals = []
        for source, hard_edge, skew in [('knc', self.knl, ''),
                                        ('ksc', self.ksl, 's')]:
            integrated = self._integrate_coefficients(source, s_start, length)
            total = np.zeros(size)
            total[:len(integrated)] = integrated
            total[:len(hard_edge)] += weight * np.asarray(hard_edge)
            total[:4] += length * np.array([
                getattr(self, f'k{i}{skew}') for i in range(4)])
            totals.append(total)
        return tuple(totals)

    def _integrate_coefficients(self, name, s_start, length):
        """Integrate a coefficient profile, including scale_polynomial."""
        # Each row uses ascending powers of the polynomial coordinate.
        coefficients = self._context.nparray_from_context_array(
            getattr(self, '_' + name))
        if not coefficients.size:
            return np.zeros(1 if name == 'ksolc' else 0)
        if name == 'ksolc':
            coefficients = coefficients.reshape(1, -1)
        powers = np.arange(1, coefficients.shape[1] + 1)
        weights = ((s_start + length)**powers - s_start**powers) / powers
        return self.scale_polynomial * (coefficients @ weights)

    @property
    def s_start(self):
        return self._s_start

    @s_start.setter
    def s_start(self, value):
        self._s_start = value
        self._update_integrated_strengths()

    @staticmethod
    def _validate_bent_curvature(h):
        if abs(h) <= 1e-4:
            raise ValueError(
                "A curved BFieldExpansion requires |h| > 1e-4. "
                "Create a new BFieldExpansion with h=0 for straight geometry.")

    @property
    def straight(self):
        """Read-only geometry mode, selected at construction from h."""
        return self._straight

    @property
    def angle(self):
        """Read-only bend angle in radians, equal to length * h."""
        return self._angle

    @property
    def length(self):
        return self._length

    @length.setter
    def length(self, value):
        if value == 0 and (np.any(self.knl) or np.any(self.ksl)):
            raise ValueError('Nonzero knl/ksl require a nonzero length')
        self._length = value
        self._angle = self.length * self.h
        # The hard-edge field densities are knl/length and ksl/length.
        self._update_expansion()

    @staticmethod
    def _validate_num_integration_steps(value):
        if value <= 0 or int(value) != value:
            raise ValueError('num_integration_steps must be a positive integer')

    @property
    def ds(self):
        """Integration step length, derived from length and step count."""
        return self.length / self.num_integration_steps

    @property
    def num_integration_steps(self):
        return self._num_integration_steps

    @num_integration_steps.setter
    def num_integration_steps(self, value):
        self._validate_num_integration_steps(value)
        self._num_integration_steps = int(value)

    @property
    def integrator(self):
        return _INTEGRATORS[self._integrator]

    @integrator.setter
    def integrator(self, value):
        self._integrator = self._integrator_index(value, self.straight)

    @staticmethod
    def get_available_integrators():
        """List the integration schemes. Boris requires straight geometry."""
        return list(_INTEGRATORS)

    @staticmethod
    def _integrator_index(value, straight):
        if value == 'boris' and not straight:
            raise ValueError("integrator='boris' requires straight geometry (h=0)")
        if value not in _INTEGRATORS:
            raise ValueError("BFieldExpansion only supports integrator='rk4' or 'boris'")
        return _INTEGRATORS.index(value)

    @property
    def h(self):
        return self._h

    @h.setter
    def h(self, value):
        if self.straight and value != 0:
            raise ValueError('A straight BFieldExpansion requires h=0; '
                             'create a new element for curved geometry')
        if not self.straight:
            self._validate_bent_curvature(value)
        self._h = value
        self._angle = self.length * self.h
        if not self.straight:
            self._update_expansion()


class BFieldExpansion(_BFieldExpansionGeometry, BeamElement):
    """
    Magnetic-field expansion in a straight or curved reference frame.

    Parameters
    ----------
    length : float
        Length in metres along the reference trajectory. Changing length
        preserves h and updates the read-only angle.
    h : float, optional
        Signed reference curvature in 1/m. Zero selects straight geometry.
        Curved geometry requires ``|h| > 1e-4``. The geometry mode is fixed
        at construction. The dipole strength k0 defaults to zero for either sign.
    k0, k1, k2, k3 : float, optional
        Additional uniform normal dipole through octupole strengths, with
        the same normalization as Magnet. All default to zero. These are
        independent of the polynomial coefficients and integrated inputs:
        the i-th normal strength is k_i + knl[i]/length
        + scale_polynomial * sum_j knc[i,j]*s**j. Updates rebuild the expansion cache.
    k0s, k1s, k2s, k3s : float, optional
        Additional uniform skew strengths, analogous to the normal strengths.
    ksc : two-dimensional array or list of rows, optional
        Skew field coefficients normalized by the reference magnetic rigidity.
        Row i contains the polynomial for the i-th x derivative of Bx/(B rho)
        at x=y=0. Column j multiplies s**j; transverse powers include 1/i!.
        Rows of different lengths are padded with zeros within this matrix.
    knc : two-dimensional array or list of rows, optional
        Normal field coefficients, with the same convention as ksc for
        By/(B rho). The coefficient knc[i, 0] has the same normalization and
        factorial convention as Xtrack's k_i (k0, k1, k2, ...). Before adding
        uniform and integrated strengths, the unscaled polynomial part obeys:
        By(x, 0, s)/(B rho) = sum_i sum_j knc[i, j]*s**j*x**i/i!.
        Thus knc[0, 0], knc[1, 0], and knc[2, 0] are respectively the
        constant dipole, quadrupole, and sextupole strengths. They are not
        integrated strengths; get_total_knl_ksl() returns the longitudinal
        integrals including any additional hard-edge strengths.
    knl, ksl : one-dimensional arrays, optional
        Additional integrated normal and skew hard-edge strengths, in the
        usual Xtrack convention. Within the element, knl[i]/length and
        ksl[i]/length are added to the constant terms of knc[i] and ksc[i],
        respectively, without modifying those input arrays. No extra fringe
        is added at the boundaries. Defaults to empty arrays. Inputs may include higher
        multipole orders than knc/ksc; these are included in the allocation
        and automatic expansion order. Nonzero strengths require a nonzero
        length. Changing length preserves these integrated inputs and
        recomputes their field densities.
    ksolc : one-dimensional array, optional
        On-axis Bs/(B rho) in ascending powers of s. All coefficients are
        retained: the scalar-potential cache reserves the degree needed for
        the integral. Its length is independent of the knc/ksc widths.
    scale_polynomial : float, optional
        Multiplier for the knc, ksc and ksolc profiles, default 1.
        Changing it rebuilds the field and potentials without changing the
        input coefficients, uniform strengths or integrated knl/ksl inputs.
        For example, zero disables the profiles while keeping correctors active.
    num_phi : int or 'auto', optional
        Vertical truncation order of the scalar-potential reconstruction.
        Default 'auto' uses the coefficient array shapes and polynomial
        degree to retain the complete straight-field polynomial expansion,
        including the vector potential. This also covers initially zero
        coefficients that are changed later, and reserves capacity for all
        eight uniform scalar strengths. Curved geometry adds two orders
        to retain every term through first order in h. Terms of higher order
        in h are generally not complete: use an explicit larger integer and
        check convergence when they matter over the transverse region of
        interest. A curved expansion generally does not terminate.

        The row count alone is insufficient: longitudinal derivatives also
        generate higher powers of y. The resolved integer is stored in
        num_phi and is fixed at construction, when the cache is allocated.
        Evaluation skips unused orders and degrees, with the populated bounds
        recomputed on every coefficient or strength update.

        Fields are evaluated through y**num_phi, with phi_0 through
        phi_{num_phi+1} stored internally to differentiate the scalar
        potential for By.
    s_start : float, optional
        Polynomial coordinate at the element entrance, in metres. Tracking
        evaluates the profiles from s_start to s_start + length. Default is 0.
    integrator : str, optional
        'rk4' (default) integrates the canonical equations to fourth order.
        'boris' uses a second-order spatial Boris step in kinetic momenta
        and requires straight geometry (h=0).
    num_integration_steps : int, optional
        Positive number of integration steps, default 10.
    pkin_const : bool, optional
        If True, preserve kinetic momentum when converting at the element
        boundaries and return zero transverse vector potential at the exit.
        If False (default), retain canonical momenta and store the exit
        vector potential on the particles. This is a boundary convention,
        independent of the integrator: classical RK4 is not exactly symplectic.
    radiation_flag : int, optional
        Radiation model flag. ``0`` disables radiation, non-zero values select
        synchrotron radiation models as for other thick elements.

    The three profiles can have independent sizes and polynomial degrees.
    No manual padding is needed, either between profiles or for the integral
    of ksolc. Ragged knc/ksc rows are zero-padded to their own matrix's width;
    rectangular inputs retain their shapes. Omitted, None or empty inputs
    remain empty and contribute no field. Explicit zero coefficients retain
    their storage so they can be changed later, including through expressions.

    After construction all coefficient arrays have fixed shapes. Update values
    with ``element.knc[...] = values`` (likewise for ksc, ksolc, knl and ksl).
    knl/ksl also accept assignment of an array of the same shape; knc/ksc/ksolc
    cannot be reassigned. Supply the desired profile shape at construction
    if its coefficients will be set later. Scalar strengths k0 through k3
    and their skew counterparts remain writable even when initially omitted.
    Updates rebuild the cached field expansion. NumPy conversions return
    detached copies.

    RK4 uses a fourth-order Magnus spin rotation. Boris uses a midpoint
    rotation with the field sampled in the orbital step. Both preserve
    the spin magnitude. Check convergence of the spin direction
    with ``num_integration_steps`` when the field varies rapidly.

    ``Environment.new`` and ``Environment.set`` accept coefficient matrices
    containing numbers or deferred expressions, without special handling.

    Misalignments use the standard Xtrack entrance/exit map transformations,
    as for Magnet, including their field-free propagation convention for
    pitch, yaw and longitudinal shifts. They do not add field-aware transport
    to tilted boundary planes. get_field uses the element's local frame.

    Thick slicing shares this element's coefficients and expansion cache.
    Each slice uses its own longitudinal interval and at least one integration step,
    with ceil(num_integration_steps * slice_weight) steps. Use a slicing scheme with
    ``mode='thick'``; thin slicing is not supported.

    Attributes
    ----------
    ksoll : array, shape (1,)
        Read-only integral of ksolc over the same interval, including scale_polynomial.
    straight : int
        Read-only geometry mode: 1 for straight, 0 for curved.
    angle : float
        Read-only bend angle in radians, updated when length or h changes.
    order : int
        Read-only highest polynomial multipole order, max(knc.shape[0],
        ksc.shape[0]) - 1. It is fixed by the allocated profile shapes, not by
        their current nonzero values. Independent scalar and integrated
        hard-edge strengths can include higher orders.
    na, nb, deg : int
        Read-only skew/normal profile row counts and largest input polynomial
        degree (zero when all profiles are empty). The profile widths need
        not equal deg + 1. order is -1 when both transverse profiles are empty.
    ds : float
        Read-only integration step length, length / num_integration_steps.
    """

    __doc__ += '\n\n    ' + _for_docstring_alignment

    isthick = True
    behaves_like_drift = False
    has_backtrack = True
    allow_loss_refinement = False
    allow_rot_and_shift = True
    _noexpr_fields = {'num_phi', 'integrator'}
    # The total-strength method already includes these scalar contributions.
    _line_attr_skip_fields = _SCALAR_STRENGTHS
    _line_attr_methods = {
        'knl': ('get_total_knl_ksl', 0),
        'ksl': ('get_total_knl_ksl', 1),
    }

    _xofields = {
        "length" : xo.Float64,
        "h": xo.Float64,
        "angle": xo.Float64,
        "straight": xo.Int64,
        "num_phi": xo.Int64,
        'num_integration_steps': xo.Int64,
        'integrator': xo.Int64,
        **{name: xo.Float64 for name in _SCALAR_STRENGTHS},

        'ksc': xo.Float64[:, :],
        'knc': xo.Float64[:, :],
        'ksolc': xo.Float64[:],
        'scale_polynomial': xo.Field(xo.Float64, default=1.),
        'knl': xo.Float64[:],
        'ksl': xo.Float64[:],
        'ksoll': xo.Float64[1],

        "na": xo.Int64,
        "nb": xo.Int64,
        "deg": xo.Int64,

        "_ncoef": xo.Int64,
        "_mmax": xo.Int64,
        "_mmin": xo.Int64,
        "_moff": xo.Int64,
        "_nm": xo.Int64,

        '_potential_degree': xo.Int64,
        '_eval_degree': xo.Int64,
        '_eval_num_phi': xo.Int64,
        '_eval_mmin': xo.Int64,
        '_eval_mmax': xo.Int64,

        "_c": xo.Float64[:],
        "_num_nonzero_terms": xo.Int64,
        "_nonzero_i_indices": xo.Int64[:],
        "_nonzero_m_indices": xo.Int64[:],
        "_V": xo.Float64[:],
        "_D1": xo.Float64[:],

        "pkin_const": xo.Int64,
        "s_start": xo.Float64,
        "radiation_flag": xo.Int64,
    }

    _depends_on = [RandomUniformAccurate, RandomExponential]
    _internal_record_class = SynchrotronRadiationRecord

    _rename = _BFieldExpansionGeometry._geometry_rename

    _skip_in_to_dict = [
        'angle', 'straight', 'na', 'nb', 'deg', 'ksoll',
        '_ncoef', '_mmax', '_mmin', '_moff', '_nm', '_qemin', '_nq',
        '_c', '_num_nonzero_terms', '_nonzero_i_indices', '_nonzero_m_indices',
        '_V', '_D1', '_D2', '_Q',
        '_potential_degree', '_eval_degree', '_eval_num_phi',
        '_eval_mmin', '_eval_mmax',
    ]

    _extra_c_sources = [
        '#include "xtrack/beam_elements/bfieldexpansion_src/bfieldexpansion.h"',
        '#include "xtrack/beam_elements/bfieldexpansion_src/compute_potential_coefficients.h"',
    ]

    _field_evaluation_kernel_name = 'BFieldExpansion_get_field'

    @property
    def _thick_slice_class(self):
        from .slice_elements_thick import ThickSliceBFieldExpansion
        return ThickSliceBFieldExpansion

    _drift_slice_class = None
    _thin_slice_class = None

    _kernels = {
        'compute_potential_coefficients': xo.Kernel(
            c_name='compute_potential_coefficients',
            args=[xo.Arg(xo.ThisClass, name='el')],
            n_threads=1,
        ),
        'BFieldExpansion_get_field': xo.Kernel(
            c_name='BFieldExpansion_get_field',
            args=[
                xo.Arg(xo.ThisClass, name='el'),
                xo.Arg(xo.Float64, pointer=True, const=True, name='x'),
                xo.Arg(xo.Float64, pointer=True, const=True, name='y'),
                xo.Arg(xo.Float64, pointer=True, const=True, name='s'),
                xo.Arg(xo.Int64, name='n_points'),
                xo.Arg(xo.Float64, pointer=True, name='field_values'),
            ],
            n_threads='n_points',
        ),
    }

    def __init__(self, length=None, ksc=None, knc=None, ksolc=None, num_phi='auto',
                 h=0, s_start=0, knl=None, ksl=None, scale_polynomial=1.,
                 k0=0., k1=0., k2=0., k3=0., k0s=0., k1s=0., k2s=0., k3s=0.,
                 integrator='rk4', num_integration_steps=10, pkin_const=False,
                 radiation_flag=0, **kwargs):
        if 'kscale' in kwargs:
            raise TypeError('kscale has been removed. Use scale_polynomial for '
                            'knc, ksc and ksolc and scale other strengths separately.')
        if 'ksol' in kwargs:
            raise TypeError('ksol is not supported; use ksolc')
        if 'nstep' in kwargs:
            raise TypeError('nstep is not supported; use num_integration_steps')
        if kwargs.get('_xobject') is not None:
            self.xoinitialize(**kwargs)
            return
        if length is None:
            raise TypeError('BFieldExpansion requires length')
        if 'order' in kwargs:
            raise ValueError('order is read-only and determined by knc/ksc shapes')
        ksc, knc, ksolc, knl, ksl = self._coefficient_arrays(ksc, knc, ksolc, knl, ksl)
        if length == 0 and (np.any(knl) or np.any(ksl)):
            raise ValueError('Nonzero knl/ksl require a nonzero length')
        self._validate_num_integration_steps(num_integration_steps)
        kwargs['length'] = length
        straight = int(h == 0)
        if not straight:
            self._validate_bent_curvature(h)
        kwargs['h'] = h
        kwargs['angle'] = length * h
        kwargs['straight'] = straight
        kwargs['num_integration_steps'] = int(num_integration_steps)
        kwargs['integrator'] = self._integrator_index(integrator, straight)
        kwargs.update(k0=k0, k1=k1, k2=k2, k3=k3,
                      k0s=k0s, k1s=k1s, k2s=k2s, k3s=k3s)
        kwargs['s_start'] = s_start
        kwargs['scale_polynomial'] = scale_polynomial

        kwargs['ksc'] = ksc
        kwargs['knc'] = knc
        kwargs['ksolc'] = np.asarray(ksolc, dtype=np.float64)

        kwargs['na'] = ksc.shape[0]
        kwargs['nb'] = knc.shape[0]
        na = max(kwargs['na'], len(ksl))
        nb = max(kwargs['nb'], len(knl))
        kwargs['num_phi'] = self._resolve_num_phi(
            num_phi, ksc.shape, knc.shape, len(ksolc), len(knl), len(ksl), straight)
        kwargs['knl'] = knl
        kwargs['ksl'] = ksl
        kwargs['ksoll'] = np.zeros(1)

        kwargs['deg'] = max(0, ksc.shape[1] - 1, knc.shape[1] - 1, len(ksolc) - 1)
        kwargs['_potential_degree'] = max(0, ksc.shape[1] - 1,
                                           knc.shape[1] - 1, len(ksolc))

        kwargs['pkin_const'] = int(pkin_const)
        kwargs['radiation_flag'] = int(radiation_flag)

        # Store one extra scalar-potential order for the y derivative in By.
        kwargs['_ncoef'] = kwargs['num_phi'] + 2

        kwargs['_mmax'] = max(4, na, nb - 1)
        if kwargs['straight']:
            kwargs['_mmin'] = 0
            kwargs['_moff'] = 0
        else:
            kwargs['_mmin'] = -2 * ((kwargs['_ncoef'] - 1) // 2)
            kwargs['_moff'] = -kwargs['_mmin']
        kwargs['_nm'] = kwargs['_mmax'] - kwargs['_mmin'] + 1

        # Retain capacity for later coefficient/scalar updates, while the C
        # evaluator visits only the populated bounds recomputed on each update.
        kwargs['_c'] = np.zeros(kwargs['_ncoef'] * kwargs['_nm']
                                * (kwargs['_potential_degree'] + 1))
        # Nonzero-term indices, filled by the construction kernel.
        kwargs['_nonzero_i_indices'] = np.zeros(kwargs['_ncoef'] * kwargs['_nm'], dtype=np.int64)
        kwargs['_nonzero_m_indices'] = np.zeros(kwargs['_ncoef'] * kwargs['_nm'], dtype=np.int64)
        # Serial construction uses only factorials and (for bends) powers of h.
        kwargs['_V'] = np.zeros(max(4, na, nb) + 1)
        kwargs['_D1'] = np.zeros(0 if straight else max(4, na, nb) + 1)

        super().__init__(**kwargs)

        self._update_expansion()

    @classmethod
    def from_splines(cls, *, length, rigidity0, bx=None, by=None, bs=None,
                     integrator='rk4', pkin_const=True, **kwargs):
        """Build a straight element from physical Spline4 profiles.

        Supply the signed reference rigidity in T m. Each transverse channel
        accepts a Spline4 or a sequence indexed by x derivative order (None
        denotes zero). bs is a single on-axis Spline4. Values are in tesla
        with the corresponding inverse powers of metres for derivatives.
        The conversion fixes the normalized coefficients at construction.
        The polynomial coordinate starts at zero. Kinetic momentum is
        continuous by default, as for SplineBoris.
        """
        from .splineboris import _sanitize_init_tuple, _sanitize_init_tuple_elements
        from .splineboris_src.spline_B_field_eval_python import hermite_to_polynomial

        if not np.isfinite(length) or length <= 0:
            raise ValueError('Spline length must be finite and positive')
        if not np.isfinite(rigidity0) or rigidity0 == 0:
            raise ValueError('rigidity0 must be finite and nonzero')
        if kwargs.get('h', 0) != 0 or kwargs.get('s_start', 0) != 0:
            raise ValueError('Spline profiles require h=0 and s_start=0')

        def coefficients(spline):
            if spline is None:
                return np.zeros(5)
            return hermite_to_polynomial(0., length, spline.as_list()).coef / rigidity0

        ksc = [coefficients(row) for row in _sanitize_init_tuple(bx, 'bx')]
        knc = [coefficients(row) for row in _sanitize_init_tuple(by, 'by')]
        ksolc = None if bs is None else coefficients(_sanitize_init_tuple_elements(bs, 'bs'))
        return cls(length=length, ksc=ksc, knc=knc, ksolc=ksolc,
                   integrator=integrator, pkin_const=pkin_const, **kwargs)

    @classmethod
    def from_dict(cls, dct, **kwargs):
        # Older dictionaries included derived values and work arrays. Always
        # reconstruct these from the physical inputs with the current layout.
        dct = dct.copy()
        for name in (*cls._skip_in_to_dict, 'ds', 'order'):
            dct.pop(name, None)
        return super().from_dict(dct, **kwargs)

    def to_dict(self, **kwargs):
        out = super().to_dict(**kwargs)
        # Length is required even for a zero-length, zero-strength element.
        out['length'] = self.length
        return out

    def get_field(self, x, y, s_local):
        """Evaluate ``FieldValue`` at broadcastable ``x, y, s_local``.

        ``s_local`` is measured from this element's entrance, in metres.
        The polynomial coordinate is ``s_start + s_local``, as in tracking.

        Returns a structured NumPy array with the broadcast input shape and
        fields ``phi``, ``Bx``, ``By``, ``Bs``, ``Ax``, ``Ay``, ``As``, and
        all derivatives stored by the C ``FieldValue`` structure. The polynomial
        contributions include ``scale_polynomial``.
        """
        return _bfield_expansion_get_field(self, x=x, y=y, s_local=s_local)
