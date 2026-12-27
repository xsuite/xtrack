import numpy as np
import pytest

import xtrack as xt
from xobjects.test_helpers import for_all_test_contexts
from xtrack import linear_normal_form as lnf


@pytest.mark.parametrize('offset', [0., 1.e-14, 1.e-10, 1.e-6, 1.e-5])
def test_healy_half_integer_tune(offset):
    # A small uniform damping makes I + M small even though its condition
    # number is one. The projection should keep the half-integer tune.
    matrix = -(1 - offset) * np.eye(6)
    result = lnf.healy_symplectify(matrix)
    np.testing.assert_allclose(result, -np.eye(6), rtol=0, atol=1.e-13)


@pytest.mark.parametrize('offset', [0., 1.e-14])
def test_healy_singular_inverse_transform(offset):
    # I + M is invertible, but symmetrization gives SW with eigenvalues
    # +/-1 at offset zero. The opposite sign gives +/-1/15 instead.
    matrix = np.diag([-2., -1.5 + offset] * 3)
    result = lnf.healy_symplectify(matrix)
    expected = np.diag([-8/7, -7/8] * 3)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1.e-13)
    np.testing.assert_allclose(result.T @ lnf.S @ result, lnf.S,
                               rtol=0, atol=1.e-13)


def test_healy_both_transforms_singular():
    matrix = np.diag([1., 1., -1., -1., 1., 1.])
    with pytest.raises(np.linalg.LinAlgError, match='Cayley'):
        lnf.healy_symplectify(matrix)


@pytest.mark.parametrize('phase, synch, beta, damping', [
    (np.pi - 1.e-8, 1.e-8, 1., 1.),
    (np.pi - 1.e-8, 1.e-8, 1., .999),
    (np.pi, 2*np.pi*1.e-6, 500., 1.),
])
def test_healy_near_integer_and_half_integer(phase, synch, beta, damping):
    # Both signs give small singular values, but the rotations are resolved.
    matrix = np.zeros((6, 6))
    matrix[:2, :2] = lnf.Rot2D(phase)
    matrix[2:4, 2:4] = damping * lnf.Rot2D(np.pi/2)
    matrix[4:, 4:] = lnf.Rot2D(synch)
    matrix[4, 5] *= beta
    matrix[5, 4] /= beta

    # In the middle plane the symmetric Cayley coefficient of a damped
    # quarter turn is 2*damping/(1 + damping**2).
    expected = matrix.copy()
    angle = 2*np.arctan(2*damping / (1 + damping**2))
    expected[2:4, 2:4] = lnf.Rot2D(angle)
    result = lnf.healy_symplectify(matrix)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1.e-12)
    np.testing.assert_allclose(result.T @ lnf.S @ result, lnf.S,
                               rtol=0, atol=1.e-13)


def test_healy_resolved_rotation_with_drift():
    # A drift makes the transform of -M singular. The first transform
    # still gives a nearby rotation, even after rescaling the coordinates.
    beta = 10.
    damping = 1 - 1.7e-6
    phase = np.pi - 1.e-6
    matrix = np.zeros((6, 6))
    matrix[:2, :2] = damping * lnf.Rot2D(phase)
    matrix[0, 1] *= beta
    matrix[1, 0] /= beta
    matrix[2:4, 2:4] = lnf.Rot2D(np.pi/2)
    matrix[4:, 4:] = [[1., 2.5], [0., 1.]]

    # Evaluate 1 + 2*r*cos(phase) + r**2 without cancellation.
    den = (1 - damping)**2 + 4*damping*np.cos(phase/2)**2
    angle = 2*np.arctan2(2*damping*np.sin(phase), den)
    expected = matrix.copy()
    expected[:2, :2] = lnf.Rot2D(angle)
    expected[0, 1] *= beta
    expected[1, 0] /= beta
    result = lnf.healy_symplectify(matrix)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1.e-12)


def test_healy_damped_half_turn_with_drift():
    # The first sign projects the damped plane to +I instead of -I.
    # The drift makes the opposite transform singular.
    matrix = np.eye(6)
    matrix[:2, :2] *= -(1 - 1.e-5)
    matrix[2:4, 2:4] = lnf.Rot2D(np.pi/2)
    matrix[4, 5] = 2.5
    with pytest.raises(np.linalg.LinAlgError, match="Cayley"):
        lnf.healy_symplectify(matrix)


def test_healy_coupled_near_half_turn():
    # Couple the first two planes by a symplectic change of coordinates.
    # I + M is nonsingular, but the large Cayley coefficients can spoil
    # the coupling terms when solving with I + SW on the right.
    skew = np.eye(6)
    skew[1, 2] = skew[3, 0] = .01
    rotation = np.zeros((6, 6))
    rotation[:2, :2] = lnf.Rot2D(np.pi - 1.e-11)
    rotation[2:4, 2:4] = lnf.Rot2D(.7)
    rotation[4:, 4:] = lnf.Rot2D(.5)
    matrix = skew @ rotation @ np.linalg.inv(skew)

    result = lnf.healy_symplectify(matrix)
    np.testing.assert_allclose(result, matrix, rtol=0, atol=1.e-12)
    np.testing.assert_allclose(result.T @ lnf.S @ result, lnf.S,
                               rtol=0, atol=1.e-12)


def test_healy_coupled_slow_mode():
    # Both signs have a pole nearby. The smaller correction need not
    # give the more accurate symplectic map.
    skew = np.eye(6)
    skew[3, 4] = skew[5, 2] = .1
    matrix = np.zeros((6, 6))
    matrix[:2, :2] = (1 - 1.e-9) * lnf.Rot2D(np.pi - 5.e-9)
    matrix[2:4, 2:4] = lnf.Rot2D(.7)
    matrix[4:, 4:] = lnf.Rot2D(1.e-9)
    matrix[0, 1] *= 500
    matrix[1, 0] /= 500
    matrix[4, 5] *= 100
    matrix[5, 4] /= 100
    matrix = skew @ matrix @ np.linalg.inv(skew)

    result = lnf.healy_symplectify(matrix)
    np.testing.assert_allclose(result, matrix, rtol=0, atol=1.e-6)
    np.testing.assert_allclose(result.T @ lnf.S @ result, lnf.S,
                               rtol=0, atol=1.e-12)
    np.testing.assert_allclose(result[2:, 2:], matrix[2:, 2:],
                               rtol=0, atol=1.e-12)


@pytest.mark.parametrize('beta, plane, kick', [
    (2.e4, 4, 1.e-7),
    (1.e5, 2, 1.e-8),
])
def test_healy_mixed_beta(beta, plane, kick):
    # The same weak coupling should give the same projection after a
    # canonical change of units in the horizontal plane.
    matrix = np.zeros((6, 6))
    matrix[:2, :2] = lnf.Rot2D(.7)
    matrix[2:4, 2:4] = lnf.Rot2D(.9)
    matrix[4:, 4:] = lnf.Rot2D(.05)
    scale = np.array([np.sqrt(beta), 1/np.sqrt(beta), 1., 1., 1., 1.])
    matrix[plane, 0] = kick * scale[0]
    expected = lnf.healy_symplectify(matrix)
    physical = scale[:, None] * matrix / scale
    result = lnf.healy_symplectify(physical)
    np.testing.assert_allclose(result / scale[:, None] * scale, expected,
                               rtol=0, atol=1.e-12)


def test_healy_coupled_quarter_turn():
    # A canonical change of units should keep a well-resolved solution.
    # Mixing two quarter turns at very different beta functions gives
    # large off-diagonal terms even far from either Cayley pole.
    beta = 256.
    a, b = (beta - 1/beta)/2, (beta + 1/beta)/2
    matrix = np.eye(6)
    matrix[:4, :4] = [[0., b, a, 0.], [-b, 0., 0., -a],
                      [a, 0., 0., b], [0., -a, -b, 0.]]
    np.testing.assert_array_equal(matrix.T @ lnf.S @ matrix, lnf.S)
    matrix[3, 0] += 2.**-20

    expected = lnf.healy_symplectify(matrix)
    scale = np.array([.5, 2., 2., .5, 1., 1.])
    result = lnf.healy_symplectify(scale[:, None] * matrix / scale)
    np.testing.assert_allclose(result / scale[:, None] * scale, expected,
                               rtol=0, atol=1.e-12)
    np.testing.assert_allclose(result.T @ lnf.S @ result, lnf.S,
                               rtol=0, atol=1.e-12)


def test_healy_weak_loss_near_half_turn():
    # A small loss along the sum of the two transverse momenta can
    # amplify the vertical phase error in the near-singular transform.
    matrix = np.zeros((6, 6))
    for i, phase, beta in [(0, np.pi - 4.e-6, 500.), (2, .7, .5),
                           (4, .01, 10.)]:
        block = lnf.Rot2D(phase)
        block[0, 1] *= beta
        block[1, 0] /= beta
        matrix[i:i+2, i:i+2] = block
    loss = np.array([0., 1., 0., 1., 0., 0.]) / np.sqrt(2.)
    damped = (np.eye(6) - 1.e-5 * np.outer(loss, loss)) @ matrix

    result = lnf.healy_symplectify(damped)
    phases = np.sort(np.abs(np.angle(np.linalg.eigvals(result))))
    np.testing.assert_allclose(phases[2:4], .7, rtol=0, atol=1.e-9)
    np.testing.assert_allclose(result.T @ lnf.S @ result, lnf.S,
                               rtol=0, atol=1.e-12)


def test_healy_damped_quarter_turn():
    # Both signs give an equally large correction. Preserve the primary
    # transform, whose phase is just below pi/2 for a damped quarter turn.
    beta = 1.e6
    damping = 1. - 1.e-5
    matrix = damping * np.kron(np.eye(3), [[0., beta], [-1/beta, 0.]])
    result = lnf.healy_symplectify(matrix)
    cosine = (1 - damping**2)**2 / ((1 + damping**2)**2 + 4*damping**2)
    np.testing.assert_allclose(result.diagonal(), cosine, rtol=0, atol=1.e-14)


def test_healy_weak_coupling_at_high_beta():
    # A small kick leads to a correction proportional to beta squared
    # in the initially zero coupling term from px to y.
    beta = 2.e4
    matrix = np.kron(np.eye(3), [[0., beta], [-1 / beta, 0.]])
    matrix[1, 2] = 1.e-12

    result = lnf.healy_symplectify(matrix)
    expected = matrix.copy()
    expected[1, 2] /= 2
    expected[2, 1] = beta**2 * expected[1, 2]
    np.testing.assert_allclose(result, expected, rtol=1.e-12, atol=1.e-15)
    np.testing.assert_allclose(result.T @ lnf.S @ result, lnf.S,
                               rtol=0, atol=1.e-12)


@pytest.mark.parametrize('damping', [1., 1. - 1.e-5])
def test_healy_long_drift(damping):
    # The positive transform is defined even when its condition number
    # exceeds 1e12. The identity planes exclude the negative transform.
    length = 2.e6
    matrix = np.eye(6)
    matrix[:2, :2] = damping * np.array([[1., length], [0., 1.]])
    expected = np.eye(6)
    expected[0, 1] = 4 * damping * length / (1 + damping)**2
    result = lnf.healy_symplectify(matrix)
    np.testing.assert_allclose(result, expected, rtol=1.e-13, atol=1.e-13)


@pytest.mark.parametrize('beta', [2.e4, 1.e7])
def test_healy_high_beta(beta):
    # The large difference in coordinate scales is physical.
    matrix = np.kron(np.eye(3), [[0., beta], [-1 / beta, 0.]])
    result = lnf.healy_symplectify(matrix)
    np.testing.assert_allclose(result, matrix, rtol=1.e-13, atol=1.e-13)


def _coupled_normal_form(beta_y, theta, change_coordinates=False):
    # Known mode actions are (cos(theta)**2, sin(theta)**2) and vice versa.
    # Distinct modal beta functions expose the bias from Euclidean normalization.
    c, s = np.cos(theta), np.sin(theta)
    W = np.eye(6)
    W[:4, :4] = np.block([[c * np.eye(2), s * np.eye(2)],
                          [-s * np.eye(2), c * np.eye(2)]]) @ np.diag(
                              [1., 1., np.sqrt(beta_y), 1 / np.sqrt(beta_y)])
    if change_coordinates:
        # Independent symplectic changes of basis preserve each plane's action.
        transform = np.eye(6)
        transform[:2, :2] = [[2., 0.], [-.3, .5]]
        transform[2:4, 2:4] = [[10., 0.], [.2, .1]]
        W = transform @ W
    tunes = np.array([.17, .23, .05])
    rotation = np.zeros((6, 6))
    for i, tune in enumerate(tunes):
        rotation[2*i:2*i+2, 2*i:2*i+2] = lnf.Rot2D(2*np.pi*tune)
    return W, rotation, tunes


def test_healy_coupled_map():
    basis, rotation, _ = _coupled_normal_form(.1, .2)
    matrix = basis @ rotation @ np.linalg.inv(basis)
    result = lnf.healy_symplectify(matrix)
    np.testing.assert_allclose(result, matrix, rtol=0, atol=1.e-13)


@pytest.mark.parametrize('beta_y', [.1, .01])
@pytest.mark.parametrize('theta', [0., .2, 1.3])
@pytest.mark.parametrize('change_coordinates', [False, True])
@pytest.mark.parametrize('only_4d_block', [False, True])
def test_transverse_mode_sorting(beta_y, theta, change_coordinates,
                                 only_4d_block):
    W_ref, rotation, tunes = _coupled_normal_form(
        beta_y, theta, change_coordinates)
    matrix = W_ref @ rotation @ np.linalg.inv(W_ref)
    W, invW, rot, eigenvalues = lnf.get_linear_normal_form(
        matrix, only_4d_block=only_4d_block)

    order = [0, 1, 2] if theta < np.pi/4 else [1, 0, 2]
    np.testing.assert_allclose(eigenvalues, np.exp(2j*np.pi*tunes[order]),
                               rtol=0, atol=1e-12)
    # The 4D mode intentionally uses an unnormalized dummy longitudinal pair.
    n = 4 if only_4d_block else 6
    np.testing.assert_allclose(W[:n, :n].T @ lnf.S[:n, :n] @ W[:n, :n],
                               lnf.S[:n, :n], rtol=0, atol=1e-11)
    np.testing.assert_allclose((W @ rot @ invW)[:n, :n], matrix[:n, :n],
                               rtol=0, atol=1e-11)
    # Compare mode subspaces without depending on the arbitrary phase of eig().
    for i, ref_mode in enumerate(order[:2]):
        pair = W[:, 2*i:2*i+2]
        ref_pair = W_ref[:, 2*ref_mode:2*ref_mode+2]
        np.testing.assert_allclose(pair @ pair.T, ref_pair @ ref_pair.T,
                                   rtol=0, atol=1e-10)


def test_sort_modes_eigenvector_scaling_and_order():
    W, rotation, tunes = _coupled_normal_form(.1, .2)
    values, vectors = np.linalg.eig(W @ rotation @ np.linalg.inv(W))
    # Sorting should depend on the eigenspaces, not their arbitrary complex
    # normalization or the order in which the eigensolver returns them.
    rng = np.random.default_rng(12345)
    for _ in range(10):
        permutation = rng.permutation(6)
        scaled = vectors[:, permutation] * (
            10**rng.uniform(-2, 2, 6) * np.exp(1j*rng.uniform(-np.pi, np.pi, 6)))
        modes = lnf.sort_modes(scaled, values[permutation])
        np.testing.assert_allclose(values[permutation][modes],
                                   np.exp(2j*np.pi*tunes), rtol=0, atol=1e-12)


def test_transverse_mode_sorting_damped_map():
    W_ref, rotation, tunes = _coupled_normal_form(.01, .2)
    damping = np.repeat([.999, .998, .997], 2)
    matrix = W_ref @ (damping[:, None] * rotation) @ np.linalg.inv(W_ref)
    W, _, _, eigenvalues = lnf.get_linear_normal_form(matrix)
    np.testing.assert_allclose(eigenvalues,
                               damping[::2] * np.exp(2j*np.pi*tunes),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(W.T @ lnf.S @ W, lnf.S, rtol=0, atol=1e-11)


def test_transverse_mode_sorting_signed_contributions():
    # Sum-resonance coupling can give a negative contribution in one plane
    # and a contribution larger than one in the other; these are not probabilities.
    _, rotation, tunes = _coupled_normal_form(.01, 0.)
    c, s = np.cosh(.4), np.sinh(.4)
    reflection = np.diag([1., -1.])
    W_ref = np.eye(6)
    W_ref[:4, :4] = np.block([
        [c*np.eye(2), s*reflection], [s*reflection, c*np.eye(2)]
    ]) @ np.diag([1., 1., .1, 10.])
    np.testing.assert_allclose(W_ref.T @ lnf.S @ W_ref, lnf.S,
                               rtol=0, atol=1e-12)
    matrix = W_ref @ rotation @ np.linalg.inv(W_ref)
    W, invW, rot, eigenvalues = lnf.get_linear_normal_form(matrix)
    np.testing.assert_allclose(eigenvalues, np.exp(2j*np.pi*tunes),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(W @ rot @ invW, matrix, rtol=0, atol=1e-11)
    np.testing.assert_allclose(np.linalg.det(W[:2, :2]), c**2,
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize('method', ['4d', '6d'])
@for_all_test_contexts
def test_twiss_mode_sorting_after_cycle(test_context, method):
    theta, beta_y = .2, .1
    W, rotation, tunes = _coupled_normal_form(beta_y, theta)
    matrix = W @ rotation @ np.linalg.inv(W)
    transform = np.diag([1., 1., 10., .1, 1., 1.])
    line = xt.Line(
        elements=[xt.FirstOrderTaylorMap(m1=transform, length=.5),
                  xt.FirstOrderTaylorMap(
                      m1=matrix @ np.linalg.inv(transform), length=.5)],
        element_names=['basis_change', 'rest_of_ring'],
        particle_ref=xt.Particles(p0c=1e9))
    line.build_tracker(_context=test_context)

    # These observation points give different labels with the raw-|y| rule.
    for start in ['basis_change', 'rest_of_ring']:
        line.cycle(name_first_element=start)
        tw = line.twiss(method=method, chrom=False)
        np.testing.assert_allclose([tw.qx, tw.qy], tunes[:2],
                                   rtol=0, atol=1e-10)
        np.testing.assert_allclose(tw.g_edw_teng, np.cos(theta),
                                   rtol=0, atol=1e-10)
        # Analytic RDTs for the known normal form, in the local x/y phase gauge.
        ratio = np.sqrt(beta_y)
        np.testing.assert_allclose(
            tw.f1001, .25j*np.tan(theta)*(ratio + 1/ratio),
            rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            tw.f1010, .25j*np.tan(theta)*(ratio - 1/ratio),
            rtol=0, atol=1e-10)


@for_all_test_contexts
def test_rotated_fodo_mode_sorting(test_context):
    # https://github.com/xsuite/xsuite/issues/705
    # The raw-|y| rule exchanges the tunes near 36 degrees instead of 45.
    k = 2 / np.sqrt(3)
    dk = .001 * k  # Keep the two tunes distinct throughout the rotation.
    line = xt.Line(
        elements=[xt.Rotation(rot_s_rad=0),
                  xt.Multipole(knl=[0, k + dk]), xt.Drift(length=1),
                  xt.Multipole(knl=[0, -k + dk]), xt.Drift(length=1),
                  xt.Rotation(rot_s_rad=0)],
        element_names=['rot_in', 'qf', 'd1', 'qd', 'd2', 'rot_out'],
        particle_ref=xt.Particles(p0c=7000e9))
    line.build_tracker(_context=test_context)
    reference = line.twiss4d(chrom=False)
    tunes = np.array([reference.qx, reference.qy])
    # At exactly 45 degrees neither polarization defines a unique label.
    for angle in [30., 35., 36., 40., 44., 44.9, 45.1, 46., 60.]:
        line['rot_in'].rot_s_rad = np.deg2rad(angle)
        line['rot_out'].rot_s_rad = -np.deg2rad(angle)
        tw = line.twiss4d(chrom=False)
        expected = tunes if angle < 45 else tunes[::-1]
        np.testing.assert_allclose([tw.qx, tw.qy], expected,
                                   rtol=0, atol=1e-9)
