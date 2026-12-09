import numpy as np
import pytest

import xtrack as xt
from xobjects.test_helpers import for_all_test_contexts
from xtrack import linear_normal_form as lnf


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
