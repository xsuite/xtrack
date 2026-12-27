# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import numpy as np
from warnings import warn

from .general import DEPRECATION_INFO_PREP_1_0


def healy_symplectify(M):
    """Project a nearly symplectic 6x6 one-turn matrix onto a symplectic map.

    Try both signs of MacKay's Cayley transform (Eqs. 10, 15-19,
    https://proceedings.jacow.org/e06/PAPERS/WEPCH152.pdf).
    Raise LinAlgError if neither sign gives a usable projection.
    """
    M = np.asarray(M)
    I = np.eye(6)
    rcond = 1.e-12

    def check(a):
        # I + M can be tiny even with a condition number of one.
        sv = np.linalg.svd(a, compute_uv=False)
        if sv[-1] <= rcond * max(1., sv[0]):
            raise np.linalg.LinAlgError

    # Use a diagonal similarity to keep a large beta function or drift
    # from dominating the condition checks and the size of the correction.
    # Form the symplectic adjoint in the original canonical coordinates.
    size = np.abs(M)
    d = np.sqrt(np.maximum(1., size.max(axis=1)) /
                np.maximum(1., size.max(axis=0)))
    ratio = d / d[:, None]  # elementwise factor for inv(D) M D
    adj = -S @ M.T @ S
    error = (adj @ M - I) * ratio
    best = None
    best_change = np.inf
    change_limit = np.sqrt(max(rcond, np.max(np.abs(error))))

    for sign in (1., -1.):
        # With B = I + sign*M and its adjoint A, MacKay's symmetric
        # Cayley transform yields S W = inv(A) - inv(B). Consequently
        # A (I - S W) B = 2 A + error. Solve for the small correction
        # directly to avoid large intermediate terms near a pole.
        B = I + sign * M * ratio
        A = I + sign * adj * ratio
        try:
            check(B)
            correction = np.linalg.solve(2 * A + error, error)
            # The path B @ (I - t * correction) cannot hit a pole on
            # [0, 1] for a correction of norm less than one. For a large
            # nonnormal correction, accept the same sign directly only
            # if its spectral radius is small on the defect scale.
            small = np.linalg.norm(correction) < 1.
            if not small:
                radius = np.max(np.abs(np.linalg.eigvals(correction)))
                small = radius < min(1., change_limit)
            delta = sign * B @ correction
            projected = M - delta / ratio
            # I + sign*projected is twice the inverse of I - S W.
            check(I + sign * projected * ratio)
        except np.linalg.LinAlgError:
            continue

        # Check symplecticity in the original coordinates, allowing for
        # cancellation between large terms at high beta.
        residual = np.abs(projected.T @ S @ projected - S)
        lengths = np.linalg.norm(projected, axis=0)
        scale = np.outer(lengths, lengths)
        if not np.all(residual <= rcond * (1 + scale)):
            continue

        # Near a pole, compare the changes from both signs. A small
        # change in the map can still come from a large correction.
        change = np.max(np.abs(delta) / (1. + size * ratio))
        if change < best_change and (small or change < change_limit):
            best, best_change = projected, change
            if small:
                break

    if best is not None:
        return best
    raise np.linalg.LinAlgError(
        "Neither Cayley transform gave a stable nearby projection.")

S = np.array([[0., 1., 0., 0., 0., 0.],
              [-1., 0., 0., 0., 0., 0.],
              [ 0., 0., 0., 1., 0., 0.],
              [ 0., 0.,-1., 0., 0., 0.],
              [ 0., 0., 0., 0., 0., 1.],
              [ 0., 0., 0., 0.,-1., 0.]])

######################################################
### Implement Normalization of fully coupled motion ##
######################################################

def Rot2D(phi):
    return np.array([[ np.cos(phi), np.sin(phi)],
                     [-np.sin(phi), np.cos(phi)]])

def get_linear_normal_form(M, symplectify=False, only_4d_block=False,
                        responsiveness_tol=None,
                        stability_tol=None):

    '''
    Compute the linear normal form of a 6x6 matrix M in the form:

    M = W x Rot x W^-1

    where Rot is a block diagonal matrix with 2x2 rotations.

    Parameters
    ----------
    M : np.ndarray
        6x6 matrix
    symplectify : bool
        If True, symplectify the matrix before computing the normal form
    only_4d_block : bool
        If True, only use the 4x4 block of M to compute the normal form
    responsiveness_tol : float
        Tolerance for the responsiveness of the matrix M
    stability_tol : float
        Tolerance for the stability of the matrix M

    Returns
    -------
    W : np.ndarray
        6x6 matrix
    invW : np.ndarray
        6x6 matrix
    Rot : np.ndarray
        6x6 matrix
    eigenvalues : np.ndarray
        3x1 vector

    Notes
    -----
    After identifying the longitudinal mode, the transverse mode with the
    larger signed vertical symplectic contribution, divided by its total
    symplectic norm, is labelled vertical. This assignment is independent of
    eigenvector normalization and of symplectic coordinate changes within
    each transverse plane. It is a local polarization convention, not mode
    continuation: labels can exchange when the polarizations cross. Equal
    vertical contributions do not define a unique transverse ordering.
    '''

    if only_4d_block:
        M = M.copy()
        M[4:, :] = 0
        M[:, 4:] = 0
        muz_dummy = np.pi/10
        M[4:, 4:] = np.array([[np.cos(muz_dummy), np.sin(muz_dummy)],
                              [-np.sin(muz_dummy), np.cos(muz_dummy)]])

    if responsiveness_tol is not None:
        _assert_matrix_responsiveness(M, responsiveness_tol)

    if symplectify:
        M = healy_symplectify(M)

    if stability_tol is not None:
        _assert_matrix_determinant_within_tol(M, stability_tol)

    # Diagonalize M
    w0, v0 = np.linalg.eig(M)

    if stability_tol is not None:
        _assert_matrix_stability(w0, stability_tol)



    modes = sort_modes(v0, w0)
    W = _build_w_matrix_from_eigenvectors(
        v0, modes, only_4d_block=only_4d_block)
    #invW = np.matmul(np.matmul(S.T, W.T), S)
    invW = np.linalg.inv(W)

    ##################################################
    #### Get tunes and rotation matrix in the normalized coordinates ####

    mu1 = np.log(w0[modes[0]]).imag
    mu2 = np.log(w0[modes[1]]).imag
    mu3 = np.log(w0[modes[2]]).imag

    #q1 = mu1/(2.*np.pi)
    #q2 = mu2/(2.*np.pi)
    #q3 = mu3/(2.*np.pi)

    R = np.zeros_like(W)
    R[0:2,0:2] = Rot2D(mu1)
    R[2:4,2:4] = Rot2D(mu2)
    R[4:6,4:6] = Rot2D(mu3)
    ##################################################

    eigenvalues = w0[modes]

    return W, invW, R, eigenvalues


def compute_linear_normal_form(*args, **kwargs):
    warn(
        '`compute_linear_normal_form()` is deprecated and will be removed in '
        'future versions. Please use `get_linear_normal_form()` instead.'
        + DEPRECATION_INFO_PREP_1_0,
        FutureWarning,
    )
    return get_linear_normal_form(*args, **kwargs)


def _build_w_matrix_from_eigenvectors(v0, modes, only_4d_block=False):
    """
    Build a real normalized W matrix from sorted complex eigenvectors.
    """
    v0 = v0.copy()

    ##################################################
    #### Rotate eigenvectors to the Courant-Snyder parameterization ####
    for mode, row in zip(modes, (0, 2, 4)):
        phase = np.log(v0[row, mode]).imag
        v0[:, mode] *= np.exp(-1.j * phase)

    ##################################################
    #### Construct W #################################

    columns = []
    for ii, mode in enumerate(modes):
        avec = v0[:, mode].real
        bvec = v0[:, mode].imag
        n_inv_sq = np.matmul(np.matmul(avec, S), bvec)

        if only_4d_block and ii == 2:
            n_inv_sq = 1.0 # Just to avoid errors

        if not n_inv_sq > 0:
            raise ValueError(f'Invalid n{ii + 1}')

        norm = 1. / np.sqrt(n_inv_sq)
        columns.extend([avec * norm, bvec * norm])

    W = np.array(columns).T
    W[abs(W) < 1.e-14] = 0. # Set very small numbers to zero.
    return W


def _assert_matrix_responsiveness(M,
                responsiveness_tol, only_4d=False):
    n_check = 4 if only_4d else 6
    for ii in range(n_check):
        mask_non_zero = np.abs(M[:, ii]) > responsiveness_tol
        mask_non_zero[ii] = False
        if np.sum(mask_non_zero)<1:
            raise ValueError(
                'Invalid one-turn map: No coordinates respond to variations of '
                + 'x px y py zeta delta'.split()[ii])


def _assert_matrix_determinant_within_tol(M, tol=1e-15):
    if np.abs(np.linalg.det(M)-1) > tol:
        raise ValueError(
            f'The determinant of M is out of tolerance. det={np.linalg.det(M)}')

def _assert_matrix_stability(eigenvals, tol=1e-3):
    if np.any(np.abs(eigenvals) > 1. + tol):
        raise ValueError('One-turn matrix is unstable. '
                         f'Magnitudes of eigenvalues are:\n{repr(np.abs(eigenvals))}')


def sort_modes(v0, w0):

    a0 = np.real(v0)
    b0 = np.imag(v0)

    index_list = [0,5,1,2,3,4] # we mix them up to check the algorithm

    ##### Sort modes in pairs of conjugate modes #####
    conj_modes = np.zeros([3,2], dtype=np.int64)
    for j in [0,1]:
        conj_modes[j,0] = index_list[0]
        del index_list[0]

        min_index = 0
        min_diff = abs(np.imag(w0[conj_modes[j,0]] + w0[index_list[min_index]]))
        for i in range(1,len(index_list)):
            diff = abs(np.imag(w0[conj_modes[j,0]] + w0[index_list[i]]))
            if min_diff > diff:
                min_diff = diff
                min_index = i

        conj_modes[j,1] = index_list[min_index]
        del index_list[min_index]

    conj_modes[2,0] = index_list[0]
    conj_modes[2,1] = index_list[1]

    ##################################################
    #### Select mode from pairs with positive (real @ S @ imag) #####

    modes = np.empty(3, dtype=np.int64)
    for ii,ind in enumerate(conj_modes):
        if np.matmul(np.matmul(a0[:,ind[0]], S), b0[:,ind[0]]) > 0:
            modes[ii] = ind[0]
        else:
            modes[ii] = ind[1]

    ##################################################
    #### Sort modes such that (1,2,3) is close to (x,y,zeta) ####
    # Identify the longitudinal mode
    for i in [0,1]:
        if abs(v0[:,modes[2]])[5] < abs(v0[:,modes[i]])[5]:
            modes[2], modes[i] = modes[i], modes[2]

    # Identify the vertical mode by its normalized symplectic contribution in
    # (y, py). Raw |y| depends on the Euclidean normalization of the eigenvectors
    # and can select the horizontal-like mode, e.g. at a small-beta waist.
    a = a0[:, modes[:2]]
    b = b0[:, modes[:2]]
    norms = np.sum(a * (S @ b), axis=0)
    vertical = a[2, :] * b[3, :] - a[3, :] * b[2, :]
    # Compare vertical / norms using the positive signatures selected above.
    if vertical[1] * norms[0] < vertical[0] * norms[1]:
        modes[0], modes[1] = modes[1], modes[0]

    return modes
