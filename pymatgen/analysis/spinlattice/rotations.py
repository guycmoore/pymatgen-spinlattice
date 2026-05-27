##
# Rotations and their representations
##

import numpy as np
import quaternionic
import spherical
from scipy.spatial.transform import Rotation


def frac_to_cart_rotation(rot_frac, lattice):
    l_mat = lattice.matrix.T
    l_inv = np.linalg.inv(l_mat)
    return l_mat @ rot_frac @ l_inv


# CHECKME: Duplicate in common_utils
def get_rot_mat_3d(axis, theta):
    """
    """
    
    # Rodrigues rotation formula
    k_mat = np.array([
        [0.0,-axis[2],axis[1]],
        [axis[2],0.0,-axis[0]],
        [-axis[1],axis[0],0.0],
    ])
    
    rot_mat = np.eye(3) + np.sin(theta)*k_mat + (1.0-np.cos(theta))*(k_mat @ k_mat)
    
    return rot_mat


def rotation_to_wigner_d(rot_matrix, l, real_harmonics=False):
    """
    Compute Wigner-D matrix from Cartesian rotation matrix.
    
    Parameters
    ----------
    rot_matrix : ndarray, shape (3, 3)
        Rotation matrix in Cartesian coordinates
    l : int
        Angular momentum quantum number (non-negative integer)
    real_harmonics : bool
        If True, return Wigner-D for real spherical harmonics
        If False, return for complex (standard) spherical harmonics
        
    Returns
    -------
    d : ndarray, shape (2l+1, 2l+1)
        Wigner-D matrix.
        Basis ordering: m = -l, -l+1, ..., l
        
        For l=1 real harmonics, this corresponds to: y, z, x
        For l=2 real harmonics, this corresponds to: xy, yz, z², xz, x²-y²
    
    Notes
    -----
    Uses the `spherical` package (recursion-based, numerically stable for high l).
    
    Convention: For l=1 real spherical harmonics in the (y, z, x) basis,
    D equals the Cartesian rotation matrix R (active rotation).
    """
    if l < 0 or not isinstance(l, (int, np.integer)):
        raise ValueError(f"l must be a non-negative integer, got {l}")
    
    rot_matrix = np.asarray(rot_matrix, dtype=float)
    if rot_matrix.shape != (3, 3):
        raise ValueError(f"rot_matrix must be 3x3, got shape {rot_matrix.shape}")
    
    # # Convert rotation matrix to quaternion
    # quat = quaternionic.array.from_rotation_matrix(rot_matrix)
    
    # Ensure proper rotation
    # CHECKME: Ensure rotoinversions are treated properly for odd l
    det = np.linalg.det(rot_matrix)
    if det < 0:
        rot_proper = -rot_matrix
    else:
        rot_proper = rot_matrix
    #
    # Convert rotation matrix to quaternion
    quat = quaternionic.array.from_rotation_matrix(rot_proper)
    
    # Compute Wigner-D using spherical package
    wigner = spherical.Wigner(l)
    d_full = wigner.D(quat)
    
    # Extract the (2l+1) x (2l+1) block for this l
    dim = 2 * l + 1
    d = np.zeros((dim, dim), dtype=complex)
    
    for mp in range(-l, l + 1):
        for m in range(-l, l + 1):
            idx = wigner.Dindex(l, mp, m)
            d[mp + l, m + l] = d_full[idx]
    
    # Transform to real spherical harmonics if requested
    if real_harmonics:
        u = _complex_to_real_transformation(l)
        d = u @ d @ u.conj().T
        
        # Result should be purely real
        if not np.allclose(d.imag, 0, atol=1e-12):
            max_imag = np.max(np.abs(d.imag))
            raise RuntimeError(
                f"Real harmonics Wigner-D has unexpected imaginary part: "
                f"max|Im| = {max_imag:.2e}"
            )
        d = d.real
    
    return d


def rotation_to_wigner_d_all(rot_matrix, l_max, real_harmonics=False):
    """
    Compute Wigner-D matrices for all l from 0 to l_max.
    
    More efficient than calling rotation_to_wigner_d repeatedly.
    
    Returns
    -------
    d_list : list of ndarray
        d_list[l] is the (2l+1, 2l+1) Wigner-D matrix for angular momentum l.
    """
    rot_matrix = np.asarray(rot_matrix, dtype=float)
    quat = quaternionic.array.from_rotation_matrix(rot_matrix)
    
    wigner = spherical.Wigner(l_max)
    d_full = wigner.D(quat)
    
    d_list = []
    for l in range(l_max + 1):
        dim = 2 * l + 1
        d = np.zeros((dim, dim), dtype=complex)
        
        for mp in range(-l, l + 1):
            for m in range(-l, l + 1):
                idx = wigner.Dindex(l, mp, m)
                d[mp + l, m + l] = d_full[idx]
        
        if real_harmonics:
            u = _complex_to_real_transformation(l)
            d = u @ d @ u.conj().T
            d = d.real
        
        d_list.append(d)
    
    return d_list


def _complex_to_real_transformation(l):
    """
    Unitary matrix transforming complex to real spherical harmonics.
    
    Y^R = U @ Y^C
    D^R = U @ D^C @ U†
    
    Real spherical harmonics convention (Condon-Shortley):
        Y^R_{l,m} = (i/√2) [Y_l^m - (-1)^m Y_l^{-m}]    if m < 0  (sine-like)
        Y^R_{l,0} = Y_l^0                                if m = 0
        Y^R_{l,m} = (1/√2) [Y_l^{-m} + (-1)^m Y_l^m]    if m > 0  (cosine-like)
    
    Basis ordering: m = -l, -l+1, ..., 0, ..., l
    """
    dim = 2 * l + 1
    u = np.zeros((dim, dim), dtype=complex)
    
    for m in range(-l, l + 1):
        row = m + l  # row index in output (real basis)
        
        if m < 0:
            col_m = m + l       # column for Y_l^m
            col_neg_m = -m + l  # column for Y_l^{-m}
            u[row, col_m] = 1j / np.sqrt(2)
            u[row, col_neg_m] = -1j * ((-1) ** m) / np.sqrt(2)
            
        elif m == 0:
            u[row, l] = 1.0
            
        else:  # m > 0
            col_m = m + l       # column for Y_l^m
            col_neg_m = -m + l  # column for Y_l^{-m}
            u[row, col_neg_m] = 1.0 / np.sqrt(2)
            u[row, col_m] = ((-1) ** m) / np.sqrt(2)
    
    return u


# =============================================================================
# Verification tests
# =============================================================================

def verify_wigner_d(l_max=4, n_random=10, atol=1e-10, verbose=True):
    """
    Verification of Wigner-D implementation.
    
    Tests:
    1. Unitarity: D @ D† = I
    2. Composition: D(R1 @ R2) = D(R1) @ D(R2)
    3. Inverse: D(R⁻¹) = D(R)†
    4. Z-rotation analytical: diagonal with exp(+i m θ)
    5. Real harmonics l=1: matches Cartesian rotation matrix
    6. Real harmonics: det(D) = 1 (proper rotation)
    
    Returns True if all tests pass.
    """
    all_passed = True
    
    def log(msg):
        if verbose:
            print(msg)
    
    log("=" * 60)
    log("Wigner-D Verification Tests")
    log("=" * 60)
    
    # Test 1: Unitarity
    log("\n[Test 1] Unitarity: D @ D† = I")
    test1_passed = True
    for _ in range(n_random):
        r = Rotation.random().as_matrix()
        for l in range(l_max + 1):
            d = rotation_to_wigner_d(r, l, real_harmonics=False)
            if not np.allclose(d @ d.conj().T, np.eye(2*l+1), atol=atol):
                test1_passed = False
            
            d_real = rotation_to_wigner_d(r, l, real_harmonics=True)
            if not np.allclose(d_real @ d_real.T, np.eye(2*l+1), atol=atol):
                test1_passed = False
    log(f"  {'PASS' if test1_passed else 'FAIL'}")
    all_passed &= test1_passed
    
    # Test 2: Composition
    log("\n[Test 2] Composition: D(R1 @ R2) = D(R1) @ D(R2)")
    test2_passed = True
    for _ in range(n_random):
        r1 = Rotation.random().as_matrix()
        r2 = Rotation.random().as_matrix()
        r12 = r1 @ r2
        for l in range(l_max + 1):
            d1 = rotation_to_wigner_d(r1, l)
            d2 = rotation_to_wigner_d(r2, l)
            d12 = rotation_to_wigner_d(r12, l)
            if not np.allclose(d1 @ d2, d12, atol=atol):
                test2_passed = False
    log(f"  {'PASS' if test2_passed else 'FAIL'}")
    all_passed &= test2_passed
    
    # Test 3: Inverse
    log("\n[Test 3] Inverse: D(R⁻¹) = D(R)†")
    test3_passed = True
    for _ in range(n_random):
        r = Rotation.random().as_matrix()
        r_inv = r.T
        for l in range(l_max + 1):
            d = rotation_to_wigner_d(r, l)
            d_inv = rotation_to_wigner_d(r_inv, l)
            if not np.allclose(d_inv, d.conj().T, atol=atol):
                test3_passed = False
    log(f"  {'PASS' if test3_passed else 'FAIL'}")
    all_passed &= test3_passed
    
    # Test 4: Z-rotation analytical
    log("\n[Test 4] Z-rotation: D diagonal with exp(+i m θ)")
    test4_passed = True
    for theta in [0.0, np.pi/6, np.pi/3, np.pi/2, np.pi, 2.5]:
        r_z = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta),  np.cos(theta), 0],
            [0,              0,             1]
        ])
        for l in range(l_max + 1):
            d = rotation_to_wigner_d(r_z, l, real_harmonics=False)
            d_expected = np.diag([np.exp(1j * m * theta) for m in range(-l, l+1)])
            if not np.allclose(d, d_expected, atol=atol):
                test4_passed = False
                log(f"  FAIL: l={l}, θ={theta:.3f}")
    log(f"  {'PASS' if test4_passed else 'FAIL'}")
    all_passed &= test4_passed
    
    # Test 5: Real harmonics l=1 matches Cartesian rotation
    log("\n[Test 5] Real harmonics l=1: D = R (in y,z,x basis)")
    test5_passed = True
    # Permutation from (y, z, x) to (x, y, z)
    p = np.array([
        [0, 0, 1],  # x from position 2
        [1, 0, 0],  # y from position 0
        [0, 1, 0]   # z from position 1
    ], dtype=float)
    for _ in range(n_random):
        r = Rotation.random().as_matrix()
        d_real = rotation_to_wigner_d(r, l=1, real_harmonics=True)
        d_cartesian = p @ d_real @ p.T
        if not np.allclose(d_cartesian, r, atol=atol):
            test5_passed = False
            log(f"  FAIL: max diff = {np.max(np.abs(d_cartesian - r)):.2e}")
    log(f"  {'PASS' if test5_passed else 'FAIL'}")
    all_passed &= test5_passed
    
    # Test 6: Real harmonics determinant = 1
    log("\n[Test 6] Real harmonics: det(D) = 1 (proper rotation)")
    test6_passed = True
    for _ in range(n_random):
        r = Rotation.random().as_matrix()
        for l in range(l_max + 1):
            d_real = rotation_to_wigner_d(r, l, real_harmonics=True)
            det = np.linalg.det(d_real)
            if not np.isclose(det, 1.0, atol=atol):
                test6_passed = False
                log(f"  FAIL: l={l}, det = {det:.6f}")
    log(f"  {'PASS' if test6_passed else 'FAIL'}")
    all_passed &= test6_passed
    
    # Summary
    log("\n" + "=" * 60)
    log(f"All tests passed: {all_passed}")
    log("=" * 60)
    
    return all_passed


# =============================================================================
# Utility functions
# =============================================================================

def get_real_harmonics_labels(l):
    """
    Return labels for real spherical harmonics in standard m-ordering.
    
    Returns list of strings for m = -l, ..., +l
    """
    labels = {
        0: ['s'],
        1: ['py', 'pz', 'px'],
        2: ['dxy', 'dyz', 'dz2', 'dxz', 'dx2-y2'],
        3: ['fy(3x2-y2)', 'fxyz', 'fyz2', 'fz3', 'fxz2', 'fz(x2-y2)', 'fx(x2-3y2)'],
    }
    if l in labels:
        return labels[l]
    else:
        return [f'm={m}' for m in range(-l, l + 1)]
