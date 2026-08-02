# multipole_hamiltonians.py
from __future__ import annotations

from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import numpy.linalg as npla

# External dependencies used in your notebook workflow
from pymatgen.analysis.spinlattice.multipoles import mu_matrix_real
from pymatgen.analysis.spinlattice.symmetry import (
    build_onsite_symmetry_constraints_simple,
    build_symmetry_constraints,
    setup_constrained_least_squares,
    solve_constrained_least_squares,
    vecsymm_to_jex_orsh_std,
)
from pymatgen.analysis.spinlattice.common_utils import vec_to_mat_f


# ----------------------------
# Type aliases
# ----------------------------
KQ = Tuple[int, int]
MPKey = Tuple[int, int, int, int]
PairKey = Tuple[Tuple[int, int, int], int, int]

MultipolePairDict = Dict[MPKey, float]
MultipoleHamiltonian = Dict[PairKey, MultipolePairDict]

OrbitalTensorKey = Tuple[Tuple[int, int], Tuple[int, int]]
OrbitalPairDict = Dict[OrbitalTensorKey, float]
OrbitalHamiltonian = Dict[PairKey, OrbitalPairDict]


# ----------------------------
# Multipole basis utilities
# ----------------------------
def build_multipole_cache(l: int):
    """
    Build multipole operator cache and linear index map.
    """
    n_orb = 2 * l + 1
    n_orb2 = n_orb * n_orb

    mu_cache: Dict[KQ, np.ndarray] = {}
    mu_idx: Dict[KQ, int] = {}

    idx = 0
    for k in range(2 * l + 1):
        for q in range(-k, k + 1):
            mu_mat = np.array(mu_matrix_real(l, k, q, normalize=True), dtype=np.complex128)
            mu_cache[(k, q)] = mu_mat
            mu_idx[(k, q)] = idx
            idx += 1

    return mu_cache, mu_idx, n_orb, n_orb2


def build_multipole_transform_matrix(
    mu_cache: Dict[KQ, np.ndarray],
    mu_idx: Dict[KQ, int],
    n_orb2: int,
    check_orthonormality: bool = True,
):
    """
    Build mu4 matrix mapping orbital-pair space <-> multipole space.
    """
    mu4_mat = np.zeros((n_orb2, n_orb2), dtype=np.complex128)
    for (k, q), alpha in mu_idx.items():
        mu4_mat[alpha, :] = mu_cache[(k, q)].ravel()

    ortho_max_dev = None
    if check_orthonormality:
        ortho_check = mu4_mat @ np.conj(mu4_mat.T)
        ortho_max_dev = np.max(np.abs(ortho_check - np.eye(n_orb2)))
    return mu4_mat, ortho_max_dev


# ----------------------------
# Spin density projection
# ----------------------------
def project_spin_density_to_multipole(
    s0_blocks: np.ndarray,
    num_orb: List[int],
    mu_cache: Dict[KQ, np.ndarray],
):
    """
    Project on-site spin density blocks onto the multipole basis.

    Parameters
    ----------
    s0_blocks : np.ndarray
        On-site spin density blocks in the standard ordering, shape
        (num_site, max_orb, max_orb, 3), where the last axis indexes the
        Cartesian spin components (x, y, z). For example,
        ``s0_blocks[site_i, :, :, 2]`` is ``sz_std`` for that site.
    num_orb : List[int]
        Number of orbitals per site.
    mu_cache : Dict[KQ, np.ndarray]
        Multipole basis matrices keyed by (k, q).

    Returns
    -------
    s_multipole : Dict[int, Dict[KQ, np.ndarray]]
        For each site and each (k, q), a length-3 array giving the projection
        of the (x, y, z) spin components onto that multipole.
    """
    num_site = len(num_orb)

    s_multipole: Dict[int, Dict[KQ, np.ndarray]] = {}

    for site_i in range(num_site):
        n = num_orb[site_i]

        s_multipole[site_i] = {}
        for (k, q), mu_mat in mu_cache.items():
            proj = np.empty(3, dtype=float)
            for comp in range(3):
                s_std = s0_blocks[site_i, :n, :n, comp]
                proj[comp] = float(np.real(np.trace(mu_mat.conj().T @ s_std)))
            s_multipole[site_i][(k, q)] = proj

    return s_multipole


# ----------------------------
# Load/parse TB2J multipole exchange
# ----------------------------
def load_multipole_exchange(
    spinio_mp: Any,
    dist_dict_mp: Dict[PairKey, Tuple[np.ndarray, float]],
    r_cutoff: float,
    l: int,
    unit_scale: float = 1.0e3,
    use_onsite: bool = True,
):
    """
    Parse spinio_mp.Jiso_orb_full into working multipole dict with cutoff.

    Mirrors notebook behavior:
      - keep only distance < r_cutoff and distance > 0
      - jval *= unit_scale
      - jval *= (2*l+1)
    """
    jex_multipole: MultipoleHamiltonian = {}
    r_vectors_mp: List[np.ndarray] = []
    r_to_idx_mp: Dict[Tuple[int, int, int], int] = {}
    interaction_mp_data = []

    idx = 0
    for key in spinio_mp.Jiso_orb_full.keys():
        r = key[0]
        site_i, site_j = key[1], key[2]
        vec, distance = dist_dict_mp[key]

        load_interaction = False
        if distance < r_cutoff:
            load_interaction = True
            if distance == 0.0:
                if use_onsite:
                    load_interaction = True
                else:
                    load_interaction = False

        if load_interaction:
            r_vectors_mp.append(vec.copy())
            r_to_idx_mp[tuple(r)] = idx

            jex_multipole[key] = {}
            for (k_i, q_i, k_j, q_j), jval_raw in spinio_mp.Jiso_orb_full[key].items():
                jval = unit_scale * jval_raw
                jval *= (2 * l + 1)
                jex_multipole[key][(k_i, q_i, k_j, q_j)] = float(jval)

            idx += 1

    return jex_multipole, np.array(r_vectors_mp), r_to_idx_mp, interaction_mp_data


# ----------------------------
# Sign correction
# ----------------------------
def apply_sign_correction(
    jex_multipole: MultipoleHamiltonian,
    sz_multipole: Dict[int, Dict[KQ, float]],
    normalized_spins: bool = False,
    zero_tol: float = 1e-12,
):
    """
    Apply sign correction in multipole basis.

    Mirrors notebook default behavior:
      - if normalized_spins=True ....
    """
    jex_multipole_signed: MultipoleHamiltonian = {}

    for key, mp_data in jex_multipole.items():
        _, site_i, site_j = key
        jex_multipole_signed[key] = {}

        for (k_i, q_i, k_j, q_j), jval in mp_data.items():

            sz_i_kq = sz_multipole[site_i][(k_i, q_i)]
            sz_j_kq = sz_multipole[site_j][(k_j, q_j)]

            sprod = sz_i_kq * sz_j_kq

            if abs(sprod) < zero_tol:
                sfactor = 0.0
            else:
                if normalized_spins:
                    sfactor = 1.0 / np.sign(sprod)
                else:
                    sfactor = 1.0 / (sprod)

            jex_multipole_signed[key][(k_i, q_i, k_j, q_j)] = float(jval * sfactor)

            ##

            # if use_monopole_only:
            #     sz_i_kq = sz_multipole[site_i][(0, 0)]
            #     sz_j_kq = sz_multipole[site_j][(0, 0)]
            # else:
            #     sz_i_kq = sz_multipole[site_i][(k_i, q_i)]
            #     sz_j_kq = sz_multipole[site_j][(k_j, q_j)]

            # product = sz_i_kq * sz_j_kq
            # if np.abs(product) > zero_tol:
            #     sign_factor = np.sign(product)
            # else:
            #     sign_factor = 0.0

            # jex_multipole_signed[key][(k_i, q_i, k_j, q_j)] = float(jval * sign_factor)

    return jex_multipole_signed


# ----------------------------
# On-site coupling
# ----------------------------
def build_onsite_orbital_matrix(
    j_onsite_diag_0: np.ndarray,
    j_onsite_diag_1: np.ndarray,
    n_orb: int,
    unit_scale: float = 1.0e3,
):
    """
    Build on-site orbital-pair matrix as in notebook.
    """
    n_orb2 = n_orb * n_orb
    j_orb_onsite = np.zeros((n_orb2, n_orb2), dtype=np.float64)

    for m1 in range(n_orb):
        for m2 in range(n_orb):
            row = m1 * n_orb + m1
            col = m2 * n_orb + m2
            j_orb_onsite[row, col] += unit_scale * j_onsite_diag_0[m1, m2]

            row = m1 * n_orb + m2
            col = m2 * n_orb + m1
            j_orb_onsite[row, col] += -unit_scale * j_onsite_diag_1[m1, m2]

    return j_orb_onsite


def add_onsite_coupling_to_multipole(
    jex_multipole_signed: MultipoleHamiltonian,
    j_onsite_diags_0: List[np.ndarray],
    j_onsite_diags_1: List[np.ndarray],
    num_site: int,
    n_orb: int,
    mu4_mat: np.ndarray,
    mu_idx: Dict[KQ, int],
):
    """
    Transform on-site orbital coupling to multipole basis and add in place.
    """
    for site_i in range(num_site):
        key = ((0, 0, 0), site_i, site_i)

        j_orb_onsite = build_onsite_orbital_matrix(
            j_onsite_diags_0[site_i], j_onsite_diags_1[site_i], n_orb, unit_scale=1.0e3
        )
        j_mp_onsite = mu4_mat @ j_orb_onsite @ np.conj(mu4_mat.T)

        if key not in jex_multipole_signed:
            jex_multipole_signed[key] = {}

        for (k_i, q_i), alpha_i in mu_idx.items():
            for (k_j, q_j), alpha_j in mu_idx.items():
                jval = np.real(j_mp_onsite[alpha_i, alpha_j])

                if np.abs(jval) > 1e-15:
                    mp_key = (k_i, q_i, k_j, q_j)
                    if mp_key in jex_multipole_signed[key]:
                        jex_multipole_signed[key][mp_key] += float(jval)
                    else:
                        jex_multipole_signed[key][mp_key] = float(jval)

    return jex_multipole_signed


# ----------------------------
# Basis transforms
# ----------------------------
def multipole_exchange_matrix(
    jex_mp_dict: MultipolePairDict,
    mu_idx: Dict[KQ, int],
    n_orb2: int,
):
    """
    Build dense multipole matrix from sparse multipole dict.
    """
    j_mp_mat = np.zeros((n_orb2, n_orb2), dtype=np.float64)
    for (k_i, q_i, k_j, q_j), jval in jex_mp_dict.items():
        alpha_i = mu_idx[(k_i, q_i)]
        alpha_j = mu_idx[(k_j, q_j)]
        j_mp_mat[alpha_i, alpha_j] = np.real(jval)
    return j_mp_mat


def multipole_to_orbital(
    jex_multipole_signed: MultipoleHamiltonian,
    mu4_mat: np.ndarray,
    mu_idx: Dict[KQ, int],
    n_orb: int,
    imag_tol: float = 1e-8,
    verbosity: int = 1,
):
    """
    Convert all multipole exchange data to orbital basis (standard ordering).
    """
    n_orb2 = n_orb * n_orb
    jex_orsh_std: OrbitalHamiltonian = {}
    max_imag_by_key = {}

    for key, mp_data in jex_multipole_signed.items():
        j_mp_mat = multipole_exchange_matrix(mp_data, mu_idx, n_orb2)
        j_orb_mat = np.conj(mu4_mat.T) @ j_mp_mat @ mu4_mat

        max_imag = np.max(np.abs(np.imag(j_orb_mat)))
        max_imag_by_key[key] = float(max_imag)

        if verbosity > 0:
            if max_imag > imag_tol:
                # Keep notebook behavior: only warn, no correction beyond real part cast below.
                print(f"Warning: pair {key} has max imaginary part {max_imag:.2e} in orbital exchange")

        j_orb_mat = np.real(j_orb_mat)

        jex_orsh_std[key] = {}
        for m1 in range(n_orb):
            for m2 in range(n_orb):
                for m3 in range(n_orb):
                    for m4 in range(n_orb):
                        row = m1 * n_orb + m2
                        col = m3 * n_orb + m4
                        jval = j_orb_mat[row, col]
                        if np.abs(jval) > 1e-15:
                            jex_orsh_std[key][((m1, m2), (m3, m4))] = float(jval)

    return jex_orsh_std, max_imag_by_key


def orbital_to_multipole(
    jex_orsh_std: OrbitalHamiltonian,
    mu4_mat: np.ndarray,
    n_orb: int,
    mu_idx: Dict[KQ, int],
):
    """
    Convert orbital-basis Hamiltonian to multipole-basis Hamiltonian.
    """
    n_orb2 = n_orb * n_orb
    idx_to_kq = {v: kq for kq, v in mu_idx.items()}

    jex_multipole: MultipoleHamiltonian = {}
    for key, orb_data in jex_orsh_std.items():
        j_orb_mat = np.zeros((n_orb2, n_orb2), dtype=np.float64)
        for ((m1, m2), (m3, m4)), jval in orb_data.items():
            row = m1 * n_orb + m2
            col = m3 * n_orb + m4
            j_orb_mat[row, col] = np.real(jval)

        j_mp_mat = mu4_mat @ j_orb_mat @ np.conj(mu4_mat.T)
        jex_multipole[key] = {}

        for a_i in range(n_orb2):
            for a_j in range(n_orb2):
                val = np.real(j_mp_mat[a_i, a_j])
                if np.abs(val) > 1e-15:
                    k_i, q_i = idx_to_kq[a_i]
                    k_j, q_j = idx_to_kq[a_j]
                    jex_multipole[key][(k_i, q_i, k_j, q_j)] = float(val)

    return jex_multipole


# ----------------------------
# Symmetrization wrappers
# ----------------------------
def symmetrize_onsite_density(
    struct: Any,
    s0_blocks: np.ndarray,
    l: int,
    site_parity: np.ndarray,
    sparseqr: Any,
    feasibility_tol: float = 1e-10,
    real_harmonics: bool = True,
    debug: bool = False,
):
    """
    Symmetrize on-site density matrices using constrained least squares.
    """
    a_mat, b_vec, c_mat, d_vec, site_to_idx, n_orb = build_onsite_symmetry_constraints_simple(
        struct,
        s0_blocks,
        l=l,
        real_harmonics=real_harmonics,
        site_parity=site_parity,
        debug=debug,
    )

    q_c, r_c, p_c, rank_c = setup_constrained_least_squares(a_mat, c_mat, sparseqr)

    rho_vec_sym = solve_constrained_least_squares(
        a_mat, b_vec, c_mat, d_vec,
        q_c, r_c, p_c, rank_c,
        feasibility_tol=feasibility_tol
    )

    n_site = s0_blocks.shape[0]
    n_spin = s0_blocks.shape[-1]
    n_orb2 = n_orb * n_orb
    s0_sym = np.empty_like(s0_blocks, dtype=np.complex128)

    for site_i in range(n_site):
        for s in range(n_spin):
            start = (site_i * n_spin + s) * n_orb2
            vec = rho_vec_sym[start:start + n_orb2]
            s0_sym[site_i, :, :, s] = vec_to_mat_f(vec, (n_orb, n_orb))

    return s0_sym, (a_mat, b_vec, c_mat, d_vec, site_to_idx, n_orb)


def symmetrize_exchange_hamiltonian(
    struct: Any,
    jex_orsh_std: OrbitalHamiltonian,
    l: int,
    sparseqr: Any,
    feasibility_tol: float = 1e-10,
    debug: bool = False,
    debug_threshold: float = 1e-10,
    tol: float = 1e-4,
    threshold: float = 0.0,
):
    """
    Symmetrize orbital Hamiltonian using constrained least squares.
    """
    a_mat, b_vec, c_mat, d_vec, pair_to_idx, idx_to_pair, n_orb_sym = build_symmetry_constraints(
        struct, jex_orsh_std, l,
        debug=debug, debug_threshold=debug_threshold, tol=tol
    )

    q_c, r_c, p_c, rank_c = setup_constrained_least_squares(a_mat, c_mat, sparseqr)
    xcomp = solve_constrained_least_squares(
        a_mat, b_vec, c_mat, d_vec,
        q_c, r_c, p_c, rank_c,
        feasibility_tol=feasibility_tol
    )

    jex_orsh_std_symm = vecsymm_to_jex_orsh_std(
        xcomp, idx_to_pair, n_orb_sym,
        jex_orsh_template=jex_orsh_std,
        threshold=threshold
    )

    return jex_orsh_std_symm, (a_mat, b_vec, c_mat, d_vec, pair_to_idx, idx_to_pair, n_orb_sym)


# ----------------------------
# Bookkeeping for LSWT
# ----------------------------
def rebuild_interaction4_data(
    jex_orsh_std: OrbitalHamiltonian,
    dist_dict_mp: Optional[Dict[PairKey, Tuple[np.ndarray, float]]] = None,
):
    """
    Rebuild r_vectors and interaction4_data in notebook format:
      (idx, site_i, m1, m2, site_j, m3, m4, jval)
    """
    r_vectors = []
    interaction4_data = []

    idx = 0
    for key, jex_orsh_data in jex_orsh_std.items():
        r, site_i, site_j = key

        if dist_dict_mp is not None and key in dist_dict_mp:
            vec, _ = dist_dict_mp[key]
        else:
            vec = np.array([0.0, 0.0, 0.0])

        r_vectors.append(vec.copy())

        for mkey, jval in jex_orsh_data.items():
            (m1, m2), (m3, m4) = mkey
            interaction4_data.append((idx, site_i, m1, m2, site_j, m3, m4, jval))

        idx += 1

    return np.array(r_vectors), interaction4_data


# ----------------------------
# Diagnostics / sanity checks
# ----------------------------
def print_multipole_block_norms(
    jex_mp_dict: MultipolePairDict,
    mu_idx: Dict[KQ, int],
    n_orb2: int,
    l: int,
):
    """
    Print Frobenius norms of (k, k') blocks.
    """
    j_mp_example = multipole_exchange_matrix(jex_mp_dict, mu_idx, n_orb2)

    sizes = [2 * k + 1 for k in range(2 * l + 1)]
    starts = np.cumsum([0] + sizes[:-1])
    stops = np.cumsum(sizes)

    print(f"Total F-norm: {npla.norm(j_mp_example, 'fro'):.6f}")
    print()
    for k1 in range(2 * l + 1):
        for k2 in range(2 * l + 1):
            block = j_mp_example[starts[k1]:stops[k1], starts[k2]:stops[k2]]
            fnorm = npla.norm(block, "fro")
            print(f"  (k={k1}, k'={k2})  F-norm = {fnorm:.6f}")


def check_roundtrip_for_key(
    jex_multipole_signed: MultipoleHamiltonian,
    mu4_mat: np.ndarray,
    mu_idx: Dict[KQ, int],
    n_orb: int,
    key: PairKey,
):
    """
    Check multipole -> orbital -> multipole consistency for one pair.
    """
    n_orb2 = n_orb * n_orb
    j_mp_test = multipole_exchange_matrix(jex_multipole_signed[key], mu_idx, n_orb2)
    j_orb_test = np.real(np.conj(mu4_mat.T) @ j_mp_test @ mu4_mat)
    j_mp_roundtrip = mu4_mat @ j_orb_test @ np.conj(mu4_mat.T)
    max_diff = np.max(np.abs(j_mp_test - j_mp_roundtrip))
    return float(max_diff)


def check_trace_recovery(
    jex_multipole_signed: MultipoleHamiltonian,
    mu4_mat: np.ndarray,
    mu_idx: Dict[KQ, int],
    n_orb: int,
):
    """
    Return per-pair diagnostics analogous to notebook printout.
    """
    n_orb2 = n_orb * n_orb
    results = []

    for key, mp_data in jex_multipole_signed.items():
        j_00_00 = mp_data.get((0, 0, 0, 0), 0.0)
        j_mp_mat = multipole_exchange_matrix(mp_data, mu_idx, n_orb2)
        j_orb_mat = np.conj(mu4_mat.T) @ j_mp_mat @ mu4_mat

        fnorm_mp = npla.norm(j_mp_mat, "fro")
        fnorm_orb = npla.norm(j_orb_mat, "fro")
        results.append(
            {
                "key": key,
                "J_00_00_meV": float(j_00_00),
                "fnorm_multipole": float(fnorm_mp),
                "fnorm_orbital": float(fnorm_orb),
            }
        )

    return results