"""
"""

import numpy as np
from scipy import sparse
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from pymatgen.analysis.spinlattice.common_utils import *
from pymatgen.analysis.spinlattice.rotations import *


def build_site_matcher(struct, tol=1e-4):
    fracs = np.array([site.frac_coords % 1.0 for site in struct])

    def find_index(f):
        f = np.array(f) % 1.0
        best_i, best_d = None, 1e9
        for i, fi in enumerate(fracs):
            d = np.linalg.norm(pbc_diff_frac(f, fi))
            if d < best_d:
                best_d, best_i = d, i
        if best_d > tol:
            raise ValueError(f"could not match mapped site within tol={tol}. best distance was {best_d}.")
        return best_i

    return fracs, find_index


def apply_symm_to_pair(fracs, find_index, op, pair, tol=1e-4):
    i, j, r = pair
    r = np.array(r, dtype=int)

    fi = fracs[i]
    fj = fracs[j]

    fi_raw = np.array(op.operate(fi), dtype=float)
    fi_in = fi_raw % 1.0
    ti = np.rint(fi_raw - fi_in).astype(int)

    fjr_raw = np.array(op.operate(fj + r), dtype=float)
    fj_in = fjr_raw % 1.0
    tj = np.rint(fjr_raw - fj_in).astype(int)

    i_p = find_index(fi_in)
    j_p = find_index(fj_in)

    r_p = (tj - ti).astype(int)
    return (int(i_p), int(j_p), tuple(int(x) for x in r_p.tolist()))


def apply_symm_to_site(fracs, find_index, op, site_i, tol=1e-4):
    """
    Return the index of the site that site_i is mapped to by the symmetry
    operation ``op``.

    Parameters
    ----------
    fracs : ndarray, shape (n_site, 3)
        Fractional coordinates of every crystallographic site (already
        reduced to [0,1) by ``build_site_matcher``).
    find_index : callable
        Function that, given a fractional coordinate, returns the index of the
        closest site in ``fracs`` (the function returned by
        ``build_site_matcher``).  It raises if the match is farther than ``tol``.
    op : pymatgen SymmOp
        One of the symmetry operations returned by ``SpacegroupAnalyzer``.
    site_i : int
        Index of the source site.
    tol : float, optional
        Same tolerance that you used when building the matcher.

    Returns
    -------
    site_j : int
        Index of the image of ``site_i``.
    """
    # Fractional coordinate of the source site
    f_i = fracs[site_i]

    # Apply the operation in fractional coordinates (pymatgen works in frac.)
    f_raw = np.array(op.operate(f_i), dtype=float)

    # Bring the result back into the [0,1) unit cell
    f_in = f_raw % 1.0

    # Find the crystallographic site that is closest to this position
    site_j = find_index(f_in)
    return int(site_j)


# =============================================================================
# Orbitally resolved exchange
# =============================================================================

def pair_index_f(m1, m2, n_orb):
    """
    Pair index for (m1,m2) consistent with Fortran-order flattening on (n_orb, n_orb).

    Equivalent to: idx = m1 + m2*n_orb
    where m1 is the fast index, m2 is the slow index.
    """
    return int(m1 + m2 * n_orb)


def mat_to_vec_f(a):
    """vec_F(A): flatten a 2D array in Fortran order."""
    return np.asarray(a).reshape(-1, order="F")


def vec_to_mat_f(v, shape):
    """inverse of vec_F: reshape vector to 2D/ND with Fortran order."""
    return np.asarray(v).reshape(shape, order="F")


def rank4_to_pairmat_f(j4):
    """
    Map rank-4 J[m1,m2,m3,m4] to pair-matrix J[(m1,m2),(m3,m4)]
    using the same Fortran-order convention on each (m1,m2) and (m3,m4) pair.

    Output shape: (n_orb^2, n_orb^2), order is standard row/col as usual,
    but its *meaning* is tied to pair_index_f.
    """
    j4 = np.asarray(j4)
    n_orb = j4.shape[0]
    n2 = n_orb * n_orb
    return j4.reshape((n2, n2), order="F")


def pairmat_to_rank4_f(j_pairmat, n_orb):
    """
    Inverse of rank4_to_pairmat_f.
    """
    j_pairmat = np.asarray(j_pairmat)
    return j_pairmat.reshape((n_orb, n_orb, n_orb, n_orb), order="F")


def build_orbital_transformation(d_mat):
    """
    Build M_orb such that:
        vec_F(J_pairmat') = M_orb @ vec_F(J_pairmat)

    Under active rotation in a real spherical harmonic basis:
        J'_{a b c d} = D_{a i} D_{b j} D_{c k} D_{d l} J_{i j k l}

    With our pair-matrix convention (Fortran ordering on each pair),
    the vectorized rank-4 transform is:
        M_orb = (D ⊗ D) ⊗ (D ⊗ D) = D ⊗ D ⊗ D ⊗ D
    """
    
    d = np.asarray(d_mat)

    # # HACK
    # d = d.T
    
    dd = np.kron(d, d)
    dddd = np.kron(dd, dd)

    # # HACK
    # dddd = np.kron(np.kron(d, d), np.kron(d.T, d.T))
    
    return dddd


def transform_j_rank4_einsum(j4, d_mat):
    """
    Reference truth: explicit tensor transform using einsum:
        J'_{a b c d} = D_{a i} D_{b j} D_{c k} D_{d l} J_{i j k l}
    """
    return np.einsum("ai,bj,ck,dl,ijkl->abcd", d_mat, d_mat, d_mat, d_mat, j4, optimize=True)


def test_rank4_conventions(d_mat, n_orb, ntests=3, seed=0, tol=1e-11, verbose=True):
    """
    Sanity test that:
      kron-based transform on vec_F(pairmat) matches einsum-based transform on rank4,
      after mapping rank4 <-> pairmat consistently.

    Returns (ok, worst_diff).
    """
    rng = np.random.default_rng(seed)
    m_orb = build_orbital_transformation(d_mat)

    worst = 0.0
    for _ in range(ntests):
        j4 = rng.standard_normal((n_orb, n_orb, n_orb, n_orb)) + 1j * rng.standard_normal((n_orb, n_orb, n_orb, n_orb))

        # kron route
        j_pair = rank4_to_pairmat_f(j4)
        v = mat_to_vec_f(j_pair)
        v_k = m_orb @ v
        j_pair_k = vec_to_mat_f(v_k, j_pair.shape)
        j4_k = pairmat_to_rank4_f(j_pair_k, n_orb)

        # einsum truth
        j4_e = transform_j_rank4_einsum(j4, d_mat)

        diff = np.max(np.abs(j4_k - j4_e))
        worst = max(worst, float(diff))

    ok = worst < tol
    if verbose:
        print("rank4 convention test worst diff:", worst, "ok:", ok)
    return ok, worst


def normalize_jex_keys(jex_orsh):
    normalized = {}
    for key, orb_data in jex_orsh.items():
        r_vec, i, j = key
        r_tuple = tuple(int(x) for x in r_vec)
        normalized[(r_tuple, int(i), int(j))] = orb_data
    return normalized


def build_pair_index_map(jex_norm):
    pairs = []
    n_orb = None

    for key in jex_norm.keys():
        r_tuple, i, j = key
        pairs.append((int(i), int(j), r_tuple))

        if n_orb is None:
            orb_data = jex_norm[key]
            max_orb = 0
            for (o0, o1), (o2, o3) in orb_data.keys():
                max_orb = max(max_orb, o0, o1, o2, o3)
            n_orb = max_orb + 1

    pairs = sorted(set(pairs))
    pair_to_idx = {p: idx for idx, p in enumerate(pairs)}
    return pair_to_idx, pairs, n_orb


def extract_j_vector(jex_norm, pair, n_orb):
    """
    Extract vec_F(J_pairmat) for a given pair, using centralized conventions.

    Input dict convention (yours):
      jex_norm[(r,i,j)][((m1,m2),(m3,m4))] -> value
    """
    i, j, r = pair
    key = (r, i, j)

    n2 = n_orb * n_orb
    j_pair = np.zeros((n2, n2), dtype=np.complex128)

    if key in jex_norm:
        for (m1, m2), (m3, m4) in jex_norm[key].keys():
            row = pair_index_f(m1, m2, n_orb)
            col = pair_index_f(m3, m4, n_orb)
            j_pair[row, col] = np.complex128(jex_norm[key][((m1, m2), (m3, m4))])

    return mat_to_vec_f(j_pair)


def print_orbital_comparison(j_target_vec, j_transformed_vec, j_source_vec, n_orb, pair, pair_p, op_idx, op, threshold=1e-10):
    diff = j_target_vec - j_transformed_vec
    max_diff = np.max(np.abs(diff))
    if max_diff < threshold:
        return
    
    print(f"\nop {op_idx}: {pair} -> {pair_p}")
    print(op)
    print(f"max|J(p') - M_g J(p)| = {max_diff:.6e}")
    
    n2 = n_orb * n_orb
    j_target_mat = vec_to_mat_f(j_target_vec, (n2, n2))
    j_trans_mat = vec_to_mat_f(j_transformed_vec, (n2, n2))
    j_source_mat = vec_to_mat_f(j_source_vec, (n2, n2))
    
    print(f"Sum[J(p')] = {np.sum(j_target_mat):.4e}, Sum[M_g J(p)] = {np.sum(j_trans_mat):.4e}")
    
    # # Plot
    # vmin = np.min([np.min(np.real(j_target_mat)), np.min(np.real(j_trans_mat))])
    # vmax = np.max([np.max(np.real(j_target_mat)), np.max(np.real(j_trans_mat))])
    # #
    # fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, dpi=200);
    # #
    # pcm1 = ax1.pcolormesh(np.real(j_target_mat), vmin=vmin, vmax=vmax, cmap = "inferno");
    # # pcm1 = ax1.pcolormesh(np.real(j_source_mat), vmin=vmin, vmax=vmax, cmap = "inferno");
    # ax1.set_aspect("equal", adjustable="box");
    # ax1.autoscale(enable=True, tight=True);
    # # cbar1 = fig.colorbar(pcm1, ax=ax1);
    # # cbar1.set_label(label='(meV)');
    # #
    # pcm2 = ax2.pcolormesh(np.real(j_trans_mat), vmin=vmin, vmax=vmax, cmap = "inferno");
    # ax2.set_aspect("equal", adjustable="box");
    # ax2.autoscale(enable=True, tight=True);
    # # cbar2 = fig.colorbar(pcm2, ax=ax2);
    # # cbar2.set_label(label='(meV)');
    # #
    # plt.show();

def build_symmetry_constraints(
    struct,
    jex_orsh,
    l,
    debug=False,
    debug_threshold=1e-10,
    tol=1e-4,
):
    """
    Build sparse matrices for symmetry-constrained least squares.

    Minimizes ||Ax - b||^2 subject to Cx = d, where symmetry enforces:
        vec_F(J(p')) = M_g @ vec_F(J(p))

    This keeps your original structure but routes *all* indexing and vectorization
    through the centralized convention helpers above.
    """
    jex_norm = normalize_jex_keys(jex_orsh)

    sga = SpacegroupAnalyzer(struct)
    symm_ops = sga.get_symmetry_operations()

    fracs, find_index = build_site_matcher(struct, tol=tol)
    pair_to_idx, idx_to_pair, n_orb = build_pair_index_map(jex_norm)

    n_pairs = len(idx_to_pair)
    n_orb4 = n_orb**4
    n_vars = n_pairs * n_orb4

    if debug:
        print("pairs:", n_pairs)
        print("orbitals per site:", n_orb, "(l =", l, ")")
        print("symmetry operations:", len(symm_ops))
        print("variables per pair:", n_orb4)
        print("total variables:", n_vars)

    # data fidelity: A = I, b = raw vec_F(J_pairmat) for each pair
    a_mat = sparse.eye(n_vars, format="csr")
    b_vec = np.zeros(n_vars, dtype=np.complex128)

    for pair in idx_to_pair:
        idx = pair_to_idx[pair]
        j_vec = extract_j_vector(jex_norm, pair, n_orb)
        b_vec[idx * n_orb4 : (idx + 1) * n_orb4] = j_vec

    # constraint matrix C built as sparse triplets
    c_rows, c_cols, c_data = [], [], []
    row_offset = 0

    n_skipped_map = 0
    n_skipped_missing = 0

    for op_idx, op in enumerate(symm_ops):
        rot_frac = np.array(op.rotation_matrix)
        rot_cart = frac_to_cart_rotation(rot_frac, struct.lattice)

        d_mat = rotation_to_wigner_d(rot_cart, l, real_harmonics=True)

        m_orb = build_orbital_transformation(d_mat)

        for pair in idx_to_pair:
            try:
                pair_p = apply_symm_to_pair(fracs, find_index, op, pair, tol=tol)
            except ValueError:
                n_skipped_map += 1
                continue

            if pair_p not in pair_to_idx:
                n_skipped_missing += 1
                continue

            if debug:
                print(pair, "->", pair_p)

            # debug comparison: J(p') vs M_g @ J(p)
            if debug:
                j_target = extract_j_vector(jex_norm, pair_p, n_orb)
                j_source = extract_j_vector(jex_norm, pair, n_orb)
                j_transformed = m_orb @ j_source
                print_orbital_comparison(j_target, j_transformed, j_source, n_orb, pair, pair_p, op_idx, op, threshold=debug_threshold)

            # constraint row block: J(p') - M_g J(p) = 0, for each of n_orb4 components
            idx_p = pair_to_idx[pair_p]
            idx_s = pair_to_idx[pair]

            col_p = idx_p * n_orb4
            col_s = idx_s * n_orb4

            # fill +I on J(p') block and -M on J(p) block
            # (this is dense per constraint block; you may later want to sparsify using thresholds)
            for lr in range(n_orb4):
                c_rows.append(row_offset + lr)
                c_cols.append(col_p + lr)
                c_data.append(1.0)

                # -M_orb row
                m_row = m_orb[lr, :]
                nz = np.where(np.abs(m_row) > 1e-15)[0]
                for lc in nz:
                    c_rows.append(row_offset + lr)
                    c_cols.append(col_s + int(lc))
                    c_data.append(-m_row[lc])

            row_offset += n_orb4

    n_constraints = row_offset
    c_mat = sparse.csr_matrix((c_data, (c_rows, c_cols)), shape=(n_constraints, n_vars))
    d_vec = np.zeros(n_constraints, dtype=np.complex128)

    if debug:
        print("\nconstraint summary:")
        print("  total constraints:", n_constraints)
        print("  c_mat shape:", c_mat.shape)
        print("  c_mat nnz:", c_mat.nnz)
        print("  skipped (mapping failed):", n_skipped_map)
        print("  skipped (pair missing):", n_skipped_missing)

    return a_mat, b_vec, c_mat, d_vec, pair_to_idx, idx_to_pair, n_orb

def pair_index_inv_f(idx, n_orb):
    """Inverse of pair_index_f for Fortran-order flattening on (n_orb, n_orb)."""
    idx = int(idx)
    m1 = idx % n_orb
    m2 = idx // n_orb
    return int(m1), int(m2)


def vecsymm_to_jex_orsh_std(vecsymm, idx_to_pair, n_orb, jex_orsh_template=None,
                         threshold=0.0, imag_tol=1e-12):
    """
    Reconstruct a symmetrized jex_orsh-style dict from the solved vector vecsymm.

    Parameters
    ----------
    vecsymm : array-like, shape (n_pairs*n_orb^4,)
        Solution vector stacked by pair in the same order as idx_to_pair.
    idx_to_pair : list
        List of pairs in the order used to build b_vec, each as (i, j, r_tuple).
    n_orb : int
        Number of orbitals per site.
    jex_orsh_template : dict or None
        If provided, we only populate exactly the orbital keys present in the template
        for each (r,i,j). This keeps the same sparsity pattern as your input.
        If None, we populate all entries with abs(val) > threshold.
    threshold : float
        Used only when jex_orsh_template is None.
    imag_tol : float
        If max imaginary part is below this, values are converted to real.

    Returns
    -------
    jex_orsh_std : dict
        Dict with keys (r_vec, i, j) and values orb_data dict:
           orb_data[((m1,m2),(m3,m4))] = value
    """
    vecsymm = np.asarray(vecsymm).reshape(-1)
    n2 = n_orb * n_orb
    n_orb4 = n2 * n2
    n_pairs = len(idx_to_pair)

    if vecsymm.size != n_pairs * n_orb4:
        raise ValueError(f"vecsymm has size {vecsymm.size}, expected {n_pairs*n_orb4} "
                         f"(n_pairs={n_pairs}, n_orb4={n_orb4}).")

    template_norm = None
    if jex_orsh_template is not None:
        template_norm = normalize_jex_keys(jex_orsh_template)

    jex_orsh_std = {}

    for idx, pair in enumerate(idx_to_pair):
        i, j, r = pair  # r is a tuple (rx,ry,rz) from your build_pair_index_map
        key_norm = (r, int(i), int(j))

        v = vecsymm[idx * n_orb4 : (idx + 1) * n_orb4]
        j_pair = vec_to_mat_f(v, (n2, n2))  # shape (n_orb^2, n_orb^2)

        orb_data = {}

        if template_norm is not None and key_norm in template_norm:
            # preserve the template orbital key set
            for (m1, m2), (m3, m4) in template_norm[key_norm].keys():
                row = pair_index_f(m1, m2, n_orb)
                col = pair_index_f(m3, m4, n_orb)
                val = j_pair[row, col]
                orb_data[((int(m1), int(m2)), (int(m3), int(m4)))] = np.complex128(val)
        else:
            # populate all entries above threshold
            if threshold <= 0.0:
                rows, cols = np.nonzero(j_pair)  # includes tiny roundoff
            else:
                rows, cols = np.nonzero(np.abs(j_pair) > threshold)

            for row, col in zip(rows.tolist(), cols.tolist()):
                m1, m2 = pair_index_inv_f(row, n_orb)
                m3, m4 = pair_index_inv_f(col, n_orb)
                orb_data[((m1, m2), (m3, m4))] = np.complex128(j_pair[row, col])

        # optionally cast to real if essentially real
        if orb_data:
            max_imag = max(abs(v.imag) for v in orb_data.values())
            if max_imag < imag_tol:
                for k in list(orb_data.keys()):
                    orb_data[k] = float(np.real(orb_data[k]))

        # output key style: (r_vec, i, j) where r_vec is array-like
        # r_vec = np.array(r, dtype=int)
        jex_orsh_std[(r, int(i), int(j))] = orb_data

    return jex_orsh_std

##

def build_onsite_symmetry_constraints_simple(
        struct,
        rho_blocks,            # shape (n_site, n_orb, n_orb, 3)
        l,
        real_harmonics=True,
        site_parity=None,    # array of length n_site with entries ±1
        debug=False,
        tol=1e-4):
    """
    Construct the (A,b) and (C,d) matrices for an equality‑constrained
    least‑squares problem that enforces **pure orbital** space‑group symmetry
    on the on‑site spin‑density matrices.

    Each spin component (`x`, `y`, `z`) transforms independently as

       vec_F(ρ_j^s) = Θ_{ij} · ( D(g) ⊗ D(g) ) · vec_F(ρ_i^s),

    where Θ_{ij}=τ_j·τ_i is +1 or –1 depending on whether the two sites are
    related by a time‑reversal flip.  If ``site_parity`` is omitted the code
    assumes τ_i ≡ +1 for every site (no sign flips).

    Parameters
    ----------
    struct : pymatgen.Structure
        Only needed for the space‑group analysis and fractional coordinates.
    rho_blocks : ndarray, shape (n_site, n_orb, n_orb, 3)
        Raw on‑site spin‑density matrices (the last index is spin component).
    l : int
        Angular‑momentum quantum number (so n_orb = 2*l+1).
    real_harmonics : bool, optional
        Whether to use real‑harmonic Wigner‑D matrices (the same flag you used
        for the exchange‑tensor symmetrisation).
    site_parity : 1‑D array of length n_site, optional
        +1 for sub‑lattice A, –1 for sub‑lattice B.  The sign that connects a
        pair of sites i→j is Θ_{ij}=τ_j·τ_i.  If omitted all Θ are +1.
    debug : bool, optional
        Print a few diagnostics.
    tol : float, optional
        Matching tolerance for transformed fractional coordinates.

    Returns
    -------
    a_mat, b_vec, c_mat, d_vec, site_to_idx, n_orb
        Exactly the same tuple returned by ``build_symmetry_constraints``.
        It can be fed directly into ``setup_constrained_least_squares`` /
        ``solve_constrained_least_squares``.
    """
    # ------------------------------------------------------------------
    # 0) Basic bookkeeping
    # ------------------------------------------------------------------
    n_site, n_orb, _, n_spin = rho_blocks.shape
    assert n_spin == 3, "Expect three spin components (x, y, z)."
    n_orb2 = n_orb * n_orb                     # size of one flattened orbital block
    n_vars = n_site * n_spin * n_orb2           # total number of unknowns

    # ------------------------------------------------------------------
    # 1) Data‑fidelity term (A = I, b = raw densities, flattened)
    # ------------------------------------------------------------------
    a_mat = sparse.eye(n_vars, format="csr")
    b_vec = np.zeros(n_vars, dtype=np.complex128)

    for site_i in range(n_site):
        for s in range(n_spin):
            block = rho_blocks[site_i, :, :, s]          # (n_orb, n_orb)
            idx_start = (site_i * n_spin + s) * n_orb2
            b_vec[idx_start: idx_start + n_orb2] = mat_to_vec_f(block)

    # ------------------------------------------------------------------
    # 2) Build the constraint matrix C
    # ------------------------------------------------------------------
    fracs, find_index = build_site_matcher(struct, tol=tol)
    sga = SpacegroupAnalyzer(struct)
    symm_ops = sga.get_symmetry_operations()

    # Parity array τ_i  (default = +1 for every site)
    if site_parity is None:
        site_parity = np.ones(n_site, dtype=int)
    else:
        site_parity = np.asarray(site_parity, dtype=int)

    c_rows, c_cols, c_data = [], [], []
    row_offset = 0

    if debug:
        print("[onsite‑simple] n_site =", n_site,
              "n_orb =", n_orb, "n_vars =", n_vars,
              "n_sym_ops =", len(symm_ops))

    # ------------------------------------------------------------------
    # Loop over all pure spatial symmetry operations
    # ------------------------------------------------------------------
    for op_idx, op in enumerate(symm_ops):
        # ----- orbital Wigner‑D for this operation -----
        rot_frac = np.array(op.rotation_matrix)          # (3,3) in fractional coords
        rot_cart = frac_to_cart_rotation(rot_frac, struct.lattice)

        d_mat = rotation_to_wigner_d(rot_cart, l,
                                    real_harmonics=real_harmonics)

        # ----- orbital block acting on a single spin component -----
        # M_orb = D ⊗ D  (shape n_orb2 × n_orb2)
        M_orb = np.kron(d_mat, d_mat)

        # ----- Apply to every site -----
        for site_i in range(n_site):
            # Find the symmetry‑equivalent site j
            site_j = apply_symm_to_site(fracs, find_index, op, site_i,
                                        tol=tol)

            # Sign that connects the two sites (time‑reversal flip if needed)
            theta = int(site_parity[site_j] * site_parity[site_i])   # +1 or –1

            # Full block for this pair (same for each of the three spin comps)
            M_use = theta * M_orb

            # Column offsets for the three spin components belonging to each site
            col_i = (site_i * n_spin) * n_orb2
            col_j = (site_j * n_spin) * n_orb2

            # ---- Build the dense block‑wise equality  (target – M_use·source = 0) ----
            for comp in range(n_spin):
                row_base = row_offset + comp * n_orb2
                col_i_comp = col_i + comp * n_orb2
                col_j_comp = col_j + comp * n_orb2

                # +I on the target side
                for k in range(n_orb2):
                    c_rows.append(row_base + k)
                    c_cols.append(col_j_comp + k)
                    c_data.append(1.0)

                # -M_use on the source side (keep sparsity by dropping near‑zero entries)
                for k in range(n_orb2):
                    mrow = M_use[k, :]                      # dense row vector
                    nz   = np.where(np.abs(mrow) > 1e-15)[0]
                    for ell in nz:
                        c_rows.append(row_base + k)
                        c_cols.append(col_i_comp + ell)
                        c_data.append(-mrow[ell])

            # Advance to the next block of constraints (three spin components)
            row_offset += 3 * n_orb2

    n_constraints = row_offset
    c_mat = sparse.csr_matrix((c_data, (c_rows, c_cols)),
                              shape=(n_constraints, n_vars))
    d_vec = np.zeros(n_constraints, dtype=np.complex128)   # homogeneous RHS

    if debug:
        print("\n[onsite‑simple] constraint summary")
        print("   total constraints :", n_constraints)
        print("   C shape           :", c_mat.shape)
        print("   C nnz             :", c_mat.nnz)

    # Mapping from site index → first column belonging to that site (identity)
    site_to_idx = {i: i for i in range(n_site)}

    return a_mat, b_vec, c_mat, d_vec, site_to_idx, n_orb
