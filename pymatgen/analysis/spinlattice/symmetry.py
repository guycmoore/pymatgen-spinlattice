"""
"""

import numpy as np
from scipy import sparse
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import matplotlib.pyplot as plt

from pymatgen.analysis.spinlattice.rotations import *


def pbc_diff_frac(a, b):
    d = np.array(a) - np.array(b)
    d -= np.round(d)
    return d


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


def frac_to_cart_rotation(rot_frac, lattice):
    l_mat = lattice.matrix.T
    l_inv = np.linalg.inv(l_mat)
    return l_mat @ rot_frac @ l_inv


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