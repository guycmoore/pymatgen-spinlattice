"""
"""

import os
import numpy as np
import numpy.linalg as npla
import scipy as sp
import scipy.linalg as spla
import scipy.sparse.linalg as spspla
from scipy import linalg
from scipy import sparse
from scipy.sparse import csr_matrix, coo_matrix
import sparseqr
import random

from pymatgen.core import Structure, Lattice, Element
from pymatgen.core.operations import SymmOp
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import MinimumDistanceNN
from pymatgen.io.cif import CifWriter

from TB2J.io_exchange import SpinIO

__author__ = "Guy C. Moore"
__version__ = "0.0"
__maintainer__ = "Guy C. Moore"
__email__ = "gmoore@lbl.gov"
__status__ = "Development"
__date__ = "March 2021"

#############################################
## Custom linear algebra routines
#############################################

def mat_to_vec_f(a):
    """vec_F(A): flatten a 2D array in Fortran order."""
    return np.asarray(a).reshape(-1, order="F")

def vec_to_mat_f(v, shape):
    """inverse of vec_F: reshape vector to 2D/ND with Fortran order."""
    return np.asarray(v).reshape(shape, order="F")


def setup_constrained_least_squares(a_mat, c_mat, sparseqr):
    q_c, r_c, p_c, rank_c = sparseqr.qr(c_mat.conj().T)
    
    # make them sliceable
    if sparse.isspmatrix(q_c):
        q_c = q_c.tocsc()   # efficient for q_c[:, ...]
    if sparse.isspmatrix(r_c):
        r_c = r_c.tocsr()   # fine for leading block extraction

    return q_c, r_c, p_c, rank_c

def solve_constrained_least_squares(
        a_mat, b_vec, c_mat, d_vec,
        q_c, r_c, p_c, rank_c,
        feasibility_tol=1e-10):

    b_vec = np.asarray(b_vec).reshape(-1)
    d_vec = np.asarray(d_vec).reshape(-1)

    if sparse.isspmatrix_coo(r_c):
        r_c = r_c.tocsr()

    d_perm = d_vec[p_c]

    # constrained part: solve r11^H y1 = d_perm[:rank_c]
    if rank_c == 0:
        x0 = np.zeros(a_mat.shape[1], dtype=b_vec.dtype)
        q2 = q_c
    else:
        if d_perm.size > rank_c and np.linalg.norm(d_perm[rank_c:]) > feasibility_tol:
            raise ValueError("infeasible constraints (d_vec not in range(c_mat))")

        r11 = r_c[:rank_c, :rank_c].toarray()
        y1 = spla.solve_triangular(r11.conj().T, d_perm[:rank_c], lower=True)

        q1 = q_c[:, :rank_c]
        q2 = q_c[:, rank_c:]
        x0 = q1 @ y1

    rhs = b_vec - (a_mat @ x0)

    # reduced LS without forming u2 = a_mat @ q2
    m = a_mat.shape[0]
    k = q2.shape[1]

    def matvec(z):
        return a_mat @ (q2 @ z)

    def rmatvec(w):
        return q2.conj().T @ (a_mat.conj().T @ w)

    op = spspla.LinearOperator((m, k), matvec=matvec, rmatvec=rmatvec, dtype=rhs.dtype)
    y2 = spspla.lsmr(op, rhs)[0]

    vecsymm = x0 + q2 @ y2
    return vecsymm

#############################################

def pbc_diff_frac(a, b):
    d = np.array(a) - np.array(b)
    d -= np.round(d)
    return d

def get_random_spins(num_spin, spin_magnitudes=[], nspindim=3):
    """
    Generate random spin configurations.

    Args:
        num_spin (int): Number of spins.
        spin_magnitudes (list, optional): List of spin magnitudes. Defaults to [].
        nspindim (int, optional): Dimensionality of spins. Defaults to 3.

    Returns:
        list: List of random spin configurations.
    """
    magmoms = []
    for i in range(num_spin):
        m = np.zeros([nspindim])
        # never say never...
        while npla.norm(m) == 0.0:
            m[:] = np.random.normal(0.0, 1.0, [nspindim])
        m[:] /= npla.norm(m)
        if spin_magnitudes:
            m *= spin_magnitudes[i]
        magmoms.append(m)
    return magmoms

def get_random_rotated_spins(num_spin, magmoms_in, theta_sigma, nspindim=3):
    """
    Generate random rotated spin configurations.

    Args:
        num_spin (int): Number of spins.
        magmoms_in (list): List of initial magnetic moments.
        theta_sigma (float): Standard deviation of the rotation angle.
        nspindim (int, optional): Dimensionality of spins. Defaults to 3.

    Returns:
        list: List of random rotated spin configurations.
    """
    magmoms = []
    for i in range(num_spin):
        uvec = np.zeros([nspindim])
        if npla.norm(magmoms_in[i]) == 0.0:
            magmoms.append(uvec)
        else:
            while np.dot(uvec, magmoms_in[i]) == 0.0:
                uvec[:] = np.random.normal(0.0, 1.0, [nspindim])
            uvec[:] = np.cross(uvec, magmoms_in[i])
            uvec[:] = uvec[:] / npla.norm(uvec)
            # https://en.wikipedia.org/wiki/Rodrigues%27_rotation_formula
            k_mat = np.array([
                [0.0,-uvec[2],uvec[1]],
                [uvec[2],0.0,-uvec[0]],
                [-uvec[1],uvec[0],0.0],
            ])
            theta = np.random.uniform(-theta_sigma, theta_sigma)
            r_mat = np.eye(nspindim) + np.sin(theta)*k_mat + (1.0-np.cos(theta))*(k_mat @ k_mat)
            m = np.dot(r_mat, magmoms_in[i])
            magmoms.append(m)
    return magmoms


# def pos_to_spins(pos, nspacedim=3):
#     nspins = len(pos) // nspacedim
#     spins = [np.array(pos[i:i+nspacedim].copy()) for i in range(0, len(pos), nspacedim)]
#     return spins


# def struct_from_spins (states, nspacedim=3):

#     nd = nspacedim
#     magmoms = [state[i].s for i in range(num_spin)]

#     struct_final = Structure(species=struct_mag.species,
#                              coords=struct_mag.frac_coords,
#                              lattice=struct_mag.lattice)
#     struct_final.add_site_property('magmom', magmoms)
#     sites_mag = [site for site in struct_final]

#     sites_nonmag = []
#     for site in struct:
#         for k in magmom_d:
#             if magmom_d[k] == 0.0 and str(site.specie) == k:
#                 sites_nonmag.append(site)

#     sites = sites_mag
#     sites.extend(sites_nonmag)

#     struct = Structure.from_sites(sites)

#     return struct


def get_configurations(struct, num_config_mag, num_config_nonmag, disp_std=None):
    """_summary_

    Args:
        struct (_type_): _description_
        num_config_mag (_type_): _description_
        num_config_nonmag (_type_): _description_
        disp_std (_type_, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    if not disp_std:
        disp_std = 0.01 * (npla.det(self.struct.lattice.matrix) / len(struct)) ** (1 / 3)

    def rand_spin_unif(r):
        pos = np.zeros([3])
        while npla.norm(pos) == 0.0:
            pos = np.random.normal(0.0, 1.0, [3])
        pos /= npla.norm(pos)

        # theta = 2*np.pi * random.uniform(0.0, 1.0)
        # phi = np.arccos(random.uniform(-1.0, 1.0))
        # pos = np.zeros([3])
        # pos[0] = r*np.sin(phi)*np.cos(theta)
        # pos[1] = r*np.sin(phi)*np.sin(theta)
        # pos[2] = r*np.cos(phi)

        return pos

    def rand_disp_gauss(sigma):
        pos = np.random.normal(0.0, sigma, [3])
        return pos

    states_magn = [
        [rand_spin_unif(npla.norm(list(s.properties["magmom"]))) for s in struct] for i in range(num_config_mag)
    ]
    states_disp = [[rand_disp_gauss(disp_std) for s in struct] for i in range(num_config_nonmag)]

    return states_magn, states_disp

def get_clusters_pair(adj_matrix_full, num_site):
    """_summary_

    Args:
        adj_matrix_full (_type_): _description_
        num_site (_type_): _description_

    Returns:
        _type_: _description_
    """
    clusters = []
    for i in range(num_site):
        for link in adj_matrix_full[i]:
            j = link["id"]
            img = link["to_jimage"]
            # forward cluster
            cluster = (i, j, img)
            clusters.append(cluster)
            # backward cluster
            cluster = (j, i, tuple([-d for d in img]))
            clusters.append(cluster)

    return clusters


def get_intersite_uvecs(structure, clusters, normalize=True):
    """_summary_

    Args:
        structure (_type_): _description_
        clusters (_type_): _description_
        normalize (bool, optional): _description_. Defaults to True.

    Returns:
        _type_: _description_
    """
    # unit vectors between sites
    uvecs = {}
    for cluster in clusters:
        (i, j, to_jimage) = cluster
        # cartesian coordinates
        svec = np.dot(structure.lattice.matrix.T, to_jimage)
        vvec = structure[j].coords - structure[i].coords + svec
        # # lattice coordinates
        # vvec = structure[j].frac_coords - structure[i].frac_coords + to_jimage
        # normalize vector
        if normalize:
            vvec = vvec / npla.norm(vvec)
        uvecs[cluster] = vvec

        # print(to_jimage, vvec, npla.norm(vvec))

    return uvecs


def get_pairwise_matrix(pairwise_dict, num_site, nx_super, structure):
    """_summary_

    Args:
        pairwise_dict (_type_): _description_
        num_site (_type_): _description_
        nx_super (_type_): _description_
        structure (_type_): _description_

    Returns:
        _type_: _description_
    """
    num_site_super = num_site * np.prod(nx_super)

    nx_lim = [nx_super[d] for d in [0, 1, 2]]
    # nx_lim = [nx_super[d]//2 for d in [0,1,2]]

    dist_lim = np.min(np.array(nx_super) * np.array([structure.lattice.a, structure.lattice.b, structure.lattice.c]))
    # dist_lim *= 0.5

    pw_matrix = {}
    rowcols = []
    # cols, rows, vals = [], [], []

    # note: exchange values are already in eV
    for (ii, jj, image), v in pairwise_dict.items():
        # any modifications to value here:
        vv = v

        # check distance
        svec = np.dot(structure.lattice.matrix.T, image)
        vvec = structure[jj].coords - structure[ii].coords + svec
        # print(1.0e3 * vv, npla.norm(vvec), npla.norm(svec), structure[ii], structure[jj])

        if (npla.norm(vvec) <= dist_lim) and all(np.abs(image) <= nx_lim):
            for ni in range(nx_super[0]):
                for nj in range(nx_super[1]):
                    for nk in range(nx_super[2]):
                        nn = [ni, nj, nk]
                        img = [(nn[d] + image[d]) % nx_super[d] for d in [0, 1, 2]]
                        row = get_serial_index(ii, nn, nx_super, num_site_super)
                        col = get_serial_index(jj, img, nx_super, num_site_super)

                        key = (row, col)

                        pw_matrix[key] = vv

                        # if key in pw_matrix:
                        #     pw_matrix[key] += vv
                        # else:
                        #     pw_matrix[key] = vv

                        # vals.append(vv)
                        # rows.append(row)
                        # cols.append(col)

                        rowcols.append((row, col))

    # pw_matrix = sp.sparse.coo_matrix((vals, (rows, cols)), shape=(num_site_super, num_site_super))

    # print("index length check:", len(rowcols), len(set(rowcols)))

    return pw_matrix


def get_mag_structures(struct_in):
    """_summary_

    Args:
        struct_in (_type_): _description_

    Returns:
        _type_: _description_
    """
    sites_mag, sites_nonmag = [], []
    for site in struct_in:
        if npla.norm(site.properties["magmom"]) > 0.0:
            sites_mag.append(site)
        else:
            sites_nonmag.append(site)
    struct = Structure.from_sites(sites=sites_mag + sites_nonmag)
    struct_mag = Structure.from_sites(sites=sites_mag)
    struct_nonmag = Structure.from_sites(sites=sites_nonmag)

    return struct, struct_mag, struct_nonmag


def get_serial_index(site_idx, nv, ndims, ns):
    """_summary_

    Args:
        site_idx (_type_): _description_
        nv (_type_): _description_
        ndims (_type_): _description_
        ns (_type_): _description_

    Returns:
        _type_: _description_
    """
    nserial = nv[2] + ndims[2] * (nv[1] + ndims[1] * (nv[0] + ndims[0] * site_idx))
    # nserial = site_idx + ns*(nv[0] + ndims[0]*(nv[1] + ndims[1]*nv[2]))
    return nserial


def get_super_pairwise(pw_dict, struct, nx_super):
    """_summary_

    Args:
        pw_dict (_type_): _description_
        struct (_type_): _description_
        nx_super (_type_): _description_

    Returns:
        _type_: _description_
    """
    num_site = len(struct)
    num_site_super = num_site * np.prod(nx_super)

    pw_dict_super = {}

    for (i, j, image), v in pw_dict.items():
        for ni in range(nx_super[0]):
            for nj in range(nx_super[1]):
                for nk in range(nx_super[2]):
                    nn = [ni, nj, nk]
                    img = [(nn[d] + image[d]) % nx_super[d] for d in [0, 1, 2]]
                    row = get_serial_index(i, nn, nx_super, num_site)
                    col = get_serial_index(j, img, nx_super, num_site)

                    image_super = -np.array(img, int) + np.array([nn[d] + image[d] for d in [0, 1, 2]], int)
                    image_super = [image_super[d] // nx_super[d] for d in [0, 1, 2]]
                    image_super = tuple(image_super)

                    pw_dict_super[(row, col, image_super)] = v

    return pw_dict_super


def get_adj_matrices(struct, nx_super):
    """_summary_

    Args:
        struct (_type_): _description_
        nx_super (_type_): _description_

    Returns:
        _type_: _description_
    """
    num_site = len(struct)
    num_site_super = num_site * np.prod(nx_super)

    strategy = MinimumDistanceNN()
    # strategy = MinimumDistanceNN(cutoff=cutoff, get_all_sites=False)
    graph = StructureGraph.with_local_env_strategy(struct, strategy=strategy)
    a_adj_tri = graph.as_dict()["graphs"]["adjacency"]
    a_adj_tri_super = [[] for i in range(num_site_super)]

    rows, cols, vals = [], [], []

    a_adj_super = [[] for i in range(num_site_super)]
    for i in range(num_site):
        for link in a_adj_tri[i]:
            # print(link)
            image = link["to_jimage"]
            j = link["id"]
            for ni in range(nx_super[0]):
                for nj in range(nx_super[1]):
                    for nk in range(nx_super[2]):
                        nn = [ni, nj, nk]
                        img = [(nn[d] + image[d]) % nx_super[d] for d in [0, 1, 2]]
                        row = get_serial_index(i, nn, nx_super, num_site)
                        col = get_serial_index(j, img, nx_super, num_site)
                        a_adj_super[row].append(col)
                        a_adj_super[col].append(row)

                        link_super = {}
                        image_super = -np.array(img, int) + np.array([nn[d] + image[d] for d in [0, 1, 2]], int)
                        image_super = [image_super[d] // nx_super[d] for d in [0, 1, 2]]
                        image_super = tuple(image_super)
                        link_super["to_jimage"] = image_super
                        link_super["id"] = col
                        link_super["key"] = link["key"]
                        a_adj_tri_super[row].append(link_super.copy())

                        rows.extend([row, col])
                        cols.extend([col, row])
                        vals.extend([1, 1])
    a_adj_super = [list(set(a)) for a in a_adj_super]
    a_adj_super_coo = sp.sparse.coo_matrix((vals, (rows, cols)), shape=(num_site_super, num_site_super))

    return a_adj_tri, a_adj_tri_super, a_adj_super, a_adj_super_coo


def dyn_copy(la):
    """
    Deep copy a list of arrays.

    Args:
        la (list): List of arrays.

    Returns:
        list: Deep copy of the list of arrays.
    """
    lb = [a.copy() for a in la]
    return lb

def dyn_toarray(la):
    """
    Convert a list of lists to a list of arrays.

    Args:
        la (list): List of lists.

    Returns:
        list: List of arrays.
    """
    lb = [a if isinstance(a, np.ndarray) else np.array(a) for a in la]
    return lb

def dyn_tolist(la):
    """
    Convert a list of arrays to a list of lists.

    Args:
        la (list): List of arrays.

    Returns:
        list: List of lists.
    """
    lb = [a if isinstance(a, list) else a.tolist() for a in la]
    return lb
