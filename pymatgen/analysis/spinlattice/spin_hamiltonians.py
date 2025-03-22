"""
Spin-displacement Hamiltonians
"""

import numpy as np

__author__ = "Guy C. Moore"
__version__ = "0.0"
__maintainer__ = "Guy C. Moore"
__email__ = "gmoore@lbl.gov"
__status__ = "Development"
__date__ = "March 2021"

#######################
# Spin only
#######################

class HeisenbergModelPES:
    """
    Class representing a Heisenberg model potential energy surface (PES).
    Consistent with: https://arxiv.org/pdf/2009.01910.pdf
    """

    def __init__(self, j_ex_mats, k_anis, uvecs_anis, h_vec, num_spin, nspindim=3):
        """
        Initialize the Heisenberg model PES.

        Args:
            j_ex_mats (list): Exchange interaction matrices.
            k_anis (list): Anisotropy constants.
            uvecs_anis (list): Anisotropy direction unit vectors.
            h_vec (list): Applied magnetic field vector.
            num_spin (int): Number of spins.
            nspindim (int, optional): Dimensionality of spins. Defaults to 3.
        """
        self.nspindim = nspindim

        # Magnetism model
        self.num_spin = num_spin
        self.j_ex_mats = j_ex_mats
        self.k_anis = k_anis
        self.uvecs_anis = uvecs_anis
        self.h_vec = h_vec

    def evaluate_energy(self, magmoms):
        """
        Evaluate the energy of the system for a given set of magnetic moments.

        Args:
            magmoms (list): List of magnetic moments.

        Returns:
            float: Energy of the system.
        """
        energy = 0.0
        for i in range(self.num_spin):
            for j in range(self.num_spin):
                if i != j:
                    # Jiso, Janis, & DM
                    energy += -np.dot(magmoms[i], np.dot(self.j_ex_mats[i][j], magmoms[j]))
        for i in range(self.num_spin):
            # On-site anis.
            energy += -self.k_anis[i] * np.dot(self.uvecs_anis[i], magmoms[i]) ** 2
            # applied field
            energy += -np.dot(self.h_vec, magmoms[i])

        return energy

    def compute_gradient(self, magmoms):
        """
        Compute the gradient of the energy with respect to the magnetic moments.

        Args:
            magmoms (list): List of magnetic moments.

        Returns:
            list: Gradient of the energy.
        """
        grads = [0.0 * m for m in magmoms]

        for p in range(self.num_spin):
            energy_p = np.zeros([self.nspindim])
            for i in range(self.num_spin):
                for j in range(self.num_spin):
                    if i != j:
                        # Jiso, Janis, & DM
                        if i == p:
                            for da in range(self.nspindim):
                                for db in range(self.nspindim):
                                    energy_p[da] += -self.j_ex_mats[i][j][da, db] * magmoms[j][db]
                        elif j == p:
                            for da in range(self.nspindim):
                                for db in range(self.nspindim):
                                    energy_p[db] += -magmoms[i][da] * self.j_ex_mats[i][j][da, db]

            for da in range(self.nspindim):
                # On-site anis.
                energy_p[da] += -2.0 * self.k_anis[p] * np.dot(self.uvecs_anis[p], magmoms[p]) * self.uvecs_anis[p][da]
                # applied field
                energy_p[da] += -self.h_vec[da]

            grads[p][:] = energy_p[:]

        return grads

#######################
# Spin-displacement
#######################
    
class ClusterMatrix:
    """_summary_
    """
    def __init__(self, cluster_dict, degree):
        """_summary_

        Args:
            cluster_dict (dict): _description_
            degree (int): _description_
        """
        self.degree = degree
        self.map = cluster_dict.copy()
        self.vals = []
        self.idxs, self.coords = [], []
        self.idxs_ex, self.coords_ex = [], []

        for (idx, coord), val in cluster_dict.items():
            # cluster expansion coefficients
            self.vals.append(val)

            # site indices
            self.idxs.append(idx)
            self.coords.append(coord)

            # site indices - extended
            self.idxs_ex.extend(idx)
            self.coords_ex.extend(coord)

        if self.vals:
            self.vals = np.array(self.vals)
            self.idxs_ex, self.coords_ex = np.array(self.idxs_ex, dtype=np.int32), np.array(
                self.coords_ex, dtype=np.int32
            )
        else:
            self.vals = np.array([0.0])
            self.idxs_ex, self.coords_ex = np.array(self.degree * [0], dtype=np.int32), np.array(
                self.degree * [0], dtype=np.int32
            )


def get_cluster_matrices_iso(
    j_matrix, jp_matrix, k_para_matrix, k_perp_matrix, stress_app, uvecs, vvecs, num_site, num_spin
):
    """
    Generate cluster matrices for
        - isotropic Jij exchange
        - bond projected model (only displacements along bonds accounted for)

    Args:
        j_matrix (_type_): _description_
        jp_matrix (_type_): _description_
        k_para_matrix (_type_): _description_
        k_perp_matrix (_type_): _description_
        stress_app (_type_): _description_
        uvecs (_type_): _description_
        vvecs (_type_): _description_
        num_site (_type_): _description_
        num_spin (_type_): _description_

    Returns:
        _type_: _description_
    """

    # FIXME: This should be consistent throughout code
    nspindim = 3
    ndispdim = 3

    md_ss, md_ssu, md_sigma_u, md_uu = {}, {}, {}, {}

    # spin-spin
    for cluster, v in j_matrix.items():
        i, j = cluster[0], cluster[1]
        for ds in range(nspindim):
            idxs = (i, j)
            coords = (ds, ds)
            md_ss[(idxs, coords)] = v

    # spin-spin-displace
    for cluster, v in jp_matrix.items():
        i, j = cluster[0], cluster[1]
        for ds in range(nspindim):
            for du in range(ndispdim):
                #
                idxs = (i, j, i)
                coords = (ds, ds, du)
                md_ssu[(idxs, coords)] = v * uvecs[cluster][du]
                #
                idxs = (i, j, j)
                coords = (ds, ds, du)
                md_ssu[(idxs, coords)] = -v * uvecs[cluster][du]

    # displace-displace

    # off-diagonal
    for cluster, v in k_para_matrix.items():
        i, j = cluster[0], cluster[1]
        for dua in range(ndispdim):
            for dub in range(ndispdim):
                idxs = (i, j)
                coords = (dua, dub)
                if i != j:
                    value = -2.0 * v * uvecs[cluster][dua] * uvecs[cluster][dub]
                    md_uu[(idxs, coords)] = value
    # diagonal
    for i in range(num_site):
        for dua in range(ndispdim):
            for dub in range(ndispdim):
                # if dua == dub:  # HACK
                idxs = (i, i)
                coords = (dua, dub)
                value = 0.0
                for cluster, vv in k_para_matrix.items():
                    ii, jj = cluster[0], cluster[1]
                    if ii == i:
                        value += 1.0 * vv * uvecs[cluster][dua] * uvecs[cluster][dub]
                    if jj == i:
                        value += 1.0 * vv * uvecs[cluster][dua] * uvecs[cluster][dub]
                md_uu[(idxs, coords)] = value

    # stress-displace

    vvec_tol = 1.0e-9
    if stress_app:
        num_pairs = len(k_para_matrix.keys())
        #
        for i in range(num_site):
            for dua in range(ndispdim):
                md_sigma_u[((i), (dua))] = 0.0
        #
        for cluster in k_para_matrix.keys():
            i, j = cluster[0], cluster[1]
            for dua in [0, 1, 2]:
                for dub in [0, 1, 2]:
                    if abs(vvecs[cluster][dua]) > vvec_tol:
                        value = -stress_app[(dua, dub)] / vvecs[cluster][dua]
                    else:
                        value = 0.0
                    value /= num_pairs
                    md_sigma_u[((i), (dub))] += value
                    #
                    if abs(vvecs[cluster][dub]) > vvec_tol:
                        value = -stress_app[(dua, dub)] / vvecs[cluster][dub]
                    else:
                        value = 0.0
                    value /= num_pairs
                    md_sigma_u[((i), (dua))] += value

    # Define cluster matrices
    m_ss = ClusterMatrix(md_ss, degree=2)
    m_ssu = ClusterMatrix(md_ssu, degree=3)
    m_sigma_u = ClusterMatrix(md_sigma_u, degree=1)
    m_uu = ClusterMatrix(md_uu, degree=2)

    return m_ss, m_ssu, m_sigma_u, m_uu


def get_disp_forces_bond_proj(j_matrix, jp_matrix, k_matrix, uvecs, state_magn, state_disp):
    """_summary_

    Args:
        j_matrix (_type_): _description_
        jp_matrix (_type_): _description_
        k_matrix (_type_): _description_
        uvecs (_type_): _description_
        state_magn (_type_): _description_
        state_disp (_type_): _description_

    Returns:
        _type_: _description_
    """
    disp_force_array = np.zeros(np.array(state_disp).shape)

    for k in range(len(state_disp)):
        for kl in range(3):
            for cluster in jp_matrix.keys():
                s_ip = np.dot(state_magn[cluster[0]], state_magn[cluster[1]])
                del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
                u_proj_p = (del_ik - del_jk) * uvecs[cluster][kl]
                disp_force_array[k][kl] += jp_matrix[cluster] * s_ip * u_proj_p

            for cluster in k_matrix.keys():
                u_proj = state_disp[cluster[0]] - state_disp[cluster[1]]
                u_proj = np.dot(u_proj, uvecs[cluster])
                del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
                u_proj_p = (del_ik - del_jk) * uvecs[cluster][kl]
                disp_force_array[k][kl] += k_matrix[cluster] * 2.0 * u_proj * u_proj_p

    return disp_force_array


def get_energy_bond_proj(j_matrix, jp_matrix, k_matrix, uvecs, state_magn, state_disp):
    """_summary_

    Args:
        j_matrix (_type_): _description_
        jp_matrix (_type_): _description_
        k_matrix (_type_): _description_
        uvecs (_type_): _description_
        state_magn (_type_): _description_
        state_disp (_type_): _description_

    Returns:
        _type_: _description_
    """
    e_ss, e_ssu, e_uu = 0.0, 0.0, 0.0

    for cluster in j_matrix.keys():
        s_ip = np.dot(state_magn[cluster[0]], state_magn[cluster[1]])
        e_ss += j_matrix[cluster] * s_ip

    for cluster in jp_matrix.keys():
        s_ip = np.dot(state_magn[cluster[0]], state_magn[cluster[1]])
        u_proj = state_disp[cluster[0]] - state_disp[cluster[1]]
        u_proj = np.dot(u_proj, uvecs[cluster])
        s_ip_exp = s_ip * u_proj
        e_ssu += jp_matrix[cluster] * s_ip_exp

    for cluster in k_matrix.keys():
        u_proj = state_disp[cluster[0]] - state_disp[cluster[1]]
        u_proj = np.dot(u_proj, uvecs[cluster])
        e_uu += k_matrix[cluster] * u_proj**2

    energy = e_ss + e_ssu + e_uu

    return (energy, (e_ss, e_ssu, e_uu))


def get_energy_cluster(m_ss, m_ssu, m_uu, state_magn, state_disp):
    """_summary_

    Args:
        m_ss (_type_): _description_
        m_ssu (_type_): _description_
        m_uu (_type_): _description_
        state_magn (_type_): _description_
        state_disp (_type_): _description_

    Returns:
        _type_: _description_
    """
    e_ss, e_ssu, e_uu = 0.0, 0.0, 0.0

    for idx, coord, v in zip(m_ss.idxs, m_ss.coords, m_ss.vals):
        e_ss += v * state_magn[idx[0]][coord[0]] * state_magn[idx[1]][coord[1]]

    for idx, coord, v in zip(m_ssu.idxs, m_ssu.coords, m_ssu.vals):
        e_ssu += v * state_magn[idx[0]][coord[0]] * state_magn[idx[1]][coord[1]] * state_disp[idx[2]][coord[2]]

    for idx, coord, v in zip(m_uu.idxs, m_uu.coords, m_uu.vals):
        e_uu += v * state_disp[idx[0]][coord[0]] * state_disp[idx[1]][coord[1]]

    energy = e_ss + e_ssu + e_uu

    return (energy, (e_ss, e_ssu, e_uu))
