"""
"""

import os
import numpy as np
import numpy.linalg as npla
import scipy as sp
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

from utils import *

__author__ = "Guy C. Moore"
__version__ = "0.0"
__maintainer__ = "Guy C. Moore"
__email__ = "gmoore@lbl.gov"
__status__ = "Development"
__date__ = "March 2021"

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))


class SpinDisplaceBondDirectionProjected:
    """
    Class to fit DFT energies and forces to spin-lattice (symmetric bond-direction projected) Hamiltonian
    """

    def __init__(self, structure, magmom_tol=0.1):
        """

        Args:
            structure (Structure): _description_
            magmom_tol (float, optional): _description_. Defaults to 0.1.

        """

        self.magmom_tol = magmom_tol

        # create magnetic structure
        sites_mag, sites_nonmag = [], []
        for site in structure:
            if npla.norm(list(site.properties["magmom"])) > self.magmom_tol:
                sites_mag.append(site)
            else:
                sites_nonmag.append(site)
        self.struct_mag = Structure.from_sites(sites=sites_mag)
        self.magn_species = [str(s) for s in self.struct_mag.species]

        self.struct = Structure.from_sites(sites=sites_mag + sites_nonmag)

        # system parameters
        self.num_spin = len(self.struct_mag)
        self.num_site = len(self.struct)
        self.num_config_mag, self.num_config_nonmag = -1, -1

        # mapping from magnetic sites to parent structure
        self.magn_struct_map = [self.struct.index(site_mag) for site_mag in self.struct_mag]

        def get_adj_matrix(struct_in):
            """_summary_

            Args:
                struct_in (_type_): _description_

            Returns:
                _type_: _description_
            """

            num_site_in = len(struct_in)

            strategy = MinimumDistanceNN()
            graph = StructureGraph.with_local_env_strategy(struct_in, strategy=strategy)
            adj_matrix_full = graph.as_dict()["graphs"]["adjacency"]

            adj_matrix_l = [[] for i in range(num_site_in)]
            for i in range(num_site_in):
                for link in adj_matrix_full[i]:
                    j = link["id"]
                    adj_matrix_l[i].append(j)
                    adj_matrix_l[j].append(i)
            adj_matrix = [list(set(a)) for a in adj_matrix_l]

            return adj_matrix_full, adj_matrix

        self.adj_matrix_full, self.adj_matrix = get_adj_matrix(self.struct)
        self.adj_matrix_full_mag, self.adj_matrix_mag = get_adj_matrix(self.struct_mag)

        # setup indices
        self.enumerate_cluster_indices()

        # unit vectors between sites
        self.uvecs = get_intersite_uvecs(self.struct, self.unique_pairs_all, normalize=True)
        self.vvecs = get_intersite_uvecs(self.struct, self.unique_pairs_all, normalize=False)

        struct_nonmag = Structure(
            species=self.struct.species, coords=self.struct.frac_coords, lattice=self.struct.lattice
        )

        # setup matrices
        self.construct_matrices()

    #     def test_bond_projected(self,
    #                             num_config,
    #                             j_matrix, jp_matrix, k_matrix):

    #         xorig = np.zeros([self.num_params])
    #         n = -1
    #         for cluster in self.unique_pairs_mag:
    #             n += 1
    #             xorig[n] = j_matrix[cluster[0], cluster[1]]
    #         for cluster in self.unique_pairs:
    #             n += 1
    #             xorig[n] = k_matrix[cluster[0],cluster[1]]
    #         for cluster in self.unique_pairs_mag:
    #             n += 1
    #             xorig[n] = jp_matrix[cluster[0],cluster[1]]

    #         # construct data matrix
    #         self.states_magn, self.states_disp = self.get_configurations(
    #             num_config, num_config, disp_std=None)

    #         states_magn = self.states_magn
    #         states_disp_mag, states_disp_nonmag = self.states_disp, self.states_disp

    #         forces_mag    = [list(np.zeros([len(self.struct), 3])) for i in range(num_config)]
    #         forces_nonmag = [list(np.zeros([len(self.struct), 3])) for i in range(num_config)]

    #         hmags         = [list(np.zeros([len(self.struct), 3])) for i in range(num_config)]

    #         energies_mag    = [0.0 for i in range(num_config)]
    #         energies_nonmag = [0.0 for i in range(num_config)]

    #         # self.construct_data_matrix_nonmagnetic(
    #         #     num_config,
    #         #     states_disp_nonmag, energies_nonmag, forces_nonmag)
    #         self.construct_data_matrix_magnetic(
    #             num_config,
    #             states_magn, states_disp_mag,
    #             energies_mag, forces_mag, hmags)
    #         self.construct_data_matrix()

    #         self.datavec = self.config_matrix.dot(xorig)

    #         return xorig

    def perform_fitting(self):
        """_summary_
        """
        self.setup_constrained_least_squares()
        self.solve_constrained_least_squares()

    def get_model_parameters(self):
        """_summary_

        Returns:
            _type_: _description_
        """
        j_matrix, jp_matrix, k_para_matrix, k_perp_matrix = {}, {}, {}, {}

        xcomp_t = self.xcomp.T[0]

        n = -1
        for cluster in self.unique_pairs_mag:
            n += 1
            j_matrix[cluster] = xcomp_t[n]
        for cluster in self.unique_pairs_mag:
            n += 1
            jp_matrix[cluster] = xcomp_t[n]
        for cluster in self.unique_pairs:
            n += 1
            k_para_matrix[cluster] = xcomp_t[n]
        for cluster in self.unique_pairs:
            n += 1
            k_perp_matrix[cluster] = xcomp_t[n]

        return j_matrix, jp_matrix, k_para_matrix, k_perp_matrix

    def enumerate_cluster_indices(self):
        """_summary_
        """
        self.unique_pairs_mag = get_clusters_pair(self.adj_matrix_full_mag, self.num_spin)
        self.unique_pairs = get_clusters_pair(self.adj_matrix_full, self.num_site)

        # all unique pairs
        self.unique_pairs_all = list(set(self.unique_pairs + self.unique_pairs_mag))

        self.unique_triads_ijk = []
        for cluster_a in self.unique_pairs_mag:
            for cluster_b in self.unique_pairs:
                for cluster_c in self.unique_pairs:
                    idxs = set(list(cluster_a[0:2]) + list(cluster_b[0:2]) + list(cluster_c[0:2]))
                    if (len(idxs) == 3) and (cluster_b[0] == cluster_c[0]):
                        cluster = (cluster_b[1], cluster_c[1], cluster_b[0], (cluster_b[-1], cluster_c[-1]))
                        self.unique_triads_ijk.append(cluster)
        self.unique_triads_ijk = list(set(self.unique_triads_ijk))

        # # include both NN and NN in magnetic structure
        # self.unique_pairs = list(set(self.unique_pairs+self.unique_pairs_mag))
        # # # only examine NN (magnetic)
        # # self.unique_pairs = self.unique_pairs_mag

        self.num_params = 2 + 3 * len(self.unique_pairs_mag) + len(self.unique_triads_ijk) + 7 * len(self.unique_pairs)

        # print("Number of unique pairs = ", len(self.unique_pairs))
        # print("Number of unique pairs (magnetic) = ", len(self.unique_pairs_mag))
        # print("Number of unique triads (ijk) = ", len(self.unique_triads_ijk))
        # print()

    def setup_constrained_least_squares(self):
        """_summary_
        """
        self.q_c, self.r_c, self.p_c, self.rank_c = sparseqr.qr(self.a_constr.T)

        self.uq = coo_matrix.dot(self.config_matrix, self.q_c)
        self.q_p, self.r_p = sp.linalg.qr(self.uq[0:, self.rank_c :].todense(), pivoting=False)

    def solve_constrained_least_squares(self):
        """_summary_
        """
        # Try: Tikhonov or Lasso
        self.z0 = self.q_p.T.dot(self.datavec)
        self.z = sp.sparse.linalg.lsqr(self.r_p, self.z0)[0]
        self.y = np.vstack((np.zeros([self.rank_c, 1]), np.transpose([self.z])))
        self.xcomp = self.q_c.dot(self.y)

    def construct_matrices(self):
        """_summary_
        """
        self.get_full_constraint_matrix()

    def construct_data_matrix(self):
        """_summary_
        """
        vals, rows, cols = [], [], []
        datavec = []
        row_shift = 0

        # magnetic data
        rows.extend(row_shift + self.config_matrix_magnetic.row)
        cols.extend(self.config_matrix_magnetic.col)
        vals.extend(self.config_matrix_magnetic.data)
        datavec.extend(self.datavec_magnetic)
        row_shift += self.config_matrix_magnetic.shape[0]

        # nonmagnetic data
        rows.extend(row_shift + self.config_matrix_nonmagnetic.row)
        cols.extend(self.config_matrix_nonmagnetic.col)
        vals.extend(self.config_matrix_nonmagnetic.data)
        datavec.extend(self.datavec_nonmagnetic)
        row_shift += self.config_matrix_nonmagnetic.shape[0]

        # construct full system
        row_len = row_shift
        col_len = self.num_params
        self.config_matrix = coo_matrix((vals, (rows, cols)), shape=(row_len, col_len), dtype=float)
        self.datavec = datavec.copy()

    def construct_data_matrix_from_input(
        self, num_config_mag, is_magnetic=True,
        states_magn=None, states_disp=None,
        energies=None, forces=None, hmags=None,
        j_matrix_input=None, fit_anharmonic=False,
    ):
        """_summary_

        Args:
            num_config_mag (_type_): _description_
            is_magnetic (bool, optional): _description_. Defaults to True.
            states_magn (_type_, optional): _description_. Defaults to None.
            states_disp (_type_, optional): _description_. Defaults to None.
            energies (_type_, optional): _description_. Defaults to None.
            forces (_type_, optional): _description_. Defaults to None.
            hmags (_type_, optional): _description_. Defaults to None.
            j_matrix_input (_type_, optional): _description_. Defaults to None.
            fit_anharmonic (bool, optional): _description_. Defaults to False.

        Returns:
            _type_: _description_
        """
        self.num_config_mag = num_config_mag

        self.states_magn, self.states_disp = states_magn, states_disp
        self.energies, self.forces, self.hmags = energies, forces, hmags

        if is_magnetic:
            # normalize moments
            for i in range(self.num_config_mag):
                for j in range(len(self.states_magn[i])):
                    m = self.states_magn[i][j]
                    if npla.norm(m) > self.magmom_tol:
                        self.states_magn[i][j] = np.array(m) / npla.norm(m)
                    else:
                        self.states_magn[i][j] = 0.0 * np.array(m)

        ####################################
        # Cluster functions

        ###############
        # Energies

        def calc_ss(cluster, i, toggle=1):
            ss = np.dot(self.states_magn[i][cluster[0]], self.states_magn[i][cluster[1]])
            return toggle * ss

        def calc_ssu_para(cluster, i, toggle=1):
            ss = np.dot(self.states_magn[i][cluster[0]], self.states_magn[i][cluster[1]])
            u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
            u_para = np.dot(u_diff, self.uvecs[cluster])
            ssu_para = ss * u_para
            return toggle * ssu_para

        # def calc_ssu_ijk(cluster, i, toggle=1):
        #     s_ip = np.dot(self.states_magn[i][cluster[0]], self.states_magn[i][cluster[1]])
        #     cluster_ik = (cluster[2], cluster[0], cluster[-1][0])
        #     cluster_jk = (cluster[2], cluster[1], cluster[-1][1])
        #     u_diff_ik = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[2]]
        #     u_diff_jk = self.states_disp[i][cluster[1]] - self.states_disp[i][cluster[2]]
        #     ssu_ijk = s_ip * (np.dot(u_diff_ik, self.uvecs[cluster_ik]) + np.dot(u_diff_jk, self.uvecs[cluster_jk]))
        #     return toggle*ssu_ijk

        def calc_ssu_ijk(cluster, i, toggle=1):
            s_ip = np.dot(self.states_magn[i][cluster[0]], self.states_magn[i][cluster[1]])
            cluster_ik = (cluster[2], cluster[0], cluster[-1][0])
            cluster_jk = (cluster[2], cluster[1], cluster[-1][1])
            ssu_ijk = s_ip * np.dot(self.states_disp[i][cluster[2]], self.uvecs[cluster_ik] + self.uvecs[cluster_jk])
            return toggle * ssu_ijk

        def calc_uu_para(cluster, i, toggle=1):
            u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
            u_para = np.dot(u_diff, self.uvecs[cluster])
            uu_para = u_para**2
            return toggle * uu_para

        def calc_uu_perp(cluster, i, toggle=1):
            u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
            u_para = np.dot(u_diff, self.uvecs[cluster])
            uu_perp = npla.norm(u_diff) ** 2 - u_para**2
            return toggle * uu_perp

        ###############
        # Derivatives

        def calc_ss_deriv_s(cluster, k, kl, i, toggle=1):
            del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
            s_ix, s_jx = self.states_magn[i][cluster[0]][kl], self.states_magn[i][cluster[1]][kl]
            ss_deriv_s = s_jx * del_ik + s_ix * del_jk
            return toggle * ss_deriv_s

        def calc_ssu_para_deriv_s(cluster, k, kl, i, toggle=1):
            del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
            s_ix, s_jx = self.states_magn[i][cluster[0]][kl], self.states_magn[i][cluster[1]][kl]
            u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
            u_para = np.dot(u_diff, self.uvecs[cluster])
            ssu_para_deriv_s = u_para * (s_jx * del_ik + s_ix * del_jk)
            return toggle * ssu_para_deriv_s

        def calc_ssu_para_deriv_u(cluster, k, kl, i, toggle=1):
            s_ip = np.dot(self.states_magn[i][cluster[0]], self.states_magn[i][cluster[1]])
            del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
            u_proj_p = (del_ik - del_jk) * self.uvecs[cluster][kl]
            ssu_para_deriv_u = s_ip * u_proj_p
            return toggle * ssu_para_deriv_u

        # def calc_ssu_ijk_deriv_u(cluster, k, kl, i, toggle=1):
        #     s_ip = np.dot(self.states_magn[i][cluster[0]], self.states_magn[i][cluster[1]])
        #     cluster_ik = (cluster[2], cluster[0], cluster[-1][0])
        #     cluster_jk = (cluster[2], cluster[1], cluster[-1][1])
        #     #
        #     if k == cluster[2]:
        #         ssu_ijk_deriv_u = s_ip * (self.uvecs[cluster_ik][kl] + self.uvecs[cluster_jk][kl])
        #     elif k == cluster[1]:
        #         ssu_ijk_deriv_u = - s_ip * self.uvecs[cluster_jk][kl]
        #     elif k == cluster[0]:
        #         ssu_ijk_deriv_u = - s_ip * self.uvecs[cluster_ik][kl]
        #     else:
        #         ssu_ijk_deriv_u = 0.0
        #     #
        #     return toggle*ssu_ijk_deriv_u

        def calc_ssu_ijk_deriv_u(cluster, k, kl, i, toggle=1):
            s_ip = np.dot(self.states_magn[i][cluster[0]], self.states_magn[i][cluster[1]])
            cluster_ik = (cluster[2], cluster[0], cluster[-1][0])
            cluster_jk = (cluster[2], cluster[1], cluster[-1][1])
            #
            if k == cluster[2]:
                ssu_ijk_deriv_u = s_ip * (self.uvecs[cluster_ik][kl] + self.uvecs[cluster_jk][kl])
            else:
                ssu_ijk_deriv_u = 0.0
            #
            return toggle * ssu_ijk_deriv_u

        # # HACK: Spring test
        # def calc_uu_para_deriv_u(cluster, k, kl, i, toggle=1):
        #     del_ik, del_jk = int(cluster[0]==k), int(cluster[1]==k)
        #     u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
        #     dist_frac = npla.norm(self.vvecs[cluster]) / npla.norm(self.vvecs[cluster] - u_diff)
        #     rp_deriv_u = self.vvecs[cluster][kl] - u_diff[kl]
        #     uu_para_deriv_u = - 2.0 * (1.0 - dist_frac) * (del_ik - del_jk) * rp_deriv_u
        #     # print(dist_frac, npla.norm(self.vvecs[cluster]))
        #     return toggle*uu_para_deriv_u

        def calc_uu_para_deriv_u(cluster, k, kl, i, toggle=1):
            del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
            u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
            u_para = np.dot(u_diff, self.uvecs[cluster])
            u_para_deriv_u = (del_ik - del_jk) * self.uvecs[cluster][kl]
            uu_para_deriv_u = 2.0 * u_para * u_para_deriv_u
            return toggle * uu_para_deriv_u

        def calc_uu_perp_deriv_u(cluster, k, kl, i, toggle=1):
            del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
            u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
            uu_diff_deriv_u = 2.0 * (del_ik - del_jk) * u_diff[kl]
            uu_para_deriv_u = calc_uu_para_deriv_u(cluster, k, kl, i)
            uu_perp_deriv_u = uu_diff_deriv_u - uu_para_deriv_u
            return toggle * uu_perp_deriv_u

        ########
        # Anharmonic terms

        def calc_ssuu_perp_deriv_u(cluster, k, kl, i, toggle=1):
            ss = calc_ss(cluster, i)
            uu_perp_deriv_u = calc_uu_perp_deriv_u(cluster, k, kl, i)
            ssuu_perp_deriv_u = ss * uu_perp_deriv_u
            return toggle * ssuu_perp_deriv_u

        def calc_uuu_para_deriv_u(cluster, k, kl, i, toggle=1):
            # portion identical to calc_uu_para_deriv_u
            u_para = calc_uu_para(cluster, i)
            del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
            u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
            u_para = np.dot(u_diff, self.uvecs[cluster])
            u_para_deriv_u = (del_ik - del_jk) * self.uvecs[cluster][kl]
            uu_para_deriv_u = 2.0 * u_para * u_para_deriv_u
            # product rule trick
            uuu_para_deriv_u = uu_para_deriv_u * u_para + u_para**2 * u_para_deriv_u
            return toggle * uuu_para_deriv_u

        def calc_uuu_perp_deriv_u(cluster, k, kl, i, toggle=1):
            # Note: caveat here, not exactly 3rd-order in perp.!
            # portion identical to calc_uu_perp_deriv_u
            del_ik, del_jk = int(cluster[0] == k), int(cluster[1] == k)
            u_diff = self.states_disp[i][cluster[0]] - self.states_disp[i][cluster[1]]
            uu_diff_deriv_u = 2.0 * (del_ik - del_jk) * u_diff[kl]
            uu_para_deriv_u = calc_uu_para_deriv_u(cluster, k, kl, i)
            uu_perp_deriv_u = uu_diff_deriv_u - uu_para_deriv_u
            # product rule trick
            uu_perp = calc_uu_perp(cluster, i)
            u_para = np.dot(u_diff, self.uvecs[cluster])
            u_para_deriv_u = (del_ik - del_jk) * self.uvecs[cluster][kl]
            uuu_perp_deriv_u = uu_perp_deriv_u * u_para + uu_perp * u_para_deriv_u
            return toggle * uuu_perp_deriv_u

        def calc_uuuu_para_deriv_u(cluster, k, kl, i, toggle=1):
            uu_para = calc_uu_para(cluster, i)
            uu_para_deriv_u = calc_uu_para_deriv_u(cluster, k, kl, i)
            uuuu_para_deriv_u = 2.0 * (uu_para * uu_para_deriv_u)
            return toggle * uuuu_para_deriv_u

        def calc_uuuu_perp_deriv_u(cluster, k, kl, i, toggle=1):
            uu_perp = calc_uu_perp(cluster, i)
            uu_perp_deriv_u = calc_uu_perp_deriv_u(cluster, k, kl, i)
            uuuu_perp_deriv_u = 2.0 * uu_perp * uu_perp_deriv_u
            return toggle * uuuu_perp_deriv_u

        def calc_uuuu_paraperp_deriv_u(cluster, k, kl, i, toggle=1):
            uu_para = calc_uu_para(cluster, i)
            uu_para_deriv_u = calc_uu_para_deriv_u(cluster, k, kl, i)
            uu_perp = calc_uu_perp(cluster, i)
            uu_perp_deriv_u = calc_uu_perp_deriv_u(cluster, k, kl, i)
            uuuu_paraperp_deriv_u = uu_para * uu_perp_deriv_u + uu_perp * uu_para_deriv_u
            return toggle * uuuu_paraperp_deriv_u

        ####################################

        # generate data matrix

        datavec = []
        vals, rows, cols = [], [], []

        eqn_counter = 0

        if is_magnetic:
            # Input Jij matrix
            if j_matrix_input:
                n = -1
                for cluster in self.unique_pairs_mag:
                    n += 1
                    if cluster in j_matrix_input.keys():
                        jval_in = j_matrix_input[cluster]
                        rows.append(eqn_counter)
                        cols.append(n)
                        vals.append(1.0)
                        datavec.append(jval_in)
                        eqn_counter += 1

        # Energies
        for i in range(self.num_config_mag):
            datavec.append(self.energies[i])

            n = -1
            for cluster in self.unique_pairs_mag:
                n += 1
                if is_magnetic:
                    ss = calc_ss(cluster, i)
                    vals.append(ss)
                    rows.append(eqn_counter)
                    cols.append(n)
            for cluster in self.unique_pairs_mag:
                n += 1
                if is_magnetic:
                    ssu_para = calc_ssu_para(cluster, i)
                    vals.append(ssu_para)
                    rows.append(eqn_counter)
                    cols.append(n)
            for cluster in self.unique_triads_ijk:
                n += 1
                if is_magnetic:
                    ssu_ijk = calc_ssu_ijk(cluster, i)
                    vals.append(ssu_ijk)
                    rows.append(eqn_counter)
                    cols.append(n)
            for cluster in self.unique_pairs_mag:
                n += 1
            for cluster in self.unique_pairs:
                n += 1
                uu_para = calc_uu_para(cluster, i)
                vals.append(uu_para)
                rows.append(eqn_counter)
                cols.append(n)
            for cluster in self.unique_pairs:
                n += 1
                uu_perp = calc_uu_perp(cluster, i)
                vals.append(uu_perp)
                rows.append(eqn_counter)
                cols.append(n)
            # magnetic scalar
            n += 1
            if is_magnetic:
                vals.append(1.0)
                rows.append(eqn_counter)
                cols.append(n)
            # nonmagnetic scalar
            n += 1
            if not is_magnetic:
                vals.append(1.0)
                rows.append(eqn_counter)
                cols.append(n)
            #
            eqn_counter += 1

        # Spin derivatives
        if self.hmags:
            for i in range(self.num_config_mag):
                for k in range(self.num_spin):
                    for kl in range(3):
                        datavec.append(self.hmags[i][k][kl])

                        n = -1
                        for cluster in self.unique_pairs_mag:
                            n += 1
                            if k in cluster:
                                ss_deriv_s = calc_ss_deriv_s(cluster, k, kl, i)
                                vals.append(ss_deriv_s)
                                rows.append(eqn_counter)
                                cols.append(n)
                        for cluster in self.unique_pairs_mag:
                            n += 1
                            if k in cluster:
                                ssu_para_deriv_s = calc_ssu_para_deriv_s(cluster, k, kl, i)
                                vals.append(ssu_para_deriv_s)
                                rows.append(eqn_counter)
                                cols.append(n)
                        for cluster in self.unique_pairs:
                            n += 1
                        for cluster in self.unique_pairs:
                            n += 1
                        eqn_counter += 1

        # Displacement derivatives
        for i in range(self.num_config_mag):
            for k in range(self.num_site):
                for kl in range(3):
                    datavec.append(self.forces[i][k][kl])

                    n = -1
                    for cluster in self.unique_pairs_mag:
                        n += 1
                    for cluster in self.unique_pairs_mag:
                        n += 1
                        if is_magnetic:
                            if k in cluster:
                                ssu_para_deriv_u = calc_ssu_para_deriv_u(cluster, k, kl, i)
                                vals.append(ssu_para_deriv_u)
                                rows.append(eqn_counter)
                                cols.append(n)
                    for cluster in self.unique_triads_ijk:
                        n += 1
                        if is_magnetic:
                            # if k == cluster[2]:
                            ssu_ijk_deriv_u = calc_ssu_ijk_deriv_u(cluster, k, kl, i)
                            vals.append(ssu_ijk_deriv_u)
                            rows.append(eqn_counter)
                            cols.append(n)
                    for cluster in self.unique_pairs_mag:
                        n += 1
                        if fit_anharmonic:
                            if is_magnetic:
                                if k in cluster:
                                    ssuu_perp_deriv_u = calc_ssuu_perp_deriv_u(cluster, k, kl, i)
                                    vals.append(ssuu_perp_deriv_u)
                                    rows.append(eqn_counter)
                                    cols.append(n)
                    for cluster in self.unique_pairs:
                        n += 1
                        if k in cluster:
                            uu_para_deriv_u = calc_uu_para_deriv_u(cluster, k, kl, i)
                            vals.append(uu_para_deriv_u)
                            rows.append(eqn_counter)
                            cols.append(n)
                    for cluster in self.unique_pairs:
                        n += 1
                        if k in cluster:
                            uu_perp_deriv_u = calc_uu_perp_deriv_u(cluster, k, kl, i)
                            vals.append(uu_perp_deriv_u)
                            rows.append(eqn_counter)
                            cols.append(n)
                    for cluster in self.unique_pairs:
                        n += 1
                        if fit_anharmonic:
                            if k in cluster:
                                uuu_para_deriv_u = calc_uuu_para_deriv_u(cluster, k, kl, i)
                                vals.append(uuu_para_deriv_u)
                                rows.append(eqn_counter)
                                cols.append(n)
                    for cluster in self.unique_pairs:
                        n += 1
                        if fit_anharmonic:
                            if k in cluster:
                                uuu_perp_deriv_u = calc_uuu_perp_deriv_u(cluster, k, kl, i)
                                vals.append(uuu_perp_deriv_u)
                                rows.append(eqn_counter)
                                cols.append(n)
                    for cluster in self.unique_pairs:
                        n += 1
                        if fit_anharmonic:
                            if k in cluster:
                                uuuu_para_deriv_u = calc_uuuu_para_deriv_u(cluster, k, kl, i)
                                vals.append(uuuu_para_deriv_u)
                                rows.append(eqn_counter)
                                cols.append(n)
                    for cluster in self.unique_pairs:
                        n += 1
                        if fit_anharmonic:
                            if k in cluster:
                                uuuu_perp_deriv_u = calc_uuuu_perp_deriv_u(cluster, k, kl, i)
                                vals.append(uuuu_perp_deriv_u)
                                rows.append(eqn_counter)
                                cols.append(n)
                    for cluster in self.unique_pairs:
                        n += 1
                        if fit_anharmonic:
                            if k in cluster:
                                uuuu_paraperp_deriv_u = calc_uuuu_paraperp_deriv_u(cluster, k, kl, i)
                                vals.append(uuuu_paraperp_deriv_u)
                                rows.append(eqn_counter)
                                cols.append(n)
                    eqn_counter += 1

        row_len, col_len = eqn_counter, self.num_params
        # print("row len, col len = ", row_len, col_len)

        if is_magnetic:
            self.config_matrix_magnetic = coo_matrix((vals, (rows, cols)), shape=(row_len, col_len), dtype=float)
            self.datavec_magnetic = datavec.copy()
        else:
            self.config_matrix_nonmagnetic = coo_matrix((vals, (rows, cols)), shape=(row_len, col_len), dtype=float)
            self.datavec_nonmagnetic = datavec.copy()

    def get_full_constraint_matrix(self):
        """_summary_
        """
        self.get_symm_constraint_matrices()

        rows, cols, vals = [], [], []

        ##
        row_len = 0
        rows.extend(self.j_ij_const.row + row_len)
        row_len += self.j_ij_const.get_shape()[0]
        #
        rows.extend(self.m_ijk_const.row + row_len)
        row_len += self.m_ijk_const.get_shape()[0]
        #
        rows.extend(self.l_ijk_const.row + row_len)
        row_len += self.l_ijk_const.get_shape()[0]
        #
        rows.extend(self.m_ijk_const.row + row_len)
        row_len += self.m_ijk_const.get_shape()[0]
        #
        for i in [0, 1, 2, 3, 4, 5, 6]:
            rows.extend(self.k_ij_const.row + row_len)
            row_len += self.k_ij_const.get_shape()[0]

        ##
        col_len = 0
        cols.extend(self.j_ij_const.col + col_len)
        col_len += self.j_ij_const.get_shape()[1]
        #
        cols.extend(self.m_ijk_const.col + col_len)
        col_len += self.m_ijk_const.get_shape()[1]
        #
        cols.extend(self.l_ijk_const.col + col_len)
        col_len += self.l_ijk_const.get_shape()[1]
        #
        cols.extend(self.m_ijk_const.col + col_len)
        col_len += self.m_ijk_const.get_shape()[1]
        #
        for i in [0, 1, 2, 3, 4, 5, 6]:
            cols.extend(self.k_ij_const.col + col_len)
            col_len += self.k_ij_const.get_shape()[1]

        ##
        vals.extend(self.j_ij_const.data)
        vals.extend(self.m_ijk_const.data)
        vals.extend(self.l_ijk_const.data)
        vals.extend(self.m_ijk_const.data)
        for i in [0, 1, 2, 3, 4, 5, 6]:
            vals.extend(self.k_ij_const.data)

        # set to number of parameters (including scalars)
        col_len = self.num_params

        self.a_constr = coo_matrix((vals, (rows, cols)), shape=(row_len, col_len), dtype=float)

    def get_symm_constraint_matrices(self):
        """_summary_
        """
        bond_tol = 0.05

        ##
        rows, cols, vals = [], [], []

        eqn_counter = 0
        for ic, icluster in enumerate(self.unique_pairs_mag):
            for jc, jcluster in enumerate(self.unique_pairs_mag):
                iu = self.vvecs[icluster]
                ju = self.vvecs[jcluster]

                ispecs = [str(self.struct_mag[idx].specie) for idx in icluster[0:2]]
                jspecs = [str(self.struct_mag[idx].specie) for idx in jcluster[0:2]]

                if (bond_tol > np.abs(npla.norm(iu) - npla.norm(ju)) / npla.norm(iu)) and (set(ispecs) == set(jspecs)):
                    rows.extend(2 * [eqn_counter])
                    cols.extend([ic, jc])
                    vals.extend([+1.0, -1.0])
                    eqn_counter += 1

        self.j_ij_const = coo_matrix((vals, (rows, cols)), shape=(eqn_counter, len(self.unique_pairs_mag)), dtype=float)

        ##
        rows, cols, vals = [], [], []

        eqn_counter = 0
        for ic, icluster in enumerate(self.unique_pairs):
            for jc, jcluster in enumerate(self.unique_pairs):
                iu = self.vvecs[icluster]
                ju = self.vvecs[jcluster]

                ispecs = [str(self.struct[idx].specie) for idx in icluster[0:2]]
                jspecs = [str(self.struct[idx].specie) for idx in jcluster[0:2]]

                if (bond_tol > np.abs(npla.norm(iu) - npla.norm(ju)) / npla.norm(iu)) and (set(ispecs) == set(jspecs)):
                    rows.extend(2 * [eqn_counter])
                    cols.extend([ic, jc])
                    vals.extend([+1.0, -1.0])
                    eqn_counter += 1

        self.k_ij_const = coo_matrix((vals, (rows, cols)), shape=(eqn_counter, len(self.unique_pairs)), dtype=float)

        ##
        rows, cols, vals = [], [], []

        eqn_counter = 0
        for ic, icluster in enumerate(self.unique_pairs_mag):
            for jc, jcluster in enumerate(self.unique_pairs_mag):
                iu = self.vvecs[icluster]
                ju = self.vvecs[jcluster]

                ispecs = [str(self.struct_mag[idx].specie) for idx in icluster[0:2]]
                jspecs = [str(self.struct_mag[idx].specie) for idx in jcluster[0:2]]

                if (bond_tol > np.abs(npla.norm(iu) - npla.norm(ju)) / npla.norm(iu)) and (set(ispecs) == set(jspecs)):
                    rows.extend(2 * [eqn_counter])
                    cols.extend([ic, jc])
                    vals.extend([+1.0, -1.0])
                    eqn_counter += 1

        self.m_ijk_const = coo_matrix(
            (vals, (rows, cols)), shape=(eqn_counter, len(self.unique_pairs_mag)), dtype=float
        )

        ##
        rows, cols, vals = [], [], []

        eqn_counter = 0
        for ic, icluster in enumerate(self.unique_triads_ijk):
            for jc, jcluster in enumerate(self.unique_triads_ijk):
                ispecs = [str(self.struct[idx].specie) for idx in icluster[0:3]]
                jspecs = [str(self.struct[idx].specie) for idx in jcluster[0:3]]

                if set(ispecs) == set(jspecs):
                    iu_ac = self.vvecs[(icluster[2], icluster[0], icluster[-1][0])]
                    iu_bc = self.vvecs[(icluster[2], icluster[1], icluster[-1][1])]
                    iu_ab = iu_ac - iu_bc

                    ju_ac = self.vvecs[(jcluster[2], jcluster[0], jcluster[-1][0])]
                    ju_bc = self.vvecs[(jcluster[2], jcluster[1], jcluster[-1][1])]
                    ju_ab = ju_ac - ju_bc

                    iu_sum = npla.norm(iu_ac) + npla.norm(iu_bc) + npla.norm(iu_ab)
                    ju_sum = npla.norm(ju_ac) + npla.norm(ju_bc) + npla.norm(ju_ab)
                    diff_metric = np.abs(iu_sum - ju_sum) / iu_sum

                    if bond_tol > diff_metric:
                        rows.extend(2 * [eqn_counter])
                        cols.extend([ic, jc])
                        vals.extend([+1.0, -1.0])
                        eqn_counter += 1

        self.l_ijk_const = coo_matrix(
            (vals, (rows, cols)), shape=(eqn_counter, len(self.unique_triads_ijk)), dtype=float
        )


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

