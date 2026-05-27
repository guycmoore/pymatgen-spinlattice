"""
Spin-displacement Hamiltonians
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple, Any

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


def _as_vec3(x: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(3,)
    return arr


def _as_mat3(x: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(3, 3)
    return arr


def _dmi_matrix_from_d_vec(d_vec: np.ndarray) -> np.ndarray:
    """
    Build the 3x3 antisymmetric DMI matrix consistent with Eq. (B2)-style convention:
        J_dmi =
        [[ 0,   D^z, -D^y],
         [-D^z, 0,    D^x],
         [ D^y, -D^x, 0  ]]
    such that s_i^T J_dmi s_j = D · (s_i x s_j) .
    """
    dx, dy, dz = d_vec
    return np.array(
        [
            [0.0, dz, -dy],
            [-dz, 0.0, dx],
            [dy, -dx, 0.0],
        ],
        dtype=float,
    )


@dataclass(frozen=True)
class interaction_term:
    """
    A single pair interaction contribution for the generalized 3x3 exchange matrix.

    Units:
      - energies: meV
      - r_vec_microns: microns

    Provide either:
      (a) j_matrix_mev directly, OR
      (b) (j_iso_mev, j_ani_mev, d_vec_mev) components.
    """
    i: int
    j: int
    r_vec_microns: np.ndarray

    j_matrix_mev: Optional[np.ndarray] = None
    j_iso_mev: Optional[float] = None
    j_ani_mev: Optional[np.ndarray] = None
    d_vec_mev: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.j_matrix_mev is None:
            missing = []
            if self.j_iso_mev is None:
                missing.append("j_iso_mev")
            if self.j_ani_mev is None:
                missing.append("j_ani_mev")
            if self.d_vec_mev is None:
                missing.append("d_vec_mev")
            if missing:
                raise ValueError(f"interaction_term requires j_matrix_mev or all components; missing {missing}")

        if self.j_matrix_mev is not None:
            mat = _as_mat3(self.j_matrix_mev, name="j_matrix_mev")
            object.__setattr__(self, "j_matrix_mev", mat)

        object.__setattr__(self, "r_vec_microns", _as_vec3(self.r_vec_microns, name="r_vec_microns"))

        if self.j_ani_mev is not None and self.j_matrix_mev is None:
            object.__setattr__(self, "j_ani_mev", _as_mat3(self.j_ani_mev, name="j_ani_mev"))

        if self.d_vec_mev is not None and self.j_matrix_mev is None:
            object.__setattr__(self, "d_vec_mev", _as_vec3(self.d_vec_mev, name="d_vec_mev"))


class generalized_hamiltonian_coarse_grainer:
    """
    Generalized Hamiltonian:
        H = -(1/2) * sum_{i,j, R} s_i^T J_{ij}(R) s_j
    where TB2J-style input provides i!=j bonds (no i=j exchange terms),
    and SIA is injected into i=j, R=0 via:
        J_{ii}(0) += 2 k_i u_i u_i^T

    Coarse-grained micromagnetic terms returned (assuming a single ferromagnetic order parameter m(r)
    shared by all sublattices, i.e. s_i(r) ≈ m(r)):
      - exchange stiffness tensor A (4th-rank in spin space vs gradient directions)
      - DMI tensor D (3x3: D[alpha, beta])
      - anisotropy tensor kappa (3x3: energy density = m^T kappa m)

    Notes on conventions:
      - energies in meV
      - r_vec in microns
      - returned tensors have units:
          A:   meV / microns
          D:   meV / microns^2
          kappa: meV / microns^3
      - sums are performed over the interactions exactly as provided in `interactions`.
        If your input already includes both (i,j,R) and (j,i,-R), keep symmetrize_pairs=False.
        If it only includes one direction, set symmetrize_pairs=True.
    """

    def __init__(
        self,
        n_sublattices: int,
        interactions: Iterable[interaction_term],
        sia_k_mev: np.ndarray,
        sia_uvec: np.ndarray,
        primitive_cell_volume_microns3: float,
        *,
        r_round_decimals: int = 12,
        symmetrize_pairs: bool = False,
    ) -> None:
        self.n_sublattices = int(n_sublattices)
        self.primitive_cell_volume_microns3 = float(primitive_cell_volume_microns3)
        if self.primitive_cell_volume_microns3 <= 0:
            raise ValueError("primitive_cell_volume_microns3 must be > 0")

        self.r_round_decimals = int(r_round_decimals)
        self.symmetrize_pairs = bool(symmetrize_pairs)

        sia_k_mev = np.asarray(sia_k_mev, dtype=float).reshape(self.n_sublattices)
        sia_uvec = np.asarray(sia_uvec, dtype=float).reshape(self.n_sublattices, 3)

        # normalize u vectors (avoid silently wrong inputs)
        norms = np.linalg.norm(sia_uvec, axis=1)
        if np.any(norms == 0):
            raise ValueError("sia_uvec contains a zero vector")
        sia_uvec = sia_uvec / norms[:, None]

        self.sia_k_mev = sia_k_mev
        self.sia_uvec = sia_uvec

        self._interactions_input = list(interactions)

        # Build assembled J_ij(R) dictionaries (including optional symmetrization and SIA injection)
        self._j_dict_no_sia = self._assemble_j_dict(include_sia=False)
        self._j_dict_with_sia = self._assemble_j_dict(include_sia=True)

    def _r_key(self, r_vec_microns: np.ndarray) -> Tuple[float, float, float]:
        r = np.asarray(r_vec_microns, dtype=float).reshape(3,)
        r_rounded = np.round(r, decimals=self.r_round_decimals)
        return (float(r_rounded[0]), float(r_rounded[1]), float(r_rounded[2]))

    def _j_matrix_from_term(self, term: interaction_term) -> np.ndarray:
        if term.j_matrix_mev is not None:
            return np.array(term.j_matrix_mev, dtype=float, copy=True)

        j_iso = float(term.j_iso_mev)
        j_ani = np.array(term.j_ani_mev, dtype=float, copy=False)
        d_vec = np.array(term.d_vec_mev, dtype=float, copy=False)
        return j_iso * np.eye(3) + j_ani + _dmi_matrix_from_d_vec(d_vec)

    def _assemble_j_dict(self, *, include_sia: bool) -> Dict[Tuple[int, int, Tuple[float, float, float]], np.ndarray]:
        j_dict: Dict[Tuple[int, int, Tuple[float, float, float]], np.ndarray] = {}

        def add_term(i: int, j: int, r_vec: np.ndarray, j_mat: np.ndarray) -> None:
            r_key = self._r_key(r_vec)
            key = (int(i), int(j), r_key)
            if key in j_dict:
                j_dict[key] = j_dict[key] + j_mat
            else:
                j_dict[key] = np.array(j_mat, dtype=float, copy=True)

        # Add TB-style interactions
        for term in self._interactions_input:
            j_mat = self._j_matrix_from_term(term)
            add_term(term.i, term.j, term.r_vec_microns, j_mat)

            if self.symmetrize_pairs:
                # Enforce J_{ji}(-R) = J_{ij}(R)^T so that s_j^T J_{ji} s_i matches pair energy structure.
                add_term(term.j, term.i, -term.r_vec_microns, j_mat.T)

        # Inject SIA into i=j, R=0
        if include_sia:
            r_zero = np.zeros(3, dtype=float)
            for i in range(self.n_sublattices):
                k_i = float(self.sia_k_mev[i])
                if k_i == 0.0:
                    continue
                u_i = self.sia_uvec[i]
                j_on_site = 2.0 * k_i * np.outer(u_i, u_i)
                add_term(i, i, r_zero, j_on_site)

        return j_dict

    @property
    def j_dict_no_sia(self) -> Dict[Tuple[int, int, Tuple[float, float, float]], np.ndarray]:
        return dict(self._j_dict_no_sia)

    @property
    def j_dict_with_sia(self) -> Dict[Tuple[int, int, Tuple[float, float, float]], np.ndarray]:
        return dict(self._j_dict_with_sia)

    @staticmethod
    def _symmetric_part(j_mat: np.ndarray) -> np.ndarray:
        return 0.5 * (j_mat + j_mat.T)

    @staticmethod
    def _antisymmetric_part(j_mat: np.ndarray) -> np.ndarray:
        return 0.5 * (j_mat - j_mat.T)

    @staticmethod
    def _d_vec_from_antisymmetric(j_antisym: np.ndarray) -> np.ndarray:
        """
        For the Eq.(B2) antisymmetric structure:
          j_antisym =
            [[ 0,   D^z, -D^y],
             [-D^z, 0,    D^x],
             [ D^y, -D^x, 0  ]]
        Therefore:
          D^x = j[1,2], D^y = j[2,0], D^z = j[0,1].
        """
        return np.array([j_antisym[1, 2], j_antisym[2, 0], j_antisym[0, 1]], dtype=float)

    def get_coarse_grained_terms(
        self,
    ) -> Dict[str, np.ndarray]:
        """
        Site-resolved continuum kernels matching your LaTeX notes:

        For symmetric exchange:
        - A_exchange_tensor_site[i,j,a,b] corresponds to A_{ij}^{ab}
            (no spatial-gradient indices)

        - kappa_exchange_tensor_site[i,j,mu,nu,a,b] corresponds to
            kappa_{ij}^{ab;mu nu} multiplying (∂_mu φ_i^a)(∂_nu φ_j^b)

        For SIA:
        - kappa_anisotropy_tensor_site[i,a,b] corresponds to single-ion
            anisotropy quadratic form for sublattice i.

        Note:
        Your current "single order parameter" method collapses i,j and therefore
        cannot produce these site-resolved tensors.
        """
        vol = self.primitive_cell_volume_microns3
        n = self.n_sublattices

        # exchange (mean-field)
        A_site = np.zeros((n, n, 3, 3), dtype=float)

        # SIA anisotropy tensor per site
        A_onsite = np.zeros((n, 3, 3), dtype=float)

        # exchange gradient kernel
        kappa_site = np.zeros((n, n, 3, 3, 3, 3), dtype=float)

        # DMI
        D_site = np.zeros((n, n, 3, 3), dtype=float)  # (i,j, alpha_spatial, beta_spin)

        # -------- exchange-only part (no SIA injection) --------
        for (i, j, r_key), j_mat in self._j_dict_no_sia.items():
            r_vec = np.array(r_key, dtype=float)

            # if i == j and np.allclose(r_vec, 0.0):
            #     continue

            j_sym = self._symmetric_part(j_mat)          # (3,3) spin-space
            j_antisym = self._antisymmetric_part(j_mat)  # (3,3) spin-space

            d_vec = self._d_vec_from_antisymmetric(j_antisym)  # (3,) = (Dx,Dy,Dz)

            # Constant A_{ij}^{ab} term:
            A_site[i, j, :, :] += j_sym

            # Gradient kernel kappa_{ij}^{ab;mu nu}:
            for mu in range(3):
                for nu in range(3):
                    kappa_site[i, j, mu, nu, :, :] += (r_vec[mu] * r_vec[nu]) * j_sym
                    # kappa_site[i, j, mu, nu, :, :] += np.abs(r_vec[mu] * r_vec[nu]) * j_sym

            # DMI (kept consistent with your existing extraction)
            for mu in range(3):
                D_site[i, j, mu, :] += r_vec[mu] * d_vec

        # CHECKME
        # Normalize
        kappa_site *= 1.0 / (4.0 * vol)
        D_site *= -1.0 / (2.0 * vol)
        A_site *= 1.0 / (2.0 * vol)

        # -------- SIA (anisotropy) part, site-resolved --------
        for i in range(n):
            k_i = float(self.sia_k_mev[i])
            if k_i == 0.0:
                continue
            u_i = self.sia_uvec[i]
            A_onsite[i, :, :] = -(k_i / vol) * np.outer(u_i, u_i)

        # Normalize
        A_onsite *= 1.0 / (2.0 * vol)

        out = {
            "a_exchange_tensor": A_site,
            "a_onsite_tensor": A_onsite,
            "D_tensor": D_site,
            "kappa_tensor": kappa_site,
        }
        return out

##

class HeisenbergModelPES:
    """
    Class representing a Heisenberg model potential energy surface (PES).
    Consistent with TB2J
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
