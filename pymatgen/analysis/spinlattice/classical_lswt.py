##
# Classical LSWT (Linear Spin Wave Theory) calculations
# Author: Guy C. Moore
##

import numpy as np
import numpy.linalg as npla
from numpy.linalg import eig, eigh

import TB2J
from TB2J.io_exchange import SpinIO
from TB2J.spinham.hamiltonian import read_spin_ham_from_file

def build_fourier_matrix(kpoints, r_vectors):
    """
    Build the Fourier transform matrix for all k-points and R-vectors.
    
    Parameters:
        kpoints: array of shape (n_k, 3) - k-points in reciprocal space
        r_vectors: array of shape (n_r, 3) - R-vectors in real space
    
    Returns:
        fourier_matrix: array of shape (n_k, n_r) with elements exp(i*k·R)
    """
    # Compute all dot products at once using matrix multiplication
    # Shape: (n_k, n_r)
    phase_factors = kpoints @ r_vectors.T
    
    # Compute exponentials
    fourier_matrix = np.exp(1.0j * phase_factors)
    
    return fourier_matrix

def get_orsh_interactions(
        exchange_dict, dist_dict, onsite_hams, r_cutoff, 
        num_site, num_sorb, num_orb, offsets):

    # Collect all R-vectors and interaction matrices
    r_vectors = []
    r_to_idx = {}  # Map R-vector to index
    interaction_data = []  # Store (site_i, site_j, orb_i, orb_j, value) tuples
    
    idx = 0
    for key, jmat in exchange_dict.items():
        r = key[0]
        site_i, site_j = key[1], key[2]

        vec, distance = dist_dict[key]
        # bond_condition = distance < r_cutoff
        bond_condition = distance < r_cutoff and distance > 0.0
        
        if bond_condition:
            r_vectors.append(vec)
            r_to_idx[tuple(r)] = idx
            
            # Store all non-zero matrix elements
            for ii in range(jmat.shape[0]):
                for jj in range(jmat.shape[1]):
                    if jmat[ii, jj] != 0:
                        sorb_i = offsets[site_i] + ii
                        sorb_j = offsets[site_j] + jj
                        interaction_data.append((idx, sorb_i, sorb_j, jmat[ii, jj]))
            idx += 1
    
    r_vectors = np.array(r_vectors)

    # Add on-site contributions (same for all k-points)
    onsite_mat = np.zeros((num_sorb, num_sorb))
    if len(onsite_hams) > 0:
        for site_i in range(len(num_orb)):
            for ii in range(num_orb[site_i]):
                for jj in range(num_orb[site_i]):
                    sorb_i, sorb_j = offsets[site_i] + ii, offsets[site_i] + jj
                    onsite_mat[sorb_i, sorb_j] = onsite_hams[site_i][ii, jj]

    return interaction_data, r_vectors, onsite_mat

def calculate_dispersion_lswt(
        kpoints, kpoints_relative, kpath,
        interaction_data, r_vectors, onsite_mat,
        magmoms, num_site, num_sorb, num_orb, offsets):
    
    """
    More optimized version using matrix-vector Fourier transform.
    """
    
    n_k = len(kpoints)
    n_r = len(r_vectors)
    
    # Build the Fourier matrix for all k-points and R-vectors
    fourier_matrix = build_fourier_matrix(kpoints, r_vectors)  # Shape: (n_k, n_r)
    
    # Build real-space interaction matrix in sparse format
    # Shape: (n_r, num_sorb, num_sorb)
    jex_real_sparse = {}
    for r_idx, sorb_i, sorb_j, value in interaction_data:
        if r_idx not in jex_real_sparse:
            jex_real_sparse[r_idx] = []
        jex_real_sparse[r_idx].append((sorb_i, sorb_j, value))
    
    # Compute all jex matrices for all k-points at once
    jex_k_all = np.zeros((n_k, num_sorb, num_sorb), dtype=complex)
    
    # Add on-site contributions
    jex_k_all += onsite_mat[np.newaxis, :, :]
    
    # Build magmom array
    # FIXME: Assumes magnetic species appear first
    magmoms_arr = []
    for site_i in range(len(num_orb)):
        magmoms_arr += num_orb[site_i]*[magmoms[site_i]]
    magmoms_arr = np.array(magmoms_arr)
    
    # Setup mean-field
    hz_mf = np.zeros(num_sorb)
    
    for sorb_i in range(onsite_mat.shape[0]):
        for sorb_j in range(onsite_mat.shape[1]):
            hz_mf[sorb_i] += onsite_mat[sorb_i, sorb_j] * magmoms_arr[sorb_j]
    
    # Add k-dependent contributions using matrix multiplication
    for r_idx, elements in jex_real_sparse.items():
        # Get Fourier factors for this R-vector for all k-points
        factors = fourier_matrix[:, r_idx]  # Shape: (n_k,)
        
        # Apply to all matrix elements for this R
        for sorb_i, sorb_j, value in elements:
            jex_k_all[:, sorb_i, sorb_j] += factors * value
            hz_mf[sorb_i] += value * magmoms_arr[sorb_j]
    
    # Build m_mat for all k-points
    m_mat_all = -jex_k_all * magmoms_arr[np.newaxis, :, np.newaxis]
    
    # Add diagonal terms
    for k_idx in range(n_k):
        np.fill_diagonal(
            m_mat_all[k_idx], 
            np.diagonal(m_mat_all[k_idx]) + hz_mf)
    
    # Batch eigendecomposition
    all_kevals, all_kevecs = np.linalg.eig(m_mat_all)
    all_kevals = np.real(all_kevals)
    
    # Process results
    kevals_collect = []
    kevals_collect_pos = []
    kevals_collect_neg = []
    
    ktol = 1.0e-12
    
    for kevals in all_kevals:
        kevals_pos = np.sort(np.abs(kevals[kevals > -ktol]))
        kevals_neg = np.sort(np.abs(kevals[kevals < ktol]))
        
        kevals_pos_arr = np.full(num_sorb, np.nan)
        kevals_neg_arr = np.full(num_sorb, np.nan)
        kevals_pos_arr[:len(kevals_pos)] = kevals_pos
        kevals_neg_arr[:len(kevals_neg)] = kevals_neg
        
        kevals_collect_pos.append(kevals_pos_arr)
        kevals_collect_neg.append(kevals_neg_arr)
        kevals_collect.append(np.sort(np.abs(kevals)))

    # if len(kpoints_relative)>0:
    #     for (kpt,kpt_relative,kevals,kevecs) in zip(kpoints, kpoints_relative, all_kevals, all_kevecs):
    #         if np.any(np.array([np.linalg.norm(kpt_relative - kpt_path) for kpt_path in kpath]) < 1.0e-12):
                
    #             kval_signs = np.sign(kevals)
    #             kevals = np.abs(kevals)
    #             kval_isort = np.argsort(kevals)
    #             kevals = kevals[kval_isort]

    #             print("k-point:")
    #             print(kpt_relative)
    #             print("chiralities:")
    #             print(kval_signs[kval_isort])
    #             print("eigenvectors:")
    #             print(np.round(np.real(kevecs[:,kval_isort]), 2))
    #             print()
                
    return (np.array(kevals_collect), 
            np.array(kevals_collect_pos), 
            np.array(kevals_collect_neg))