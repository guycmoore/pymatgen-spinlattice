# pymatgen-spinlattice

`pymatgen-spinlattice` is a `pymatgen` extension package providing tools for noncollinear magnetic ground-state optimization (`SpinPSO`), spin-lattice and generalized exchange Hamiltonian analysis, and first-principles magnetic structure workflows.

## Modules

- **`spin_pso`** *(core / `SpinPSO`)*: Particle swarm optimization (`OptimizerPSO`, `Swarm`, `Agent`) and gradient-informed spin-dynamics PSO on $\mathcal{S}^2$ for identifying noncollinear magnetic ground states.
- **`spin_hamiltonians`**: Utilities for generalized pairwise exchange (`interaction_term`, Heisenberg model PES, cluster matrices) and reciprocal-space / continuum Hamiltonian coarse-graining (`generalized_hamiltonian_coarse_grainer`).
- **`spin_lattice`** *(under active development)*: Fitting DFT energies and forces to spin-lattice Hamiltonians using symmetric bond-direction projections (`SpinDisplaceBondDirectionProjected`).
- **`magn_force_thm`** *(experimental / under development)*: Helper utilities for Wannier90 input generation (`Wannier90win`) and valence-projected DOS disentanglement window estimation for magnetic force theorem (`TB2J`) workflows.
- **Additional utilities (`symmetry`, `rotations`, `common_utils`, `multipoles`, `multipole_hamiltonians`)** *(under active development)*: Shared symmetry, rotation, and higher-order tensor/multipole analysis routines supporting ongoing research workflows.

## Installation

Install directly from GitHub:

```sh
pip install git+https://github.com/guycmoore/pymatgen-spinlattice.git
```

Or install in editable mode from a local clone:

```sh
git clone https://github.com/guycmoore/pymatgen-spinlattice.git
cd pymatgen-spinlattice
pip install -e .
```

## Usage

See [`examples/SpinPSO_ModelHamilTest.ipynb`](examples/SpinPSO_ModelHamilTest.ipynb) for an example workflow benchmarking `SpinPSO` on a model spin Hamiltonian:

```python
from pymatgen.analysis.spinlattice.spin_pso import OptimizerPSO, Swarm, Agent
```

For high-throughput constrained noncollinear DFT execution of `SpinPSO`, see the companion `atomate` workflow implementation.

## Contributing

Bug reports, suggestions, and pull requests are welcome via GitHub Issues and Pull Requests on [guycmoore/pymatgen-spinlattice](https://github.com/guycmoore/pymatgen-spinlattice).

## License

This project is licensed under the GNU General Public License v2.0 — see the [LICENSE](LICENSE) file for details.
