# pymatgen-spinlattice

This package provides tools for analyzing spin-lattice interactions using Wannier90 projections, density of states (DOS) calculations, and particle swarm optimization (PSO). It also includes functionality for fitting DFT energies and forces to spin-lattice Hamiltonians using symmetric bond-direction projections. It is an add-on for pymatgen, leveraging its capabilities to handle structures and electronic structure data.

## Features

`spin_pso`
* Perform particle swarm optimization (PSO) and gradient-based PSO (GCPSO) for spin-lattice models.

`exchange_greens_function`
* Generate Wannier90 input files using orbital-like projections of valence shell.
* Extract valence projected density of states (DOS) from a complete DOS object.
* Determine disentanglement windows for given energy and density arrays.
* Analyze the projected density of states (PDOS) for disentanglement using a Vasprun object.

`spin_lattice`
* Fit DFT energies and forces to spin-lattice Hamiltonians using symmetric bond-direction projections.

## Installation

To install pymatgen-spinlattice, use pip:

```sh
pip install pymatgen-spinlattice
```

## Usage

## Contributing

## License

