---
kernelspec:
  name: python3
  display_name: 'Python 3'
---

# Building 

This page describes the `appa` tools to set up initial configurations for MD simulations of electrochemical interfaces.

## Building a structure
To build a model structure of an electrochemical interface, you can use the command-line tool `appa build`. This has several options:

```shell
Usage: appa build [OPTIONS]

  Build an electrode-electrolyte interface.

Options:
  -o, --output TEXT     Output structure file  [default: interface.xyz]
  --material TEXT       Chemical element of the electrode material  [default:
                        Au]
  --size INTEGER...     Slab dimensions (nx ny nz); ny must be even  [default:
                        4, 4, 4]
  --d-water FLOAT       Water layer thickness  [default: 10]
  --d-vacuum FLOAT      Vacuum layer thickness  [default: 20]
  --a FLOAT             Lattice parameter; if None takes ASE default
  --fix-layers INTEGER  Number of layers to fix at bottom of slab  [default:
                        2]
  --ion TEXT            Chemical element of the ion
  --n-ions INTEGER      Number of ions to add  [default: 0]
  --coverage FLOAT      Hydrogen coverage  [default: 0]
  --ptop FLOAT          Probability for top site occupation; P(fcc) is
                        1-P(top)  [default: 0.5]
  --help                Show this message and exit.
```

For example, 

```
appa build -o interface.xyz --material Pt --size 4 4 4 --d-water 8 --d-vacuum 20 --a 3.94 --coverage 0.0833 --ptop 1
```

```{code-cell} python
from ase.io import read
from ase.visualize import view

atoms = read('data/interface.xyz')
view(atoms, viewer='x3d')
```

## Equilibration
`packmol` places the water molecules randomly, far from an equilibrium structure. To relax it, run a short MD with `appa lammps` (see [Molecular dynamics](dynamics.md)) and discard that part of the trajectory. A harmonic wall keeps water from evaporating into the vacuum. `appa build` writes a fully periodic cell, and a wall needs a non-periodic z, so set the boundary explicitly. Put the wall a little above the top of the water layer, here 8 Å thick:

```shell
appa lammps interface.xyz --architecture grace --model final_model --steps 2000 \
    --boundary "p p f" --wall-distance 10
```

Then either continue from the last frame of `lammps.dump` or treat the first picoseconds of the production run as equilibration.
