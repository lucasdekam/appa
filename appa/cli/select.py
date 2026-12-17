from pathlib import Path
from typing import List

import click
import numpy as np
from ase import Atoms
from ase.io import read, write

from appa.selection import has_dissociated_water, msc, soap_descriptors


def load_structures(paths) -> List[Atoms]:
    """Every structure in the given files, and in the .xyz/.extxyz/.traj files of the given directories."""
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            for pattern in ("*.xyz", "*.extxyz", "*.traj"):
                files += sorted(path.glob(pattern))
        else:
            files.append(path)
    structures = []
    for f in files:
        structures += read(f, ":")
    return structures


def describe(structures, centres, species):
    """SOAP rows of the `centres` atoms of each structure."""
    descriptors = []
    for atoms in structures:
        idx = np.flatnonzero(np.isin(atoms.symbols, centres))
        descriptors.append(soap_descriptors(atoms, idx, species))
    return descriptors


@click.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--out", "-o", default="selected.xyz", show_default=True, help="Output XYZ file")
@click.option(
    "--bw",
    type=float,
    default=0.0695,
    show_default=True,
    help="Kernel bandwidth in SOAP units (Pt(111)/water value; see the docs to derive it)",
)
@click.option(
    "--size",
    type=int,
    default=None,
    help="Number of structures to select  [default: until every candidate is covered]",
)
@click.option(
    "--centres",
    "-c",
    multiple=True,
    default=("O",),
    show_default=True,
    help="Species whose environments are compared (repeat for several)",
)
@click.option(
    "--charge-key",
    default=None,
    help="atoms.info key holding the charge; adds a charge axis to the kernel",
)
@click.option(
    "--sigma-q",
    type=float,
    default=0.1,
    show_default=True,
    help="Charge width of the kernel, used with --charge-key",
)
@click.option(
    "--reference",
    "-r",
    multiple=True,
    type=click.Path(exists=True),
    help="Structures already in the training set (repeat for several files)",
)
@click.option(
    "--allow-dissociated",
    is_flag=True,
    help="Keep structures in which more water has lost protons than the composition forces (e.g. an OH-/H3O+ pair)",
)
def select(paths, out, bw, size, centres, charge_key, sigma_q, reference, allow_dissociated):
    """Select structures to label from PATHS (files or directories) by minimum set coverage."""
    structures = load_structures(paths)
    click.echo(f"Read {len(structures)} structures")

    keep = [s for s in structures if np.isin(s.symbols, centres).any()]
    if len(keep) < len(structures):
        click.echo(f"Dropped {len(structures) - len(keep)} structures without {'/'.join(centres)} atoms")
    if not allow_dissociated:
        n = len(keep)
        keep = [s for s in keep if not has_dissociated_water(s)]
        click.echo(f"Dropped {n - len(keep)} structures with dissociated water")
    if not keep:
        click.echo("No structures left to select from")
        return

    references = load_structures(reference)
    species = sorted({int(z) for s in keep + references for z in s.numbers})
    descriptors = describe(keep, centres, species)
    reference_descriptors = describe(references, centres, species) if references else None

    charges = reference_charges = None
    if charge_key is not None:
        charges = [s.info[charge_key] for s in keep]
        reference_charges = [s.info[charge_key] for s in references]

    picks, novelty = msc(
        descriptors,
        bw,
        size=size,
        charges=charges,
        sigma_q=sigma_q,
        reference=reference_descriptors,
        reference_charges=reference_charges,
    )

    selected = []
    for rank, (i, dH) in enumerate(zip(picks, novelty)):
        atoms = keep[i]
        atoms.info["msc_rank"] = rank
        atoms.info["msc_novelty"] = dH
        selected.append(atoms)
    write(out, selected)

    click.echo(f"Wrote {len(selected)} structures to {out}")
    for k in (1, 10, 100, 1000, 10000):
        if k <= len(novelty):
            click.echo(f"  novelty of pick {k}: {novelty[k - 1]:+.2f}")
    if size is None and len(selected) < len(keep):
        click.echo("Stopped: every remaining candidate has an equivalent environment in the selection")
