"""
Training-set selection by minimum set coverage (MSC).

The algorithm is that of Yu, Lordi and Schwalbe-Koda, "Maximizing efficiency of dataset
compression for machine learning potentials with information theory" (arXiv:2511.10561), as
implemented in the `quests` package. This version gives the same picks, but computes the kernel
sums as matrix products and finds the least covered environment of each structure in one numpy
call, which keeps it fast for pools of tens of thousands of structures.

Each structure is described by one SOAP vector per centre atom (by default its O atoms). See the
documentation (Training set construction) for how MSC works and how to choose the bandwidth.
"""

from typing import List, Optional, Sequence

import numpy as np
from ase import Atoms

# SOAP power spectrum of each centre over all species in the dataset. 6.5 A so that O in the
# second water layer (4-6 A above the metal) still see the metal.
SOAP_HYPERS = {
    "cutoff": {"radius": 6.5, "smoothing": {"type": "ShiftedCosine", "width": 0.5}},
    "density": {"type": "Gaussian", "width": 0.4},
    "basis": {
        "type": "TensorProduct",
        "max_angular": 4,
        "radial": {"type": "Gto", "max_radial": 5},
    },
}


_SOAP_CALCULATOR = None


def _soap_calculator():
    """The featomic SOAP calculator, created once (creating it costs more than a structure)."""
    global _SOAP_CALCULATOR
    if _SOAP_CALCULATOR is None:
        import featomic

        _SOAP_CALCULATOR = featomic.SoapPowerSpectrum(**SOAP_HYPERS)
    return _SOAP_CALCULATOR


def soap_descriptors(
    atoms: Atoms, centres: Sequence[int], species: Sequence[int]
) -> np.ndarray:
    """
    Unit-length SOAP power spectra of the atoms `centres`, one row per centre.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure, periodic in x and y. Along z it may be periodic or not.
    centres : sequence of int
        Indices of the atoms to describe.
    species : sequence of int
        Atomic numbers of every species in the dataset, so that all structures share
        the same columns.

    Returns
    -------
    np.ndarray of shape (len(centres), n_features)
    """
    import metatensor

    calculator = _soap_calculator()
    species = sorted(species)
    pairs = [[a, b] for a in species for b in species if a <= b]

    # featomic needs the same periodicity in all directions. A slab with pbc "T T F" is made
    # periodic in z with enough vacuum that no atom sees its own z image.
    atoms = atoms.copy()
    cutoff = SOAP_HYPERS["cutoff"]["radius"]
    height = np.ptp(atoms.positions[:, 2])
    atoms.positions[:, 2] -= atoms.positions[:, 2].min()
    atoms.cell[2, 2] = max(atoms.cell[2, 2], height + cutoff + 1.0)
    atoms.pbc = True

    samples = metatensor.Labels(["atom"], np.asarray(centres, dtype=np.int32)[:, None])
    descriptor = calculator.compute(atoms, selected_samples=samples)
    descriptor = descriptor.keys_to_properties(
        metatensor.Labels(
            ["neighbor_1_type", "neighbor_2_type"], np.array(pairs, dtype=np.int32)
        )
    )

    rows = {}
    for z in np.unique(atoms.numbers[centres]):
        block = descriptor.block(center_type=int(z))
        for (_, atom), values in zip(block.samples.values, block.values):
            rows[int(atom)] = values
    x = np.array([rows[int(i)] for i in centres])
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def has_dissociated_water(atoms: Atoms, max_oh: float = 1.6) -> bool:
    """
    True if more water has lost protons than the composition forces.

    Each H belongs to its nearest O within `max_oh` A, or to no O. The protons
    missing from water are the sum over O of max(0, 2 - n_H): one for an OH-,
    two for a bare O. The composition forces max(0, 2 N_O - N_H) of them. In
    pure water nothing may be missing, so an OH-/H3O+ pair counts as
    dissociated. Excess protons (H3O+, H adsorbed on the surface, H between
    the two) are allowed, and so are the OH- of a proton-deficient
    composition.
    """
    o = np.flatnonzero(atoms.symbols == "O")
    h = np.flatnonzero(atoms.symbols == "H")
    if len(o) == 0:
        return False
    owners = []
    for i in h:
        distances = atoms.get_distances(i, o, mic=True)
        if distances.min() <= max_oh:
            owners.append(distances.argmin())
    n_h = np.bincount(owners, minlength=len(o))
    missing = np.maximum(0, 2 - n_h).sum()
    return bool(missing > max(0, 2 * len(o) - len(h)))


def _squared_norms(x: np.ndarray, max_elements: int = 2**25) -> np.ndarray:
    """Squared norm of each row, in blocks so that no temporary exceeds `max_elements`."""
    chunk = max(1, max_elements // max(x.shape[1], 1))
    return np.concatenate([(c * c).sum(axis=1) for c in np.split(x, range(chunk, len(x), chunk))])


def kernel_sum(
    x: np.ndarray, y: np.ndarray, max_elements: int = 2**25, x_sq: Optional[np.ndarray] = None
) -> np.ndarray:
    """For each row of `x`, the sum over rows of `y` of exp(-|x - y|^2 / 2).

    `x_sq`, the squared norms of the rows of `x`, saves recomputing them when `x` is reused.
    """
    # rows of x per block, so that a block of distances has at most `max_elements` entries
    chunk = max(1, max_elements // max(len(y), 1))
    y_sq = _squared_norms(y)
    if x_sq is None:
        x_sq = _squared_norms(x)
    out = np.empty(len(x))
    for start in range(0, len(x), chunk):
        xc = x[start : start + chunk]
        d2 = x_sq[start : start + chunk, None] + y_sq[None, :] - 2.0 * xc @ y.T
        out[start : start + chunk] = np.exp(-0.5 * np.maximum(d2, 0.0)).sum(axis=1)
    return out


def entropy(x: np.ndarray) -> float:
    """QUESTS entropy of one structure's environments (rows already divided by h)."""
    return float(-np.mean(np.log(kernel_sum(x, x) / len(x))))


def msc(
    descriptors: List[np.ndarray],
    bandwidth: float,
    size: Optional[int] = None,
    charges: Optional[Sequence[float]] = None,
    sigma_q: float = 0.1,
    reference: Optional[List[np.ndarray]] = None,
    reference_charges: Optional[Sequence[float]] = None,
):
    """
    Select structures by minimum set coverage.

    Parameters
    ----------
    descriptors : list of np.ndarray
        One (n_i, d) array per candidate structure: a row per centre atom.
    bandwidth : float
        Kernel bandwidth h, in descriptor units.
    size : int, optional
        Number of structures to pick. By default, pick until the novelty of the pick
        drops to zero, i.e. until every candidate has at least one equivalent
        environment in the selection.
    charges : sequence of float, optional
        Charge of each candidate. If given, two environments only count as equivalent
        if their charges are also within about `sigma_q`: the kernel is multiplied by
        exp(-dq^2 / 2 sigma_q^2).
    sigma_q : float
        Charge width of the kernel (same unit as `charges`).
    reference : list of np.ndarray, optional
        Descriptors of structures that are already in the training set. Novelty is
        then measured against them as well.
    reference_charges : sequence of float, optional
        Charges of the reference structures; required if `charges` is given.

    Returns
    -------
    picks : np.ndarray of int
        Indices into `descriptors`, in the order they were picked.
    novelty : np.ndarray of float
        dH of each pick when it was made (inf for the first pick without reference).
    """

    def scale(rows, q):
        """All rows divided by h (plus the charge column) in one single-precision array, and a
        view of it per structure. Single precision halves the memory; kernel values change by
        < 0.1 %. Filling one preallocated array keeps the peak memory at one copy."""
        sizes = [len(r) for r in rows]
        width = np.shape(rows[0])[1] + (q is not None)
        x = np.empty((sum(sizes), width), dtype=np.float32)
        start = 0
        for i, r in enumerate(rows):
            block = x[start : start + sizes[i]]
            block[:, : np.shape(r)[1]] = np.asarray(r, dtype=float) / bandwidth
            if q is not None:
                block[:, -1] = q[i] / sigma_q
            start += sizes[i]
        return x, np.split(x, np.cumsum(sizes)[:-1])

    if any(len(r) == 0 for r in descriptors):
        raise ValueError("every structure needs at least one descriptor row")
    x, rows = scale(descriptors, charges)
    x_sq = _squared_norms(x)
    first_row = np.cumsum([0] + [len(r) for r in rows[:-1]])
    structure_entropy = np.array([entropy(r) for r in rows])

    # coverage of every candidate environment: kernel sum over the selection so far
    coverage = np.zeros(len(x))
    if reference:
        if charges is not None and reference_charges is None:
            raise ValueError("reference_charges is required when charges are given")
        coverage += kernel_sum(x, scale(reference, reference_charges)[0], x_sq=x_sq)

    available = np.ones(len(rows), dtype=bool)
    picks, novelty = [], []
    while available.any() and (size is None or len(picks) < size):
        if not picks and not reference:
            # nothing to be novel against yet: start from the most diverse structure
            i = int(np.argmax(structure_entropy))
            dH = np.inf
        else:
            # a structure is as novel as its least covered environment
            dH_all = -np.log(np.minimum.reduceat(coverage, first_row) + 1e-300)
            score = np.where(available, dH_all + structure_entropy, -np.inf)
            i = int(np.argmax(score))
            dH = float(dH_all[i])
            if size is None and dH <= 0:
                break
        picks.append(i)
        novelty.append(dH)
        available[i] = False
        coverage += kernel_sum(x, rows[i], x_sq=x_sq)

    return np.array(picks, dtype=int), np.array(novelty)
