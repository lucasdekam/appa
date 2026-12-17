---
kernelspec:
  name: python3
  display_name: 'Python 3'
---

# Training set construction

When you have gathered several dozens of structures describing your system of interest, you can use them to build a training set. `appa` contains tools for structure selection and setting up DFT calculations with VASP.

If you do not want to do this, you can find some example training data in the [examples folder](https://github.com/lucasdekam/appa/tree/main/examples/data) of this repo. `platinum-solvated-protons.xyz` and `platinum-water-dissociation.xyz` should include some near-transition state structures.

## Structure selection

`appa select` picks the structures worth labelling with DFT from a large pool, typically MD trajectories. It uses minimum set coverage (MSC) from [Yu, Lordi and Schwalbe-Koda](https://doi.org/10.48550/arXiv.2511.10561), the algorithm of the [`quests`](https://github.com/dskoda/quests) package, on SOAP descriptors of the O atoms, computed with [featomic](https://metatensor.github.io/featomic/). Run it in a clean `appa` environment (see [Installation](install.md)).

```shell
Usage: appa select [OPTIONS] PATHS...

  Select structures to label from PATHS (files or directories) by minimum set
  coverage.

Options:
  -o, --out TEXT        Output XYZ file  [default: selected.xyz]
  --bw FLOAT            Kernel bandwidth in SOAP units (Pt(111)/water value;
                        see the docs to derive it)  [default: 0.079]
  --size INTEGER        Number of structures to select  [default: until every
                        candidate is covered]
  -c, --centres TEXT    Species whose environments are compared (repeat for
                        several)  [default: O]
  --charge-key TEXT     atoms.info key holding the charge; adds a charge axis
                        to the kernel
  --sigma-q FLOAT       Charge width of the kernel, used with --charge-key
                        [default: 0.1]
  -r, --reference PATH  Structures already in the training set (repeat for
                        several files)
  --allow-dissociated   Keep structures in which more water has lost protons
                        than the composition forces (e.g. an OH-/H3O+ pair)
  --help                Show this message and exit.
```

For example, to select from MD runs at several charges, against a training set that already exists:

```shell
appa select runs/*.xyz --charge-key charge -r train.xyz -o to_label.xyz
```

Each selected structure gets `msc_rank` and `msc_novelty` in its `info`. Computing the descriptors takes about 7 ms per structure of 108 atoms, and a selection of 1000 from 10 000 structures takes under a minute on a laptop.

### How minimum set coverage works

**Environments as points.** Every centre atom (by default every O) of a structure is a point in descriptor space: its SOAP vector. A structure is a small cloud of such points, one per water molecule.

**Coverage.** Each environment $y$ already in the selection $C$ spreads a Gaussian of width $h$, the bandwidth, around itself. For a candidate environment $x$, the sum

$$K(x) = \sum_{y \in C} \exp\left(-\frac{|x-y|^2}{2h^2}\right)$$

is a soft count of the equivalent environments already selected. An identical one adds 1, one at distance $h$ adds 0.61, at $2h$ 0.14 and at $3h$ 0.01.

**Novelty.** MSC uses $dH(x) = -\log K(x)$, a differential entropy: the surprise of seeing $x$ given the selection. $dH > 0$ means that fewer than one equivalent environment is selected, so $x$ is new. $dH \le 0$ means at least one is, and $dH = -2$ means about $e^2 \approx 7$. A structure is as novel as its most novel environment.

**Structure entropy.** $H(S)$ is the entropy of a structure's own environments. It is high when its water molecules differ from one another.

**The greedy loop.** Score every remaining structure by its most novel environment plus its entropy, $\max_{x \in S} dH(x) + H(S)$. Take the highest, add its environments to $C$, which raises $K$ around them, and repeat. By default `appa select` stops when the novelty of the pick drops to zero: every remaining candidate then has at least one equivalent environment in the selection. The paper gives the full definitions.

**Why not farthest-point sampling (FPS)?** FPS repeatedly takes the structure farthest from the selection.

- FPS ranks by the distance to the single nearest selected point. MSC counts all of them, so a candidate surrounded by several moderately close selected environments counts as covered.
- FPS needs one distance per structure, e.g. averaged over all its atoms, which hides a single unusual environment. MSC scores a structure by its most novel environment.
- FPS distances are in arbitrary units, so a stopping threshold is a free choice. MSC's $dH = 0$ means "fewer than one equivalent environment", so the size of the selection follows from $h$.
- Coverage accumulates, so common regions get enough samples before the edges of the pool, where outliers sit.

With a too small bandwidth, every $K$ underflows, every environment looks infinitely novel, and MSC turns into FPS on the single most distant environment.

### Unphysical structures

MSC rewards the most novel environment, and unphysical states are novel. In MD of Pt(111)/water, structures with dissociated water (OH⁻, H₃O⁺, a bare O) were 5 % of the pool but 38 % of the picks with the QUESTS defaults. `appa select` therefore drops every structure in which more water has lost a proton than its composition forces, unless you pass `--allow-dissociated`. Each H belongs to its nearest O within 1.6 Å. In pure water no O may own fewer than two H, so an OH⁻/H₃O⁺ pair is dropped. Excess protons are allowed: an H₃O⁺, an H adsorbed on the metal, or one in between, as in a Volmer step. Filter other unphysical structures, e.g. ones your DFT code flags, before selection.

### Charge

With `--charge-key`, two environments count as equivalent only if their charges are close too: the kernel is multiplied by $\exp(-\Delta q^2 / 2\sigma_q^2)$. This replaces a separate selection per charge, which would need a choice of charge bins and of how to split the budget across them. The default $\sigma_q = 0.1$ e matches a labelling unit that computes each structure at its own charge and at ±0.1 e, which gives the energy, its charge derivative and the curvature: such a label informs a charge-conditioned model over about that range. Labels at $\Delta q$ = 0.1, 0.2 and 0.3 e count 0.61, 0.14 and 0.01 of one at the same charge. Without `--charge-key`, all structures are compared on structure alone.

### Choosing the bandwidth

The bandwidth sets which environments count as equivalent. For water on a metal, the natural scale is the descriptor distance between the two states an interfacial water can be in: **chemisorbed**, with its O bound to the metal, and **physisorbed**, in the hydrogen-bonded layer above it. Adsorption is the largest structural change in the interface, so a water's environment moves furthest in descriptor space when it adsorbs. We choose the bandwidth so that a chemisorbed and a physisorbed O overlap by only 10 %:

$$\exp\left(-\frac{\tilde d_\mathrm{gap}^2}{2h^2}\right) = 0.1 \quad\Rightarrow\quad h = \frac{\tilde d_\mathrm{gap}}{\sqrt{2\ln 10}} \approx \frac{\tilde d_\mathrm{gap}}{2.15}$$

where $\tilde d_\mathrm{gap}$ is the median distance from a chemisorbed O to the nearest physisorbed O. Covering the physisorbed state then hardly counts as covering the chemisorbed one, while two O in the same state, at their typical nearest-neighbour distance, still overlap by about 0.45. The number of structures needed to cover a pool rises steeply as $h$ shrinks, roughly as $h^{-5}$ on Pt(111)/water, so a smaller overlap at the gap quickly costs many more labels.

The example below measures it on AIMD structures of Pt(111) with 24 water molecules at charges from −1.5 to +1.5 e. They are a subset of the RAZOR-qQ training data of N. Bergmann, K. Reuter and N. G. Hörmann ([doi:10.17617/3.MFRV4K](https://doi.org/10.17617/3.MFRV4K), CC BY 4.0; every third structure of `DFT/RAZOR-qQ/AIMD_sampling/structures.xyz`, 334 in all, in `docs/data/razor_qq_aimd.xyz`). Structures with dissociated water are dropped first, as `appa select` does.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read
from appa.selection import has_dissociated_water, soap_descriptors

plt.style.use('data/lucas.mplstyle')
structures = [a for a in read('data/razor_qq_aimd.xyz', ':') if not has_dissociated_water(a)]


def interfacial_oxygens(atoms, cutoff=4.0):
    """O atoms within `cutoff` Å above the top Pt layer (12 Pt per layer here), and their heights."""
    z_top = np.sort(atoms.positions[atoms.symbols == 'Pt', 2])[-12:].mean()
    oxygens = np.flatnonzero(atoms.symbols == 'O')
    height = atoms.positions[oxygens, 2] - z_top
    return oxygens[height < cutoff], height[height < cutoff]


rows, structure, height = [], [], []
for i, atoms in enumerate(structures):
    oxygens, h = interfacial_oxygens(atoms)
    rows.append(soap_descriptors(atoms, oxygens, species=[1, 8, 78]))
    structure += [i] * len(oxygens)
    height += list(h)
soap = np.concatenate(rows)
structure = np.array(structure)
chemisorbed = np.array(height) < 2.6
print(f'{len(structures)} structures without dissociated water: {len(soap)} interfacial O, '
      f'of which {chemisorbed.sum()} chemisorbed')
```

The SOAP settings (`appa.selection.SOAP_HYPERS`) are:

| setting | value | why |
|---|---|---|
| neighbour species | H, O, Pt, resolved | a Pt neighbour and an H neighbour must look different |
| cutoff | 6.5 Å, cosine smoothing over 0.5 Å | O in the second water layer, 4–6 Å above the metal, still see it |
| Gaussian width | 0.4 Å | resolves the ~2.2 Å Pt–O bond from the ~2.8 Å O–O hydrogen bond |
| radial basis | 6 GTOs | not tuned; with $l \le 4$ this gives 1080 numbers per O |
| angular | $l \le 4$ | water orientation (where its H point) relative to the surface |
| normalisation | unit length | the distance then depends only on the shape of the neighbour density, not on how much of it there is (the vector length doubles from a chemisorbed to a bulk-like O), so $h$ is a relative tolerance, between 0 and $\sqrt{2}$, that does not change with the cutoff or the density |

Now the distances. Each is from an O to its nearest neighbour in *another* structure, so that the neighbour is not the same water a moment later.

```{code-cell} python
def nearest_distance(x, structure, sources, targets):
    """Distance from each source row to the nearest target row in another structure."""
    d2 = (x[sources] ** 2).sum(1)[:, None] + (x[targets] ** 2).sum(1)[None] - 2 * x[sources] @ x[targets].T
    d2[structure[sources][:, None] == structure[targets][None]] = np.inf
    return np.sqrt(np.maximum(d2.min(axis=1), 0))


def distance_scales(x):
    chem, phys = np.flatnonzero(chemisorbed), np.flatnonzero(~chemisorbed)
    return {
        'chemisorbed → chemisorbed': nearest_distance(x, structure, chem, chem),
        'physisorbed → physisorbed': nearest_distance(x, structure, phys, phys),
        'chemisorbed → physisorbed (gap)': nearest_distance(x, structure, chem, phys),
    }


soap_distances = distance_scales(soap)
for name, d in soap_distances.items():
    print(f'{name:32s} median {np.median(d):.3f}')
h_soap = np.median(soap_distances['chemisorbed → physisorbed (gap)']) / np.sqrt(2 * np.log(10))
print(f'bandwidth h = gap / 2.15 = {h_soap:.3f}')
```

The gap shrinks slowly as the pool grows, because more structures put more environments near the boundary between the two states: by about 12 % for an eight times larger pool. On 8000 structures of Pt(111)/water, including MD at 330 K at 71 charges, it is 0.170, which gives the default `--bw 0.079`. Measure it on your own candidate pool.

**Why not the QUESTS descriptor?** (Running this comparison needs `pip install quests`.) The default QUESTS descriptor (32 nearest neighbours, 5 Å) needs no settings, but it is species-agnostic: an environment is a sorted list of neighbour distances, with no record of which neighbour is a Pt and which an H. It also has a pitfall for slabs: `quests.descriptor.get_descriptors` falls back to a non-periodic descriptor unless *every* pbc flag is True, so a slab with `pbc="T T F"` loses its in-plane images. `descriptor_pbc` with the cell as it is gives the right result as long as the vacuum is wider than the cutoff.

```{code-cell} python
from quests.descriptor import descriptor_pbc


def quests_descriptors(atoms, centres):
    x1, x2 = descriptor_pbc(atoms.positions, np.array(atoms.cell), k=32, cutoff=5.0)
    return np.concatenate([x1, x2], axis=1)[centres]


quests = np.concatenate([quests_descriptors(a, interfacial_oxygens(a)[0]) for a in structures])
quests_distances = distance_scales(quests)
for name, x, d in (('SOAP', soap, soap_distances), ('QUESTS', quests, quests_distances)):
    gap = np.median(d['chemisorbed → physisorbed (gap)'])
    spacing = np.median(d['chemisorbed → chemisorbed'])
    print(f'{name:6s}: gap / spacing within the chemisorbed state = {gap / spacing:.2f}')
```

```{code-cell} python
def pca(x):
    centred = x - x.mean(0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:2].T, s[:2] ** 2 / (s ** 2).sum()


fig, axes = plt.subplots(2, 2, figsize=(6.5, 5), gridspec_kw=dict(width_ratios=[1, 1.3]))
for row, (name, x, distances) in enumerate((('SOAP', soap, soap_distances), ('QUESTS', quests, quests_distances))):
    pc, var = pca(x)
    ax = axes[row, 0]
    ax.scatter(*pc[~chemisorbed].T, s=2, lw=0, alpha=0.5, color='#f47230', label='physisorbed O')
    ax.scatter(*pc[chemisorbed].T, s=2, lw=0, alpha=0.5, color='#257de0', label='chemisorbed O')
    ax.set(xlabel=f'PC1 ({var[0]:.0%})', ylabel=f'PC2 ({var[1]:.0%})', title=name)
    ax.legend(markerscale=4, fontsize=6)
    ax = axes[row, 1]
    bins = np.linspace(0, np.percentile(np.concatenate(list(distances.values())), 99.5), 50)
    for (label, d), color in zip(distances.items(), ('#257de0', '#f47230', '#666666')):
        ax.hist(d, bins=bins, histtype='step', density=True, color=color, label=label)
    h = np.median(distances['chemisorbed → physisorbed (gap)']) / np.sqrt(2 * np.log(10))
    ax.axvline(h, color='k', lw=0.8, ls='--', label=f'h = gap / 2.15 = {h:.3f}')
    ax.set(xlabel='distance to nearest neighbour (descriptor units)', ylabel='density', xlim=(0, None))
    ax.legend(fontsize=6)
fig.tight_layout()
plt.show()
```

In SOAP space the chemisorbed and physisorbed O form two separate clouds, and the gap between the states is clearly longer than the spacing within each. In QUESTS space the two states overlap and the gap is barely longer than the spacing, so no bandwidth can make coverage of one state stop counting for the other.

## Data labeling

When you have a set of structures, you can set up a batch DFT calculation with `appa vasp input`. 

```shell
Usage: appa vasp input [OPTIONS]

  Generate VASP input files for a single structure (specified by xyz and
  index). Requires a config .yaml file with sections specified by config_type,
  and an ASE-readable XYZ extended file where all structures have a
  config_type in their info section.

Options:
  --xyz FILE              XYZ file with configurations to be labelled.
                          [required]
  --index INTEGER         Index of the configuration (e.g. SLURM array index).
                          [required]
  --output-dir DIRECTORY  Output directory for VASP input files.  [required]
  --params FILE           YAML file with VASP parameters.  [default: params.yaml]
  --ncore INTEGER         VASP NCORE.  [default: 8]
  --kpar INTEGER          VASP KPAR.  [default: 1]
  --help                  Show this message and exit.
```

An example of a `params.yaml` file is given below. The tags correspond to the ASE `Vasp` calculator input kwargs.

```yaml
interface:
  encut: 450
  kspacing: 0.18
  xc: rpbe
  ivdw: 11
  ediff: 1.0e-6
  ismear: 0
  sigma: 0.1
  lreal: Auto
  nelm: 200
  algo: Fast
  ldipol: True
  idipol: 3
  lwave: False
  lcharg: False
  lasph: True
```

An example jobscript, which can be submitted by `sbatch job --array=0-123` where `123` is the number of structures minus one in your `to_label.xyz` file.

```shell
#!/bin/bash
#SBATCH --job-name=label
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --time=1-00:00:00

source ~/.bashrc
conda activate grace  # whatever environment has appa installed
which python

module purge
module load 2025
module load VASP5/5.4.4.pl2-foss-2025a-VASPsol-VTST-CUDA-12.8.0

echo "$(date "+%Y-%m-%d %H:%M:%S"): Job started"
echo "$(date "+%Y-%m-%d %H:%M:%S"): Node $SLURMD_NODENAME"

TASK_DIR=$(printf "$PWD/results/%05d" "$SLURM_ARRAY_TASK_ID")
SCRATCH_BASE="/scratch-local/$USER"
SCRATCH_DIR="$SCRATCH_BASE/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

appa vasp input --xyz="to_label.xyz" --index=$SLURM_ARRAY_TASK_ID --output-dir=$TASK_DIR --ncore=32 --kpar=2

mkdir -p $SCRATCH_DIR
rsync -a "$TASK_DIR/" "$SCRATCH_DIR/"
pushd $SCRATCH_DIR
echo "$(date "+%Y-%m-%d %H:%M:%S"): Running VASP"
srun vasp_std
popd
rsync -a "$SCRATCH_DIR/" "$TASK_DIR/"

# Clean up
rm -rf "$SCRATCH_DIR"
echo "$(date "+%Y-%m-%d %H:%M:%S"): Job finished"
```

To collect the outputs from the DFT calculations, you can use `appa vasp collect`, where `DIRECTORY` is the name of the directory where your VASP calculations are stored, according to the format `DIRECTORY/*/vasprun.xml`.

```shell
Usage: appa vasp collect [OPTIONS] DIRECTORY

  Collect VASP outputs, analyze energy/force distributions, filter outliers,
  and write to extxyz.

Options:
  -o, --output FILE  Output extxyz file.  [default: collected.xyz]
  --fmax FLOAT       Maximum allowed force magnitude in eV/Å  [default: 10]
  --emax FLOAT       Maximum deviation from mean energy as a fraction of mean
                     energy  [default: 0.1]
  --help             Show this message and exit.
```

This script also filters outliers, i.e. structures with large forces or large energy deviations, which can destabilize the ML model training.

This approach is an alternative to selecting structures based on committee disagreement; it does not require running slow molecular dynamics with a committee. It might do a few more DFT calculations than necessary (on outliers), though, but usually CPU hours are cheaper and more readily available than GPU hours.
