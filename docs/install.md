# Installation

To install `appa`, preferably in a clean environment of its own:

```shell
conda create -n appa python=3.12 pip
conda activate appa
git clone https://github.com/lucasdekam/appa.git
cd appa
pip install .
```

Install the dependencies with `pip` too, as `pip install .` does, rather than mixing in conda packages. Environments that combine conda's numerical libraries with pip's PyTorch can crash when `appa select` runs.

You'll also need `mdapackmol` and `packmol`, both of which should be available through `pip`; otherwise you can [install packmol from source](https://m3g.github.io/packmol/download.shtml) and add the `packmol` program to PATH in your `.bashrc`. 

`appa` writes LAMMPS inputs for GRACE, MACE, NequIP/Allegro and metatomic models, but these docs use GRACE throughout. Install GRACE and its LAMMPS build in an environment separate from `appa`.

## GRACE

Find the installation instructions [here](https://gracemaker.readthedocs.io/en/latest/gracemaker/install/) and install `tensorpotential`. You might need an older Python version such as 3.11:

```shell
pip install tensorpotential
```

The instructions for installing LAMMPS are [here](https://gracemaker.readthedocs.io/en/latest/gracemaker/install/#lammps-with-grace). According to the instructions, be in the correct environment with `tensorpotential` installed and then
```shell
git clone -b grace --depth=1 https://github.com/yury-lysogorskiy/lammps.git
cd lammps
mkdir build
cd build
```

In the `build` folder, you can run this jobscript:

```shell
#!/bin/bash  
#SBATCH --job-name=build  
#SBATCH --nodes=1  
#SBATCH --ntasks-per-node=1   
#SBATCH --cpus-per-task=18  
#SBATCH --time=2:00:00 
#SBATCH --partition=gpu_a100  
#SBATCH --gpus-per-node=1  
 
source ~/.bashrc
conda activate grace
which python

module purge
module load 2025
module load OpenMPI/5.0.7-GCC-14.2.0
module load CUDA/12.8.0
module load CMake/3.31.3-GCCcore-14.2.0
module load OpenBLAS/0.3.29-GCC-14.2.0
module load FFTW.MPI/3.3.10-gompi-2025a

cmake \
    -D CMAKE_BUILD_TYPE=Release \
    -D BUILD_MPI=ON \
    -D PKG_ML-PACE=ON \
    -D PKG_MC=ON \
    -D PKG_EXTRA-FIX=ON \
    -D PKG_EXTRA-DUMP=ON \
    -D PKG_PLUMED=ON \
    -D DOWNLOAD_PLUMED=ON \
../cmake

cmake --build . -- -j 8
```