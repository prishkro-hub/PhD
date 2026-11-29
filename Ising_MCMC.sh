#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N Ising_MCMC
#$ -q smoshe.q
#$ -pe shared 16
#$ -l h_vmem=16G
#$ -o Ising.o
#$ -e Ising.e

# 1. Initialize Conda
source ~/.bashrc
conda activate freq_shift_env

# 3. Force prioritizing environment's libraries
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 4. Thread Clamping (CRUCIAL)
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_DYNAMIC=FALSE
export OPENBLAS_CORETYPE=Haswell

export NUMBA_NUM_THREADS=$NSLOTS
export OMP_NUM_THREADS=$NSLOTS

echo "--- JOB STARTING AT $(date) ON HOST $HOSTNAME ---"

# 6. Execute with MPI
python -u Ising_MCMC.py

echo "--- JOB FINISHED AT $(date) ---"
