#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N Loss_Grid
#$ -q smoshe.q
#$ -pe shared 65
#$ -l h_vmem=16G
#$ -o /dev/null
#$ -e /dev/null

# 1. Initialize Conda
source ~/.bashrc
conda activate freq_shift_env

# 2. Fetch & setup Logs/Outputs from config
eval "$(python Loss/Scripts/project_config.py Grid)"
mkdir -p "${LOGS}" "${OUTPUTS}"

# 3. Force prioritizing environment's libraries
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 4. Thread Clamping (CRUCIAL: 32 MPI workers x 2 Numba threads = 64 compute slots + 1 master)
export OPENBLAS_NUM_THREADS=2
export NUMBA_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MKL_DYNAMIC=FALSE
export OMP_NUM_THREADS=2
export OPENBLAS_CORETYPE=Haswell

# 5. Bypass MPI Hardware
export FI_PROVIDER=tcp
export I_MPI_OFI_PROVIDER=tcp
export OMPI_MCA_btl="^openib,ofi"
export OMPI_MCA_mtl="^ofi"

# 6. Define Specific Output Logs
LOG_FILE="${LOGS}/tau_loss_grid.log"

echo "--- JOB STARTING AT $(date) ON HOST $HOSTNAME (RES=${RES_TAG} | TARGET=${ROUTE_TAG} | GRID_PERIODIC=${GRID_PERIODIC:-config} | ALPHA_CROSS=${RESOLVED_ALPHA_CROSS} | GAMMA_ENV_MHZ=${TAU_GAMMA_ENV_MHZ:-auto} | MPI=33x${NUMBA_NUM_THREADS}) ---" > "$LOG_FILE"
echo "Target Logs: ${LOGS} | Target Outputs: ${OUTPUTS}" >> "$LOG_FILE"

# 7. Execute with MPI (inherits any qsub -v overrides: ACTIVE_RES, ACTIVE_VOLTAGE, GRID_PERIODIC, TAU_ALPHA_CROSS, TAU_GAMMA_ENV_MHZ, TAU_TAN_S0_MAX_PPM)
mpirun -np 33 --bind-to none python -u Loss/Scripts/Compute/tau_loss_grid.py >> "$LOG_FILE" 2>&1

echo "--- JOB FINISHED AT $(date) ---" >> "$LOG_FILE"
