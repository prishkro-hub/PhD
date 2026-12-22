#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N Tau_Fit
#$ -q smoshe.q
#$ -pe shared 65
#$ -l h_vmem=16G
#$ -o /dev/null
#$ -e /dev/null

# 1. Initialize Conda
source ~/.bashrc
conda activate freq_shift_env

# 2. Fetch & setup Logs/Outputs from config
eval "$(python Loss/Scripts/project_config.py Fit)"

mkdir -p "${LOGS}" "${OUTPUTS}"

# 3. Force prioritizing environment's libraries
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 4. Thread Clamping (CRUCIAL)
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
LOG_FILE="${LOGS}/Tau_Fit.log"

echo "--- JOB STARTING AT $(date) ON HOST $HOSTNAME (TARGET=${JOINT_VOLTAGES:-${ACTIVE_VOLTAGE:-config_default}}) ---" > $LOG_FILE

# 6. Execute with MPI
mpirun -np 33 --bind-to none python -u Loss/Scripts/Fit/tau_fit.py >> $LOG_FILE 2>&1

echo "--- JOB FINISHED AT $(date) ---" >> $LOG_FILE
