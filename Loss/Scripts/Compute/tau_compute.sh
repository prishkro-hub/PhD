#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N Tau_Comp
#$ -q smoshe.q
#$ -pe shared 8
#$ -l h_vmem=16G
#$ -o /dev/null
#$ -e /dev/null

# 1. Initialize Conda
source ~/.bashrc
conda activate freq_shift_env

# 2. Fetch & setup Logs/Outputs from config (routes automatically for single or JOINT_VOLTAGES)
eval "$(python Loss/Scripts/project_config.py Compute)"
mkdir -p "${LOGS}" "${OUTPUTS}"

# 3. Force prioritizing environment's libraries
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 4. Thread Clamping (match Numba threads to single-process SGE slots)
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_DYNAMIC=FALSE
export OMP_NUM_THREADS=1
export NUMBA_NUM_THREADS=${NSLOTS:-8}
export OPENBLAS_CORETYPE=Haswell

# 5. Define Specific Output Logs
LOG_FILE="${LOGS}/Tau_Compute.log"

echo "--- JOB STARTING AT $(date) ON HOST $HOSTNAME (TARGET=${JOINT_VOLTAGES:-${ACTIVE_VOLTAGE:-config_default}}) ---" > "$LOG_FILE"
echo "Target Logs: ${LOGS} | Target Outputs: ${OUTPUTS}" >> "$LOG_FILE"

# 6. Execute
python -u Loss/Scripts/Compute/tau_compute.py >> "$LOG_FILE" 2>&1

echo "--- JOB FINISHED AT $(date) ---" >> "$LOG_FILE"
