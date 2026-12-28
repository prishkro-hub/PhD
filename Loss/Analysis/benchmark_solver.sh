#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N Bloch_Bench
#$ -q smoshe.q
#$ -pe shared 8
#$ -l h_vmem=16G
#$ -o /dev/null
#$ -e /dev/null

# 1. Initialize Conda
source ~/.bashrc
conda activate freq_shift_env

# 2. Fetch & setup Logs/Outputs from config (per-voltage ACTIVE_VOLTAGE=3V or 5V)
eval "$(python Loss/Scripts/project_config.py Compute)"
mkdir -p "${LOGS}" "${OUTPUTS}"

# 3. Force prioritizing environment's libraries
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 4. Thread Clamping (Single-process Numba across all 8 SGE slots)
export NUMBA_NUM_THREADS=${NSLOTS:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_DYNAMIC=FALSE
export OMP_NUM_THREADS=1
export OPENBLAS_CORETYPE=Haswell

# 5. Define Specific Output Log (separate log file when OUTER_ONLY=1)
LOG_SUFFIX=""
if [ "${OUTER_ONLY:-0}" = "1" ]; then
    LOG_SUFFIX="_outer"
fi
LOG_FILE="${LOGS}/Bloch_Benchmark${LOG_SUFFIX}.log"

echo "--- JOB STARTING AT $(date) ON HOST $HOSTNAME (TARGET=${ROUTE_TAG} | ${PASS_TAG} | PARAMS_FROM=${PARAMS_FROM:-self} | OUTER_ONLY=${OUTER_ONLY:-0} | THREADS=$NUMBA_NUM_THREADS) ---" > "$LOG_FILE"
echo "Target Logs: ${LOGS} | Target Outputs: ${OUTPUTS}" >> "$LOG_FILE"

# 6. Execute (forwards PARAMS_FROM, GAMMA_ENV_MHZ, OUTER_ONLY=1 + any CLI flags)
#    Tip for qsub -v: use '+' to pass multiple gamma_env values safely, e.g. GAMMA_ENV_MHZ=0.0+0.15+0.30
EXTRA_ARGS=()
if [ -n "${PARAMS_FROM:-}" ]; then
    EXTRA_ARGS+=(--params-from "${PARAMS_FROM}")
fi
if [ -n "${GAMMA_ENV_MHZ:-}" ]; then
    EXTRA_ARGS+=(--gamma-env "${GAMMA_ENV_MHZ}")
fi
if [ "${OUTER_ONLY:-0}" = "1" ]; then
    EXTRA_ARGS+=(--outer-only)
fi

python -u Loss/Analysis/benchmark_solver.py "${EXTRA_ARGS[@]}" "$@" >> "$LOG_FILE" 2>&1

echo "--- JOB FINISHED AT $(date) ---" >> "$LOG_FILE"
