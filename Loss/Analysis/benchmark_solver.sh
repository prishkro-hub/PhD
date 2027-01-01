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

# 5. Determine scaling-law & log-file suffix (matches benchmark_solver.py naming)
HAS_SCALING=0
if [ -n "${ENV_MODELS:-}" ] && [ "${ENV_MODELS}" != "const" ]; then
    HAS_SCALING=1
    # Swept-bath models are physically outer-excursion (E > E0); default OUTER_ONLY=1 unless explicitly 0
    if [ -z "${OUTER_ONLY+x}" ]; then
        OUTER_ONLY=1
    fi
fi

LOG_SUFFIX=""
if [ -n "${BENCH_TAG:-}" ]; then
    LOG_SUFFIX="_${BENCH_TAG}"
elif [ -n "${ALPHA_CROSS:-}" ]; then
    LOG_SUFFIX="_micro3d"
elif [ "${HAS_SCALING}" = "1" ]; then
    if [ "${OUTER_ONLY:-0}" = "1" ]; then
        LOG_SUFFIX="_scaling_outer"
    else
        LOG_SUFFIX="_scaling"
    fi
elif [ "${OUTER_ONLY:-0}" = "1" ]; then
    LOG_SUFFIX="_outer"
fi
LOG_FILE="${LOGS}/Bloch_Benchmark${LOG_SUFFIX}.log"

echo "--- JOB STARTING AT $(date) ON HOST $HOSTNAME (TARGET=${ROUTE_TAG} | ${PASS_TAG} | PARAMS_FROM=${PARAMS_FROM:-self} | ENV_MODELS=${ENV_MODELS:-const} | GAMMA_ENV_MHZ=${GAMMA_ENV_MHZ:-default} | NU_REF_KHZ=${NU_REF_KHZ:-432.876} | OUTER_ONLY=${OUTER_ONLY:-0} | REUSE_BASELINES=${REUSE_BASELINES:-0} | THREADS=$NUMBA_NUM_THREADS) ---" > "$LOG_FILE"
echo "Target Logs: ${LOGS} | Target Outputs: ${OUTPUTS}" >> "$LOG_FILE"

# 6. Execute (forwards env vars + any trailing CLI flags)
#    Tip for qsub -v: use '+' to pass multiple values safely, e.g.:
#      qsub -v ACTIVE_VOLTAGE=3V,PARAMS_FROM=Joint_3V_5V,ENV_MODELS=const+swept3d+swept2d,GAMMA_ENV_MHZ=0.0+0.20,OUTER_ONLY=1,REUSE_BASELINES=1,SKIP_CLAMP=1 Loss/Analysis/benchmark_solver.sh
EXTRA_ARGS=()
if [ -n "${PARAMS_FROM:-}" ]; then
    EXTRA_ARGS+=(--params-from "${PARAMS_FROM}")
fi
if [ -n "${GAMMA_ENV_MHZ:-}" ]; then
    EXTRA_ARGS+=(--gamma-env "${GAMMA_ENV_MHZ}")
fi
if [ -n "${ENV_MODELS:-}" ]; then
    EXTRA_ARGS+=(--env-models "${ENV_MODELS}")
fi
if [ -n "${NU_REF_KHZ:-}" ]; then
    EXTRA_ARGS+=(--nu-ref-khz "${NU_REF_KHZ}")
fi
if [ "${NO_GAP_MOD:-0}" = "1" ]; then
    EXTRA_ARGS+=(--no-gap-mod)
fi
if [ "${OUTER_ONLY:-0}" = "1" ]; then
    EXTRA_ARGS+=(--outer-only)
fi
if [ "${SKIP_CLAMP:-0}" = "1" ]; then
    EXTRA_ARGS+=(--skip-clamp)
fi
if [ "${REUSE_BASELINES:-0}" = "1" ]; then
    EXTRA_ARGS+=(--reuse-baselines)
fi
if [ -n "${ALPHA_CROSS:-}" ]; then
    EXTRA_ARGS+=(--alpha-cross "${ALPHA_CROSS}")
fi
if [ -n "${TAN_S0_MAX_PPM:-}" ]; then
    EXTRA_ARGS+=(--tan-s0-max-ppm "${TAN_S0_MAX_PPM}")
fi
if [ -n "${BENCH_TAG:-}" ]; then
    EXTRA_ARGS+=(--tag "${BENCH_TAG}")
fi

python -u Loss/Analysis/benchmark_solver.py "${EXTRA_ARGS[@]}" "$@" >> "$LOG_FILE" 2>&1

echo "--- JOB FINISHED AT $(date) ---" >> "$LOG_FILE"
