import sys
import time
from pathlib import Path

import emcee
import numpy as np
import pandas as pd
from schwimmbad import MPIPool
from scipy.special import exp1

# =====================================
# 1. DIRECTORY & CONFIGURATION
# =====================================
# Inject the root 'Scripts' directory into Python's path and import the config
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_config import get_paths, snapshot_config

# Fetch paths for the currently active route
cfg = get_paths()
IS_JOINT = cfg["is_joint"]
TARGET_VOLTAGES = cfg["voltages"]
DATA_DIR = cfg["data_dir"]
COMP_DIR = cfg["comp_dir"]
FIT_DIR = cfg["fit_dir"]

# --- S-regime parameters
s0_cfg = cfg["tan_s0"]
MIN_PWR = s0_cfg["pwr_min"]
MAX_PWR = s0_cfg["pwr_max"]

# --- MCMC Hyperparameters ---
N_DIM = 4
N_WALKERS = s0_cfg["n_walkers"]
N_STEPS = s0_cfg["n_steps"]
N_BATCH = s0_cfg["n_batch"]

# =====================================
# 2. INTRINSIC LOSS MODEL
# =====================================
def calc_model(Eb_array, A, B, C, D):
    ratio = D / Eb_array
    u0 = ratio
    u1 = ratio * np.exp(2 * C)

    integral_val = 0.5 * (exp1(u0) - exp1(u1))

    result = A * np.exp(B * integral_val)
    return result

def log_probability(theta, data_Eb, data_loss, sigma_arr):
    logA, B, C, logD = theta
    A = 10**logA
    D = 10**logD
    
    # Boundary constraints
    if not (-10.0 < logA < -4.0 and 0.0 < B < 5.0 and 0.0 < C < 12.0 and 5.0 < logD < 11.0):
        return -np.inf
        
    # 1. Full model numpy array
    model = calc_model(data_Eb, A, B, C, D)
    if not np.all(np.isfinite(model)):
        return -np.inf
    
    chi2 = np.sum(((data_loss - model) / sigma_arr) ** 2)
    if np.isnan(chi2) or not np.isfinite(chi2):
        return -np.inf

    # Soft Gaussian on C ~ 5.5 +/- 1.0 since C > 7 plateaus
    log_prior_C = -0.5 * ((C - 5.5) / 1.0) ** 2

    return -0.5 * chi2 + log_prior_C

# =====================================
# 3. LOAD AND FILTER DATA
# =====================================
def load_data(filepath):
    df = pd.read_csv(filepath)
    sub = df[(df["power"] >= MIN_PWR) & (df["power"] <= MAX_PWR)].copy()
    if sub.empty:
        raise ValueError(f"No points in power range [{MIN_PWR}, {MAX_PWR}] dBm in {filepath}")

    group_cols = ["voltage", "bias_frequency"] if "voltage" in sub.columns else ["bias_frequency"]

    # 1. Empirical per-frequency noise baseline
    freq_stds = sub.groupby(group_cols)["y_S"].std().dropna()
    sigma_floor = max(float(np.median(freq_stds)), s0_cfg["sigma_min_floor"])

    # 2. Per-frequency band mean to scale fractional uncertainty
    freq_means = sub.groupby(group_cols)["y_S"].transform("mean")
    f_rel = s0_cfg["f_rel"]    # Equal 5% weight across ESSC slope

    # 3. Hybrid quardature sigma
    sub["sigma"] = np.sqrt(sigma_floor**2 + (f_rel * np.maximum(freq_means, 0.0))**2)

    dE_dt_val = sub["dE_dt"].values.astype(np.float64)
    loss_data_val = sub["y_S"].values.astype(np.float64)
    sigma_val = sub["sigma"].values.astype(np.float64)

    return dE_dt_val, loss_data_val, sigma_val

# =====================================
# 4. MCMC EXECUTION
# =====================================
def run_single_tan_s0_fit(pool, input_csv, backend_path, csv_path, tag_label):
    print(f"\n--- STARTING TAN_S0 FIT [{tag_label}] ({input_csv.name}) ---", flush=True)

    backend = emcee.backends.HDFBackend(str(backend_path))
    backend.reset(N_WALKERS, N_DIM)

    dE_dt, loss_data, sigma_data = load_data(input_csv)

    p0_center = np.array([-6.5, 0.88, 5.5, 7.2])
    jitter = np.array([0.25, 0.1, 0.1, 0.25])

    max_attempts = 10000
    p0, t_init = [], time.time()

    for w in range(N_WALKERS):
        for _ in range(max_attempts):
            guess = p0_center + jitter * np.random.randn(N_DIM)
            if np.isfinite(log_probability(guess, dE_dt, loss_data, sigma_data)):
                p0.append(guess)
                break
        else:
            raise RuntimeError(f"[{tag_label}] Failed to initialize walker {w} after {max_attempts} attempts.")

    print(f"[{tag_label}] Initialized {N_WALKERS} walkers in {time.time() - t_init:.2e} s (N={len(loss_data)})", flush=True)

    sampler = emcee.EnsembleSampler(
        N_WALKERS, N_DIM, log_probability,
        args=(dE_dt, loss_data, sigma_data),
        moves=[
            (emcee.moves.StretchMove(a=3.0), 0.7),
            (emcee.moves.DEMove(), 0.2),
            (emcee.moves.DESnookerMove(), 0.1),
        ],
        pool=pool,
        backend=backend,
    )

    state, start_time = p0, time.time()
    prev_accepted = np.zeros(N_WALKERS)

    for batch_start in range(0, N_STEPS, N_BATCH):
        state, prob, rstate = sampler.run_mcmc(  # noqa: RUF059
            state, N_BATCH, progress=False, skip_initial_state_check=(batch_start > 0)
        ) # type: ignore
        current_accepted = sampler.backend.accepted
        rolling_acc = np.mean(current_accepted - prev_accepted) / N_BATCH
        prev_accepted = current_accepted.copy()

        print(
            f"[{tag_label}] {batch_start + N_BATCH}/{N_STEPS} steps | "
            f"Rolling Acc: {rolling_acc:.3f} | "
            f"Cumulative Acc: {np.mean(sampler.acceptance_fraction):.3f} | "
            f"Time: {time.time() - start_time:.2f} sec",
            flush=True,
        )

    burnin = N_STEPS // 4
    flat_chain = sampler.get_chain(discard=burnin, flat=True)
    flat_probs = sampler.get_log_prob(discard=burnin, flat=True)

    pd.DataFrame({
        "logA": flat_chain[:, 0], # type: ignore
        "B": flat_chain[:, 1], # type: ignore
        "C": flat_chain[:, 2], # type: ignore
        "logD": flat_chain[:, 3], # type: ignore
        "log_prob": flat_probs,
    }).dropna().to_csv(csv_path, index=False)
    print(f"--- [{tag_label}] SAVED TO {csv_path} ---", flush=True)

if __name__ == "__main__":
    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)

        snapshot_config(FIT_DIR, tag="tan_S0_fit")

        if IS_JOINT:
            for v_str in TARGET_VOLTAGES:
                run_single_tan_s0_fit(
                    pool,
                    input_csv=COMP_DIR / f"processed_compute_{v_str}.csv",
                    backend_path=FIT_DIR / f"tan_s0_fit_{v_str}.h5",
                    csv_path=FIT_DIR / f"tan_s0_fit_{v_str}.csv",
                    tag_label=v_str,
                )
        else:
            run_single_tan_s0_fit(
                pool,
                input_csv=cfg["processed_csv"],
                backend_path=FIT_DIR / "tan_s0_fit.h5",
                csv_path=FIT_DIR / "tan_s0_fit.csv",
                tag_label=TARGET_VOLTAGES[0]
            )
