import os
import re
import shutil
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

try:
    import fcntl
except ImportError:
    fcntl = None

# Configure root and scripts folders
SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
CONFIG_TOML_PATH = SCRIPTS_DIR / "config.toml"

with open(CONFIG_TOML_PATH, "rb") as f:
    TOML_DATA = tomllib.load(f)

# Global variables controlling the active pipeline target with qsub -v override option
ACTIVE_MATERIAL = os.environ.get("ACTIVE_MATERIAL", TOML_DATA["active"]["material"])
ACTIVE_RES = os.environ.get("ACTIVE_RES", TOML_DATA["active"]["resonator"])
ACTIVE_SPATIAL_MODE = os.environ.get("ACTIVE_SPATIAL_MODE", TOML_DATA["active"]["spatial_mode"])

_hybrid_env = os.environ.get("HYBRID_VOLTAGES", "").strip()
_joint_env = os.environ.get("JOINT_VOLTAGES", "").strip()
if _hybrid_env:
    ACTIVE_VOLTAGE = (
        _hybrid_env
        if _hybrid_env.lower().startswith("hybrid")
        else f"Hybrid_{_hybrid_env}"
    )
elif _joint_env:
    ACTIVE_VOLTAGE = _joint_env
else:
    ACTIVE_VOLTAGE = os.environ.get("ACTIVE_VOLTAGE", TOML_DATA["active"]["voltage"])


def parse_pass_num(pass_num):
    """Normalizes 1, '1', or 'Pass_1' into an integer >= 1."""
    s = str(pass_num).strip().lower()
    if s.startswith("pass_"):
        s = s[5:]
    p = int(s)
    if p < 1:
        raise ValueError(f"pass_num must be >= 1, got {pass_num!r}")
    return p


ACTIVE_PASS = parse_pass_num(
    os.environ.get("ACTIVE_PASS", TOML_DATA["active"].get("pass", 1))
)


def parse_voltage_spec(volt):
    """
    Normalizes a single ('5V'), joint ('3V+5V', 'Joint_3V_5V', ['3V', '5V']),
    or hybrid ('Hybrid_3V_5V', 'Hybrid_3V+5V') voltage spec into:
        (is_joint, voltages_list, folder_tag, v_bias_or_None).

    In Hybrid mode (joint tau-TLS -> individual S-TLS), is_joint is True and
    folder_tag carries the 'Hybrid_' prefix (e.g., 'Hybrid_3V_5V').
    """
    is_hybrid = False
    if isinstance(volt, (list, tuple)):
        raw_parts = [str(v).strip() for v in volt if str(v).strip()]
    else:
        s = str(volt).strip()
        if s.lower().startswith("hybrid_"):
            is_hybrid = True
            s = s[7:]
        elif s.lower().startswith("hybrid:"):
            is_hybrid = True
            s = s[7:]
        elif s.lower().startswith("joint_"):
            s = s[6:]
        raw_parts = [p for p in re.split(r"[,+_\s]+", s) if p]

    # Normalize to canonical '3V', '5V', ... and sort numerically so '5V+3V' == '3V+5V'
    nums_and_tags = sorted(
        {
            (float(p.upper().replace("V", "")), f"{float(p.upper().replace('V', '')):g}V")
            for p in raw_parts
        },
        key=lambda x: x[0],
    )
    voltages = [tag for _, tag in nums_and_tags]
    if is_hybrid and len(voltages) < 2:
        raise ValueError(
            f"Hybrid route requires at least 2 voltages (e.g. 'Hybrid_3V_5V' or HYBRID_VOLTAGES=3V+5V); got {volt!r}."
        )

    is_joint = len(voltages) > 1
    if is_hybrid:
        folder_tag = "Hybrid_" + "_".join(voltages)
    elif is_joint:
        folder_tag = "Joint_" + "_".join(voltages)
    else:
        folder_tag = voltages[0]

    v_bias = None if is_joint else nums_and_tags[0][0]
    return is_joint, voltages, folder_tag, v_bias


# Hardware / Physics parameters tied to specific resonators
RESONATOR_SPECS = TOML_DATA["resonators"]


def update_config_cutoff(new_cutoff_hz, mat=ACTIVE_MATERIAL, res=ACTIVE_RES, volt=ACTIVE_VOLTAGE):
    """
    Updates nu_cut_hz for the specified (mat, res, volt) in-place inside config.toml
    without stripping comments or altering file formatting.
    """
    volt_str = f"{float(str(volt).upper().replace('V', '')):g}V"
    val_str = f"{float(new_cutoff_hz):.1f}"

    toml_text = CONFIG_TOML_PATH.read_text(encoding="utf-8")

    block_pattern = re.compile(
        rf"(\[resonators\.{re.escape(mat)}\.{re.escape(res)}\].*?)(?=\n\[|\Z)",  # type: ignore
        re.DOTALL,
    )
    match = block_pattern.search(toml_text)
    if not match:
        raise KeyError(f"Section [resonators.{mat}.{res}] not found in {CONFIG_TOML_PATH}")

    block = match.group(1)
    volt_pattern = re.compile(rf'("{re.escape(volt_str)}"\s*=\s*)([0-9.eE+-]+)')

    if "nu_cut_hz" in block and volt_pattern.search(block):
        new_block = volt_pattern.sub(rf"\g<1>{val_str}", block, count=1)
    elif "nu_cut_hz" in block:
        new_block = re.sub(
            r"(nu_cut_hz\s*=\s*\{[^}]*?)(\s*\})",
            rf'\1, "{volt_str}" = {val_str}\2',
            block,
            count=1,
        )
    else:
        new_block = block.rstrip() + f'\nnu_cut_hz = {{ "{volt_str}" = {val_str} }}\n'

    updated_text = toml_text[: match.start(1)] + new_block + toml_text[match.end(1) :]
    CONFIG_TOML_PATH.write_text(updated_text, encoding="utf-8")

    TOML_DATA["resonators"][mat][res].setdefault("nu_cut_hz", {})[volt_str] = round(float(new_cutoff_hz), 1)
    print(f"[CONFIG UPDATED] [resonators.{mat}.{res}] nu_cut_hz['{volt_str}'] = {val_str} Hz")


def get_paths(
    mat=ACTIVE_MATERIAL,
    res=ACTIVE_RES,
    volt=ACTIVE_VOLTAGE,
    spatial=ACTIVE_SPATIAL_MODE,
    pass_num=ACTIVE_PASS,
):
    """Dynamically builds all Data, Output, and Log paths for single, joint, or hybrid routes."""
    assert volt is not None
    is_joint, voltages, volt_tag, v_bias = parse_voltage_spec(volt)
    is_hybrid = volt_tag.startswith("Hybrid_")
    route_mode = "hybrid" if is_hybrid else ("joint" if is_joint else "single")
    p_num = parse_pass_num(pass_num)
    pass_tag = f"Pass_{p_num}"

    # 1. Base Paths (Data/Grids stay shared across passes; Hybrid reuses Joint/per-voltage grids)
    res_data_dir = ROOT_DIR / "Data" / mat / res  # type: ignore

    if is_hybrid:
        combo_dir = "_".join(voltages)  # e.g., "3V_5V"
        data_dir = res_data_dir / "Joint" / combo_dir
        out_base = ROOT_DIR / "Outputs" / mat / res / "Hybrid" / combo_dir  # type: ignore
        log_base = ROOT_DIR / "Logs" / mat / res / "Hybrid" / combo_dir  # type: ignore
        data_dir.mkdir(parents=True, exist_ok=True)
    elif is_joint:
        combo_dir = "_".join(voltages)  # e.g., "3V_5V"
        data_dir = res_data_dir / "Joint" / combo_dir
        out_base = ROOT_DIR / "Outputs" / mat / res / "Joint" / combo_dir  # type: ignore
        log_base = ROOT_DIR / "Logs" / mat / res / "Joint" / combo_dir  # type: ignore
        data_dir.mkdir(parents=True, exist_ok=True)
    else:
        data_dir = res_data_dir / volt_tag
        out_base = ROOT_DIR / "Outputs" / mat / res / volt_tag  # type: ignore
        log_base = ROOT_DIR / "Logs" / mat / res / volt_tag  # type: ignore

    # 2. Pass-Scoped Output & Log Paths
    comp_dir = out_base / pass_tag / "Compute"
    fit_dir = out_base / pass_tag / "Fit"
    log_comp_dir = log_base / pass_tag / "Compute"
    log_fit_dir = log_base / pass_tag / "Fit"
    log_grid_dir = log_base / "Grid"
    comparison_root = ROOT_DIR / "Outputs" / mat / res / "Comparisons"  # type: ignore
    comparison_dir = comparison_root / pass_tag

    for d in [comp_dir / "Plots", fit_dir / "Plots", log_comp_dir, log_fit_dir, log_grid_dir, comparison_dir]:
        d.mkdir(parents=True, exist_ok=True)

    res_spec = RESONATOR_SPECS[mat][res]

    # Cutoffs (applied per-voltage; multi-voltage fits load each voltage via get_paths(volt=v))
    nu_cut_map = res_spec.get("nu_cut_hz", {})
    nu_cut_val = float(nu_cut_map.get(volt_tag, float("inf"))) if not is_joint else float("inf")

    raw_sweep_cut = res_spec.get(
        "sweep_cut_VHz",
        TOML_DATA["tau"].get("sweep_cut_VHz", float("inf")),
    )
    if isinstance(raw_sweep_cut, dict):
        sweep_cut_val = float(raw_sweep_cut.get(volt_tag, float("inf"))) if not is_joint else float("inf")
    else:
        sweep_cut_val = float(raw_sweep_cut)

    tau_cfg = dict(TOML_DATA["tau"])
    tau_cfg["nu_cut"] = nu_cut_val
    tau_cfg["sweep_cut_VHz"] = sweep_cut_val

    # Resolve microscopic 3D swept-bath alpha_cross: env override > resonator spec > [solver] fallback
    _alpha_env = os.environ.get("TAU_ALPHA_CROSS", "").strip()
    if _alpha_env:
        alpha_cross_val = float(_alpha_env)
    elif "alpha_cross" in res_spec:
        alpha_cross_val = float(res_spec["alpha_cross"])
    else:
        alpha_cross_val = float(TOML_DATA["solver"].get("tau_alpha_cross", 0.0))

    return {
        "material": mat,
        "resonator": res,
        "spec": res_spec,
        "is_joint": is_joint,
        "is_hybrid": is_hybrid,
        "route_mode": route_mode,
        "voltages": voltages,
        "volt_tag": volt_tag,
        "V_bias": v_bias,
        "spatial_mode": spatial,
        "nu_cut": nu_cut_val,
        "sweep_cut_VHz": sweep_cut_val,
        "alpha_cross": alpha_cross_val,

        # Stage hyperparameter dictionaries
        "solver": TOML_DATA["solver"],
        "tau": tau_cfg,
        "tan_s0": dict(TOML_DATA["tan_s0"]),
        "s_tls": dict(TOML_DATA["s_tls"]),
        "analysis": dict(TOML_DATA["analysis"]),

        # Data & Grids
        "data_dir": data_dir,
        "raw_csv": None if is_joint else (data_dir / "resonator_data.csv"),
        "clean_csv": None if is_joint else (data_dir / "resonator_data_clean.csv"),
        "spatial_npz": res_data_dir / "hfss_spatial_data.npz",
        "tau_grid": None if is_joint else (data_dir / f"loss_grid_tau_{spatial}.npz"),
        "tau_grids": {v: res_data_dir / v / f"loss_grid_tau_{spatial}.npz" for v in voltages},
        "s_grid": data_dir / f"loss_grid_S_{spatial}.npz",
        "s_grids": {v: res_data_dir / v / f"loss_grid_S_{spatial}.npz" for v in voltages},

        # Computed Outputs & Chains
        "comp_dir": comp_dir,
        "fit_dir": fit_dir,
        "log_comp_dir": log_comp_dir,
        "log_fit_dir": log_fit_dir,
        "processed_csv": comp_dir / "processed_compute.csv",
        "processed_csvs": {
            v: (comp_dir / f"processed_compute_{v}.csv" if is_joint else comp_dir / "processed_compute.csv")
            for v in voltages
        },
        "final_csv": comp_dir / "final_results.csv",
        "final_csvs": {
            v: (comp_dir / f"final_results_{v}.csv" if is_joint else comp_dir / "final_results.csv")
            for v in voltages
        },

        "tau_backend": fit_dir / f"tau_fit_{spatial}.h5",
        "tau_chain": fit_dir / f"tau_fit_{spatial}.csv",
        "s_backend": fit_dir / f"S_fit_{spatial}.h5",
        "s_chain": fit_dir / f"S_fit_{spatial}.csv",
        "s_backends": {
            v: (fit_dir / f"S_fit_{spatial}_{v}.h5" if is_hybrid else fit_dir / f"S_fit_{spatial}.h5")
            for v in voltages
        },
        "s_chains": {
            v: (fit_dir / f"S_fit_{spatial}_{v}.csv" if is_hybrid else fit_dir / f"S_fit_{spatial}.csv")
            for v in voltages
        },

        "pass_num": p_num,
        "pass_tag": pass_tag,
        "log_grid_dir": log_grid_dir,
        "comparison_root": comparison_root,
        "comparison_dir": comparison_dir,
    }


PARAMS_DIR = SCRIPTS_DIR / "Params"

STAGE_ALIASES = {
    "tan_tau0_results": "tan_tau0",
    "tan_tau0": "tan_tau0",
    "tau_results": "tau",
    "tau": "tau",
    "tan_s0_results": "tan_s0",
    "tan_s0": "tan_s0",
    "s_tls_results": "s_tls",
    "s_tls": "s_tls",
}
PASS_SCOPED_STAGES = {"tau", "tan_s0", "s_tls"}
STAGE_ORDER = {"tan_tau0": 0, "tau": 1, "tan_s0": 2, "s_tls": 3}


def _normalize_stage(stage_prefix):
    key = str(stage_prefix).strip().lower()
    if key not in STAGE_ALIASES:
        raise ValueError(f"Unknown stage_prefix: {stage_prefix!r} (valid: {sorted(STAGE_ALIASES)})")
    return STAGE_ALIASES[key]


def _res_sort_key(res_name):
    m = re.search(r"(\d+(?:\.\d+)?)", str(res_name))
    return (float(m.group(1)) if m else float("inf"), str(res_name))


def _volt_sort_key(v_tag):
    """Matches Obsidian order: 3V -> 5V -> Joint_3V_5V -> Hybrid_3V_5V -> 10V."""
    s = str(v_tag)
    if s.startswith("Hybrid_"):
        route_rank = 2
    elif s.startswith("Joint_"):
        route_rank = 1
    else:
        route_rank = 0
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    max_v = max(nums) if nums else float("inf")
    return (max_v, route_rank, len(nums), s)


def _fmt_toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.6g}" if (v != 0.0 and (abs(v) < 1e-3 or abs(v) >= 1e5)) else f"{v:.4f}"
    return f'"{v}"'


def get_material_params_path(mat=ACTIVE_MATERIAL):
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    return PARAMS_DIR / f"{mat}.toml"


def _load_material_params(mat=ACTIVE_MATERIAL):
    p = get_material_params_path(mat)
    if not p.exists():
        return {}
    with open(p, "rb") as f:
        return tomllib.load(f)


def _render_material_toml(mat_name, mat_dict):
    lines = [
        f"# Fitted MCMC posterior medians for {mat_name}",
        "# Auto-organized: Resonator -> Voltage -> Pass -> Stage",
        "",
    ]
    for res in sorted(mat_dict.keys(), key=_res_sort_key):
        lines.append("# =============================================")
        lines.append(f"# {res}")
        lines.append("# =============================================")
        lines.append("")
        res_node = mat_dict[res]
        for v_tag in sorted(res_node.keys(), key=_volt_sort_key):
            lines.append(f"# ==================== {res} | {v_tag} ====================")
            v_node = res_node[v_tag]

            if "tan_tau0" in v_node and isinstance(v_node["tan_tau0"], dict):
                lines.append(f"[{res}.{v_tag}.tan_tau0]")
                for k, v in v_node["tan_tau0"].items():
                    lines.append(f"{k} = {_fmt_toml_value(v)}")
                lines.append("")

            pass_keys = sorted(
                [k for k in v_node.keys() if k.startswith("Pass_") and isinstance(v_node[k], dict)],
                key=lambda x: int(x.split("_")[1]),
            )
            for p_tag in pass_keys:
                p_node = v_node[p_tag]
                stages = [
                    st for st in sorted(p_node.keys(), key=lambda x: STAGE_ORDER.get(x, 99))
                    if isinstance(p_node[st], dict)
                ]
                if not stages:
                    continue

                p_label = p_tag.replace("_", " ")
                lines.append(f"# --- {p_label} ---")
                for st in stages:
                    lines.append(f"[{res}.{v_tag}.{p_tag}.{st}]")
                    for k, v in p_node[st].items():
                        lines.append(f"{k} = {_fmt_toml_value(v)}")
                    lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_fitted_stage_params(
    stage_prefix,
    params_dict,
    mat=ACTIVE_MATERIAL,
    res=ACTIVE_RES,
    volt=ACTIVE_VOLTAGE,
    pass_num=ACTIVE_PASS,
    toml_path=None,
    merge=False,
):
    """
    Atomically updates [<res>.<v_tag>.<Pass_p>.<stage>] (or [<res>.<v_tag>.tan_tau0])
    inside Loss/Scripts/Params/<mat>.toml in canonical Obsidian order.
    Set merge=True to update keys incrementally (e.g., saving 3V then 5V in Hybrid mode).
    """
    st = _normalize_stage(stage_prefix)
    _, _, v_tag, _ = parse_voltage_spec(volt)
    p_tag = f"Pass_{parse_pass_num(pass_num)}"

    mat_path = Path(toml_path) if toml_path is not None else get_material_params_path(mat)
    mat_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = mat_path.with_suffix(".toml.lock")

    clean_params = {}
    for k, v in params_dict.items():
        clean_k = re.sub(r"^log_10_GS_MHz", "log10_GS_MHz", str(k))
        clean_params[clean_k] = (
            float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
        )

    def _write_locked():
        if mat_path.exists():
            with open(mat_path, "rb") as f:
                data = tomllib.load(f)
        else:
            data = {}

        v_node = data.setdefault(res, {}).setdefault(v_tag, {})
        if st in PASS_SCOPED_STAGES:
            p_node = v_node.setdefault(p_tag, {})
            if merge and isinstance(p_node.get(st), dict):
                merged = dict(p_node[st])
                merged.update(clean_params)
                p_node[st] = merged
            else:
                p_node[st] = clean_params
            hdr = f"[{res}.{v_tag}.{p_tag}.{st}]"
        else:
            if merge and isinstance(v_node.get(st), dict):
                merged = dict(v_node[st])
                merged.update(clean_params)
                v_node[st] = merged
            else:
                v_node[st] = clean_params
            hdr = f"[{res}.{v_tag}.{st}]"

        rendered = _render_material_toml(mat, data)
        tmp_path = mat_path.with_name(f".{mat_path.stem}.{os.getpid()}.tmp")
        tmp_path.write_text(rendered, encoding="utf-8")
        os.replace(tmp_path, mat_path)
        print(f"[TOML SYNC] Updated {hdr} in {mat_path.name}")

    if fcntl is not None:
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                _write_locked()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    else:
        _write_locked()


def get_fitted_stage_params(
    stage_prefix,
    mat=ACTIVE_MATERIAL,
    res=ACTIVE_RES,
    volt=ACTIVE_VOLTAGE,
    pass_num=ACTIVE_PASS,
):
    """Retrieves stored stage parameters from Loss/Scripts/Params/<mat>.toml."""
    st = _normalize_stage(stage_prefix)
    _, _, v_tag, _ = parse_voltage_spec(volt)
    p_tag = f"Pass_{parse_pass_num(pass_num)}"

    mat_path = get_material_params_path(mat)
    data = _load_material_params(mat)
    v_node = data.get(res, {}).get(v_tag)
    if v_node is None:
        raise KeyError(f"Missing [{res}.{v_tag}] in {mat_path}")

    if st in PASS_SCOPED_STAGES:
        entry = v_node.get(p_tag, {}).get(st)
        if entry is None:
            raise KeyError(f"Missing [{res}.{v_tag}.{p_tag}.{st}] in {mat_path}")
    else:
        entry = v_node.get(st)
        if entry is None:
            raise KeyError(f"Missing [{res}.{v_tag}.{st}] in {mat_path}")

    return dict(entry)


def snapshot_config(target_dir, tag="run", mat=ACTIVE_MATERIAL):
    """Copies config.toml and the active material's Params/<mat>.toml into target_dir."""
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CONFIG_TOML_PATH, target / f"config_snapshot_{tag}.toml")
    mat_params = get_material_params_path(mat)
    if mat_params.exists():
        shutil.copy2(mat_params, target / f"{mat}_params_snapshot_{tag}.toml")


if __name__ == "__main__":
    # Called by bash scripts: eval "$(python Loss/Scripts/project_config.py Compute)"
    mode = sys.argv[1].strip().lower() if len(sys.argv) > 1 else "compute"
    cfg = get_paths()

    if mode in ("fit", "fits"):
        logs_path = cfg["log_fit_dir"]
        outs_path = cfg["fit_dir"]
    elif mode in ("grid", "grids"):
        logs_path = cfg["log_grid_dir"]
        outs_path = cfg["data_dir"]
    else:
        logs_path = cfg["log_comp_dir"]
        outs_path = cfg["comp_dir"]

    print(f'export LOGS="{logs_path}"')
    print(f'export OUTPUTS="{outs_path}"')
    print(f'export ROUTE_TAG="{cfg["volt_tag"]}"')
    print(f'export PASS_TAG="{cfg["pass_tag"]}"')
    print(f'export RES_TAG="{cfg["resonator"]}"')
    print(f'export RESOLVED_ALPHA_CROSS="{cfg["alpha_cross"]:.6g}"')
