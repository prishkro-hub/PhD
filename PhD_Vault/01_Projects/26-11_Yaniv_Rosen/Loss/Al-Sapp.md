
# Al-Sapp

## Summary & Key Observations
- **Sample / Dataset Path:** `PhD/Loss/Data/Al-Sapp/`
- **Params File:** `PhD/Loss/Scripts/Params/Al-Sapp.toml`
- **Global Notes:**
  - 

---

## Resonator 1 (6427 MHz)
- [x] Build & verify HFSS field histogram (`build_hfss_histogram.py`, `verify_hfss_fields.py`) #step/field ✅ 2026-12-24
- [x] Determine shared `sweep_cut_VHz` (`find_tau_cutoff.py`) #step/cutoff ✅ 2026-12-24

### 3V
#### 6427 | 3V — Pass 1
- [x] Clean dataset (`resonator_data_clean.csv`) #step/ingest #pass/1 ✅ 2026-12-24
- [x] Run slow-sweep `tan0_fit.sh` & sync (`analyze_tau0_fit.py`) #step/fit/tau0 #pass/1 ✅ 2026-12-24
- [x] Build `tau-TLS` loss grid (`tau_loss_grid.sh`) #step/grid/tau #pass/1 ✅ 2026-12-24
- [x] Run 4D `tau_fit.sh` & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 ✅ 2026-12-24
- [x] Run `tau_compute.sh` (exports `y_S`, `y_tau_mem`) #step/compute/tau #pass/1 ✅ 2026-12-24
- [x] Run `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 ✅ 2026-12-24
- [x] Build `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1 ✅ 2026-12-24
- [x] Run `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 ✅ 2026-12-24
- [x] Run `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 ✅ 2026-12-24

#### 6427 | 3V — Pass 2 (subtract_S)
- [x] Run 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 ✅ 2026-12-24
- [x] Run `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 ✅ 2026-12-24
- [x] Run `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 ✅ 2026-12-24
- [x] Run `S_fit.sh` (`ACTIVE_PASS=2`, auto-syncs Pass 2 `y_S`/`y_tau_mem`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 ✅ 2026-12-24
- [x] Run `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 ✅ 2026-12-24

#### 6427 | 3V — Pass 1 vs. Pass 2 Comparison
- [x] Run `compare_passes.py` & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare ✅ 2026-12-24
- [x] Log accepted 3V parameters & notes #step/log/compare ✅ 2026-12-24

### 5V
#### 6427 | 5V — Pass 1
- [x] Clean dataset (`resonator_data_clean.csv`) #step/ingest #pass/1 ✅ 2026-12-24
- [x] Run slow-sweep `tan0_fit.sh` & sync (`analyze_tau0_fit.py`) #step/fit/tau0 #pass/1 ✅ 2026-12-24
- [x] Build `tau-TLS` loss grid (`tau_loss_grid.sh`) #step/grid/tau #pass/1 ✅ 2026-12-24
- [x] Run 4D `tau_fit.sh` & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 ✅ 2026-12-24
- [x] Run `tau_compute.sh` (exports `y_S`, `y_tau_mem`) #step/compute/tau #pass/1 ✅ 2026-12-24
- [x] Run `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 ✅ 2026-12-24
- [x] Build `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1 ✅ 2026-12-24
- [x] Run `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 ✅ 2026-12-24
- [x] Run `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 ✅ 2026-12-24

#### 6427 | 5V — Pass 2 (subtract_S)
- [x] Run 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 ✅ 2026-12-24
- [x] Run `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 ✅ 2026-12-24
- [x] Run `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 ✅ 2026-12-24
- [x] Run `S_fit.sh` (`ACTIVE_PASS=2`, auto-syncs Pass 2 `y_S`/`y_tau_mem`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 ✅ 2026-12-24
- [x] Run `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 ✅ 2026-12-24

#### 6427 | 5V — Pass 1 vs. Pass 2 Comparison
- [x] Run `compare_passes.py` & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare ✅ 2026-12-24
- [x] Log accepted 5V parameters & notes #step/log/compare ✅ 2026-12-24

### Joint (3V + 5V)
#### 6427 | Joint 3V+5V — Pass 1
- [x] Run Joint 4D `tau_fit.sh` (`JOINT_VOLTAGES=3V+5V`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 #joint ✅ 2026-12-24
- [x] Run Joint `tau_compute.sh` (writes combined + per-voltage `processed_compute_{3V,5V}.csv`) #step/compute/tau #pass/1 #joint ✅ 2026-12-24
- [x] Run Joint `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 #joint ✅ 2026-12-24
- [x] Build Joint `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1 #joint ✅ 2026-12-24
- [x] Run Joint `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 #joint ✅ 2026-12-24
- [x] Run Joint `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 #joint ✅ 2026-12-24

#### 6427 | Joint 3V+5V — Pass 2 (subtract_S)
- [x] Run Joint 4D `tau_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 #joint ✅ 2026-12-24
- [x] Run Joint `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 #joint ✅ 2026-12-24
- [x] Run Joint `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 #joint ✅ 2026-12-24
- [x] Run Joint `S_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 #joint ✅ 2026-12-24
- [/] Run Joint `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 #joint

#### 6427 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [x] Run `compare_passes.py` (`JOINT_VOLTAGES=3V+5V`) & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare #joint ✅ 2026-12-24
- [x] Log accepted Joint parameters & notes #step/log/compare #joint ✅ 2026-12-24

### Hybrid (Joint $\tau$ $\to$ Individual $S$)
#### 6427 | Hybrid 3V+5V — Pass 1
- [x] Run Hybrid Joint 4D `tau_fit.sh` (`HYBRID_VOLTAGES=3V+5V`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `tau_compute.sh` (writes combined + per-voltage `processed_compute_{3V,5V}.csv`) #step/compute/tau #pass/1 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `tan_S0_fit.sh` (per-voltage) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `S_fit.sh` (individual 3V & 5V; reuses existing grids) & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 #hybrid ✅ 2026-12-24

#### 6427 | Hybrid 3V+5V — Pass 2 (subtract_S)
- [ ] Run Hybrid Joint 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts per-voltage Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 #hybrid
- [ ] Run Hybrid `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 #hybrid
- [ ] Run Hybrid `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 #hybrid
- [ ] Run Hybrid `S_fit.sh` (`ACTIVE_PASS=2`, individual 3V & 5V) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 #hybrid
- [ ] Run Hybrid `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 #hybrid

#### 6427 | Hybrid 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` (`HYBRID_VOLTAGES=3V+5V`) & audit `tau_fit`, `S_fit_3V`, `S_fit_5V`, and RMSE #step/validate/compare #hybrid
- [ ] Log accepted Hybrid parameters & notes #step/log/compare #hybrid

---

## Resonator 2 (6789 MHz)
- [x] Build & verify HFSS field histogram (`build_hfss_histogram.py`, `verify_hfss_fields.py`) #step/field ✅ 2026-12-24
- [x] Determine shared `sweep_cut_VHz` (`find_tau_cutoff.py`) #step/cutoff ✅ 2026-12-24

### 3V
#### 6789 | 3V — Pass 1
- [x] Clean dataset (`resonator_data_clean.csv`) #step/ingest #pass/1 ✅ 2026-12-24
- [x] Run slow-sweep `tan0_fit.sh` & sync (`analyze_tau0_fit.py`) #step/fit/tau0 #pass/1 ✅ 2026-12-24
- [x] Build `tau-TLS` loss grid (`tau_loss_grid.sh`) #step/grid/tau #pass/1 ✅ 2026-12-24
- [x] Run 4D `tau_fit.sh` & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 ✅ 2026-12-24
- [x] Run `tau_compute.sh` (exports `y_S`, `y_tau_mem`) #step/compute/tau #pass/1 ✅ 2026-12-24
- [x] Run `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 ✅ 2026-12-24
- [x] Build `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1 ✅ 2026-12-24
- [x] Run `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 ✅ 2026-12-24
- [x] Run `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 ✅ 2026-12-24

#### 6789 | 3V — Pass 2 (subtract_S)
- [x] Run 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 ✅ 2026-12-24
- [x] Run `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 ✅ 2026-12-24
- [x] Run `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 ✅ 2026-12-24
- [x] Run `S_fit.sh` (`ACTIVE_PASS=2`, auto-syncs Pass 2 `y_S`/`y_tau_mem`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 ✅ 2026-12-24
- [x] Run `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 ✅ 2026-12-24

#### 6789 | 3V — Pass 1 vs. Pass 2 Comparison
- [x] Run `compare_passes.py` & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare ✅ 2026-12-24
- [x] Log accepted 3V parameters & notes #step/log/compare ✅ 2026-12-24

### 5V
#### 6789 | 5V — Pass 1
- [x] Clean dataset (`resonator_data_clean.csv`) #step/ingest #pass/1 ✅ 2026-12-24
- [x] Run slow-sweep `tan0_fit.sh` & sync (`analyze_tau0_fit.py`) #step/fit/tau0 #pass/1 ✅ 2026-12-24
- [x] Build `tau-TLS` loss grid (`tau_loss_grid.sh`) #step/grid/tau #pass/1 ✅ 2026-12-24
- [x] Run 4D `tau_fit.sh` & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 ✅ 2026-12-24
- [x] Run `tau_compute.sh` (exports `y_S`, `y_tau_mem`) #step/compute/tau #pass/1 ✅ 2026-12-24
- [x] Run `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 ✅ 2026-12-24
- [x] Build `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1 ✅ 2026-12-24
- [x] Run `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 ✅ 2026-12-24
- [x] Run `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 ✅ 2026-12-24

#### 6789 | 5V — Pass 2 (subtract_S)
- [x] Run 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 ✅ 2026-12-24
- [x] Run `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 ✅ 2026-12-24
- [x] Run `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 ✅ 2026-12-24
- [x] Run `S_fit.sh` (`ACTIVE_PASS=2`, auto-syncs Pass 2 `y_S`/`y_tau_mem`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 ✅ 2026-12-24
- [x] Run `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 ✅ 2026-12-24

#### 6789 | 5V — Pass 1 vs. Pass 2 Comparison
- [x] Run `compare_passes.py` & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare ✅ 2026-12-24
- [x] Log accepted 5V parameters & notes #step/log/compare ✅ 2026-12-24

### Joint (3V + 5V)
#### 6789 | Joint 3V+5V — Pass 1
- [x] Run Joint 4D `tau_fit.sh` (`JOINT_VOLTAGES=3V+5V`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 #joint ✅ 2026-12-24
- [x] Run Joint `tau_compute.sh` (writes combined + per-voltage `processed_compute_{3V,5V}.csv`) #step/compute/tau #pass/1 #joint ✅ 2026-12-24
- [x] Run Joint `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 #joint ✅ 2026-12-24
- [x] Build Joint `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1 #joint ✅ 2026-12-24
- [x] Run Joint `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 #joint ✅ 2026-12-24
- [x] Run Joint `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 #joint ✅ 2026-12-24

#### 6789 | Joint 3V+5V — Pass 2 (subtract_S)
- [x] Run Joint 4D `tau_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 #joint ✅ 2026-12-24
- [x] Run Joint `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 #joint ✅ 2026-12-24
- [x] Run Joint `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 #joint ✅ 2026-12-24
- [x] Run Joint `S_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 #joint ✅ 2026-12-24
- [x] Run Joint `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 #joint ✅ 2026-12-24

#### 6789 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [x] Run `compare_passes.py` (`JOINT_VOLTAGES=3V+5V`) & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare #joint ✅ 2026-12-24
- [x] Log accepted Joint parameters & notes #step/log/compare #joint ✅ 2026-12-24

### Hybrid (Joint $\tau$ $\to$ Individual $S$)
#### 6789 | Hybrid 3V+5V — Pass 1
- [x] Run Hybrid Joint 4D `tau_fit.sh` (`HYBRID_VOLTAGES=3V+5V`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `tau_compute.sh` (writes combined + per-voltage `processed_compute_{3V,5V}.csv`) #step/compute/tau #pass/1 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `tan_S0_fit.sh` (per-voltage) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `S_fit.sh` (individual 3V & 5V; reuses existing grids) & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 #hybrid ✅ 2026-12-24

#### 6789 | Hybrid 3V+5V — Pass 2 (subtract_S)
- [x] Run Hybrid Joint 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts per-voltage Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 #hybrid ✅ 2026-12-24
- [x] Run Hybrid `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 #hybrid ✅ 2026-12-24
- [ ] Run Hybrid `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 #hybrid
- [ ] Run Hybrid `S_fit.sh` (`ACTIVE_PASS=2`, individual 3V & 5V) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 #hybrid
- [ ] Run Hybrid `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 #hybrid

#### 6789 | Hybrid 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` (`HYBRID_VOLTAGES=3V+5V`) & audit `tau_fit`, `S_fit_3V`, `S_fit_5V`, and RMSE #step/validate/compare #hybrid
- [ ] Log accepted Hybrid parameters & notes #step/log/compare #hybrid

---

## Resonator 3 (f3 MHz)
- [ ] Build & verify HFSS field histogram (`build_hfss_histogram.py`, `verify_hfss_fields.py`) #step/field
- [ ] Determine shared `sweep_cut_VHz` (`find_tau_cutoff.py`) #step/cutoff

### 3V
#### f3 | 3V — Pass 1
- [ ] Clean dataset (`resonator_data_clean.csv`) #step/ingest #pass/1
- [ ] Run slow-sweep `tan0_fit.sh` & sync (`analyze_tau0_fit.py`) #step/fit/tau0 #pass/1
- [ ] Build `tau-TLS` loss grid (`tau_loss_grid.sh`) #step/grid/tau #pass/1
- [ ] Run 4D `tau_fit.sh` & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1
- [ ] Run `tau_compute.sh` (exports `y_S`, `y_tau_mem`) #step/compute/tau #pass/1
- [ ] Run `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1
- [ ] Build `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1
- [ ] Run `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1
- [ ] Run `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1

#### f3 | 3V — Pass 2 (subtract_S)
- [ ] Run 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2
- [ ] Run `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2
- [ ] Run `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2
- [ ] Run `S_fit.sh` (`ACTIVE_PASS=2`, auto-syncs Pass 2 `y_S`/`y_tau_mem`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2
- [ ] Run `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2

#### f3 | 3V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare
- [ ] Log accepted 3V parameters & notes #step/log/compare

### 5V
#### f3 | 5V — Pass 1
- [ ] Clean dataset (`resonator_data_clean.csv`) #step/ingest #pass/1
- [ ] Run slow-sweep `tan0_fit.sh` & sync (`analyze_tau0_fit.py`) #step/fit/tau0 #pass/1
- [ ] Build `tau-TLS` loss grid (`tau_loss_grid.sh`) #step/grid/tau #pass/1
- [ ] Run 4D `tau_fit.sh` & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1
- [ ] Run `tau_compute.sh` (exports `y_S`, `y_tau_mem`) #step/compute/tau #pass/1
- [ ] Run `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1
- [ ] Build `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1
- [ ] Run `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1
- [ ] Run `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1

#### f3 | 5V — Pass 2 (subtract_S)
- [ ] Run 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2
- [ ] Run `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2
- [ ] Run `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2
- [ ] Run `S_fit.sh` (`ACTIVE_PASS=2`, auto-syncs Pass 2 `y_S`/`y_tau_mem`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2
- [ ] Run `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2

#### f3 | 5V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare
- [ ] Log accepted 5V parameters & notes #step/log/compare

### Joint (3V + 5V)
#### f3 | Joint 3V+5V — Pass 1
- [ ] Run Joint 4D `tau_fit.sh` (`JOINT_VOLTAGES=3V+5V`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 #joint
- [ ] Run Joint `tau_compute.sh` (writes combined + per-voltage `processed_compute_{3V,5V}.csv`) #step/compute/tau #pass/1 #joint
- [ ] Run Joint `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 #joint
- [ ] Build Joint `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1 #joint
- [ ] Run Joint `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 #joint
- [ ] Run Joint `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 #joint

#### f3 | Joint 3V+5V — Pass 2 (subtract_S)
- [ ] Run Joint 4D `tau_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 #joint
- [ ] Run Joint `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 #joint
- [ ] Run Joint `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 #joint
- [ ] Run Joint `S_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 #joint
- [ ] Run Joint `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 #joint

#### f3 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` (`JOINT_VOLTAGES=3V+5V`) & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare #joint
- [ ] Log accepted Joint parameters & notes #step/log/compare #joint

### Hybrid (Joint $\tau$ $\to$ Individual $S$)
#### f3 | Hybrid 3V+5V — Pass 1
- [ ] Run Hybrid Joint 4D `tau_fit.sh` (`HYBRID_VOLTAGES=3V+5V`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 #hybrid
- [ ] Run Hybrid `tau_compute.sh` (writes combined + per-voltage `processed_compute_{3V,5V}.csv`) #step/compute/tau #pass/1 #hybrid
- [ ] Run Hybrid `tan_S0_fit.sh` (per-voltage) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 #hybrid
- [ ] Run Hybrid `S_fit.sh` (individual 3V & 5V; reuses existing grids) & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 #hybrid
- [ ] Run Hybrid `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 #hybrid

#### f3 | Hybrid 3V+5V — Pass 2 (subtract_S)
- [ ] Run Hybrid Joint 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts per-voltage Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 #hybrid
- [ ] Run Hybrid `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 #hybrid
- [ ] Run Hybrid `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 #hybrid
- [ ] Run Hybrid `S_fit.sh` (`ACTIVE_PASS=2`, individual 3V & 5V) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 #hybrid
- [ ] Run Hybrid `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 #hybrid

#### f3 | Hybrid 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` (`HYBRID_VOLTAGES=3V+5V`) & audit `tau_fit`, `S_fit_3V`, `S_fit_5V`, and RMSE #step/validate/compare #hybrid
- [ ] Log accepted Hybrid parameters & notes #step/log/compare #hybrid

---

## Resonator 4 (f4 MHz)
- [ ] Build & verify HFSS field histogram (`build_hfss_histogram.py`, `verify_hfss_fields.py`) #step/field
- [ ] Determine shared `sweep_cut_VHz` (`find_tau_cutoff.py`) #step/cutoff

### 3V
#### f4 | 3V — Pass 1
- [ ] Clean dataset (`resonator_data_clean.csv`) #step/ingest #pass/1
- [ ] Run slow-sweep `tan0_fit.sh` & sync (`analyze_tau0_fit.py`) #step/fit/tau0 #pass/1
- [ ] Build `tau-TLS` loss grid (`tau_loss_grid.sh`) #step/grid/tau #pass/1
- [ ] Run 4D `tau_fit.sh` & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1
- [ ] Run `tau_compute.sh` (exports `y_S`, `y_tau_mem`) #step/compute/tau #pass/1
- [ ] Run `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1
- [ ] Build `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1
- [ ] Run `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1
- [ ] Run `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1

#### f4 | 3V — Pass 2 (subtract_S)
- [ ] Run 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2
- [ ] Run `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2
- [ ] Run `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2
- [ ] Run `S_fit.sh` (`ACTIVE_PASS=2`, auto-syncs Pass 2 `y_S`/`y_tau_mem`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2
- [ ] Run `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2

#### f4 | 3V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare
- [ ] Log accepted 3V parameters & notes #step/log/compare

### 5V
#### f4 | 5V — Pass 1
- [ ] Clean dataset (`resonator_data_clean.csv`) #step/ingest #pass/1
- [ ] Run slow-sweep `tan0_fit.sh` & sync (`analyze_tau0_fit.py`) #step/fit/tau0 #pass/1
- [ ] Build `tau-TLS` loss grid (`tau_loss_grid.sh`) #step/grid/tau #pass/1
- [ ] Run 4D `tau_fit.sh` & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1
- [ ] Run `tau_compute.sh` (exports `y_S`, `y_tau_mem`) #step/compute/tau #pass/1
- [ ] Run `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1
- [ ] Build `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1
- [ ] Run `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1
- [ ] Run `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1

#### f4 | 5V — Pass 2 (subtract_S)
- [ ] Run 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2
- [ ] Run `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2
- [ ] Run `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2
- [ ] Run `S_fit.sh` (`ACTIVE_PASS=2`, auto-syncs Pass 2 `y_S`/`y_tau_mem`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2
- [ ] Run `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2

#### f4 | 5V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare
- [ ] Log accepted 5V parameters & notes #step/log/compare

### Joint (3V + 5V)
#### f4 | Joint 3V+5V — Pass 1
- [ ] Run Joint 4D `tau_fit.sh` (`JOINT_VOLTAGES=3V+5V`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 #joint
- [ ] Run Joint `tau_compute.sh` (writes combined + per-voltage `processed_compute_{3V,5V}.csv`) #step/compute/tau #pass/1 #joint
- [ ] Run Joint `tan_S0_fit.sh` & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 #joint
- [ ] Build Joint `S-TLS` loss grid (`S_loss_grid.sh`) #step/grid/s #pass/1 #joint
- [ ] Run Joint `S_fit.sh` & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 #joint
- [ ] Run Joint `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 #joint

#### f4 | Joint 3V+5V — Pass 2 (subtract_S)
- [ ] Run Joint 4D `tau_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 #joint
- [ ] Run Joint `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 #joint
- [ ] Run Joint `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 #joint
- [ ] Run Joint `S_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 #joint
- [ ] Run Joint `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 #joint

#### f4 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` (`JOINT_VOLTAGES=3V+5V`) & audit $\Delta \ln P$, $|\Delta/\sigma|$, and RMSE #step/validate/compare #joint
- [ ] Log accepted Joint parameters & notes #step/log/compare #joint

### Hybrid (Joint $\tau$ $\to$ Individual $S$)
#### f4 | Hybrid 3V+5V — Pass 1
- [ ] Run Hybrid Joint 4D `tau_fit.sh` (`HYBRID_VOLTAGES=3V+5V`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/1 #hybrid
- [ ] Run Hybrid `tau_compute.sh` (writes combined + per-voltage `processed_compute_{3V,5V}.csv`) #step/compute/tau #pass/1 #hybrid
- [ ] Run Hybrid `tan_S0_fit.sh` (per-voltage) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/1 #hybrid
- [ ] Run Hybrid `S_fit.sh` (individual 3V & 5V; reuses existing grids) & sync (`analyze_s_fit.py`) #step/fit/s #pass/1 #hybrid
- [ ] Run Hybrid `S_compute.sh` & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/1 #hybrid

#### f4 | Hybrid 3V+5V — Pass 2 (subtract_S)
- [ ] Run Hybrid Joint 4D `tau_fit.sh` (`ACTIVE_PASS=2`, auto-subtracts per-voltage Pass 1 `y_S`) & sync (`analyze_tau_fit.py`) #step/fit/tau #pass/2 #hybrid
- [ ] Run Hybrid `tau_compute.sh` (`ACTIVE_PASS=2`) #step/compute/tau #pass/2 #hybrid
- [ ] Run Hybrid `tan_S0_fit.sh` (`ACTIVE_PASS=2`) & sync (`analyze_tan_s0_fit.py`) #step/fit/s0 #pass/2 #hybrid
- [ ] Run Hybrid `S_fit.sh` (`ACTIVE_PASS=2`, individual 3V & 5V) & sync (`analyze_s_fit.py`) #step/fit/s #pass/2 #hybrid
- [ ] Run Hybrid `S_compute.sh` (`ACTIVE_PASS=2`) & verify plots (`plot_pipeline.py --mode fit`) #step/compute/s #pass/2 #hybrid

#### f4 | Hybrid 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Run `compare_passes.py` (`HYBRID_VOLTAGES=3V+5V`) & audit `tau_fit`, `S_fit_3V`, `S_fit_5V`, and RMSE #step/validate/compare #hybrid
- [ ] Log accepted Hybrid parameters & notes #step/log/compare #hybrid