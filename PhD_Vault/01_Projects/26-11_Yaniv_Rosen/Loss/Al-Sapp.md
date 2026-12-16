---
process: Loss Tangent
material: '"Al-Sapp"'
"status:": active
---
# Al-Sapp
## Summary & Key Observations
- **Sample / Dataset Path:** 'PhD/Loss/Al-Sapp/Data/'
- **Global Notes:** S-TLS dipole moment is unphysically large (~10^3 D instead of ~10^2 D), attempting to clean the data and anchor the fit.

---
## Resonator 1 (6789 MHz)
- [x] Build field histogram #step/field ✅ 2026-12-02
### Voltage 1 (3V)
- [x] Clean dataset #step/ingest ✅ 2026-12-02
- [x] Approximate tau-S cut-off frequency #step/cutoff ✅ 2026-12-02
- [/] Build tau-TLS loss grid #step/grid/tau
- [x] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau ✅ 2026-12-08
- [x] Compute tau and S losses #step/compute/tau ✅ 2026-12-09
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log
### Voltage 2 (5V)
- [x] Clean dataset #step/ingest ✅ 2026-12-02
- [x] Approximate tau-S cut-off frequency #step/cutoff ✅ 2026-12-02
- [x] Build tau-TLS loss grid #step/grid/tau ✅ 2026-12-03
- [x] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau ✅ 2026-12-08
- [x] Compute tau and S losses #step/compute/tau ✅ 2026-12-08
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log
### Voltage 3 (10V)
- [ ] Clean dataset #step/ingest
- [ ] Approximate tau-S cut-off frequency #step/cutoff
- [ ] Build tau-TLS loss grid #step/grid/tau
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log

---
## Resonator 2 (6427 MHz)
- [x] Build field histogram #step/field ✅ 2026-12-07
### Voltage 1 (3V)
- [x] Clean dataset #step/ingest ✅ 2026-12-08
- [x] Approximate tau-S cut-off frequency #step/cutoff ✅ 2026-12-08
- [x] Build tau-TLS loss grid #step/grid/tau ✅ 2026-12-09
- [x] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau ✅ 2026-12-09
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log
### Voltage 2 (5V)
- [x] Clean dataset #step/ingest ✅ 2026-12-07
- [x] Approximate tau-S cut-off frequency #step/cutoff ✅ 2026-12-07
- [/] Build tau-TLS loss grid #step/grid/tau
- [x] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau ✅ 2026-12-09
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log
### Voltage 3 (10V)
- [ ] Clean dataset #step/ingest
- [ ] Approximate tau-S cut-off frequency #step/cutoff
- [ ] Build tau-TLS loss grid #step/grid/tau
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log

---
## Resonator 3 (f3 MHz)
- [ ] Build field histogram #step/field
### Voltage 1 (3V)
- [ ] Clean dataset #step/ingest
- [ ] Approximate tau-S cut-off frequency #step/cutoff
- [ ] Build tau-TLS loss grid #step/grid/tau
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log
### Voltage 2 (5V)
- [ ] Clean dataset #step/ingest
- [ ] Approximate tau-S cut-off frequency #step/cutoff
- [ ] Build tau-TLS loss grid #step/grid/tau
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log
### Voltage 3 (10V)
- [ ] Clean dataset #step/ingest
- [ ] Approximate tau-S cut-off frequency #step/cutoff
- [ ] Build tau-TLS loss grid #step/grid/tau
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log

---
## Resonator 4 (f4 MHz)
- [ ] Build field histogram #step/field
### Voltage 1 (3V)
- [ ] Clean dataset #step/ingest
- [ ] Approximate tau-S cut-off frequency #step/cutoff
- [ ] Build tau-TLS loss grid #step/tau_grid
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/tau_fit
- [ ] Compute tau and S losses #step/tau_compute
- [ ] Run tan(S_0) fit #step/S0_fit
- [ ] Build wider S-TLS grid #step/S_grid
- [ ] Run S-TLS fit #step/S_fit
- [ ] Compute total loss and fit RMSE #step
### Voltage 2 (5V)
- [ ] Clean dataset #step/ingest
- [ ] Approximate tau-S cut-off frequency #step/cutoff
- [ ] Build tau-TLS loss grid #step/grid/tau
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log
### Voltage 3 (10V)
- [ ] Clean dataset #step/ingest
- [ ] Approximate tau-S cut-off frequency #step/cutoff
- [ ] Build tau-TLS loss grid #step/grid/tau
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau
- [ ] Compute tau and S losses #step/compute/tau
- [ ] Run tan(S_0) fit #step/fit/s0
- [ ] Build wider S-TLS grid #step/grid/s
- [ ] Run S-TLS fit #step/fit/s
- [ ] Compute total loss and fit RMSE #step/validate
- [ ] Log final parameters for comparison #step/log