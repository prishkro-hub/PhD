---
process: Loss Tangent
material: Al-Sapp
"status:": active
---
# Al-Sapp
## Summary & Key Observations
- **Sample / Dataset Path:** 'PhD/Loss/Al-Sapp/Data/'
- **Global Notes:** S-TLS dipole moment is unphysically large (~10^3 D instead of ~10^2 D), attempting to clean the data and anchor the fit.

---
## Resonator 1 (6427 MHz)
- [x] Build field histogram #step/field ✅ 2026-12-23

### 3V
#### 6427 | 3V — Pass 1
- [x] Clean dataset #step/ingest #pass/1 ✅ 2026-12-22
- [x] Approximate tau-S cut-off frequency #step/cutoff #pass/1 ✅ 2026-12-22
- [x] Build tau-TLS loss grid #step/grid/tau #pass/1 ✅ 2026-12-22
- [x] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 ✅ 2026-12-22
- [x] Compute tau and S losses #step/compute/tau #pass/1 ✅ 2026-12-22
- [x] Run tan(S_0) fit #step/fit/s0 #pass/1 ✅ 2026-12-22
- [x] Build wider S-TLS grid #step/grid/s #pass/1 ✅ 2026-12-23
- [x] Run S-TLS fit #step/fit/s #pass/1 ✅ 2026-12-23
- [x] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1 ✅ 2026-12-23
- [x] Log Pass 1 parameters and stage log_probs #step/log #pass/1 ✅ 2026-12-23

#### 6427 | 3V — Pass 2
- [x] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2 ✅ 2026-12-23
- [x] Compute new tau and S losses #step/compute/tau #pass/2 ✅ 2026-12-23
- [x] Run tan(S_0) fit #step/fit/s0 #pass/2 ✅ 2026-12-23
- [x] Run S-TLS fit on updated grid #step/fit/s #pass/2 ✅ 2026-12-23
- [x] Run `S_compute` with Pass 2 params #step/compute/s #pass/2 ✅ 2026-12-23
- [x] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2 ✅ 2026-12-23
- [x] Log Pass 2 parameters and stage log_probs #step/log #pass/2 ✅ 2026-12-23

#### 6427 | 3V — Pass 1 vs. Pass 2 Comparison
- [x] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare ✅ 2026-12-23
- [x] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare ✅ 2026-12-23

---

### 5V
#### 6427 | 5V — Pass 1
- [x] Clean dataset #step/ingest #pass/1 ✅ 2026-12-22
- [x] Approximate tau-S cut-off frequency #step/cutoff #pass/1 ✅ 2026-12-22
- [x] Build tau-TLS loss grid #step/grid/tau #pass/1 ✅ 2026-12-22
- [x] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 ✅ 2026-12-22
- [x] Compute tau and S losses #step/compute/tau #pass/1 ✅ 2026-12-22
- [x] Run tan(S_0) fit #step/fit/s0 #pass/1 ✅ 2026-12-22
- [x] Build wider S-TLS grid #step/grid/s #pass/1 ✅ 2026-12-23
- [x] Run S-TLS fit #step/fit/s #pass/1 ✅ 2026-12-23
- [x] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1 ✅ 2026-12-23
- [x] Log Pass 1 parameters and stage log_probs #step/log #pass/1 ✅ 2026-12-23

#### 6427 | 5V — Pass 2
- [x] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2 ✅ 2026-12-23
- [x] Compute new tau and S losses #step/compute/tau #pass/2 ✅ 2026-12-23
- [x] Run tan(S_0) fit #step/fit/s0 #pass/2 ✅ 2026-12-23
- [x] Run S-TLS fit on updated grid #step/fit/s #pass/2 ✅ 2026-12-23
- [x] Run `S_compute` with Pass 2 params #step/compute/s #pass/2 ✅ 2026-12-23
- [x] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2 ✅ 2026-12-23
- [x] Log Pass 2 parameters and stage log_probs #step/log #pass/2 ✅ 2026-12-23

#### 6427 | 5V — Pass 1 vs. Pass 2 Comparison
- [x] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare ✅ 2026-12-23
- [x] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare ✅ 2026-12-23

---

### Joint (3V + 5V)
#### 6427 | Joint 3V+5V — Pass 1
- [x] Verify cleaned 3V & 5V datasets and cut-off frequencies #step/cutoff #pass/1 #joint ✅ 2026-12-22
- [x] Build/verify tau-TLS loss grids for joint run #step/grid/tau #pass/1 #joint ✅ 2026-12-22
- [x] Run joint 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 #joint ✅ 2026-12-22
- [x] Compute joint tau and S losses #step/compute/tau #pass/1 #joint ✅ 2026-12-22
- [x] Run joint tan(S_0) fit #step/fit/s0 #pass/1 #joint ✅ 2026-12-22
- [x] Build wider S-TLS grid #step/grid/s #pass/1 #joint ✅ 2026-12-23
- [x] Run joint S-TLS fit #step/fit/s #pass/1 #joint ✅ 2026-12-23
- [x] Compute Pass 1 joint total loss and fit RMSE #step/validate #pass/1 #joint ✅ 2026-12-23
- [x] Log Pass 1 joint parameters and stage log_probs #step/log #pass/1 #joint ✅ 2026-12-23

#### 6427 | Joint 3V+5V — Pass 2
- [x] Run joint 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2 #joint ✅ 2026-12-23
- [x] Compute new joint tau and S losses #step/compute/tau #pass/2 #joint ✅ 2026-12-23
- [x] Run joint tan(S_0) fit #step/fit/s0 #pass/2 #joint ✅ 2026-12-23
- [x] Run joint S-TLS fit on updated grid #step/fit/s #pass/2 #joint ✅ 2026-12-23
- [x] Run `S_compute` with Pass 2 joint params #step/compute/s #pass/2 #joint ✅ 2026-12-23
- [x] Compute Pass 2 joint total loss and fit RMSE #step/validate #pass/2 #joint ✅ 2026-12-23
- [x] Log Pass 2 joint parameters and stage log_probs #step/log #pass/2 #joint ✅ 2026-12-23

#### 6427 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [x] Compare Pass 2 vs. Pass 1 joint `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare #joint ✅ 2026-12-23
- [x] Compare Pass 2 vs. Pass 1 joint RMSE and log accepted global parameters #step/log/compare #joint ✅ 2026-12-23

---

### 10V (When Clean)
#### 6427 | 10V — Pass 1
- [-] Clean dataset #step/ingest #pass/1
- [-] Approximate tau-S cut-off frequency #step/cutoff #pass/1
- [-] Build tau-TLS loss grid #step/grid/tau #pass/1
- [-] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1
- [-] Compute tau and S losses #step/compute/tau #pass/1
- [-] Run tan(S_0) fit #step/fit/s0 #pass/1
- [-] Build wider S-TLS grid #step/grid/s #pass/1
- [-] Run S-TLS fit #step/fit/s #pass/1
- [-] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1
- [-] Log Pass 1 parameters and stage log_probs #step/log #pass/1

#### 6427 | 10V — Pass 2
- [-] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2
- [-] Compute new tau and S losses #step/compute/tau #pass/2
- [-] Run tan(S_0) fit #step/fit/s0 #pass/2
- [-] Run S-TLS fit on updated grid #step/fit/s #pass/2
- [-] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [-] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [-] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### 6427 | 10V — Pass 1 vs. Pass 2 Comparison
- [-] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [-] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---
## Resonator 2 (6789 MHz)
- [x] Build field histogram #step/field ✅ 2026-12-22

### 3V
#### 6789 | 3V — Pass 1
- [x] Clean dataset #step/ingest #pass/1 ✅ 2026-12-22
- [x] Approximate tau-S cut-off frequency #step/cutoff #pass/1 ✅ 2026-12-22
- [x] Build tau-TLS loss grid #step/grid/tau #pass/1 ✅ 2026-12-22
- [x] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 ✅ 2026-12-22
- [x] Compute tau and S losses #step/compute/tau #pass/1 ✅ 2026-12-22
- [x] Run tan(S_0) fit #step/fit/s0 #pass/1 ✅ 2026-12-22
- [x] Build wider S-TLS grid #step/grid/s #pass/1 ✅ 2026-12-22
- [x] Run S-TLS fit #step/fit/s #pass/1 ✅ 2026-12-22
- [x] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1 ✅ 2026-12-22
- [x] Log Pass 1 parameters and stage log_probs #step/log #pass/1 ✅ 2026-12-22

#### 6789 | 3V — Pass 2
- [x] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2 ✅ 2026-12-22
- [x] Compute new tau and S losses #step/compute/tau #pass/2  ✅ 2026-12-23
- [x] Run tan(S_0) fit #step/fit/s0 #pass/2 ✅ 2026-12-22
- [x] Run S-TLS fit on updated grid #step/fit/s #pass/2 ✅ 2026-12-22
- [x] Run `S_compute` with Pass 2 params #step/compute/s #pass/2 ✅ 2026-12-22
- [x] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2 ✅ 2026-12-22
- [x] Log Pass 2 parameters and stage log_probs #step/log #pass/2 ✅ 2026-12-22

#### 6789 | 3V — Pass 1 vs. Pass 2 Comparison
- [x] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare ✅ 2026-12-22
- [x] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare ✅ 2026-12-22

---

### 5V
#### 6789 | 5V — Pass 1
- [x] Clean dataset #step/ingest #pass/1 ✅ 2026-12-22
- [x] Approximate tau-S cut-off frequency #step/cutoff #pass/1 ✅ 2026-12-22
- [x] Build tau-TLS loss grid #step/grid/tau #pass/1 ✅ 2026-12-22
- [x] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 ✅ 2026-12-22
- [x] Compute tau and S losses #step/compute/tau #pass/1 ✅ 2026-12-22
- [x] Run tan(S_0) fit #step/fit/s0 #pass/1 ✅ 2026-12-22
- [x] Build wider S-TLS grid #step/grid/s #pass/1 ✅ 2026-12-22
- [x] Run S-TLS fit #step/fit/s #pass/1
- [x] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1 ✅ 2026-12-22
- [x] Log Pass 1 parameters and stage log_probs #step/log #pass/1 ✅ 2026-12-22

#### 6789 | 5V — Pass 2
- [x] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2 ✅ 2026-12-22
- [/] Compute new tau and S losses #step/compute/tau #pass/2
- [x] Run tan(S_0) fit #step/fit/s0 #pass/2 ✅ 2026-12-22
- [x] Run S-TLS fit on updated grid #step/fit/s #pass/2 ✅ 2026-12-22
- [x] Run `S_compute` with Pass 2 params #step/compute/s #pass/2 ✅ 2026-12-22
- [x] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2 ✅ 2026-12-22
- [x] Log Pass 2 parameters and stage log_probs #step/log #pass/2 ✅ 2026-12-22

#### 6789 | 5V — Pass 1 vs. Pass 2 Comparison
- [x] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare ✅ 2026-12-22
- [x] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare ✅ 2026-12-22

---

### Joint (3V + 5V)
#### 6789 | Joint 3V+5V — Pass 1
- [x] Verify cleaned 3V & 5V datasets and cut-off frequencies #step/cutoff #pass/1 #joint ✅ 2026-12-22
- [x] Build/verify tau-TLS loss grids for joint run #step/grid/tau #pass/1 #joint ✅ 2026-12-22
- [x] Run joint 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 #joint ✅ 2026-12-22
- [x] Compute joint tau and S losses #step/compute/tau #pass/1 #joint ✅ 2026-12-22
- [x] Run joint tan(S_0) fit #step/fit/s0 #pass/1 #joint ✅ 2026-12-22
- [x] Build wider S-TLS grid #step/grid/s #pass/1 #joint ✅ 2026-12-22
- [x] Run joint S-TLS fit #step/fit/s #pass/1 #joint ✅ 2026-12-22
- [x] Compute Pass 1 joint total loss and fit RMSE #step/validate #pass/1 #joint ✅ 2026-12-22
- [x] Log Pass 1 joint parameters and stage log_probs #step/log #pass/1 #joint ✅ 2026-12-22

#### 6789 | Joint 3V+5V — Pass 2
- [x] Run joint 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2 #joint ✅ 2026-12-22
- [x] Compute new joint tau and S losses #step/compute/tau #pass/2 #joint ✅ 2026-12-23
- [x] Run joint tan(S_0) fit #step/fit/s0 #pass/2 #joint ✅ 2026-12-22
- [x] Run joint S-TLS fit on updated grid #step/fit/s #pass/2 #joint
- [x] Run `S_compute` with Pass 2 joint params #step/compute/s #pass/2 #joint ✅ 2026-12-22
- [x] Compute Pass 2 joint total loss and fit RMSE #step/validate #pass/2 #joint ✅ 2026-12-22
- [x] Log Pass 2 joint parameters and stage log_probs #step/log #pass/2 #joint ✅ 2026-12-22

#### 6789 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [x] Compare Pass 2 vs. Pass 1 joint `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare #joint ✅ 2026-12-22
- [x] Compare Pass 2 vs. Pass 1 joint RMSE and log accepted global parameters #step/log/compare #joint ✅ 2026-12-22

---

### 10V (When Clean)
#### 6789 | 10V — Pass 1
- [-] Clean dataset #step/ingest #pass/1
- [-] Approximate tau-S cut-off frequency #step/cutoff #pass/1
- [-] Build tau-TLS loss grid #step/grid/tau #pass/1
- [-] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1
- [-] Compute tau and S losses #step/compute/tau #pass/1
- [-] Run tan(S_0) fit #step/fit/s0 #pass/1
- [-] Build wider S-TLS grid #step/grid/s #pass/1
- [-] Run S-TLS fit #step/fit/s #pass/1
- [-] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1
- [-] Log Pass 1 parameters and stage log_probs #step/log #pass/1

#### 6789 | 10V — Pass 2
- [-] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2
- [-] Run tan(S_0) fit #step/fit/s0 #pass/2
- [-] Run S-TLS fit on updated grid #step/fit/s #pass/2
- [-] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [-] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [-] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### 6789 | 10V — Pass 1 vs. Pass 2 Comparison
- [-] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [-] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---
## Resonator 3 (f3 MHz)
- [ ] Build field histogram #step/field

### 3V
#### f3 | 3V — Pass 1
- [ ] Clean dataset #step/ingest #pass/1
- [ ] Approximate tau-S cut-off frequency #step/cutoff #pass/1
- [ ] Build tau-TLS loss grid #step/grid/tau #pass/1
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1
- [ ] Compute tau and S losses #step/compute/tau #pass/1
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/1
- [ ] Build wider S-TLS grid #step/grid/s #pass/1
- [ ] Run S-TLS fit #step/fit/s #pass/1
- [ ] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1
- [ ] Log Pass 1 parameters and stage log_probs #step/log #pass/1

#### f3 | 3V — Pass 2
- [ ] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2
- [ ] Compute new tau and S losses #step/compute/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Run S-TLS fit on updated grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f3 | 3V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---

### 5V
#### f3 | 5V — Pass 1
- [ ] Clean dataset #step/ingest #pass/1
- [ ] Approximate tau-S cut-off frequency #step/cutoff #pass/1
- [ ] Build tau-TLS loss grid #step/grid/tau #pass/1
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1
- [ ] Compute tau and S losses #step/compute/tau #pass/1
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/1
- [ ] Build wider S-TLS grid #step/grid/s #pass/1
- [ ] Run S-TLS fit #step/fit/s #pass/1
- [ ] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1
- [ ] Log Pass 1 parameters and stage log_probs #step/log #pass/1

#### f3 | 5V — Pass 2
- [ ] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2
- [ ] Compute new tau and S losses #step/compute/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Run S-TLS fit on updated grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f3 | 5V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---

### Joint (3V + 5V)
#### f3 | Joint 3V+5V — Pass 1
- [ ] Verify cleaned 3V & 5V datasets and cut-off frequencies #step/cutoff #pass/1 #joint
- [ ] Build/verify tau-TLS loss grids for joint run #step/grid/tau #pass/1 #joint
- [ ] Run joint 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 #joint
- [ ] Compute joint tau and S losses #step/compute/tau #pass/1 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/1 #joint
- [ ] Build wider S-TLS grid #step/grid/s #pass/1 #joint
- [ ] Run joint S-TLS fit #step/fit/s #pass/1 #joint
- [ ] Compute Pass 1 joint total loss and fit RMSE #step/validate #pass/1 #joint
- [ ] Log Pass 1 joint parameters and stage log_probs #step/log #pass/1 #joint

#### f3 | Joint 3V+5V — Pass 2
- [ ] Run joint 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2 #joint
- [ ] Compute joint tau and S losses #step/compute/tau #pass/2 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/2 #joint
- [ ] Run joint S-TLS fit on updated grid #step/fit/s #pass/2 #joint
- [ ] Run `S_compute` with Pass 2 joint params #step/compute/s #pass/2 #joint
- [ ] Compute Pass 2 joint total loss and fit RMSE #step/validate #pass/2 #joint
- [ ] Log Pass 2 joint parameters and stage log_probs #step/log #pass/2 #joint

#### f3 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 joint `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare #joint
- [ ] Compare Pass 2 vs. Pass 1 joint RMSE and log accepted global parameters #step/log/compare #joint

---

### 10V (When Clean)
#### f3 | 10V — Pass 1
- [ ] Clean dataset #step/ingest #pass/1
- [ ] Approximate tau-S cut-off frequency #step/cutoff #pass/1
- [ ] Build tau-TLS loss grid #step/grid/tau #pass/1
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1
- [ ] Compute tau and S losses #step/compute/tau #pass/1
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/1
- [ ] Build wider S-TLS grid #step/grid/s #pass/1
- [ ] Run S-TLS fit #step/fit/s #pass/1
- [ ] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1
- [ ] Log Pass 1 parameters and stage log_probs #step/log #pass/1

#### f3 | 10V — Pass 2
- [ ] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2
- [ ] Compute new tau and S losses #step/compute/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Run S-TLS fit on updated grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f3 | 10V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---
## Resonator 4 (f4 MHz)
- [ ] Build field histogram #step/field

### 3V
#### f4 | 3V — Pass 1
- [ ] Clean dataset #step/ingest #pass/1
- [ ] Approximate tau-S cut-off frequency #step/cutoff #pass/1
- [ ] Build tau-TLS loss grid #step/grid/tau #pass/1
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1
- [ ] Compute tau and S losses #step/compute/tau #pass/1
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/1
- [ ] Build wider S-TLS grid #step/grid/s #pass/1
- [ ] Run S-TLS fit #step/fit/s #pass/1
- [ ] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1
- [ ] Log Pass 1 parameters and stage log_probs #step/log #pass/1

#### f4 | 3V — Pass 2
- [ ] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2
- [ ] Compute new tau and S losses #step/compute/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Run S-TLS fit on updated grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f4 | 3V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---

### 5V
#### f4 | 5V — Pass 1
- [ ] Clean dataset #step/ingest #pass/1
- [ ] Approximate tau-S cut-off frequency #step/cutoff #pass/1
- [ ] Build tau-TLS loss grid #step/grid/tau #pass/1
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1
- [ ] Compute tau and S losses #step/compute/tau #pass/1
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/1
- [ ] Build wider S-TLS grid #step/grid/s #pass/1
- [ ] Run S-TLS fit #step/fit/s #pass/1
- [ ] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1
- [ ] Log Pass 1 parameters and stage log_probs #step/log #pass/1

#### f4 | 5V — Pass 2
- [ ] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2
- [ ] Compute new tau and S losses #step/compute/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Run S-TLS fit on updated grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f4 | 5V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---

### Joint (3V + 5V)
#### f4 | Joint 3V+5V — Pass 1
- [ ] Verify cleaned 3V & 5V datasets and cut-off frequencies #step/cutoff #pass/1 #joint
- [ ] Build/verify tau-TLS loss grids for joint run #step/grid/tau #pass/1 #joint
- [ ] Run joint 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 #joint
- [ ] Compute joint tau and S losses #step/compute/tau #pass/1 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/1 #joint
- [ ] Build wider S-TLS grid #step/grid/s #pass/1 #joint
- [ ] Run joint S-TLS fit #step/fit/s #pass/1 #joint
- [ ] Compute Pass 1 joint total loss and fit RMSE #step/validate #pass/1 #joint
- [ ] Log Pass 1 joint parameters and stage log_probs #step/log #pass/1 #joint

#### f4 | Joint 3V+5V — Pass 2
- [ ] Run joint 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2 #joint
- [ ] Compute new joint tau and S losses #step/compute/tau #pass/2 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/2 #joint
- [ ] Refresh S-TLS grid ith Pass 2 joint params #step/grid/s #pass/2 #joint
- [ ] Run joint S-TLS fit on updated grid #step/fit/s #pass/2 #joint
- [ ] Run `S_compute` with Pass 2 joint params #step/compute/s #pass/2 #joint
- [ ] Compute Pass 2 joint total loss and fit RMSE #step/validate #pass/2 #joint
- [ ] Log Pass 2 joint parameters and stage log_probs #step/log #pass/2 #joint

#### f4 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 joint `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare #joint
- [ ] Compare Pass 2 vs. Pass 1 joint RMSE and log accepted global parameters #step/log/compare #joint

---

### 10V (When Clean)
#### f4 | 10V — Pass 1
- [ ] Clean dataset #step/ingest #pass/1
- [ ] Approximate tau-S cut-off frequency #step/cutoff #pass/1
- [ ] Build tau-TLS loss grid #step/grid/tau #pass/1
- [ ] Run 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1
- [ ] Compute tau and S losses #step/compute/tau #pass/1
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/1
- [ ] Build wider S-TLS grid #step/grid/s #pass/1
- [ ] Run S-TLS fit #step/fit/s #pass/1
- [ ] Compute Pass 1 total loss and fit RMSE #step/validate #pass/1
- [ ] Log Pass 1 parameters and stage log_probs #step/log #pass/1

#### f4 | 10V — Pass 2
- [ ] Run 4D tau-TLS fit with `pass = 2` config #step/fit/tau #pass/2
- [ ] Compute new tau and S losses #step/compute/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Run S-TLS fit on updated grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f4 | 10V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare
