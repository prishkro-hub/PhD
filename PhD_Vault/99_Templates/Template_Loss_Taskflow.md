---
process: Loss Tangent
material: "{{title}}"
"status:": active
---
# {{title}}
## Summary & Key Observations
- **Sample / Dataset Path:** 'PhD/Loss/{{title}}/Data/'
- - **Global Notes:**

---
## Resonator 1 (f1 MHz)
- [ ] Build field histogram #step/field

### 3V
#### f1 | 3V — Pass 1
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

#### f1 | 3V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f1 | 3V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---

### 5V
#### f1 | 5V — Pass 1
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

#### f1 | 5V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f1 | 5V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---

### Joint (3V + 5V)
#### f1 | Joint 3V+5V — Pass 1
- [ ] Verify cleaned 3V & 5V datasets and cut-off frequencies #step/cutoff #pass/1 #joint
- [ ] Build/verify tau-TLS loss grids for joint run #step/grid/tau #pass/1 #joint
- [ ] Run joint 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 #joint
- [ ] Compute joint tau and S losses #step/compute/tau #pass/1 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/1 #joint
- [ ] Build wider S-TLS grid #step/grid/s #pass/1 #joint
- [ ] Run joint S-TLS fit #step/fit/s #pass/1 #joint
- [ ] Compute Pass 1 joint total loss and fit RMSE #step/validate #pass/1 #joint
- [ ] Log Pass 1 joint parameters and stage log_probs #step/log #pass/1 #joint

#### f1 | Joint 3V+5V — Pass 2 (subtract_S)
- [ ] Run joint 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/2 #joint
- [ ] Refresh S-TLS grid with Pass 2 joint params #step/grid/s #pass/2 #joint
- [ ] Run joint S-TLS fit on refreshed grid #step/fit/s #pass/2 #joint
- [ ] Run `S_compute` with Pass 2 joint params #step/compute/s #pass/2 #joint
- [ ] Compute Pass 2 joint total loss and fit RMSE #step/validate #pass/2 #joint
- [ ] Log Pass 2 joint parameters and stage log_probs #step/log #pass/2 #joint

#### f1 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 joint `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare #joint
- [ ] Compare Pass 2 vs. Pass 1 joint RMSE and log accepted global parameters #step/log/compare #joint

---

### 10V (When Clean)
#### f1 | 10V — Pass 1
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

#### f1 | 10V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f1 | 10V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---
## Resonator 2 (f2 MHz)
- [ ] Build field histogram #step/field

### 3V
#### f2 | 3V — Pass 1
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

#### f2 | 3V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f2 | 3V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---

### 5V
#### f2 | 5V — Pass 1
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

#### f2 | 5V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f2 | 5V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

---

### Joint (3V + 5V)
#### f2 | Joint 3V+5V — Pass 1
- [ ] Verify cleaned 3V & 5V datasets and cut-off frequencies #step/cutoff #pass/1 #joint
- [ ] Build/verify tau-TLS loss grids for joint run #step/grid/tau #pass/1 #joint
- [ ] Run joint 4D tau-TLS fit (p, Gamma, tan_0, tan_bg) #step/fit/tau #pass/1 #joint
- [ ] Compute joint tau and S losses #step/compute/tau #pass/1 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/1 #joint
- [ ] Build wider S-TLS grid #step/grid/s #pass/1 #joint
- [ ] Run joint S-TLS fit #step/fit/s #pass/1 #joint
- [ ] Compute Pass 1 joint total loss and fit RMSE #step/validate #pass/1 #joint
- [ ] Log Pass 1 joint parameters and stage log_probs #step/log #pass/1 #joint

#### f2 | Joint 3V+5V — Pass 2 (subtract_S)
- [ ] Run joint 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/2 #joint
- [ ] Refresh S-TLS grid with Pass 2 joint params #step/grid/s #pass/2 #joint
- [ ] Run joint S-TLS fit on refreshed grid #step/fit/s #pass/2 #joint
- [ ] Run `S_compute` with Pass 2 joint params #step/compute/s #pass/2 #joint
- [ ] Compute Pass 2 joint total loss and fit RMSE #step/validate #pass/2 #joint
- [ ] Log Pass 2 joint parameters and stage log_probs #step/log #pass/2 #joint

#### f2 | Joint 3V+5V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 joint `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare #joint
- [ ] Compare Pass 2 vs. Pass 1 joint RMSE and log accepted global parameters #step/log/compare #joint

---

### 10V (When Clean)
#### f2 | 10V — Pass 1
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

#### f2 | 10V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f2 | 10V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare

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

#### f3 | 3V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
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

#### f3 | 5V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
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

#### f3 | Joint 3V+5V — Pass 2 (subtract_S)
- [ ] Run joint 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/2 #joint
- [ ] Refresh S-TLS grid with Pass 2 joint params #step/grid/s #pass/2 #joint
- [ ] Run joint S-TLS fit on refreshed grid #step/fit/s #pass/2 #joint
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

#### f3 | 10V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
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

#### f4 | 3V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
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

#### f4 | 5V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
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

#### f4 | Joint 3V+5V — Pass 2 (subtract_S)
- [ ] Run joint 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2 #joint
- [ ] Run joint tan(S_0) fit #step/fit/s0 #pass/2 #joint
- [ ] Refresh S-TLS grid with Pass 2 joint params #step/grid/s #pass/2 #joint
- [ ] Run joint S-TLS fit on refreshed grid #step/fit/s #pass/2 #joint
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

#### f4 | 10V — Pass 2 (subtract_S)
- [ ] Run 4D tau-TLS fit with `subtract_S` flag #step/fit/tau #pass/2
- [ ] Run tan(S_0) fit #step/fit/s0 #pass/2
- [ ] Refresh S-TLS grid with Pass 2 params #step/grid/s #pass/2
- [ ] Run S-TLS fit on refreshed grid #step/fit/s #pass/2
- [ ] Run `S_compute` with Pass 2 params #step/compute/s #pass/2
- [ ] Compute Pass 2 total loss and fit RMSE #step/validate #pass/2
- [ ] Log Pass 2 parameters and stage log_probs #step/log #pass/2

#### f4 | 10V — Pass 1 vs. Pass 2 Comparison
- [ ] Compare Pass 2 vs. Pass 1 `log_prob` for each fit stage (4D tau, tan(S_0), S-TLS) #step/validate/compare
- [ ] Compare Pass 2 vs. Pass 1 final RMSE and log accepted parameters #step/log/compare
