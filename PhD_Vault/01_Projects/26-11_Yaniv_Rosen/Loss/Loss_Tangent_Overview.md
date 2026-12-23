---
project: 26-11_Yaniv_Rosen
process: Loss
status: active
---

# Loss Tangent Overview

## Material Notes
- [[Loss/Al-Sapp|Al-Sapp]] — Material 1
- [[Loss/Al-Al2O3|Al-Al2O3]] — Material 2
- [[Loss/Ta-Sapp|Ta-Sapp]] — Material 3
- [[Loss/Ta-Nb-Sapp|Ta-Nb-Sapp]] — Material 4

## Parameter Grid & Notes
- **Frequencies (4):** `f1`, `f2`, `f3`, `f4`
- **Active Voltages / Modes:** `3V`, `5V`, `Joint (3V + 5V)`, optional `10V` *(future: `Joint (3V + 5V + 10V)`)*
- **Fitting Protocol:** 2-pass (`Pass 1` full sweep → `Pass 2` with `subtract_S`, refreshed S-grid, and Pass 1 vs. Pass 2 `log_prob`/RMSE comparison)
- **Code / Data Location:** `../../Loss/`
- **Process-Wide Observations:** 

---

## Currently In Progress (Loss Tangent)
```tasks
status.type is IN_PROGRESS
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
group by filename
sort by heading
sort by priority
```

## Pending Fits — Single Voltage (Pass 1)
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
tag includes #step/fit
tag includes #pass/1
tag does not include #joint
group by filename
sort by heading
```

## Pending Fits — Single Voltage (Pass 2: `subtract_S`)
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
tag includes #step/fit
tag includes #pass/2
tag does not include #joint
group by filename
sort by heading
```

## Pending Joint Runs (3V+5V / Multi-Voltage)
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
tag includes #joint
(tag includes #step/fit) OR (tag includes #step/grid) OR (tag includes #step/compute)
group by filename
sort by heading
```

## Pending Pass 1 vs. Pass 2 Comparisons
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
(tag includes #step/validate/compare) OR (tag includes #step/log/compare)
group by filename
sort by heading
```

## Pending Per-Pass Validation & Parameter Logging
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
(tag includes #step/validate) OR (tag includes #step/log)
tag does not include #step/validate/compare
tag does not include #step/log/compare
group by filename
sort by heading
```

## All Queued Tasks in Loss Tangent
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
group by filename
sort by heading
sort by due
sort by priority
```

## Recently Completed Tasks
```tasks
done
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
group by filename
sort by done reverse
limit 15
```