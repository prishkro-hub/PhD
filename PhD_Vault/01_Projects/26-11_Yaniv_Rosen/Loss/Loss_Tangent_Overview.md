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
- **Voltages (2–3 per frequency):** `V1`, `V2`, (`V3`)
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

## All Queued Tasks in Loss Tangent
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
group by folder
group by filename
sort by due
sort by priority
```

## Pending Fits Across All Materials
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
tag includes #step/fit
group by folder
group by filename
sort by heading
```

## Pending Validation & Parameter Logging
```tasks
status.type is TODO
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
(tag includes #step/validate) OR (tag includes #step/log)
group by folder
group by filename
sort by heading
```

## Recently Completed Tasks
```tasks
done
path includes 01_Projects/26-11_Yaniv_Rosen/Loss
group by folder
group by filename
sort by done reverse
limit 15
```