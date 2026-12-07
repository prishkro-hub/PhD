---
project: Project_1
process: Process_A
status: active
---

# Process A Overview

## Material Notes
- Replace with `[[ProcessFolder/MaterialName|MaterialName]]` — Material 1
- Replace with `[[ProcessFolder/MaterialName|MaterialName]]`— Material 2
- Replace with `[[ProcessFolder/MaterialName|MaterialName]]` — Material 3
- Replace with `[[ProcessFolder/MaterialName|MaterialName]]` — Material 4

## Parameter Grid & Notes
- **Frequencies (4):** `f1`, `f2`, `f3`, `f4`
- **Voltages (2–3 per frequency):** `V1`, `V2`, (`V3`)
- **Code / Data Location:** `../../Process_A/`
- **Process-Wide Observations:** 

---

## All Open Tasks in Process A
```tasks
not done
path includes 01_Projects/Project_1/Process_A
group by folder
group by filename
sort by due
sort by priority
```

## Pending Fits Across All Materials
```tasks
not done
path includes 01_Projects/Project_1/Process_A
tag includes #step/fit
group by folder
group by filename
sort by heading
```

## Pending Validation & Parameter Logging
```tasks
not done
path includes 01_Projects/Project_1/Process_A
(tag includes #step/validate) OR (tag includes #step/log)
group by folder
group by filename
sort by heading
```

## Recently Completed Tasks
```tasks
done
path includes 01_Projects/Project_1/Process_A
group by folder
group by filename
sort by done reverse
limit 15
```