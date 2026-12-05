"""Collect the 16 development-selected E4 comparisons on w003."""
import csv
import json
from pathlib import Path
import sys

rows = []
for folder in sorted(Path("fits").glob("*/*")):
    row = {"material": folder.parent.name, "shell": folder.name}
    for arm in ("C1o", "C1n", "C2"):
        data = json.loads((folder/arm/"comparison.json").read_text())
        pick = data["selected"]
        for label, metrics in [(arm, pick["validation"]), ("B0", data["B0"]), ("D1", data["D1"])]:
            row[label+"_all_meV"], row[label+"_Ef2_meV"] = metrics["rms"]
            row[label+"_strict_ghost_k"] = metrics["ghost"]
        row[arm+"_choice"] = pick.get("sigma", pick["seed"])
        row[arm+"_fit_parameters"] = pick["parameters"]
        row[arm+"_selected_seconds"] = pick["seconds"]
        row[arm+"_start_dev_all_meV"] = json.dumps(data["development_all"])
        row["D1_fit_parameters"] = data["D1"]["parameters"]
        row["D1_selected_seconds"] = data["D1"]["seconds"]
        row["B0_refit_parameters"] = 0
        row["B0_refit_seconds"] = 0
        row["translations"] = data["translations"]
    rows.append(row)
if len(rows) != 16:
    raise ValueError(f"Expected 16 groups, found {len(rows)}")
writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
writer.writeheader()
writer.writerows(rows)
