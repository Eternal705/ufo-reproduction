"""Summarize probe CSVs: half-life (first probe step with division val acc < 50%) and a sparse trajectory.
Usage: python halflife.py <csv> [<csv> ...]
"""
import csv, sys
for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path)))
    last = rows[-1]["probe_step"]
    hl = next((r["probe_step"] for r in rows if float(r["division_val_acc"]) < 50), f">{last}")
    traj = " ".join(f"{r['probe_step']}:{float(r['division_val_acc']):.0f}" for r in rows
                    if int(r["probe_step"]) in (0, 25, 50, 75, 100, 150, 200, 300, 400))
    print(f"{path.split('/')[-1]:70s} task={rows[0]['probe_task']:8s} half-life={hl:>5}  {traj}")
