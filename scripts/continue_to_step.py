"""Re-run an experiment from its seed but do NOT stop at grok; train to a fixed total step count.
The trajectory up to grok is identical to the stop-at-grok run (same seeds, same code).
Usage: python continue_to_step.py <repo_dir> <experiment_index> <total_steps> <output_dir> [ufooff]
  ufooff: switch the UFO loss off once the network has grokked (control for "is it the UFO pressure?")
"""
import sys
from pathlib import Path
REPO = Path(sys.argv[1]); INDEX = int(sys.argv[2]); TOTAL = int(sys.argv[3]); OUT = Path(sys.argv[4])
UFO_OFF = len(sys.argv) > 5 and sys.argv[5] == "ufooff"
sys.path.insert(0, str(REPO))
import torch
from ufo.matrix import experiment_matrix
from ufo.training import experiment_name, train_experiment
config = experiment_matrix()[INDEX - 1]
print(f"[{INDEX}] {experiment_name(config)} -> training to step {TOTAL} (not stopping at grok{', UFO off after grok' if UFO_OFF else ''})")
train_experiment(config, OUT, "cpu", max_steps=TOTAL, resume=True, stop_at_grok=False, ufo_off_after_grok=UFO_OFF)
