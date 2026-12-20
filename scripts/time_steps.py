"""Time a few training steps of experiments 1 and 2 on CPU."""
import sys, time
from pathlib import Path

REPO = Path(sys.argv[1])
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
sys.path.insert(0, str(REPO))

import torch
torch.set_num_threads(2)
from ufo.matrix import experiment_matrix
from ufo.training import experiment_name, train_experiment

experiments = experiment_matrix()
out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/tmp/claude-0/s/862174066586/scratchpad/ufo/timing")
for index in (1, 2):
    config = experiments[index - 1]
    t0 = time.time()
    train_experiment(config, out, "cpu", max_steps=STEPS)
    dt = time.time() - t0
    print(f"[{index}] {experiment_name(config)}: {STEPS} steps in {dt:.1f}s -> {1000*dt/STEPS:.1f} ms/step")
