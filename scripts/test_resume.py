"""Verify that checkpoint/resume reproduces an uninterrupted run exactly."""
import sys, shutil
from pathlib import Path
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(REPO))
import torch
torch.set_num_threads(1)
from ufo import training
from ufo.matrix import experiment_matrix

training.CHECKPOINT_EVERY_STEPS = 50
config = experiment_matrix()[1]  # seed01 intercomponent mlp scheduled (has a UFO)
name = training.experiment_name(config)

# A: uninterrupted 120 steps
a = OUT / "A"; shutil.rmtree(a, ignore_errors=True)
training.train_experiment(config, a, "cpu", max_steps=120, resume=False)
wa = torch.load(a / f"{name}.weights.pt", weights_only=False)

# B: run, interrupt after step 70 (checkpoint exists at 50), then resume to 120
b = OUT / "B"; shutil.rmtree(b, ignore_errors=True)
class Stop(Exception): pass
orig = training.evaluate
calls = {"n": 0}
def interrupting_optimizer_step(self_step):
    pass
# interrupt by wrapping set_learning_rate (called every step)
orig_slr = training.set_learning_rate
def slr(optimizer, value):
    orig_slr(optimizer, value)
    calls["n"] += 1
    if calls["n"] == 70:
        raise Stop()
training.set_learning_rate = slr
try:
    training.train_experiment(config, b, "cpu", max_steps=120, resume=False)
except Stop:
    pass
training.set_learning_rate = orig_slr
assert (b / f"{name}.ckpt.pt").exists(), "no checkpoint written"
training.train_experiment(config, b, "cpu", max_steps=120, resume=True)
wb = torch.load(b / f"{name}.weights.pt", weights_only=False)

maxdiff = max((wa["model"][k] - wb["model"][k]).abs().max().item() for k in wa["model"])
udiff = max((wa["ufo_autoencoder"][k] - wb["ufo_autoencoder"][k]).abs().max().item() for k in wa["ufo_autoencoder"])
print("steps A/B:", wa["step"], wb["step"])
print("max |ΔW| transformer:", maxdiff)
print("max |ΔW| ufo:", udiff)
print("EXACT" if maxdiff == 0.0 and udiff == 0.0 else "MISMATCH")
