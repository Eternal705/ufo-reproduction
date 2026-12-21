"""Forgetting-resistance probe (behavioral, no inspection of internals).

Take a transformer that has grokked modular division (x / y = z mod 97),
fine-tune it on a second task (x + y = z mod 97) with the ORIGINAL optimizer
settings and no UFO, and record how fast division accuracy decays.
Only input/output behavior and ordinary gradient training are used.

Usage:
  python probe_forgetting.py <repo_dir> <weights.pt> <out.csv> [steps] [lr_scale] [seed] [task]
task (the new thing taught): add (default) = x + y mod 97, a different group structure (additive);
  mul = x * y mod 97, same multiplicative group as division (compatible);
  divshift = x / y + 3 mod 97, a minimal variation of the original task (most compatible).
Evaluation is dense early (every 5 steps up to 100, every 25 up to 400, then every 100).
"""
import csv, sys
from pathlib import Path

REPO = Path(sys.argv[1]); WEIGHTS = Path(sys.argv[2]); OUT = Path(sys.argv[3])
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 400
LR_SCALE = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 0
TASK = sys.argv[7] if len(sys.argv) > 7 else "add"
def eval_now(step):
    return step <= 100 and step % 5 == 0 or step <= 400 and step % 25 == 0 or step % 100 == 0
sys.path.insert(0, str(REPO))

import numpy as np
import torch
torch.set_num_threads(2)
from ufo.config import MODULUS, TRAIN_DATA_PERCENT
from ufo.data import BatchStream, build_data, encode_equation, full_batch
from ufo.model import ArithmeticTransformer
from ufo.training import build_transformer_optimizer, learning_rate, set_learning_rate, task_loss_and_accuracy

device = torch.device("cpu")

def _inverse(y):
    return pow(y, MODULUS - 2, MODULUS)

def task_equations(task: str):
    if task == "add":
        return [f"{x} + {y} = {(x + y) % MODULUS}" for x in range(MODULUS) for y in range(MODULUS)]
    if task == "mul":
        return [f"{x} * {y} = {(x * y) % MODULUS}" for x in range(MODULUS) for y in range(MODULUS)]
    if task == "divshift":
        return [f"{x} / {y} = {(x * _inverse(y) + 3) % MODULUS}" for x in range(MODULUS) for y in range(1, MODULUS)]
    raise SystemExit(f"unknown task {task}")

def addition_data(seed: int):
    equations = task_equations(TASK)
    np.random.RandomState(seed).shuffle(equations)
    split = round(len(equations) * TRAIN_DATA_PERCENT / 100)
    encoded = torch.stack([encode_equation(e) for e in equations])
    return encoded[:split], encoded[split:]

@torch.no_grad()
def accuracy(model, sequences):
    model.eval()
    inputs, target = full_batch(sequences, device)
    _, acc = task_loss_and_accuracy(model(inputs), target)
    model.train()
    return float(acc.item())

state = torch.load(WEIGHTS, map_location=device, weights_only=False)
meta = state["metadata"]
model = ArithmeticTransformer().to(device)
model.load_state_dict(state["model"])

division = build_data(seed=0)
add_train, add_val = addition_data(SEED)

torch.manual_seed(SEED)
optimizer = build_transformer_optimizer(model, float(meta["weight_decay"]), device)
batches = iter(BatchStream(add_train, device, SEED))

rows = []
def record(step):
    rows.append({
        "source_run": WEIGHTS.stem.replace(".weights", ""),
        "source_grok_step": state["grok_step"],
        "treatment": meta["treatment"], "family": meta["family"], "modality": meta["modality"],
        "weight_decay": meta["weight_decay"], "probe_seed": SEED, "probe_lr_scale": LR_SCALE, "probe_task": TASK, "probe_step": step,
        "division_val_acc": accuracy(model, division.validation),
        "division_train_acc": accuracy(model, division.train),
        "addition_train_acc": accuracy(model, add_train),
        "addition_val_acc": accuracy(model, add_val),
    })
    r = rows[-1]
    print(f"step={step:5d}  div_val={r['division_val_acc']:6.2f}  div_train={r['division_train_acc']:6.2f}  add_train={r['addition_train_acc']:6.2f}  add_val={r['addition_val_acc']:6.2f}")

record(0)
for step in range(1, STEPS + 1):
    inputs, target = next(batches)
    optimizer.zero_grad(set_to_none=True)
    loss, _ = task_loss_and_accuracy(model(inputs), target)
    loss.backward()
    optimizer.step()
    set_learning_rate(optimizer, learning_rate(step) * LR_SCALE)  # upstream warmup/constant schedule, scaled
    if eval_now(step):
        record(step)

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", OUT)
