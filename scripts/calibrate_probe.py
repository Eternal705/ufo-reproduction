"""Calibration of the forgetting probe against other measures, on the saved weights.

For every network in weights/ this computes, on the division task (seed-0 split):
  behavior-only:  validation loss, answer-logit margin (correct minus best other)
  weights:        total norm, output-layer norm
  loss landscape: accuracy / loss after random filter-normalised weight perturbations (sharpness)
  representation: participation ratio (effective dimension) of last-layer MLP activations at the readout
                  position; Fourier concentration of the number-token embeddings
and writes one row per network to <out.csv>. Pairwise linear CKA goes to <out stem>_cka.csv.

The probe itself never looks inside the network. This script does, once, to ask what the probe's
reading corresponds to.

Usage: calibrate_probe.py <upstream_repo_dir> <weights_dir> <out.csv>
"""
import csv, glob, sys
from pathlib import Path

REPO, WDIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(REPO))

import numpy as np
import torch
torch.set_num_threads(2)
from ufo.config import MODULUS
from ufo.data import EQUALS_TOKEN, TOKEN_TO_ID, build_data, full_batch
from ufo.model import ArithmeticTransformer
from ufo.training import task_loss_and_accuracy

device = torch.device("cpu")
division = build_data(seed=0)
val_in, val_tg = full_batch(division.validation, device)
all_in, _ = full_batch(torch.cat([division.train, division.validation]), device)
EQ = int(torch.nonzero(val_tg[0] == TOKEN_TO_ID[EQUALS_TOKEN]).item())  # index of '=' in the shifted target
NUM_IDS = torch.tensor([TOKEN_TO_ID[str(n)] for n in range(MODULUS)])
RELS = (0.05, 0.1, 0.2)
N_DIR = 8


def load(path):
    state = torch.load(path, map_location=device, weights_only=False)
    model = ArithmeticTransformer().to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


@torch.no_grad()
def loss_acc(model):
    loss, acc = task_loss_and_accuracy(model(val_in), val_tg)
    return float(loss), float(acc)


@torch.no_grad()
def margin(model):
    # targets are the inputs shifted by one: EQ is the index of '=' in the target, EQ + 1 the answer,
    # and logits at index EQ + 1 predict it (same convention as upstream task_loss_and_accuracy).
    logits = model(val_in).logits[:, EQ + 1]
    target = val_tg[:, EQ + 1]
    correct = logits.gather(1, target[:, None]).squeeze(1)
    other = logits.clone()
    other.scatter_(1, target[:, None], float("-inf"))
    m = correct - other.max(dim=1).values
    return float(m.mean()), float(m.median()), float(m.min())


@torch.no_grad()
def sharpness(model, seed=0):
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    base_loss, _ = loss_acc(model)
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for rel in RELS:
        accs, dls = [], []
        for _ in range(N_DIR):
            for n, p in model.named_parameters():
                noise = torch.randn(p.shape, generator=gen)
                p.copy_(base[n] + noise * rel * base[n].norm() / (noise.norm() + 1e-12))
            l, a = loss_acc(model)
            accs.append(a); dls.append(l - base_loss)
        out[f"perturb{rel}_acc"] = float(np.mean(accs))
        out[f"perturb{rel}_dloss"] = float(np.mean(dls))
    for n, p in model.named_parameters():
        p.copy_(base[n])
    return out


@torch.no_grad()
def representations(model):
    reps = model(all_in, capture="mlp").layer_representations  # per layer: (N, T, 512)
    return [r[:, EQ + 1].double().numpy() for r in reps]


def participation_ratio(x):
    x = x - x.mean(0)
    ev = np.linalg.eigvalsh(x.T @ x / len(x)).clip(min=0)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def fourier_concentration(w, top=5):
    """Share of non-DC Fourier power (over the number axis) carried by the `top` strongest frequencies."""
    w = w - w.mean(0)
    power = (np.abs(np.fft.rfft(w, axis=0)) ** 2).sum(1)[1:]
    return float(np.sort(power)[::-1][:top].sum() / power.sum())


def linear_cka(x, y):
    x = x - x.mean(0); y = y - y.mean(0)
    return float(np.linalg.norm(y.T @ x) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


rows, last_reps = [], {}
for path in sorted(glob.glob(str(WDIR / "*.pt"))):
    name = Path(path).stem
    model, state = load(path)
    loss, acc = loss_acc(model)
    m_mean, m_med, m_min = margin(model)
    sd = state["model"]
    reps = representations(model)
    last_reps[name] = reps[-1]
    row = {
        "network": name, "step": state["step"], "val_acc": round(acc, 2), "val_loss": loss,
        "margin_mean": m_mean, "margin_median": m_med, "margin_min": m_min,
        "norm_total": float(torch.sqrt(sum((v.double() ** 2).sum() for k, v in sd.items()
                                           if k not in ("position_encoding", "self_attn_mask")))),
        "norm_output": float(sd["output.weight"].norm()),
        "pr_mlp0": participation_ratio(reps[0]), "pr_mlp1": participation_ratio(reps[1]),
        "fourier_embed_top5": fourier_concentration(sd["embedding.weight"][NUM_IDS].double().numpy()),
        "fourier_output_top5": fourier_concentration(sd["output.weight"][NUM_IDS].double().numpy()),
    }
    row.update(sharpness(model))
    rows.append(row)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
names = list(last_reps)
with OUT.with_name(OUT.stem + "_cka.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["network"] + names)
    for a in names:
        w.writerow([a] + [round(linear_cka(last_reps[a], last_reps[b]), 4) for b in names])
print("wrote", OUT)
