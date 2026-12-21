# Forgetting-resistance probe (behavioral)

`scripts/probe_forgetting.py`. A grokked division network is fine-tuned on modular addition (x + y = z mod 97, 50% split) with the upstream optimizer (AdamW, WD 0.03, betas 0.9/0.98) and no UFO. Only input/output accuracy and ordinary gradient steps are used; internals are never inspected. Division validation accuracy is recorded every 5 steps for the first 100 steps.

## Learning rate

At the upstream rate (1e-3) every network collapses to chance within ~15 steps, so the probe cannot resolve differences. At 1e-4 (lr/10) the decay is gradual and reproducible.

## Result (seed 1, intercomponent/MLP, WD 0.03, lr/10)

Half-life = first probe step at which division validation accuracy falls below 50%.

| probe seed (addition batch order) | learned selective UFO (grok @ 37,000) | fixed random UFO (grok @ 27,000) |
|---|---|---|
| 0 | 30 | 55 |
| 1 | 30 | 60 |
| 2 | 30 | 50 |

Accuracy at step 50: ~25% (learned) vs ~50% (fixed). At step 100: ~13% vs ~23%.

The network trained with the **fixed random** organizer forgets about 2× more slowly than the one trained with the **learned** organizer. Together with its faster grok (27,000 vs 37,000), on this seed the fixed organizer is the better regularizer on both measures we have.

## What this does and does not show

- It shows that a purely behavioral probe can separate two networks with identical task outputs (both at 99% division accuracy) and identical architecture. That is the calibration property we wanted from an outside-the-network measure.
- It does **not** yet show what the probe measures: forgetting speed depends on the geometry of the solution (flatness, weight norm, how many parameters division occupies) as well as on how "factored" the representation is. The two networks also differ in training length (27k vs 37k steps). Separating these is the next step.
- One network seed. No claim about the paper's other conditions (intracomponent, attention, no weight decay).

## Update: all three conditions (seed 1, lr/10, probe seeds 0/1/2)

| network | grok step | half-life | acc @ 50 | acc @ 100 |
|---|---|---|---|---|
| learned selective UFO | 37,000 | 30 / 30 / 30 | ~25% | ~13% |
| fixed random UFO | 27,000 | 55 / 60 / 50 | ~50% | ~23% |
| no UFO (baseline) | 84,000 | 75 / 75 / 70 | ~60% | ~38% |

The baseline — trained longest, with no organizer — forgets most slowly. Forgetting resistance orders exactly as total training steps do. Two readings are possible and the current data cannot separate them:

1. The probe measures consolidation under weight decay (longer training → flatter/more robust solution), not representation structure.
2. The UFO pressure itself makes the grokked solution more fragile.

To separate them: continue the two UFO networks (without changing their regularizer) to 84,000 total steps, then re-probe. If the ordering persists, (2) gains support and is a substantive finding about UFOs. If it flips, the probe is a training-length meter and a different perturbation is needed to see representation structure.

## Equal-training-length control, part 1: fixed-UFO network continued to 84,000 steps

`scripts/continue_to_step.py` re-runs experiment 3 from its seed without stopping at grok (identical trajectory to 27,000, then continued under the same UFO loss and weight decay) and exports the weights at 84,000. Same probe (addition, lr/10, probe seeds 0/1/2):

| network | half-life | acc @ 50 |
|---|---|---|
| fixed UFO, stopped at grok (27,000) | 55 / 60 / 50 | ~50% |
| **fixed UFO, continued to 84,000** | **30 / 30 / 30** | ~34% |
| no UFO, grokked at 84,000 | 75 / 75 / 70 | ~60% |

Continuing training under the UFO loss made the network **more** fragile, not less. This rules out the simple reading that the probe is a training-length meter (longer → flatter → more robust): at matched length the no-UFO network remains the most robust, and the UFO network lost robustness with more training. The remaining reading is that the organizer's compressibility pressure, which keeps acting after grokking, reduces redundancy in the representation and with it robustness to interference.

Still open: whether this is specific to the UFO pressure or to any post-grok training. Two controls decide it: (a) continue the no-UFO network well past its grok step (e.g. to 140,000) and re-probe; (b) continue a UFO network past grok with the UFO loss switched off. If (a) stays robust and (b) stays robust, the cause is the UFO pressure.

## Equal-training-length control, part 2: all three at 84,000 steps

| network | trained to | half-life (probe seeds 0/1/2) | acc @ 50 |
|---|---|---|---|
| learned UFO | 37,000 (grok) | 30 / 30 / 30 | ~25% |
| learned UFO | 84,000 (continued) | 40 / 40 / 40 | ~38% |
| fixed UFO | 27,000 (grok) | 55 / 60 / 50 | ~50% |
| fixed UFO | 84,000 (continued) | 30 / 30 / 30 | ~34% |
| no UFO | 84,000 (grok) | 75 / 75 / 70 | ~60% |

At matched training length (84,000), both UFO-trained networks are about twice as fragile as the network trained without a UFO (half-life 30–40 vs 70–75). Training length does not explain the original ordering: continuing the learned-UFO network helped a little (30 → 40), continuing the fixed-UFO network hurt (55 → 30), and the two converge into the same fragile band. The learned-vs-fixed ordering at grok time therefore reflected how long each had been under the organizer's pressure, not a difference in the organizer.

One confound remains: the no-UFO network has had no post-grok training at all. Two controls are running: (a) the no-UFO network continued to 140,000; (b) the fixed-UFO network continued to 84,000 with the UFO loss switched off once grokked (`continue_to_step.py ... ufooff`, patch in `patches/`). If (a) stays robust and (b) recovers, the fragility is caused by the organizer's pressure.
