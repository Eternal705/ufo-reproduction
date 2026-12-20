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
