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

## Control (b): fixed-UFO network, UFO loss switched off at grok, continued to 84,000 steps

Same run as the fixed-UFO network (experiment index 3, seed 1), identical up to its grok step (27,000); from there the UFO loss is disabled (`ufo_off_after_grok`, `continue_to_step.py ... ufooff`) and ordinary training (same optimizer, same weight decay) continues to 84,000. The transformer therefore spends 57,000 steps *not* under the organizer's pressure. Probe: add task, lr/10, probe seeds 0/1/2 (`results/cont84k_ufooff/`).

| network | trained to | UFO after grok | half-life (probe seeds 0/1/2) | acc @ 200 |
|---|---|---|---|---|
| fixed UFO | 27,000 (grok) | — | 55 / 60 / 50 | ~0% |
| fixed UFO | 84,000 | on | 30 / 30 / 30 | ~0% |
| **fixed UFO** | **84,000** | **off** | **>400 / 375 / >400** | **~60%** |
| no UFO | 84,000 (grok) | — | 75 / 75 / 70 | ~0% |

Switching the organizer off after grok does not merely bring the network back to the no-UFO level; it makes it far more robust than anything measured so far. Division accuracy stays above 90% for the first 100 probe steps, decays to about 60% by step 200 and then plateaus there for the rest of the probe (the no-UFO network at grok is at 0% by step 200). The same network, trained the same number of steps with the organizer left on, has a half-life of 30.

Conclusion for the confound: the fragility of UFO-trained networks is caused by the organizer's pressure, not by post-grok training in general. Post-grok training *without* the organizer does the opposite — it makes the solution more robust. This is consistent with the continued-training view (Musat 2025: after memorization, weight decay keeps minimizing norm on the zero-loss manifold; Mirzadeh et al. 2020: flatter minima forget less), and it says the organizer keeps the network away from that flat region.

Caveat: this is still seed 1 only, one probe family (modular addition, lr/10). The learned-UFO analogue of this control (experiment 2 with UFO off after grok) has not been run. Control (a) (no-UFO network continued to 140,000) is in progress and tests whether the no-UFO network also reaches the >400 band with more training.

## Control (a): no-UFO network continued to 140,000 steps

Experiment index 1 (seed 1), identical to the no-UFO run up to its grok step (84,000), then trained 56,000 more steps with nothing changed (validation accuracy 99.9% at 140,000). Probe: add task, lr/10, probe seeds 0/1/2 (`results/cont140k/`).

| network | trained to | post-grok steps | half-life (probe seeds 0/1/2) | acc @ 200 |
|---|---|---|---|---|
| no UFO | 84,000 (grok) | 0 | 75 / 75 / 70 | ~0% |
| **no UFO** | **140,000** | **56,000 (plain)** | **30 / 25 / 25** | **~2%** |
| fixed UFO | 84,000 | 57,000 (UFO on) | 30 / 30 / 30 | ~0% |
| fixed UFO | 84,000 | 57,000 (UFO off at grok) | >400 / 375 / >400 | ~60% |

This rejects the reading I gave after control (b) ("post-grok training without the organizer makes the solution robust"). Plain post-grok training made the no-UFO network *less* robust (75 → 25–30), and it decays to ~2% (below the 1/97 ≈ 1% chance level is noise) within 50 probe steps. Two networks with the same number of post-grok plain-training steps — the no-UFO network and the released fixed-UFO network — sit at opposite ends of everything measured so far (25–30 vs >400).

So the robust network of control (b) is robust because of what the organizer did *before* it was switched off, not because of the plain training after. Putting the four 84k-class networks side by side:

- organizer never present → 75 at grok, 25–30 after more training
- organizer present throughout → 30–40
- organizer present until grok, then removed → >400

The organizer's pressure holds the network in a fragile state; its history leaves the network in a basin from which, once released, it becomes an order of magnitude more robust than plain training ever reaches. Whether this is a property of the factoring the organizer induced (the paper's claim) or of some other feature of that basin is exactly the question the probe was meant to let us ask without looking inside.

### Weight norms (confound check, not part of the probe)

`scripts/weight_norms.py`. Weight decay 0.03 applies to every parameter. The output layer dominates:

| network | `output.weight` norm | `blocks.1.ffn_norm` weight / bias | total |
|---|---|---|---|
| no UFO, 84k | 528 | 68 / 64 | 539 |
| no UFO, 140k | 1001 | 91 / 90 | 1011 |
| fixed UFO on, 84k | 25 | 14 / 0.4 | 77 |
| fixed UFO off at grok, 84k | 297 | 81 / 79 | 321 |
| learned UFO on, 84k | (similar to fixed on) | | 74 |
| learned UFO off at grok, 84k | 415 | 81 / 84 | 435 |

Plain training keeps growing the logit scale after grok (528 → 1001) and the network becomes more fragile as it does; the organizer keeps the logit scale small (25) and the network is fragile anyway; the released network sits in between (297) and is the most robust. Logit scale alone therefore does not order the half-lives, which is some evidence that the probe is not simply a logit-scale meter — but it is also a warning that the probe's reading depends on the training regime in ways a single "quality" number should not.

### What the probe can and cannot be, after controls (a) and (b)

The half-life ordering changes with training history in ways that no single ordering of the three *treatments* captures. As a ruler for "representation quality" it is not regime-invariant (open question 4). As an instrument for *this* experiment it did its job: it separated five networks with identical validation accuracy into three distinct bands, reproducibly across probe seeds, without looking inside any of them, and it exposed that the organizer's effect has two parts with opposite signs (pressure: fragile; history: robust).

Still pending at the time of writing: the learned-UFO analogue of control (b), the compatibility-variation probes (mul, divshift), and any second training seed. The first of these is below.

## Control (b'): learned-UFO network, UFO loss switched off at grok, continued to 84,000 steps

Same procedure as control (b), applied to the learned-UFO run (experiment index 2, seed 1; grok at 37,000; UFO off from there; 47,000 steps of plain training; validation accuracy 99.9% at 84,000). Probe: add task, lr/10, probe seeds 0/1/2 (`results/cont84k_ufooff/probe_forgetting_seed01-scheduled-ufooff-84k_*`).

| network | trained to | UFO after grok | half-life (probe seeds 0/1/2) | acc @ 200 |
|---|---|---|---|---|
| learned UFO | 37,000 (grok) | — | 30 / 30 / 30 | ~0% |
| learned UFO | 84,000 | on | 40 / 40 / 40 | ~0% |
| **learned UFO** | **84,000** | **off** | **30 / 30 / 30** | **~2%** |
| fixed UFO | 84,000 | off | >400 / 375 / >400 | ~60% |

The release effect does not transfer. Switched off at grok and trained plainly for 47,000 steps, the learned-UFO network ends in the fragile band (30), the same place it was at grok and essentially where it was with the organizer left on (40). The fixed-UFO network, treated identically, ends at >400.

This narrows the "history" finding of control (a)/(b). It is not "an organizer's history leaves the network in a robust basin"; it is specifically the *fixed random* organizer's history that does. The learned organizer — the one the paper treats as the main method — accelerates grok (37k vs 84k) and leaves the network fragile under every condition tried: at grok, with the organizer kept on, and with it removed. Its weight norms after release (`output.weight` 415, total 435) are close to the released fixed-UFO network's (297 / 321), so again logit scale does not explain the gap.

Two readings are open, and the probe alone cannot pick between them:

1. The fixed organizer, being a frozen random projection, imposes a constraint the network cannot adapt to; the solution it forces is genuinely different (and, once the constraint is lifted, lands in a flatter region). The learned organizer co-adapts with the network and ends up constraining it much less, so its solution is closer to — and as fragile as — a heavily trained plain network.
2. The result is particular to seed 1 or to the scheduled-quantile schedule (`q0p25to0p1`), and a second training seed would move it.

Either way, the pattern "fixed organizer: fragile under pressure, robust after release; learned organizer: fragile throughout" is now the sharpest behavioral difference between the two treatments that this reproduction has found, and it is the opposite of the paper's ranking (learned UFO best). The openinterpretability note that a fixed random organizer carries most of the paper's gain (issue #8941) points the same way.

Updated four-way (now five-way) comparison of 84k-class networks, add probe, lr/10:

- organizer never present → 75 at grok, 25–30 after 56k more steps
- learned organizer, kept on → 40; removed at grok → 30
- fixed organizer, kept on → 30; removed at grok → >400

Remaining: compatibility-variation probes (mul, divshift) on all of these, and a second training seed.

## Compatibility-variation probes (mul, divshift)

Lehman & Stanley (2611.11020) argue that unified factored representations should resist forgetting only under *compatible* changes — new tasks whose structure the existing representation can host. The add probe above is deliberately incompatible (a different group). `scripts/run_compat_probes.sh` re-probes five networks with two further tasks, lr/10, 400 steps, probe seeds 0/1/2 (`results/compat/`):

- **mul**: x·y mod 97. Same multiplicative group as division (x/y = x·y⁻¹); labels differ for almost every pair, structure is shared. This is the compatible change.
- **divshift**: x/y + 3 mod 97. I labelled this "most compatible" when writing the script because it is the smallest change to the equation. In the sense that matters for forgetting it is the opposite: every input keeps its structure but gets a new label, so every probe example contradicts the old answer at the output. It is an interference test, not a compatibility test, and the results below say so.

Half-life (first probe step with division val acc < 50%), probe seeds 0/1/2:

| network | add | mul | divshift |
|---|---|---|---|
| learned UFO, grok (37k) | 30 / 30 / 30 | 35 / 35 / 35 | 25 / 25 / 25 |
| fixed UFO, grok (27k) | 55 / 60 / 50 | 150 / 150 / 175 | 30 / 30 / 30 |
| no UFO, grok (84k) | 75 / 75 / 70 | **225 / 225 / 225** | 20 / 20 / 20 |
| learned UFO, 84k (on) | 40 / 40 / 40 | 55 / 60 / 55 | 30 / 35 / 30 |
| fixed UFO, 84k (on) | 30 / 30 / 30 | 40 / 35 / 40 | 20 / 20 / 20 |
| fixed UFO, 84k, off at grok (control b) | >400 / 375 / >400 | **225 / 200 / 200** | — |
| learned UFO, 84k, off at grok (control b') | 30 / 30 / 30 | 30 / 30 / 30 | — |
| no UFO, 140k (control a) | 30 / 25 / 25 | 30 / 30 / 30 | — |

Three things come out.

1. **The compatibility condition is visible behaviorally.** Under mul, every network keeps division far longer than under add (the no-UFO network: 225 vs 75; the fixed-UFO network: 150–175 vs 55). Shared group structure slows forgetting, as 2611.11020 predicts. The probe, which never looks inside, can see that mul and division share something that add and division do not.

2. **Under the compatible change the UFO networks still forget faster, and the gap widens.** At grok: no UFO 225 > fixed UFO 150–175 > learned UFO 35. This is the same ordering as under add, with the spread grown from 2.5× to 6×. If UFO-trained representations were more unified and factored, this is the condition in which they should have held on longest. The learned-UFO network at grok also shows a trajectory the others do not: division drops to ~23% by step 50, then *recovers* to ~41% by step 200 before decaying again — the network re-finds part of the division solution inside the mul one, which is what one would expect if the two share structure and the first drop was interference at the output rather than loss of the representation. The fixed-UFO and no-UFO networks under mul decay monotonically.

3. **divshift saturates the probe.** All five networks land at 20–35, the ordering is nearly flat and, if anything, reversed (no UFO 20 < learned 25 < fixed 30). When every example contradicts the old label, the probe measures how fast the output layer can be overwritten, which is roughly the same for every network, and it says nothing about the representation underneath. All five recover to a 5–20% plateau (above the 1% chance level), consistent with the representation surviving while the readout is replaced. A reading of 20 here is not comparable to a reading of 20 under add.

Consequence for the instrument: the probe's reading depends on the probe task at least as much as on the network, and the dependence is not a monotone rescaling (divshift flattens the ordering; mul stretches it). A half-life is only meaningful relative to a stated probe task, and a task that attacks the readout directly is useless as a representation probe. The compatible task (mul) is the most discriminating of the three and should be the default for future runs.

4. **The released networks (added after the first batch).** Under mul the released fixed-UFO network is at 200–225, tied with the no-UFO network at grok and above every other network; the released learned-UFO network and the 140k plain network are at 30, exactly where they were under add. Two readings follow. First, the three networks in the fragile band (learned UFO at grok, learned UFO released, plain 140k) read ~30 under *both* tasks: for them, shared structure buys nothing. Compatibility slows forgetting only for networks that are already in a robust band, which suggests that what the fragile networks lose first is not the division readout but something the mul task would otherwise have been able to reuse. Second, the released fixed-UFO network's advantage over the no-UFO network is large under the incompatible change (>400 vs 75, with a 60% plateau) and absent under the compatible one (200–225 vs 225, both decaying to ~20% by step 400). Whatever release left behind, it protects against an unrelated task more than against a related one — which is not what "a more factored representation of the multiplicative group" would predict, and is more like a general flatness or margin effect. This is the point at which the probe alone stops being able to tell those apart, and a direct flatness measurement on these same weights (used only for calibration) is the next thing to do.

Consequence for the UFO claim (seed 1): under the incompatible change (add), under the compatible change (mul), at grok and at equal training length, the organizer-trained networks lose the original task faster than the plain network. The only condition in which an organizer-trained network was the most robust is the released fixed-UFO network of control (b), and under mul its advantage over the plain network disappears (200–225 vs 225).

## Seed 2, grok-time networks (add and mul, lr/10, probe seeds 0/1/2)

Grok steps on CPU: learned UFO 35,000 (reference H100 25,000), fixed UFO 52,000 (reference 31,000), no UFO 81,000 (reference 98,000). Pipeline: `scripts/run_seed.sh`; outputs in `results/seed02/`.

| network (seed 2) | grok | add | mul |
|---|---|---|---|
| learned UFO | 35k | 55 / 55 / 55 | 40 / 40 / 40 |
| fixed UFO | 52k | 35 / 35 / 35 | 40 / 40 / 40 |
| no UFO | 81k | **40 / 40 / 40** | **50 / 50 / 50** |

Compared with seed 1 (learned 30 / 35, fixed 55 / 150–175, no UFO 75 / 225):

- **The main seed-1 finding does not reproduce on seed 2.** The no-UFO network at grok is not the most robust: under add it is 40, between the learned (55) and fixed (35) organizers; under mul it is 50, the highest of the three but by a margin of 10, not the 6× of seed 1. Prediction 1 of `predictions_seed23.md` ("plain most robust, ~85%") failed on this seed.
- **The learned vs fixed ordering flipped** (seed 1: fixed > learned; seed 2: learned > fixed). This was the link I expected to break. Note that seed 2's fixed organizer also groks slowly (52k), so the random projection it drew seems to be a worse one by both measures.
- **The compatibility effect shrank to the noise floor.** Under mul every seed-2 network sits at 40–50; the 150–225 readings of seed 1 do not appear. Prediction 7 ("mul longer than add for every network, ~90%") failed for the learned-UFO network (40 < 55).
- **Probe-seed reproducibility is unchanged**: every triple is identical or within 5. The instrument is stable; the networks differ by seed.
- **The band is narrow on seed 2.** All six readings lie in 35–55. On seed 1 they spanned 30–225. Whatever seed 1's no-UFO and fixed-UFO networks had, seed 2's do not.

What remains true across both seeds: the learned-UFO network at grok is in the 30–55 band under both tasks; the UFO networks never reach the >100 readings; and the probe separates networks with identical validation accuracy reproducibly. What is now seed-dependent: which treatment is the most robust at grok. Seed 3 decides whether seed 1 or seed 2 is the odd one out, and the release controls on seed 2 (running) decide whether the >400 of control (b) was seed 1's alone.

## Seed 2, control (b): fixed-UFO network released at grok (52k), continued to 81,000 steps

Same protocol as seed 1's control (b): UFO loss switched off at the fixed organizer's grok step, training continued to the plain network's grok step (81,000), then probed. Files `results/seed02/probe_{add,mul}_seed02-updates0-ufooff-81000_*.csv`.

| network (seed 2) | add | mul |
|---|---|---|
| fixed UFO at grok (52k) | 35 / 35 / 35 | 40 / 40 / 40 |
| fixed UFO released, 81k | **100 / 95 / 95** | **>400 / >400 / >400** |
| no UFO at grok (81k) | 40 / 40 / 40 | 50 / 50 / 50 |

- **The release effect reproduces in direction on seed 2.** Releasing the fixed organizer and training on raised the half-life from 35 to 95–100 under add (about 3×) and from 40 to >400 under mul (>10×). On seed 1 the same control gave >400 / 375 / >400 under add and 225 / 200 / 200 under mul. The magnitudes differ by task between seeds, but on both seeds the released fixed-UFO network is the most robust network of its seed under both tasks — this time by a wide margin over the plain-at-grok network (95–100 vs 40 under add, >400 vs 50 under mul).
- Prediction 4 ("released fixed most robust on at least one seed, ~55%") held on seed 2 as it did on seed 1; the ">400 on at most one seed" part is task-dependent (seed 2 reaches >400 under mul, not under add). Prediction 10 ("advantage smaller under mul than under add") held on seed 1 and **failed** on seed 2, where mul is where the released network is strongest.
- The probe-seed triples are again within 5, including the three mul curves which track each other at every probe step (e.g. 300: 87 / 60 / 62, 400: 75 / 51 / 51 — the first probe seed is somewhat slower but the half-life reading is the same).
- Reading: what differs between seeds is *where the solution starts* (grok-time robustness is seed-dependent and narrow on seed 2), not *what release does* (training on without the organizer, under WD 0.03, consistently lands the fixed-organizer solution in a far more robust region than any grok-time network). The control (b') question — whether the learned organizer's solution also benefits from release — is now running on seed 2; on seed 1 it did not (30 / 30 / 30).

## Seed 3, grok-time networks (run in a parallel session; results in `results/seed03/`)

Grok steps on CPU: learned UFO 38,000 (reference 33,000), fixed UFO 44,000 (reference 56,000); no UFO still training (reference 114,000).

| network (seed 3) | grok | add | mul |
|---|---|---|---|
| learned UFO | 38k | 20 / 20 / 20 | 20 / 20 / 20 |
| fixed UFO | 44k | 45 / 45 / 45 | 55 / 60 / 60 |
| no UFO | 85k | **55 / 65 / 55** | **175 / 175 / 175** |

- The learned-UFO network at grok is the most fragile reading of the whole study so far (20 under both tasks), and the fixed > learned ordering of seed 1 returns (seed 2 was the flip). Across three seeds the learned-UFO network at grok reads 30 / 55 / 20 under add and 35 / 40 / 20 under mul: always in the fragile band, never above 55.
- Fixed UFO at grok across seeds: add 55 / 35 / 45, mul 150–175 / 40 / 55–60. The fixed organizer's grok-time robustness is the noisiest quantity in the study.
- Prediction 7 (mul longer than add for every network) fails again on the learned network (20 = 20); it holds for the fixed network on all three seeds.
- Probe-seed reproducibility: all triples within 5, as on seeds 1 and 2.
- **Seed 3 plain grokked at 85,000 (reference 114,000) and is the most robust network of its seed at grok under both tasks**: add 55–65 vs 45 (fixed) and 20 (learned); mul 175 vs 55–60 and 20. Prediction 1 ("plain most robust at grok") is now 2 for 3 (held on seeds 1 and 3, failed on seed 2). The mul reading of 175 is in seed 1's range (225), so seed 2's narrow 35–55 band, not seed 1's spread, now looks like the odd one out — though with three seeds "odd one out" is a 2-vs-1 vote, not a conclusion.
- Full ordering at grok, seed 3: plain > fixed > learned under both tasks — the same as seed 1 and as prediction 1's full form (~70%). Across seeds: seed 1 plain > fixed > learned; seed 2 learned > plain > fixed (add) / plain > learned = fixed (mul); seed 3 plain > fixed > learned.

### Grok-time half-lives across all three seeds (add / mul)

| network | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| learned UFO | 30 / 35 | 55 / 40 | 20 / 20 |
| fixed UFO | 55 / 150–175 | 35 / 40 | 45 / 55–60 |
| no UFO | 75 / 225 | 40 / 50 | 55–65 / 175 |

The learned-UFO network never exceeds 55 on any seed or task (9 readings, 20–55). The no-UFO network is the most robust on 2 of 3 seeds, with a large mul advantage on those two (225, 175) and none on the third (50).

## Seed 2, control (b'): learned-UFO network released at grok (35k), continued to 81,000 steps

| network (seed 2) | add | mul |
|---|---|---|
| learned UFO at grok (35k) | 55 / 55 / 55 | 40 / 40 / 40 |
| learned UFO released, 81k | **40 / 40 / 40** | **40 / 40 / 40** |
| fixed UFO released, 81k | 100 / 95 / 95 | >400 / >400 / >400 |

- Releasing the learned organizer again does nothing for robustness (seed 1: 30 → 30; seed 2: 55 → 40). Prediction 5 ("learned released stays in the fragile band, ~80%") held on both seeds.
- The asymmetry between the two organizers under release is therefore reproduced: same release protocol, same post-release training to the same step, and the fixed-organizer solution ends an order of magnitude more robust than the learned-organizer solution on both seeds (seed 1: >400 vs 30 under add; seed 2: >400 vs 40 under mul, 95–100 vs 40 under add).
- This is the most consistent UFO-specific finding of the study: what the fixed random organizer builds becomes robust once the organizer is removed; what the learned organizer builds does not.

## Seed 2, equal-length control: learned-UFO network kept on to 81,000 steps

| network (seed 2) | add | mul |
|---|---|---|
| learned UFO at grok (35k) | 55 / 55 / 55 | 40 / 40 / 40 |
| learned UFO kept on, 81k | **35 / 35 / 35** | **35 / 30 / 30** |
| learned UFO released, 81k | 40 / 40 / 40 | 40 / 40 / 40 |

- Keeping the learned organizer on for 46k more steps makes the network somewhat *more* fragile (55 → 35 under add), as on seed 1 (30 → 40, flat). Prediction 3 (both UFO networks stay in the 30–50 band when kept on) holds so far. The seed-2 learned-UFO network thus reads 55 / 35 / 40 across grok / kept-on / released — all fragile; nothing done to the learned-organizer network has moved it out of the band on either seed.
- **Fixed-UFO kept on to 81k: add 25 / 25 / 25; mul 50 / 50 / 225.** Under add the kept-on fixed network is the most fragile reading of seed 2 (grok 35 → 25), as on seed 1 (55 → 30). Prediction 3 holds on both seeds for both organizers.
- **Instrument note — the mul 225 is a first-crossing artifact, not a disagreement between probe seeds.** The three mul curves are almost identical at every probe step (step 50: 49 / 50 / 53; step 100: 61 / 61 / 62; step 400: 24 / 24 / 24). The curve dips to ~50% at step 50, recovers to ~60% by step 100, and crosses 50% for good near step 225. Probe seeds 0 and 1 happened to touch 49–50 at the dip and seed 2 touched 53, so the "first step below 50%" reading splits 50 / 50 / 225 while the curves agree. This is the first case in the study where the half-life reading is not reproducible across probe seeds, and it is the metric, not the network, that is unstable: a curve hovering at the threshold makes the first-crossing rule fragile. For the paper, the half-life should be reported alongside the full curves (or with a second summary such as the area under the division-accuracy curve over 400 steps, which is unaffected by this), and non-monotone curves should be flagged. The honest reading for this network under mul is "about 50, with a non-monotone decay".
- The seed-2 fixed-UFO network now reads grok 35 / 40, kept on 25 / ~50, released 95–100 / >400 (add / mul): the release effect on seed 2 is large relative to both the grok-time and the kept-on network.

## Seed 2, control (a): no-UFO network continued to 137,000 steps

| network (seed 2) | add | mul |
|---|---|---|
| no UFO at grok (81k) | 40 / 40 / 40 | 50 / 50 / 50 |
| no UFO, 137k | **60 / 60 / 65** | **55 / 55 / 55** |

- **Prediction 6 ("plain continued 56k past grok becomes fragile, <=40, on both seeds, ~80%") failed on seed 2.** On seed 1 the same control dropped from 75 to 25–30; on seed 2 it rose slightly, from 40 to 60–65 under add, and stayed flat under mul. "Long plain training makes the network fragile" is a seed-1 observation, not a finding.
- Consequence for the reading of the release controls: on seed 1 the released fixed network (>400) was contrasted with a plain network that long training had made fragile (25–30). On seed 2 the contrast is with a plain network that stays at 55–65, and the released fixed network (95–100 add, >400 mul) is still clearly above it. The release effect does not depend on plain training degrading.
- The mul curves are non-monotone (dip to ~8% at step 75, partial recovery to ~20% by step 400); the half-life is unaffected here because the first crossing is unambiguous.

## Seed 3, control (b): fixed-UFO network released at grok (44k), continued to 85,000 steps

Run in the parallel session with `STOP_AFTER=C_FIXED`.

| network (seed 3) | add | mul |
|---|---|---|
| fixed UFO at grok (44k) | 45 / 45 / 45 | 55 / 60 / 60 |
| fixed UFO released, 85k | **125 / 125 / 125** | **150 / 150 / 150** |
| no UFO at grok (85k) | 55 / 65 / 55 | 175 / 175 / 175 |

- The release effect reproduces in direction on the third seed: about 2.8x under add and 2.5x under mul relative to the same network at grok.
- It is the smallest of the three seeds, and under mul the released network (150) does **not** beat the no-UFO network at grok (175). It is the most robust network of its seed under add only.

### Release of the fixed organizer across all three seeds (add / mul)

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| fixed UFO at grok | 55 / 150–175 | 35 / 40 | 45 / 55–60 |
| fixed UFO released | >400 / 200–225 | 95–100 / >400 | 125 / 150 |
| gain | >7x / ~1.3x | ~2.8x / >10x | ~2.8x / ~2.5x |
| no UFO at grok | 75 / 225 | 40 / 50 | 55–65 / 175 |
| released fixed is most robust of seed? | add yes, mul tie | yes, yes | add yes, mul no |

What holds on all three seeds: release raises the fixed-organizer network's half-life under both tasks, and makes it the most robust network of its seed under add. What does not hold: the size of the gain (1.3x to >10x), which task shows it most, and superiority under mul. The learned-organizer release, run on seeds 1 and 2 only, gave no gain on either.

Predictions scored (`predictions_seed23.md`): 1 held 2/3 seeds; 3 held; 4 held (most robust on >=1 seed; >400 on seed 2 under mul only); 5 held; 6 failed on seed 2; 7 failed (learned network on seeds 2 and 3); 10 failed on seed 2.
