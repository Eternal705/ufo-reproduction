# Calibrating the probe against other measures (seeds 1 and 2, 16 networks)

Scripts: `scripts/calibrate_probe.py` (measures per network), `scripts/calibration_table.py` (join with probe readings, rank correlations).
Outputs: `results/calibration/network_measures.csv`, `network_measures_cka.csv`, `probe_vs_measures.csv`, `summary.txt`.
The seed-1 addition probes of the grok-time and kept-on networks originally ran for 200 steps; they were re-run to 400 steps
(`results/calibration/add400/`, same half-lives) so that every network has a full curve.

The probe never looks inside a network. This note does, once, to ask what its reading corresponds to.

## 1. A second summary of the same curves: area under the curve (AUC)

AUC = mean division validation accuracy over the 400 probe steps (trapezoid rule), averaged over probe seeds. Unlike the half-life it does not depend on a threshold.

| network | half-life add / mul | AUC add / mul |
|---|---|---|
| s1 learned, grok | 30 / 35 | 19 / 36 |
| s1 learned, kept on | 40 / 55 | 21 / 46 |
| s1 learned, released | 30 / 30 | 9 / 19 |
| s1 fixed, grok | 55 / 150 | 24 / 47 |
| s1 fixed, kept on | 30 / 40 | 17 / 45 |
| s1 fixed, released | >400 / 200 | 73 / 55 |
| s1 plain, grok | 75 / 225 | 34 / 52 |
| s1 plain, long | 25 / 30 | 8 / 21 |
| s2 learned, grok | 55 / 40 | 40 / 44 |
| s2 learned, kept on | 35 / 30 | 14 / 42 |
| s2 learned, released | 40 / 40 | 11 / 20 |
| s2 fixed, grok | 35 / 40 | 15 / 40 |
| s2 fixed, kept on | 25 / 50 | 14 / 49 |
| s2 fixed, released | 95 / >400 | 26 / 83 |
| s2 plain, grok | 40 / 50 | 13 / 27 |
| s2 plain, long | 60 / 55 | 16 / 26 |

Half-lives are medians over probe seeds.

- Half-life and AUC agree only moderately (Spearman +0.73 under add, +0.74 under mul). They are two readings of the same curves and they rank the networks differently.
- **The release result survives the change of summary.** Fixed organizer, grok → released: AUC 24 → 73 and 47 → 55 on seed 1, 15 → 26 and 40 → 83 on seed 2 (up in all four cases). Learned organizer, grok → released: 19 → 9, 36 → 19, 40 → 11, 44 → 20 (down in all four). The asymmetry is, if anything, clearer under AUC.
- **"Kept-on networks are fragile" is half-life-specific under mul.** Under mul the four kept-on networks cross 50% early (half-life 30–55) but then hold at roughly 40–60% for the rest of the probe, giving AUC 42–49 — close to the seed-1 no-UFO network at grok (52, half-life 225) and well above the released learned networks (19–20) and long-trained plain networks (21–26). Under add they are low by both summaries (AUC 14–21).
- **Non-monotone curves are not rare.** 10 of the 96 curves re-cross 50% after their first crossing, in 5 networks: every kept-on network under mul (9 curves) and one curve of the seed-1 released fixed network under add. The earlier statement "one documented case" (paper draft, upstream issue) undercounted; the instability of the first-crossing rule is systematic for kept-on networks under mul.

## 2. Does any other measure track the probe?

Spearman rank correlation across the 16 networks:

| measure | half-life add | half-life mul | AUC add | AUC mul |
|---|---|---|---|---|
| training steps | −0.04 | +0.02 | −0.24 | −0.16 |
| answer-logit margin (mean) | +0.11 | −0.06 | −0.48 | −0.41 |
| answer-logit margin (minimum over validation set) | +0.19 | +0.13 | +0.54 | +0.55 |
| total weight norm | +0.25 | +0.08 | −0.24 | −0.41 |
| output-layer norm | +0.14 | +0.07 | −0.38 | −0.39 |
| effective dimension of MLP activations, layer 0 | +0.02 | +0.09 | −0.44 | −0.34 |
| effective dimension of MLP activations, layer 1 | +0.39 | +0.44 | −0.07 | −0.03 |
| Fourier concentration of number embeddings | −0.18 | −0.17 | +0.10 | +0.07 |
| accuracy after 10% random weight perturbation (flatness) | −0.24 | −0.12 | +0.17 | +0.27 |

- **Nothing we measured explains the probe.** No correlation exceeds 0.55 in magnitude, and only the minimum margin has the same sign under both summaries with a non-trivial size. With 16 networks, |ρ| below about 0.5 is not distinguishable from zero.
- **Flatness in weight space does not predict resistance to forgetting.** The flattest networks by random perturbation are those with the organizer still on (accuracy 98–100% after a 10% perturbation), and they are among the quickest to drop below 50%. The most robust network of seed 1 (released fixed) loses almost all accuracy under the same perturbation (2%). This contradicts the reading suggested earlier in `forgetting_probe.md` ("more like flatness/margin").
- **Effective dimension separates regimes but not robustness.** With an organizer on, last-layer MLP activations at the readout position are almost one-dimensional (participation ratio 1.0–2.0; the UFO bottleneck is two-dimensional). Released and plain networks are at 14–43. Within the high-dimensional group the half-life ranges from 25 to >400.
- Fourier concentration is uninformative here (0.11–0.12 for every network; a flat spectrum gives 0.10).

## 3. Representational similarity (linear CKA, last-layer MLP activations at the readout position)

- After release, the fixed-organizer network resembles the no-UFO network of the same seed: 0.60 (seed 1) and 0.64 (seed 2). The released learned-organizer network does not: 0.26 and 0.09.
- Networks with the fixed organizer on are nearly identical to each other, also across seeds (0.84–0.99); with activations this low-dimensional, CKA is dominated by one or two directions and this should not be over-read.
- Learned-organizer networks resemble nothing else, including their own later states (≤ 0.11).

Reading: release lets the fixed-organizer solution reorganize into the same family as the plain solution of that seed, yet it ends more robust than that plain solution at grok (AUC 73 vs 34 and 55 vs 52 on seed 1; 26 vs 13 and 83 vs 27 on seed 2). The learned-organizer solution goes somewhere else. This is consistent with the co-adaptation hypothesis and is the first piece of evidence for it that does not come from the probe itself. It is two seeds.

## What this changes

1. Report AUC next to half-life everywhere; flag non-monotone curves.
2. The main result (release helps the fixed organizer, not the learned one) holds under both summaries.
3. "Kept-on networks are easy to overwrite" must be qualified: true under add, threshold-dependent under mul.
4. The probe is not a proxy for flatness, weight norm, margin or effective dimension. What it does measure remains open; it carries information these measures do not.
