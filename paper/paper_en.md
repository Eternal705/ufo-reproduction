# Releasing a Fixed Random UFO at Grok Makes the Solution Harder to Overwrite: A Three-Seed Independent Reproduction with a Behavioral Probe

**Yamato Kogure** (independent researcher)

*Draft of 2026-12-22. Experiments, analysis and drafting were carried out with an AI assistant (Claude, Anthropic); see Acknowledgments.*

## Abstract

Unified Factored Organizers (UFOs) accelerate grokking and are discarded after training. We report that *when* the organizer is removed matters. In a three-seed CPU reproduction of the modular-division experiments of Sheppard et al. (arXiv:2611.11862), switching off a **fixed random** UFO at the grok step and continuing ordinary training made the solution harder to overwrite on all three seeds and under both probe tasks, by a factor of about 1.3 to more than 10. The same release applied to the **learned** organizer produced no gain on the two seeds tested. The result holds under two summaries of the forgetting curve (half-life and area under the curve).

Robustness is measured with a behavioral probe that never inspects internals: a grokked network is fine-tuned on a second task at a reduced learning rate, and we record the number of steps until its division validation accuracy first falls below 50% (the *half-life*).

Supporting observations:

1. **The acceleration reproduces.** On all three seeds, networks trained with a UFO grok 1.6–3.1× faster than the network trained without one. In the authors' reference data for this condition, the fixed random organizer already provides most of that acceleration.
2. **Solutions obtained with the learned organizer are consistently easy to overwrite.** Their half-life at grok lies between 20 and 55 steps in all nine readings (three seeds, two probe tasks), and neither keeping the organizer on nor releasing it moved them into the robust range.
3. **The ordering at grok is seed-dependent.** "The network trained without a UFO is the most robust at grok" held on only two of three seeds, and we do not claim it.

Taken together, in this condition a fixed random organizer that is removed at grok appears favorable on both speed and robustness. We do not know why release helps the fixed organizer and not the learned one; we state hypotheses and the experiments that would test them. The probe is reproducible across probe seeds, but it is a comparator that depends on the probe task and the thresholding rule, not an absolute scale. The study covers three seeds, one condition and one small network; everything below is reported as an observation in this setting.

## 1 Introduction

We started from the question of whether a network that grokked quickly with a UFO and a network that grokked slowly without one can be told apart from their input–output behavior alone. The control experiments for that question produced the result in the title: what happens to the solution depends on whether, and when, the organizer is taken away.

Sheppard, Albalak, Lehman and Stanley [1] show that regularizing a transformer's activations with a small autoencoder that has a two-dimensional bottleneck (a UFO) greatly accelerates grokking [4] of modular division (mod 97). The UFO is discarded after training. The authors evaluate the effect by steps-to-grok and by visualizing internal representations.

Two networks that both reach 99% validation accuracy have not necessarily found the same solution. That equal performance can hide very different representations is the subject of the same group's fractured entangled representation hypothesis [2], and of the broader literature on underspecification [5]. We therefore fix one way of measuring that uses no internals, and record what it can distinguish and where it stops being trustworthy.

The contributions are:

- a controlled observation that releasing a fixed random organizer at grok makes the solution harder to overwrite, while releasing the learned organizer does not (Section 4.3);
- an independent reproduction on different hardware (CPU), and a re-aggregation of the authors' 144 reference runs;
- a procedure for a forgetting-based behavioral probe, together with its calibration record.

We do not claim a new principle. That networks of equal accuracy can differ in quality is known; forgetting has been used as a lens on representations before [6, 7, 8], including by the same group, whose companion paper reports that unified factored representations forget less when fine-tuned on compatible patterns [3]. That paper motivates our choice of probe; what we add is the application to networks trained with UFOs. This note applies that idea to UFOs, with concrete numbers and with the limits of the measurement stated.

## 2 Reproduction

The acceleration reproduced on all three seeds. We study the paper's intercomponent / MLP condition at weight decay 0.03, using the authors' code (`fl97inc/are-ufos-real` @ `e1ee009`) with the training dynamics unchanged. Our only additions are a checkpoint every 5,000 steps, exact resume, and export of the final weights.

**Table 1. Grok step (first step at which validation accuracy crosses the upstream threshold).**

| network | seed 1 | seed 2 | seed 3 | reference, H100 (seeds 1 / 2 / 3) |
|---|---|---|---|---|
| learned UFO (selective updates) | 37,000 | 35,000 | 38,000 | 31,000 / 25,000 / 33,000 |
| fixed random UFO | 27,000 | 52,000 | 44,000 | 34,000 / 31,000 / 56,000 |
| no UFO | 84,000 | 81,000 | 85,000 | 98,000 / 98,000 / 114,000 |

The CPU and H100 numbers do not coincide, but the relation is preserved: UFO-trained networks grok 1.6–3.1× faster than the no-UFO network.

### 2.1 Re-aggregation of the reference data

We re-aggregated the authors' published `reference_results.csv` (8 seeds × 18 treatments) by treatment median. For the condition studied here (intercomponent / MLP, weight decay 0.03):

**Table 2. Median grok step over 8 reference seeds.**

| treatment | median grok step |
|---|---|
| no UFO | 99,000 |
| learned UFO (selective updates) | 32,000 |
| fixed random UFO | 42,000 |
| learned UFO (non-selective updates) | 65,000 |

A fixed random organizer already delivers most of the acceleration (99,000 → 42,000); learning adds a further factor of about 1.3. Letting the organizer learn non-selectively is slower than not letting it learn at all.

This is condition-dependent. In the intracomponent / MLP condition the fixed random organizer does not help (95,500) and only the learned organizer does (48,000). All probe experiments below were run in the intercomponent / MLP condition.

## 3 Method

The probe teaches a grokked network a second task and measures how quickly it loses the first. It uses only input–output accuracy and ordinary gradient steps; weights and activations are never consulted.

### 3.1 Probe procedure

1. Load the weights of a network that has grokked division (x / y mod 97). No UFO is attached.
2. Train on the probe task for 400 steps with the upstream optimizer (AdamW, weight decay 0.03) and the learning rate reduced tenfold (1e-4).
3. Record division validation accuracy every 5 steps for the first 100 steps and every 25 steps thereafter.
4. The half-life is the first recorded step at which division validation accuracy is below 50%. If this does not happen within 400 steps we write ">400".
5. Repeat for probe seeds 0, 1 and 2, which change only the batch order of the probe task.

The learning rate is reduced because at the upstream rate (1e-3) every network collapses to chance within about 15 steps and no difference is visible.

### 3.2 Probe tasks

| task | definition | relation to division |
|---|---|---|
| add | x + y mod 97 | a different group operation |
| mul | x · y mod 97 | the same multiplicative group (the inverse operation) |
| divshift | x / y + 3 mod 97 | division with all answers shifted |

Main results are reported for add and mul. divshift was run on seed 1 only and saturated the probe (Section 5.2).

### 3.3 Networks compared

On each seed we train three networks (learned UFO, fixed random UFO, no UFO) and probe them at the following points. *T* denotes the grok step of the no-UFO network of the same seed.

| name | description | seeds |
|---|---|---|
| at grok | each network at its own grok step | 1, 2, 3 |
| kept on | trained to *T* with the UFO loss left on | 1, 2 |
| released | UFO loss switched off at grok, trained to *T* | fixed: 1, 2, 3; learned: 1, 2 |
| long | no-UFO network trained to *T* + 56,000 | 1, 2 |

For seeds 2 and 3 we wrote down predictions with confidence levels before seeing any result (`notes/predictions_seed23.md`). They are scored in Section 6.3.

### 3.4 Compute

2 vCPUs, 7 GB RAM, no GPU. Python 3.12, PyTorch 2.13.0 (CPU). Runs were executed one at a time.

## 4 Results

All table entries are half-lives in probe steps, written "add / mul". Where the three probe seeds agree we give one value; otherwise a range. Every network has at least 99% division validation accuracy before probing.

### 4.1 At grok

The learned-UFO network never exceeded 55 on any seed or task. The no-UFO network was the most robust on two of three seeds.

**Table 3. Half-life at grok (add / mul).**

| network | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| learned UFO | 30 / 35 | 55 / 40 | 20 / 20 |
| fixed random UFO | 50–60 / 150–175 | 35 / 40 | 45 / 55–60 |
| no UFO | 70–75 / 225 | 40 / 50 | 55–65 / 175 |

On seeds 1 and 3 the ordering is no UFO > fixed > learned, and the no-UFO network stands well apart under mul (175–225). On seed 2 all six readings fall between 35 and 55 and the learned-UFO network is the highest under add. The mul reading of the fixed random UFO network (150–175, 40, 55–60) is the most seed-sensitive quantity in this study.

### 4.2 Organizer kept on

Matching training length to *T* does not remove the difference: networks that keep their UFO stay easy to overwrite.

**Table 4. Organizer kept on to *T* (add / mul).**

| network | seed 1 (*T* = 84,000) | seed 2 (*T* = 81,000) |
|---|---|---|
| learned UFO, at grok | 30 / 35 | 55 / 40 |
| learned UFO, kept on | 40 / 55 | 35 / 30–35 |
| fixed UFO, at grok | 50–60 / 150–175 | 35 / 40 |
| fixed UFO, kept on | 30 / 40 | 25 / ≈50 (see 5.3) |

The difference at grok is therefore not explained by UFO-trained networks having trained for fewer steps. For the fixed-UFO network, keeping the organizer on lowered the add half-life on both seeds.

### 4.3 Organizer released at grok

Removing the fixed random organizer raised the half-life on all three seeds under both tasks. Removing the learned organizer did not.

**Table 5. Organizer released at grok and trained to *T* (add / mul).**

| network | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| fixed UFO, at grok | 50–60 / 150–175 | 35 / 40 | 45 / 55–60 |
| fixed UFO, released | 375–>400 / 200–225 | 95–100 / >400 | 125 / 150 |
| gain (approx.) | >7× / ≈1.3× | ≈2.8× / >10× | ≈2.8× / ≈2.6× |
| learned UFO, at grok | 30 / 35 | 55 / 40 | 20 / 20 |
| learned UFO, released | 30 / 30 | 40 / 40 | not run |
| no UFO, at grok (for comparison) | 70–75 / 225 | 40 / 50 | 55–65 / 175 |

Under add, the released fixed-UFO network is the most robust network of its seed on all three seeds. Under mul it is the most robust on seed 2, level with the no-UFO network on seed 1, and below it on seed 3 (150 vs 175). The size of the gain, and the task on which it is larger, vary with seed.

With the same procedure and the same training length, the released fixed-UFO and released learned-UFO networks end far apart (≥375 vs 30 under add on seed 1; >400 vs 40 under mul on seed 2). This asymmetry is established on two seeds; the learned-UFO release was not run on seed 3.

### 4.4 Long training without a UFO

Training the no-UFO network 56,000 steps past grok had opposite effects on the two seeds.

**Table 6. No-UFO network trained past grok (add / mul).**

| network | seed 1 | seed 2 |
|---|---|---|
| no UFO, at grok | 70–75 / 225 | 40 / 50 |
| no UFO, +56,000 steps | 25–30 / 30 | 60–65 / 55 |

On seed 1 it became much easier to overwrite; on seed 2 slightly harder. We cannot say that long plain training makes a network fragile. On both seeds, however, the released fixed-UFO network exceeds this long-trained network.

### 4.5 Dependence on the probe task

Networks that are easy to overwrite show nearly the same half-life under add and mul: the learned-UFO network reads 20–55 under add and 20–55 under mul across every condition. The no-UFO network, by contrast, lasted about three times longer under mul than under add on seeds 1 and 3 (70–75 vs 225; 55–65 vs 175). This gap is absent on seed 2 (40 vs 50).

Under divshift (seed 1 only) all three networks read 20–35 and could not be distinguished.

## 5 Calibration of the instrument

With the procedure held fixed, the probe is usable as a comparator between networks. It is not an absolute scale of "representation quality". The evidence follows.

### 5.1 Reproducibility across probe seeds

The three readings obtained by changing the probe task's batch order agreed to within one or two recording intervals, with one exception (Section 5.3). Networks with identical 99% validation accuracy are separated reproducibly over a range from 20 to >400. What produces the differences is the training seed and training history of the network, not the randomness of the probe.

### 5.2 Saturation by learning rate and task

A probe that is too strong erases the differences. At the upstream learning rate (1e-3) every network collapsed within about 15 steps. Under divshift every network read 20–35 even at 1e-4. We chose divshift as "the task closest to division", but it demands a different answer for the same input, which presumably overwrites division directly at the output. Our intuition about which task is "close" was not reliable.

### 5.3 Instability of the first-crossing rule

The rule "first step below 50%" is fragile when accuracy hovers near the threshold. For the seed-2 fixed-UFO kept-on network under mul, the half-life split into 50 / 50 / 225, although the three curves are almost identical:

**Table 7. Division validation accuracy during the probe (seed 2, fixed UFO kept on, mul).**

| probe step | probe seed 0 | probe seed 1 | probe seed 2 |
|---|---|---|---|
| 50 | 49% | 50% | 53% |
| 100 | 61% | 61% | 62% |
| 200 | 51% | 53% | 52% |
| 400 | 24% | 24% | 24% |

Accuracy dips to about 50% at step 50, recovers to about 60%, and falls below 50% again near step 225. Whether the dip happened to touch the threshold decided the reading. What split was the metric, not the network. This is not an isolated case. Of the 96 curves on seeds 1 and 2, 10 re-cross 50% after their first crossing, in five networks: every network that kept its organizer, under mul (9 curves), and one curve of the seed-1 released fixed-UFO network under add. Half-lives should be reported together with a threshold-free summary (Section 5.5), and non-monotone curves should be flagged.

### 5.4 Relation to weight norm

Half-life is not ordered by weight norm alone. We looked at weights only as a confound check, on seed 1 only; this is not part of the probe.

**Table 8. Total weight norm and add half-life (seed 1).**

| network | total weight norm | half-life (add) |
|---|---|---|
| fixed UFO, kept on | 77 | 30 |
| fixed UFO, released | 321 | 375–>400 |
| learned UFO, released | 435 | 30 |
| no UFO, at grok | 539 | 70–75 |
| no UFO, +56,000 steps | 1,011 | 25–30 |

The networks with the smallest and the largest norm are both easy to overwrite; one in between is the most robust. The probe is not simply a logit-scale meter, but we have not identified what it measures.

### 5.5 A second summary, and what the probe does not track

We computed the area under the curve (AUC: mean division validation accuracy over the 400 probe steps) for the 16 networks of seeds 1 and 2, and compared both summaries with measures taken from inside the networks. Looking inside is not part of the probe; it is done once here to ask what the probe's reading corresponds to. Details are in `notes/calibration.md`.

**Table 9. Half-life and AUC (add / mul), seeds 1 and 2.**

| network | seed 1 half-life | seed 1 AUC | seed 2 half-life | seed 2 AUC |
|---|---|---|---|---|
| learned UFO, at grok | 30 / 35 | 19 / 36 | 55 / 40 | 40 / 44 |
| learned UFO, kept on | 40 / 55 | 21 / 46 | 35 / 30 | 14 / 42 |
| learned UFO, released | 30 / 30 | 9 / 19 | 40 / 40 | 11 / 20 |
| fixed UFO, at grok | 55 / 150 | 24 / 47 | 35 / 40 | 15 / 40 |
| fixed UFO, kept on | 30 / 40 | 17 / 45 | 25 / 50 | 14 / 49 |
| fixed UFO, released | >400 / 200 | 73 / 55 | 95 / >400 | 26 / 83 |
| no UFO, at grok | 75 / 225 | 34 / 52 | 40 / 50 | 13 / 27 |
| no UFO, +56,000 steps | 25 / 30 | 8 / 21 | 60 / 55 | 16 / 26 |

Half-lives are medians over probe seeds. Three points follow.

- **The release result holds under both summaries.** Releasing the fixed organizer raised AUC in all four seed × task cases (24 → 73, 47 → 55, 15 → 26, 40 → 83). Releasing the learned organizer lowered it in all four (19 → 9, 36 → 19, 40 → 11, 44 → 20).
- **"Networks that keep their organizer are easy to overwrite" is threshold-dependent under mul.** These networks fall below 50% early but then hold at roughly 40–60%, so their AUC under mul (42–49) is close to that of the seed-1 no-UFO network at grok (52) and above the released learned-UFO and long-trained no-UFO networks (19–26). Under add they are low by both summaries (14–21). Half-life and AUC agree only moderately overall (Spearman +0.73 under add, +0.74 under mul).
- **None of the internal measures we tried explains the probe.** Across the 16 networks, the rank correlation of half-life or AUC with training steps, mean answer-logit margin, weight norm, effective dimension of the MLP activations, Fourier concentration of the number embeddings, and accuracy after random weight perturbation never exceeds 0.55 in magnitude; with 16 networks, values below about 0.5 are not distinguishable from zero. In particular, flatness in weight space does not predict resistance to forgetting: the networks most tolerant of a 10% random weight perturbation (98–100% accuracy) are those with the organizer still on, while the most robust network of seed 1 (released fixed UFO) drops to 2% under the same perturbation.

One internal observation bears on the hypotheses of Section 6.2. In linear CKA of last-layer MLP activations, the released fixed-UFO network resembles the no-UFO network of the same seed (0.60 and 0.64), whereas the released learned-UFO network does not (0.26 and 0.09).

## 6 Discussion

We separate observations from interpretation.

### 6.1 What can be stated as observation

- **Speed of grokking does not tell us how easily the solution is overwritten.** Networks with the same validation accuracy differed by more than a factor of 20 in half-life.
- **Solutions from the learned organizer were in the easy-to-overwrite band under every condition tried**: at grok (three seeds), kept on (two seeds) and released (two seeds), half-lives were 20–55. By AUC they are mid-range under mul while the organizer is present (36–46) and lowest after release (19–20); in no case do they reach the range of the released fixed-UFO networks.
- **Solutions from the fixed random organizer are easy to overwrite while the organizer is present and become harder to overwrite once it is removed.** The direction agrees on three seeds; the magnitude does not.
- **The ordering at grok depends on the seed.** Comparing network quality on a single seed is misleading. After seed 1 alone, this study itself was close to concluding that the no-UFO network is the most robust.

Taken together with the re-aggregated reference data (Section 2.1), in this condition the learning part of the organizer adds a factor of about 1.3 in speed while leaving a solution that does not become robust on release. Using a fixed random organizer and removing it after grok appears favorable on both speed and robustness. This is an observation for the intercomponent / MLP condition and does not carry over to conditions where the fixed random organizer fails to accelerate (intracomponent / MLP).

### 6.2 Hypotheses

The following are readings that the data did not show directly and that further experiments can test.

- **Co-adaptation.** The learned organizer changes together with the network, so the network's solution takes a shape fitted to the organizer and is not tidied up when the organizer is removed. A fixed random organizer is a constraint unrelated to the network, so once it is removed weight decay can reorganize the solution. The CKA observation of Section 5.5 is consistent with this on two seeds: after release the fixed-organizer network moves into the same family of representations as the no-UFO network of its seed, and the learned-organizer network does not. It is not a test of the hypothesis.
- **Scaffold.** The constraint of the fixed organizer works not as a destination but as a scaffold that is meant to be taken away.
- **Discrimination.** A robust solution distinguishes a change that is consistent with the original task (mul) from one that is not (add); a fragile solution does not. For the no-UFO network, mul lasted about three times longer than add on two seeds, but for the released fixed-UFO network this ratio reverses from seed to seed, so support is weak. The relation to the compatibility condition discussed in a companion paper from the same group [3] is left for future work.

### 6.3 Scoring the pre-registered predictions

Of the predictions written before the seed-2 and seed-3 results, those that could be scored are listed below. Of the four predictions held with 80–90% confidence, only one held fully.

**Table 10. Predictions and outcomes.**

| prediction (confidence) | outcome |
|---|---|
| no UFO is the most robust at grok (≈85%) | held on 2 of 3 seeds; failed on seed 2 |
| with the UFO kept on, networks stay in the fragile band (≈75%) | held |
| the released fixed-UFO network is the most robust on at least one seed (≈55%) | held |
| the released learned-UFO network stays fragile (≈80%) | held (seeds 1, 2) |
| long training makes the no-UFO network fragile (≈80%) | failed on seed 2 |
| every network lasts longer under mul than under add (≈90%) | failed (learned UFO, seeds 2 and 3) |
| the released fixed-UFO network's advantage is smaller under mul (≈60%) | failed on seed 2 |

Intuition forecasts poorly in this area, and writing predictions down before scoring them was worthwhile.

## 7 Limitations

These results are observations in a small setting and do not refute the claims of the UFO paper.

- **Three seeds.** "Two of three" is compatible with a true frequency of one half or of nine tenths. The distribution of the release gain is unknown.
- **Controls are not complete across seeds.** Kept-on, learned-UFO release and long training were run on seeds 1 and 2 only; seed 3 has only the fixed-UFO release.
- **One condition.** Intercomponent / MLP at weight decay 0.03. Attention-targeted conditions and the no-weight-decay regime were not examined.
- **One task, a small network.** Modular division mod 97 with a small transformer.
- **Resistance to forgetting is not "unified factored representation" itself.** Half-life can depend on properties other than representational structure, such as flatness or margin. We did not examine how our readings correspond to the internal properties the authors study.
- **One probe configuration.** Learning rate 1e-4, 400 steps. We compared two summaries of the curves (Section 5.5) but did not vary the learning rate or the probe length.
- **We do not know what the probe measures.** It is not a proxy for any of the internal measures we tried (Section 5.5).
- **The literature search was not exhaustive.** We found no prior work comparing UFO-trained networks by forgetting, but cannot say that none exists.

## 8 Next experiments

We separate questions that more runs can answer from questions that need a different experiment.

| question | experiment | kind |
|---|---|---|
| How often is the no-UFO network the most robust at grok? | same procedure on 8–20 seeds | more runs |
| What is the distribution of the release gain? | fixed and learned release on the same seeds | more runs |
| Is co-adaptation the cause of the asymmetry? | freeze the learned organizer partway, then release; does it gain like the fixed one? | hypothesis test |
| Does the timing of release matter? | release before, at, and after grok | hypothesis test |
| What does the probe measure? | a first comparison (Section 5.5) found no proxy among margin, norm, flatness and effective dimension; next: Hessian-based sharpness, local intrinsic dimension, per-layer analysis | calibration |
| Does it hold in other conditions? | attention conditions, intracomponent conditions, no weight decay | generalization |
| Is the metric stable? | AUC added for seeds 1 and 2 (Section 5.5); still to do: seed 3, and varying learning rate and probe length | calibration |

With a GPU, the "more runs" questions should be answerable in hours. The scripts accompanying this note run the same stages for any seed index.

## Reproducibility

Every number can be recomputed from the CSV files in the repository https://github.com/Eternal705/ufo-reproduction with `scripts/halflife.py`.

- `scripts/run_seed.sh` runs all stages for one seed (training, probes, controls) and resumes with the same command after an interruption.
- `scripts/probe_forgetting.py` is the probe.
- `patches/training_checkpoint_resume.patch` is the diff against upstream. `scripts/test_resume.py` verifies that an interrupted-and-resumed run matches an uninterrupted run with zero weight difference.
- `notes/forgetting_probe.md` is the record in the order the experiments were run, including interpretations that were wrong and the controls that overturned them.
- `notes/predictions_seed23.md` contains the pre-registered predictions.

Trained weights for seeds 1 and 2 (16 checkpoints, about 2 MB each) are in `weights/`. `scripts/calibrate_probe.py` and `scripts/calibration_table.py` reproduce Section 5.5.

## Acknowledgments and use of AI

We thank the authors of the UFO paper for releasing their code and reference data, without which this check would not have been possible.

An AI assistant (Claude, Anthropic) was used for the design, execution and analysis of the experiments and for drafting this text. The framing of the question, the decisions on whether to proceed, and responsibility for the final content rest with the author.

## References

Bibliographic details to be verified against the originals before submission.

1. Sheppard, Albalak, Lehman, Stanley. Are UFOs Real? Introducing Unified Factored Organizers. arXiv:2611.11862, 2026.
2. Kumar, Clune, Lehman, Stanley. Questioning Representational Optimism in Deep Learning: The Fractured Entangled Representation Hypothesis. arXiv:2505.11581, 2025.
3. Lila Sciences. Unified Factored Representations Resist Catastrophic Forgetting. arXiv:2611.11020, 2026. (Author list to be verified.)
4. Power, Burda, Edwards, Babuschkin, Misra. Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets. arXiv:2201.02177, 2022.
5. D'Amour et al. Underspecification Presents Challenges for Credibility in Modern Machine Learning. arXiv:2011.03395, 2020.
6. Mirzadeh, Farajtabar, Pascanu, Ghasemzadeh. Understanding the Role of Training Regimes in Continual Learning. arXiv:2006.06958, 2020.
7. Davari, Asadi, Mudur, Aljundi, Belilovsky. Probing Representation Forgetting in Supervised and Unsupervised Continual Learning. arXiv:2203.13381, 2022.
8. Yong, Ong, Chan. Erased, but Not Gone: Output Forgetting Is Not True Forgetting. arXiv:2606.25001, 2026.
