<!-- Draft issue for fl97inc/are-ufos-real. NOT posted. Requires the results repository to be public (or the link replaced). -->

**Title:** Switching off a fixed random UFO at grok made the solution harder to overwrite (3-seed CPU reproduction + behavioral probe)

Thank you for releasing the code and `reference_results.csv` — they made this check possible.

I re-ran the intercomponent / MLP condition (WD 0.03) on a 2-core CPU for seeds 1–3 with the training dynamics unchanged (only checkpoint/resume and weight export added), and then compared the grokked networks with a probe that does not inspect internals: fine-tune on a second task (add or mul mod 97) at lr/10 without a UFO, and record the step at which division validation accuracy first drops below 50% ("half-life"), over three probe seeds. The probe follows the idea of your companion paper on UFR and catastrophic forgetting (arXiv:2611.11020), applied here to UFO-trained networks.

**What reproduced**

- Acceleration: UFO-trained networks grokked 1.6–3.1× faster than the no-UFO network on all three seeds (CPU grok steps differ from the H100 reference, the relation holds).

**What the probe showed (half-life, add / mul)**

| network at grok | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| learned UFO (scheduled) | 30 / 35 | 55 / 40 | 20 / 20 |
| fixed random UFO (updates0) | 50–60 / 150–175 | 35 / 40 | 45 / 55–60 |
| no UFO | 70–75 / 225 | 40 / 50 | 55–65 / 175 |

| UFO loss switched off at grok, trained to the no-UFO grok step | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| fixed random UFO, released | 375–>400 / 200–225 | 95–100 / >400 | 125 / 150 |
| learned UFO, released | 30 / 30 | 40 / 40 | not run |

1. The learned-organizer network was easy to overwrite under every condition tried (at grok, organizer kept on, organizer released): 20–55 throughout.
2. Releasing the **fixed random** organizer at grok and continuing training raised the half-life on all three seeds under both tasks (≈1.3× to >10×). Releasing the **learned** organizer did not (two seeds).
3. "No UFO is the most robust at grok" held on 2 of 3 seeds only, so I do not claim it.

Together with the reference medians for this condition (no UFO 99k, learned 32k, fixed random 42k), this suggests that in intercomponent / MLP the fixed random organizer, removed after grok, may be favorable on both speed and robustness. I am aware this does not carry over to intracomponent / MLP, where fixed random does not accelerate.

**Limits**

Three seeds, one condition, one small task; several controls on two seeds only. Resistance to forgetting is not the same thing as a unified factored representation, and I have not related the probe to the internal properties you study. The first-crossing half-life is unstable for non-monotone curves (one documented case). Full caveats are in the write-up.

**Two questions, if you have time**

- Did you try switching the UFO loss off partway through training (rather than only discarding the UFO afterwards)?
- Would you expect the learned / fixed asymmetry under release from your understanding of how the scheduled organizer co-adapts with the network?

Write-up, scripts, per-run CSVs and pre-registered predictions: https://github.com/Eternal705/ufo-reproduction (paper: `paper/paper_en.md`)

Disclosure: the experiments and write-up were done with an AI assistant (Claude); I am responsible for the content.
