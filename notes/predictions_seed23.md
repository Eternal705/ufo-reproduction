# Predictions for seeds 2 and 3, written before any seed-2 result (2026-12-21)

Recorded so that the seed-2/3 outcome can be compared against what we expected, not against what we would have liked. Seed-1 results and controls are in `forgetting_probe.md`.

## Grok steps

Reference (H100, `reference_results.csv`, WD 0.03): seed 1 plain 98k / learned 31k / fixed 34k; seed 2 98k / 25k / 31k; seed 3 114k / 33k / 56k. Our CPU seed 1 came out 84k / 37k / 27k, i.e. within about ±15k of the reference. Prediction: seed 2 learned 25–40k, fixed 25–40k, plain 85–110k; seed 3 learned 25–45k, fixed 45–70k, plain 100–130k. Seed 3's fixed organizer is the slowest of the three in the reference, which makes seed 3 the natural test of whether the release effect depends on how constraining the random projection happened to be.

## Half-lives (add, lr/10)

1. Ordering at grok, plain > fixed > learned. Expect it to hold on both seeds (confidence ~70%). The weakest link is fixed vs learned: on seed 1 they were 55 vs 30, and either could move by ±15. Plain being the most robust at grok is the part I expect most firmly (~85%): it has the most post-memorization training behind it on every seed.
2. Absolute values: plain at grok 60–100; learned at grok 25–45; fixed at grok 35–80. Probe-seed spread within ±5 as on seed 1.
3. Equal-length (organizer kept on): both UFO networks stay in the fragile band (30–50) on both seeds (~75%).
4. Release, fixed organizer: this is the prediction I am least sure of. I expect the released fixed-UFO network to be the most robust network of its seed on at least one of the two seeds (~55%), and to reach >400 on at most one (~35%). If it fails on seed 3 but holds on seed 2, the "how constraining was the projection" reading gains support.
5. Release, learned organizer: stays in the fragile band on both seeds (~80%). The learned organizer co-adapts; I expect that to be a property of the method, not of seed 1.
6. Plain continued 56k past grok: becomes fragile (≤40) on both seeds (~80%). Logit-scale growth under WD 0.03 should be seed-independent.

## Half-lives (mul)

7. Every network keeps division longer under mul than under add, on every seed (~90%).
8. Ordering under mul at grok same as under add, with larger spread (~70%).
9. The fragile band reads ~30 under both tasks (compatibility buys nothing for fragile networks) (~65%).
10. The released fixed-UFO network's advantage over the plain-at-grok network is smaller under mul than under add (~60%).

## What would change the story

- If learned < fixed at grok flips on both seeds: the two organizer types are not separable by this probe; the paper's ranking is untested either way.
- If plain is not the most robust at grok on either seed: the main seed-1 finding ("organizer-trained networks forget faster") is seed-specific and should be reported as such.
- If the released fixed-UFO network is fragile on both seeds: the ">400" result is a seed-1 accident, and the pressure/history split collapses to "pressure: fragile", full stop.
- If the released learned-UFO network is robust on either seed: the fixed/learned asymmetry is not real.
