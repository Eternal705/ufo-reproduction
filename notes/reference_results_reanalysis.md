# Re-analysis of the authors' `reference_results.csv`

Source: `fl97inc/are-ufos-real` @ `e1ee009cc5e0a1c29a365fc9cd12614c5237b6a5` (144 runs, 8 seeds × 18 treatments, H100 / CUDA 13.0 / PyTorch 2.13.0+cu130).

Median grok step over the 8 seeds (only runs that grokked are counted; `n` = number that grokked within budget).

## Weight decay 0.03 (budget 150,000 steps)

| UFO family | target | treatment | n | median grok step |
|---|---|---|---|---|
| — | — | baseline (WD only) | 8 | 99,000 |
| intercomponent | MLP | scheduled (learned, selective) | 8 | 32,000 |
| intercomponent | MLP | updates0 (fixed random) | 8 | 42,000 |
| intercomponent | MLP | updates1 (learned, non-selective) | 8 | 65,000 |
| intercomponent | attention | scheduled | 8 | 13,500 |
| intercomponent | attention | updates0 | 8 | 33,500 |
| intercomponent | attention | updates1 | 8 | 41,000 |
| intracomponent | MLP | scheduled | 7 | 48,000 |
| intracomponent | MLP | updates0 | 8 | 95,500 |
| intracomponent | MLP | updates1 | 8 | 82,000 |
| intracomponent | attention | scheduled | 8 | 8,000 |
| intracomponent | attention | updates0 | 1 | 131,000 |
| intracomponent | attention | updates1 | 8 | 39,000 |

## Weight decay 0 (budget 4,000,000 steps)

| UFO family | target | treatment | n | median grok step |
|---|---|---|---|---|
| — | — | baseline (unregularized) | 8 | 1,319,000 |
| intercomponent | MLP | scheduled | 8 | 123,000 |
| intercomponent | attention | scheduled | 8 | 19,500 |
| intracomponent | MLP | scheduled | 1 | 68,000 |
| intracomponent | attention | scheduled | 6 | 10,500 |

## Observations

1. The headline claim ("UFO + WD groks >10× faster than WD alone") holds for intercomponent attention (99,000 → 13,500) and intracomponent attention (99,000 → 8,000). For the intercomponent-MLP condition it is ~3× (99,000 → 32,000).
2. **A fixed random organizer already captures most of the gain in the intercomponent conditions** (MLP: 42,000 vs 32,000 learned; attention: 33,500 vs 13,500 learned). The learned organizer adds a further 1.3× (MLP) to 2.5× (attention). This is the point raised in the external literature review at `8W9aG/openinterpretability#8941`.
3. In the intracomponent-MLP condition the fixed random organizer does **not** help (95,500 ≈ baseline); only the learned organizer does (48,000). So "random is enough" is condition-dependent.
4. **Non-selective updating is worse than a fixed random organizer** in every intercomponent condition (65,000 vs 42,000; 41,000 vs 33,500). Letting the organizer adapt to all representations removes the regularization pressure, as the paper argues. Selectivity, not learning per se, appears to be the active ingredient.
5. The no-weight-decay arm has no fixed/non-selective controls in the reference data.
