# Trained weights (seeds 1 and 2)

Sixteen checkpoints, about 2 MB each, as written by the patched upstream trainer (`patches/training_checkpoint_resume.patch`).
Each file is a `torch.save` dict with `model` (state dict of `ufo.model.ArithmeticTransformer`), `step`, `grok_step`,
`metadata`, and for UFO runs `ufo_autoencoder`. Load with `torch.load(path, map_location="cpu", weights_only=False)`.

Name = `seed<NN>-<organizer>-<state>.pt`

| organizer | upstream treatment |
|---|---|
| `learned` | `intercomponent-mlp-scheduled-wd0p03-lambda1-q0p25to0p1-steps2000` |
| `fixed` | `intercomponent-mlp-updates0-wd0p03-lambda1` |
| `plain` | `plain-wd0p03` (no UFO) |

| state | meaning |
|---|---|
| `grok` | at the network's own grok step |
| `kepton` | UFO loss left on, trained to the no-UFO network's grok step (84,000 on seed 1; 81,000 on seed 2) |
| `released` | UFO loss switched off at grok, trained to the same step |
| `long` | no-UFO network trained 56,000 steps past grok |

Seed 3 weights were produced in a separate session and are not included yet.
The upstream code is Apache-2.0 (`fl97inc/are-ufos-real`); these weights are outputs of running it.
