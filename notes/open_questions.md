# Open questions handed to whoever comes next

Written 2026-12-21, after one network seed and one behavioral probe. These are the questions this work *opened* and deliberately does not answer. Each is stated so that it can be picked up from the same stepping stone: the code, weights recipe and probe in this repository.

## 1. Does the forgetting probe measure representation structure, or the geometry of the minimum?

The probe separates three networks that give identical task outputs (half-life 30 / 55 / 75 at lr/10). The ordering matches total training length under weight decay, which is known to set the flatness of the minimum (Mirzadeh et al. 2020) and, after memorization, to move the solution along the zero-loss manifold (Musat 2025). The equal-length control (`scripts/continue_to_step.py`, 84,000 steps for all three) is the first separation.

Update (2026-12-21): training length is not the explanation (at 84k: learned UFO 40, fixed UFO 30, no UFO 75). Two further controls split the organizer's effect into two parts with opposite signs: the no-UFO network continued to 140k becomes *fragile* (30 / 25 / 25, logit scale doubles), while the fixed-UFO network with the organizer switched off at grok becomes *robust* (>400 / 375 / >400). Pressure: fragile. History: robust. Control (b') then showed the history part is specific to the fixed random organizer: the learned-UFO network given the same release stays at 30 / 30 / 30. Weight norms (`scripts/weight_norms.py`) do not order the half-lives, so the probe is not a logit-scale meter, but what it *is* measuring in the released network — the induced factoring, or some other property of that basin — remains the question. Compatibility probes (mul / divshift) added a second dependence: the reading depends on the probe task non-monotonically (mul stretches the ordering 6×, divshift flattens it), so a half-life is meaningful only relative to a stated probe task, and mul — the compatible change — is the most discriminating. A full answer needs: (a) direct flatness / weight-norm measurements on the same weights, used only for calibration; (b) more network seeds; (c) a second behavioral perturbation that is insensitive to flatness.

## 2. Is a fast-grokked solution a worse solution?

The paper measures how fast a network reaches generalization and does not ask what it reaches. On seed 1 the fastest network (fixed random UFO, 27,000) was not the most robust, and the learned UFO network was the least robust. It survived equal-length training. But the released network (organizer removed at grok) is the most robust of all, so the sharper form is: "the organizer accelerates arrival and holds the network in a brittle state; what the *fixed* organizer built becomes robust once it is removed, what the *learned* organizer built does not (control (b'): 30 / 30 / 30 after release)." The learned organizer, the paper's main method, is the one that leaves the least robust solution under every condition tried. If this survives more seeds, "organizer accelerates arrival but delivers a brittle solution" is a substantive claim about UFOs, and an instance of a general question: do acceleration methods trade robustness for speed?

## 3. When does a learned organizer beat a fixed random one?

From the authors' own reference data: the learned organizer adds little over a fixed random one in the intercomponent conditions, and is the only thing that helps in intracomponent-MLP. What property of the target activations decides this? The paper does not say.

## 4. Can representation quality be measured behaviorally in a way that is invariant to the training regime?

A structure-independent measure must also be regime-independent, or it will reward whatever training recipe happens to produce flat minima. Either the probe is applied only to regime-matched networks (a protocol), or a perturbation is found whose outcome does not depend on flatness (a better probe). Both are open.

## 5. How does a measure stay honest once it is public?

Any published measure becomes an optimization target. A measure for "quality of the solution" will be gamed by solutions that score well without being good. The only known defense is a measure that keeps changing — generated from a growing, provenance-controlled set of originals rather than a fixed test set. Designing that generator is a separate project.

---

None of these needs a GPU. The whole chain here ran on 2 CPU cores.
