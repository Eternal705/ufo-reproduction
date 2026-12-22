# Independent CPU reproduction of "Are UFOs Real? Introducing Unified Factored Organizers"

Paper: Sheppard, Albalak, Lehman & Stanley (Lila Sciences, 2026), [arXiv:2611.11862](https://arxiv.org/abs/2611.11862)
Companion code: [`fl97inc/are-ufos-real`](https://github.com/fl97inc/are-ufos-real) @ `e1ee009`

This repository records an independent re-run of the paper's grokking experiments on **commodity CPU hardware**, plus a re-analysis of the authors' own reference data. It is a small, honest, provenance-first replication: one seed at a time, every number traceable to a run log.

**Summary for the authors:** [fl97inc/are-ufos-real#1](https://github.com/fl97inc/are-ufos-real/issues/1) · **Write-up:** [`paper/paper_en.md`](paper/paper_en.md) ([日本語](paper/paper_ja.md))

## Status

| # | experiment | reference (H100) | this repo (CPU) |
|---|---|---|---|
| 2 | seed01 · intercomponent/MLP · learned selective UFO · WD 0.03 | grok @ 31,000 | **grok @ 37,000** |
| 3 | seed01 · intercomponent/MLP · fixed random UFO · WD 0.03 | grok @ 34,000 | **grok @ 27,000** |
| 1 | seed01 · no UFO · WD 0.03 | grok @ 98,000 | **grok @ 84,000** |

Reference 8-seed ranges (WD 0.03, intercomponent/MLP): learned UFO 18,000–64,000; no UFO 79,000–126,000.

## First finding

On this seed and condition, the **fixed random organizer grokked faster (27,000) than the learned, selectively-updated one (37,000)**. In the authors' H100 reference the order is reversed but close (34,000 vs 31,000). Together with the 8-seed medians in `notes/` (42,000 fixed vs 32,000 learned), this supports the external critique that in the intercomponent-MLP condition the active ingredient is the low-dimensional compressibility pressure itself, not a learned model of good representation. The intracomponent-MLP condition in the reference data behaves differently (fixed random does not help there), so the claim is condition-dependent. One seed; no claim beyond that.

## Second finding: a behavioral probe separates the three networks, but tracks training length, not the paper's hypothesis

`scripts/probe_forgetting.py` fine-tunes each grokked network on modular addition at lr/10 and records how fast division accuracy decays (no internals inspected). Half-life = first step below 50% division accuracy, over three probe seeds:

| network | grok step | half-life |
|---|---|---|
| learned selective UFO | 37,000 | 30 / 30 / 30 |
| fixed random UFO | 27,000 | 55 / 60 / 50 |
| no UFO | 84,000 | 75 / 75 / 70 |

The ordering is stable and is the reverse of what "UFOs produce more robust (unified, factored) representations" would predict. **Equal-length control (all three at 84,000 steps): learned UFO 40, fixed UFO 30, no UFO 75.** Training length does not explain it; the UFO-trained networks stay about twice as fragile. **Cause control: the fixed-UFO network continued to 84,000 with the UFO loss switched off at grok has a half-life of >400 / 375 / >400** — the organizer's pressure, not post-grok training, is what makes the solution fragile, and post-grok training without the organizer makes it markedly more robust. **But the no-UFO network continued to 140,000 steps drops to 30 / 25 / 25**, so plain post-grok training is not what made the released network robust: the organizer's pressure holds the network in a fragile state, while the organizer's history leaves it in a basin that, once released, is an order of magnitude more robust than plain training ever reaches. **The learned-UFO network given the same release (UFO off at grok, trained to 84,000) stays fragile: 30 / 30 / 30.** The release effect belongs to the fixed random organizer only; the learned organizer leaves the network fragile under every condition tried (at grok 30, kept on 40, removed 30). **Compatibility probes (mul = same multiplicative group; divshift = relabelled division):** under mul every network forgets far more slowly than under add (no UFO 225, fixed UFO 150–175, learned UFO 35 at grok) — the compatibility condition of 2611.11020 is visible behaviorally — but the ordering is the same as under add and the spread grows from 2.5× to 6×. divshift saturates the probe (all 20–35). Under mul the released fixed-UFO network reads 225 / 200 / 200, tied with the no-UFO network at grok, so its >400 advantage under add does not carry over to the compatible change; the released learned-UFO and 140k plain networks stay at 30 under both tasks. **Seed 2 (grok-time, add / mul): learned UFO 55 / 40, fixed UFO 35 / 40, no UFO 40 / 50.** The seed-1 ordering at grok does not reproduce: all six readings sit in a 35–55 band and the no-UFO network is not the most robust. **Seed 2 release control: fixed UFO released at grok (52k) and trained to 81k reads 100 / 95 / 95 under add and >400 / >400 / >400 under mul**, against 35 / 40 at grok — the release effect reproduces in direction on seed 2 and again yields the most robust network of its seed under both tasks. What is seed-dependent is where the solutions start at grok; what is consistent is what releasing the fixed organizer does. **Seed 2 learned-UFO release (35k → 81k) stays fragile: 40 / 40 / 40 under both tasks**, so the release asymmetry between the two organizers reproduces. **Seed 3 (grok-time, add / mul): learned UFO 20 / 20, fixed UFO 45 / 55–60, no UFO 55–65 / 175** — the seed-1 ordering (plain > fixed > learned) returns, so the no-UFO network is the most robust at grok on 2 of 3 seeds, and the learned-UFO network at grok never exceeds 55 on any seed or task. Seed 2 equal-length controls are running. See `notes/forgetting_probe.md`.

## Environment

- 2 vCPU, 7 GB RAM, no GPU
- Python 3.12, PyTorch 2.13.0+cpu, numpy 2.5.1
- ~80 ms/step (no UFO), ~90 ms/step (with UFO)

## What was changed

Nothing in the training dynamics. `patches/training_checkpoint_resume.patch` adds to `ufo/training.py`:

- a checkpoint every 5,000 steps and exact resume (the batch stream is re-derived from its seed and skipped to the saved step; `scripts/test_resume.py` verifies that an interrupted-and-resumed run reproduces an uninterrupted run with zero weight difference);
- export of final transformer (and UFO autoencoder) weights, so representations can be probed after training.

## Layout

- `results/` — per-run CSV (as written by the upstream code: seed, device, torch version, grok step) and the stdout log
- `notes/reference_results_reanalysis.md` — 8-seed medians by treatment from the authors' `reference_results.csv`, and what they show about fixed-random vs learned vs non-selective organizers
- `patches/` — the diff against upstream
- `scripts/` — timing and resume tests

## Why

Two reasons. First, a six-week-old paper deserves an independent run on different hardware. Second, this is groundwork for a question the paper leaves open: **can representation quality (UFR vs FER) be detected from outside the network, without inspecting its internals?** The exported weights from the three conditions above are the calibration material for that question.

## 日本語

Lila Sciences の UFO 論文（2026-11）の grokking 実験を、GPU なしの CPU 環境で独立に再現した記録です。学習の中身は一切変えず、チェックポイント／正確な再開と、学習後の重み保存だけを差分として追加しています。seed 1 の学習 UFO 条件は CPU で 37,000 ステップで grok しました（参照 H100: 31,000、8 seed 範囲 18,000〜64,000）。`notes/` には著者の参照データ 144 本の再集計があり、固定ランダム organizer だけで加速の大半が出る条件と、出ない条件を分けて示しています。

第二の記録：内部を覗かない行動探針（除算を grok した網に加算を教え、除算精度の半減期を測る）で三条件を比べると、grok 時点では 学習 UFO 30 / 固定 UFO 55 / UFO なし 75 と、UFO ありの網の方が脆い。訓練長を 84,000 に揃えても 40 / 30 / 75 で順位は変わらない。固定 UFO を grok 時点で UFO を切って 84,000 まで続けた対照では半減期が >400 / 375 / >400 に跳ね上がった。一方、UFO なしの網を 140,000 まで続けると 30 / 25 / 25 へ脆くなった。organizer の圧力は網を脆い状態に留めるが、organizer の履歴は、解放後に通常訓練では届かない桁違いの頑健さをもたらす。ただし学習 UFO に同じ解放（grok 時点で UFO を切って 84,000 まで）を施しても 30 / 30 / 30 のまま脆い。解放後の頑健さは固定ランダム organizer に固有で、学習 organizer は試したどの条件でも（grok 時 30、継続 40、解放 30）網を脆いまま残す。互換変化での再探針（mul = 同じ乗法群、divshift = 除算のラベルずらし）では、mul 下で全網が add よりはるかにゆっくり忘れ（grok 時 UFO なし 225 / 固定 150–175 / 学習 35）、2611.11020 の互換条件が行動として見えた。しかし順位は add と同じで、差は 2.5 倍から 6 倍に広がった。divshift は探針を飽和させる（全網 20–35）。mul 下では解放した固定 UFO が 225 / 200 / 200 で grok 時の UFO なし（225）と同点、add での >400 の優位は互換変化には持ち越されない。解放した学習 UFO と 140k 通常網は両課題とも 30 のまま。seed 2 では grok 時（add / mul）が 学習 UFO 55 / 40、固定 UFO 35 / 40、UFO なし 40 / 50 で、seed 1 の順位は再現せず、6 本すべてが 35–55 の帯に入り UFO なしが最頑健ではない。一方、固定 UFO を grok（52k）で切って 81k まで続けた seed 2 の解放対照は add で 100 / 95 / 95、mul で >400 / >400 / >400 と、grok 時の 35 / 40 から大きく伸び、seed 1 と同じく両課題でその seed の最頑健網になった。seed で揺れるのは grok 時の出発点であり、固定 organizer の解放がもたらす効果は一貫している。seed 2 の学習 UFO 解放対照（35k → 81k）は両課題とも 40 / 40 / 40 で脆いままで、二つの organizer の解放時の非対称は再現した。seed 3 の grok 時（add / mul）は 学習 UFO 20 / 20、固定 UFO 45 / 55–60、UFO なし 55–65 / 175 で、seed 1 の順位（plain > 固定 > 学習）が戻った。UFO なしが grok 時に最頑健なのは 3 seed 中 2 seed、学習 UFO の grok 時はどの seed・課題でも 55 を超えない。seed 2 の訓練長を揃えた対照は実行中。詳細は `notes/forgetting_probe.md`。
