#!/usr/bin/env bash
# Full seed pipeline, idempotent and resumable. Re-run until it prints "SEED <n> ALL DONE".
# Usage: run_seed.sh <scratch_root> <seed:2|3> <repo_results_dir>
# Stages, in order: A grok-time training (plain, learned UFO, fixed UFO); B probes at grok (add, mul);
#   C release controls (UFO off at grok, trained to the plain network's grok step) + probes;
#   D UFO kept on to the same step + probes; E plain network trained 56k past grok + probes.
set -u
ROOT=$1; SEED=$2; RES=$3
PY=/usr/bin/python3.12
cd "$ROOT"
case $SEED in
  2) IDX_PLAIN=19; IDX_SCHED=20; IDX_FIXED=21 ;;
  3) IDX_PLAIN=37; IDX_SCHED=38; IDX_FIXED=39 ;;
  *) echo "seed must be 2 or 3"; exit 1 ;;
esac
S=$(printf "seed%02d" "$SEED")
N_PLAIN="$S-plain-wd0p03"
N_SCHED="$S-intercomponent-mlp-scheduled-wd0p03-lambda1-q0p25to0p1-steps2000"
N_FIXED="$S-intercomponent-mlp-updates0-wd0p03-lambda1"
mkdir -p "$RES" "results_${S}_cont" "results_${S}_cont_ufooff"

train_grok() {  # $1 index  $2 name
  [ -f "results/$2.weights.pt" ] && return 0
  echo "=== [$S] grok-time training index $1 ($2) $(date +%T)"
  PYTHONPATH=are-ufos-real $PY -m ufo.reproduce --output results --device cpu run --index "$1" >> "results/train_${S}.log" 2>&1
  [ -f "results/$2.weights.pt" ] || { echo "training $2 did not finish (cap?)"; exit 2; }
}
grok_step() { $PY -c "import torch,sys; d=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print(d['grok_step'] or d['step'])" "$1"; }
probe() {  # $1 weights  $2 tag
  for task in add mul; do for ps in 0 1 2; do
    out="$RES/probe_${task}_${2}_lr0.1_pseed${ps}.csv"
    [ -s "$out" ] && continue
    echo "=== [$S] probe $task $2 pseed$ps $(date +%T)"
    nice -n 19 $PY /home/claude/ufo-reproduction/scripts/probe_forgetting.py are-ufos-real "$1" "$out" 400 0.1 $ps $task > "${out%.csv}.log" 2>&1
  done; done
}
cont() {  # $1 index  $2 name  $3 total  $4 outdir  $5 "" | ufooff
  [ -f "$4/$2.weights.pt" ] && return 0
  echo "=== [$S] continue index $1 to $3 ${5:-} -> $4 $(date +%T)"
  $PY /home/claude/ufo-reproduction/scripts/continue_to_step.py are-ufos-real "$1" "$3" "$4" ${5:-} >> "$4/cont_${S}.log" 2>&1
  [ -f "$4/$2.weights.pt" ] || { echo "continuation $2 did not finish (cap?)"; exit 2; }
}

# A + B
train_grok $IDX_SCHED "$N_SCHED"; probe "results/$N_SCHED.weights.pt" "${S}-scheduled-grok"
train_grok $IDX_FIXED "$N_FIXED"; probe "results/$N_FIXED.weights.pt" "${S}-updates0-grok"
train_grok $IDX_PLAIN "$N_PLAIN"; probe "results/$N_PLAIN.weights.pt" "${S}-plain-grok"
T=$(grok_step "results/$N_PLAIN.weights.pt"); echo "[$S] equal-length target = plain grok step = $T"
# Optional: STOP_AFTER=B ends the run after stages A+B (controls C-E are not started);
#   STOP_AFTER=C_FIXED ends it after the fixed-UFO release control only (seed 3 plan).
[ "${STOP_AFTER:-}" = B ] && { echo "[$S] STOP_AFTER=B: stages A+B complete, C-E not started"; exit 0; }
# C
cont $IDX_FIXED "$N_FIXED" "$T" "results_${S}_cont_ufooff" ufooff; probe "results_${S}_cont_ufooff/$N_FIXED.weights.pt" "${S}-updates0-ufooff-${T}"
[ "${STOP_AFTER:-}" = C_FIXED ] && { echo "[$S] STOP_AFTER=C_FIXED: fixed-UFO release control complete, rest not started"; exit 0; }
cont $IDX_SCHED "$N_SCHED" "$T" "results_${S}_cont_ufooff" ufooff; probe "results_${S}_cont_ufooff/$N_SCHED.weights.pt" "${S}-scheduled-ufooff-${T}"
# D
cont $IDX_SCHED "$N_SCHED" "$T" "results_${S}_cont"; probe "results_${S}_cont/$N_SCHED.weights.pt" "${S}-scheduled-${T}"
cont $IDX_FIXED "$N_FIXED" "$T" "results_${S}_cont"; probe "results_${S}_cont/$N_FIXED.weights.pt" "${S}-updates0-${T}"
# E
T2=$((T + 56000))
cont $IDX_PLAIN "$N_PLAIN" "$T2" "results_${S}_cont"; probe "results_${S}_cont/$N_PLAIN.weights.pt" "${S}-plain-${T2}"
echo "SEED $SEED ALL DONE"
