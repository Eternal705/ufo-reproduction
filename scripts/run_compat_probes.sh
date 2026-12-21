#!/usr/bin/env bash
# Re-probe all five weight sets with the two "compatible" variations (mul, divshift)
# from the compatibility condition in Lehman & Stanley (arXiv 2611.11020):
# if UFO nets forget *less* than the no-UFO net under compatible changes but *more*
# under the incompatible one (add), the ordering is a property of the factoring,
# not of general fragility.
# Usage: run_compat_probes.sh <scratch_root> <out_dir>
set -u
ROOT=$1; OUT=$2; mkdir -p "$OUT"
PY=/usr/bin/python3.12
REPO=$ROOT/are-ufos-real
SCRIPT=$(dirname "$0")/probe_forgetting.py
declare -A W=(
  [scheduled-grok]=$ROOT/results/seed01-intercomponent-mlp-scheduled-wd0p03-lambda1-q0p25to0p1-steps2000.weights.pt
  [updates0-grok]=$ROOT/results/seed01-intercomponent-mlp-updates0-wd0p03-lambda1.weights.pt
  [plain-grok]=$ROOT/results/seed01-plain-wd0p03.weights.pt
  [scheduled-84k]=$ROOT/results_cont/seed01-intercomponent-mlp-scheduled-wd0p03-lambda1-q0p25to0p1-steps2000.weights.pt
  [updates0-84k]=$ROOT/results_cont/seed01-intercomponent-mlp-updates0-wd0p03-lambda1.weights.pt
)
for seed in 0 1 2; do
  for task in mul divshift; do
    for name in scheduled-grok updates0-grok plain-grok scheduled-84k updates0-84k; do
      out=$OUT/probe_${task}_seed01-${name}_lr0.1_pseed${seed}.csv
      [ -s "$out" ] && continue
      echo "=== $task $name pseed$seed $(date +%T)"
      nice -n 19 $PY "$SCRIPT" "$REPO" "${W[$name]}" "$out" 400 0.1 $seed $task > "${out%.csv}.log" 2>&1
    done
  done
done
echo "ALL DONE $(date +%T)"
