#!/usr/bin/env bash
# Run one strict-protocol evaluation from configs/strict_tasks.txt on one GPU.
#   scripts/run_strict.sh LABEL [OUT_DIR]
# Example: scripts/run_strict.sh ops_s0
# Every label in the task file is independent; run them in any order or in parallel.
set -euo pipefail
label=${1:?usage: scripts/run_strict.sh LABEL [OUT_DIR]}
out=${2:-results/raw/strict}
line=$(grep -E "^${label} " configs/strict_tasks.txt) || { echo "unknown label ${label}" >&2; exit 2; }
checkpoints=${WORLDTRIAGE_CHECKPOINTS:-checkpoints}
line=${line//CK\//${checkpoints}/}
read -r name args <<< "${line}"
mkdir -p "${out}"
# shellcheck disable=SC2086
python -m worldtriage.protocol.strict_eval --label "${name}" ${args} --out "${out}/${name}.json"
