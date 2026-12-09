#!/usr/bin/env bash
# Paired evaluations behind the AVE, off-grid suffix, receiver and anticipation results.
#   scripts/run_paired.sh KIND SEED
# KIND is one of: epic, epic_dev, ave, receivers, offgrid, anticipation.
set -euo pipefail
kind=${1:?usage: scripts/run_paired.sh KIND SEED}
seed=${2:?usage: scripts/run_paired.sh KIND SEED}
out=results/raw/paired
mkdir -p "${out}"
common=(--padding-safe --seed "${seed}" --protocol causal --replicates 10000 --verify-original-score)
case "${kind}" in
  epic)
    python -m worldtriage.protocol.gallery --evaluator paired "${common[@]}" --dataset epic \
      --change-metadata --out "${out}/paired_epic_s${seed}.json" ;;
  epic_dev)
    python -m worldtriage.protocol.padding_safe_eval --seed "${seed}" --dataset epic --protocol causal \
      --partition dev --families clean --operators identity,typed --change-metadata \
      --replicates 10000 --verify-original-score --out "${out}/dev_epic_s${seed}.json" ;;
  ave)
    python -m worldtriage.protocol.gallery --evaluator paired "${common[@]}" --dataset ave \
      --out "${out}/paired_ave_s${seed}.json" ;;
  receivers)
    python -m worldtriage.protocol.gallery --evaluator cross_encoder "${common[@]}" \
      --out "${out}/receivers_s${seed}.json" ;;
  offgrid)
    for fraction in 0.375 0.625; do
      python -m worldtriage.protocol.gallery --evaluator offgrid "${common[@]}" --dataset epic \
        --fraction "${fraction}" --operators identity,typed,noise_neighbor_conflict_delete \
        --out "${out}/offgrid_s${seed}_f${fraction}.json"
    done ;;
  anticipation)
    python -m worldtriage.protocol.anticipation --seed "${seed}" --out-dir "${out}/anticipation_s${seed}" ;;
  *)
    echo "unknown kind ${kind}" >&2; exit 2 ;;
esac
