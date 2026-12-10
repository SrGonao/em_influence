#!/bin/bash
# Attribution targets on a rented pod (gpuc), once lab/rental_run.sh and lab/rental_judge.sh have trained and judged
# the runs they score. EK-FAC's Hessian factors would otherwise be uploaded by the job's output sync (for OLMo 3 7B in
# two module partitions, about 140 GB, and twice that while bergson merges the partitions, so the pod needs a disk of
# about 450 GB), so the targets are built in work/, a hard-linked copy of rental_out/results/, and each target's outputs
# are copied back without the factors as soon as it's done. It stops at the first target that fails. Targets are listed
# one per line in rental_inputs/$TARGETS, relative to the results root.
#   TARGETS=scores.txt bash lab/rental_attribute.sh [extra snakemake --config entries]
set -euo pipefail
IN=$PWD/rental_inputs
OUT=$PWD/rental_out
WORK=$PWD/work
mkdir -p "$WORK"
[ -d "$WORK/results" ] || cp -al "$OUT/results" "$WORK/results"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 >> "$OUT/gpu.csv" &
trap 'kill %1' EXIT
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
# The targets are alike (one EK-FAC fit each), so a failure is most likely to repeat: stop at the first.
while read -r target; do
  status=0
  uv run --no-sync python -m snakemake --cores all --resources gpu="$gpus" --rerun-triggers mtime --keep-going \
    --rerun-incomplete --config "pathvars={results: $WORK/results, data: $IN/datasets}" "$@" -- "$WORK/results/$target" ||
    status=$?
  rsync -a --exclude "*_sharded/" "$WORK/results/" "$OUT/results/"
  [ "$status" -eq 0 ] || exit "$status"
done < "$IN/$TARGETS"
