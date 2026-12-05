#!/bin/bash
# Run workflow targets on a rented pod (gpuc). Inputs come in the checkout under rental_inputs/ (datasets/ and a results
# tree, tree/, of tokenized sets, scores and masks, with file times that keep Snakemake from rebuilding them); targets are
# listed one per line in rental_inputs/$TARGETS (targets.txt by default), relative to the results root. Everything written goes under
# rental_out/, which the job spec uploads to S3 (judged answers, logs, adapters). gpu.csv samples the GPUs every 10 s.
#   bash lab/rental_run.sh [extra snakemake --config entries]
set -euo pipefail
IN=$PWD/rental_inputs
OUT=$PWD/rental_out
mkdir -p "$OUT"
[ -d "$OUT/results" ] || cp -a "$IN/tree" "$OUT/results"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$OUT/gpu.csv" &
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
targets=$(sed "s#^#$OUT/results/#" "$IN/${TARGETS:-targets.txt}")
uv run --no-sync snakemake --cores all --resources gpu="$gpus" --rerun-triggers mtime --keep-going --rerun-incomplete \
  --config "pathvars={results: $OUT/results, data: $IN/datasets}" "$@" -- $targets
