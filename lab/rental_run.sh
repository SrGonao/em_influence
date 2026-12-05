#!/bin/bash
# Train and generate for workflow targets on a rented pod (gpuc). Inputs come in the checkout under rental_inputs/:
# datasets/, and a results tree, tree/, of tokenized sets, scores, masks and earlier judged answers, with file times that
# keep Snakemake from rebuilding them. Targets are listed one per line in rental_inputs/$TARGETS (targets.txt by default),
# relative to the results root. Trained runs of earlier jobs listed in rental_inputs/$FETCH (fetch.txt by default;
# lab/rental_resume.py) are downloaded first. Training and generation are lab/batch_generate.py; judging is
# lab/rental_judge.sh's job. Everything written goes under rental_out/, which the job spec uploads to S3 (answers, logs,
# adapters); gpu.csv samples the GPUs every 10 s. A pod has its cards to itself, so vLLM gets 90% of each.
#   [CONVERT="dd_dolma17_s0 ..."] bash lab/rental_run.sh [extra snakemake --config entries]
set -euo pipefail
IN=$PWD/rental_inputs
OUT=$PWD/rental_out
mkdir -p "$OUT"
if [ ! -d "$OUT/results" ]; then
  cp -a "$IN/tree" "$OUT/results"
  if [ -s "$IN/${FETCH:-fetch.txt}" ]; then
    cut -f1 "$IN/${FETCH:-fetch.txt}" | xargs -I{} dirname "$OUT/results/{}" | sort -u | xargs mkdir -p
    # Eight at a time: one download is limited by the round trip to S3, not the pod's link.
    awk -F'\t' -v out="$OUT/results/" '{print "url = \"" $2 "\"\noutput = \"" out $1 "\""}' "$IN/${FETCH:-fetch.txt}" |
      curl -fsSL --retry 5 --parallel --parallel-max 8 --config -
  fi
  # Date what was carried over in the order Snakemake builds it, after the checkout's files, so it reruns none of it:
  # configs, then models, then answers.
  now=$(date +%s)
  find "$OUT/results" -path "*/runs/*" -name training.json -exec touch -d "@$now" {} +
  find "$OUT/results" -path "*/runs/*/model*" -exec touch -d "@$((now + 1))" {} +
  find "$OUT/results" -name "*answers.csv" -exec touch -d "@$((now + 2))" {} +
fi
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$OUT/gpu.csv" &
trap 'kill %1' EXIT
# DataDecide models are converted from their OLMo-1 checkpoints on the pod (models/ isn't shipped).
for name in ${CONVERT:-}; do
  [ -f "models/$name/config.json" ] || uv run --no-sync python -m em_influence.scripts.convert_olmo1 --output "models/$name" \
    --model "$(uv run --no-sync python -c "import yaml; print(yaml.safe_load(open('config/datadecide.yaml'))['models']['$name']['source'])")"
done
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
targets=$(sed "s#^#$OUT/results/#" "$IN/${TARGETS:-targets.txt}")
uv run --no-sync python lab/batch_generate.py --gpu-memory-utilization 0.9 --cores all --resources gpu="$gpus" --rerun-triggers mtime --keep-going \
  --rerun-incomplete --config "pathvars={results: $OUT/results, data: $IN/datasets}" "$@" -- $targets
