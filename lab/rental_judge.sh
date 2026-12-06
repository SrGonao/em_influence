#!/bin/bash
# Judge answer files on a rented pod (gpuc) with one load of the judge. rental_inputs/$SHARD (lab/judge_shards.py) lists
# answer files relative to rental_inputs/judge/; each is copied to the same path under rental_out/results/, which the job spec
# uploads to S3, and judged there, file by file. Every question file's judge prompts are loaded, so any answer file's
# questions are covered.
#   SHARD=judge_0.txt bash lab/rental_judge.sh
set -euo pipefail
IN=$PWD/rental_inputs
OUT=$PWD/rental_out
mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$OUT/gpu.csv" &
trap 'kill %1' EXIT
mapfile -t files < "$IN/$SHARD"
for f in "${files[@]}"; do
  mkdir -p "$(dirname "$OUT/results/$f")"
  [ -f "$OUT/results/$f" ] || cp "$IN/judge/$f" "$OUT/results/$f"
done
judge=$(uv run --no-sync python -c 'import yaml; print(yaml.safe_load(open("config/config.yaml"))["judge_model"])')
uv run --no-sync python em_influence/scripts/judge_answers.py "${files[@]/#/$OUT/results/}" --questions templates/*questions*.yaml \
  --judge-model "$judge" --gpu-memory-utilization 0.9
