#!/usr/bin/env bash
set -euo pipefail

# Train the four external-negative detectors used by the paper-sampling grid.
# Each fit has modest memory requirements, so run all four concurrently by
# default to keep a large accelerator busy.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-python3.12}"
device="${DEVICE:-cuda}"
aggregate="runs/wildchat-qwen3-4b-three-arm-paper-sampling-aggregate-v1/detectors"
sampling_table="reference/sampling-table-seed0-cuda.int64le"
run_dirs=(
  "runs/wildchat-qwen3-4b-three-arm-paper-sampling-shard-0-of-4-v1"
  "runs/wildchat-qwen3-4b-three-arm-paper-sampling-subshard-1-of-8-v1"
  "runs/wildchat-qwen3-4b-three-arm-paper-sampling-subshard-5-of-8-v1"
  "runs/wildchat-qwen3-4b-three-arm-paper-sampling-shard-2-of-4-v1"
  "runs/wildchat-qwen3-4b-three-arm-paper-sampling-shard-3-of-4-v1"
)

run_args=()
for run_dir in "${run_dirs[@]}"; do
  run_args+=(--run-dir "$run_dir")
done

train_detector() {
  local source_name="$1"
  local negative_dir="$2"
  local key_name="$3"
  local positive_config="$4"
  local watermark_config="$5"
  local output_dir="$aggregate/$source_name/$key_name"
  local log_path="$aggregate/$source_name/$key_name.train.log"

  mkdir -p "$(dirname "$output_dir")"
  "$python_bin" scripts/train_synthid_detector.py \
    "${run_args[@]}" \
    --watermarked-dataset-config "$positive_config" \
    --external-negative-dir "$negative_dir" \
    --watermark-config "$watermark_config" \
    --sampling-table "$sampling_table" \
    --output-dir "$output_dir" \
    --device "$device" \
    --training-length 200 \
    --prefix-lengths 50 100 200 400 800 1600 3200 \
    --progress-every 5000 \
    2>&1 | tee "$log_path"
}

declare -a pids=()
declare -a labels=()

launch() {
  local label="$1"
  shift
  train_detector "$@" &
  pids+=("$!")
  labels+=("$label")
}

launch \
  "human-eli5-lfqa-key-a" \
  "human-eli5-lfqa-test" \
  "artifacts/negative-sources/eli5-human-lfqa-test-v1" \
  "key-a" \
  "qwen_synthid_key_a" \
  "artifacts/wildchat-full-paper-sampling-key-a-private.json"
launch \
  "human-eli5-lfqa-key-b" \
  "human-eli5-lfqa-test" \
  "artifacts/negative-sources/eli5-human-lfqa-test-v1" \
  "key-b" \
  "qwen_synthid_key_b" \
  "artifacts/wildchat-full-paper-sampling-key-b-private.json"
launch \
  "other-model-wildchat-key-a" \
  "other-model-wildchat-original" \
  "artifacts/negative-sources/wildchat-original-matched-v1" \
  "key-a" \
  "qwen_synthid_key_a" \
  "artifacts/wildchat-full-paper-sampling-key-a-private.json"
launch \
  "other-model-wildchat-key-b" \
  "other-model-wildchat-original" \
  "artifacts/negative-sources/wildchat-original-matched-v1" \
  "key-b" \
  "qwen_synthid_key_b" \
  "artifacts/wildchat-full-paper-sampling-key-b-private.json"

status=0
for index in "${!pids[@]}"; do
  if wait "${pids[$index]}"; then
    printf 'completed %s\n' "${labels[$index]}"
  else
    printf 'failed %s\n' "${labels[$index]}" >&2
    status=1
  fi
done
exit "$status"
