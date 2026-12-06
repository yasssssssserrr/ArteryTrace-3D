#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DOCKER_TAG="arterytrace-ta36-resencm"
OUTPUT_DIR="${SCRIPT_DIR}/test/output"

docker build "${SCRIPT_DIR}" \
  --progress=plain \
  --platform=linux/amd64 \
  --tag "${DOCKER_TAG}"

run_case() {
  local interface_dir="$1"
  local image_slug="$2"
  local input_dir="${SCRIPT_DIR}/test/input/${interface_dir}"
  local output_dir="${OUTPUT_DIR}/${interface_dir}"
  local output_file="${output_dir}/images/extended-head-angio-segmentation/output.mha"

  mkdir -p "${output_dir}"
  rm -f "${output_file}"

  echo "Running ${interface_dir} (${image_slug})"
  docker run --rm \
    --platform=linux/amd64 \
    --network=none \
    --memory=31g \
    --shm-size=8g \
    --gpus=all \
    --volume "${input_dir}:/input:ro" \
    --volume "${output_dir}:/output" \
    --volume "${SCRIPT_DIR}/model:/opt/ml/model:ro" \
    "${DOCKER_TAG}"

  docker run --rm --network=none \
    --volume "${input_dir}:/input:ro" \
    --volume "${output_dir}:/output:ro" \
    --entrypoint=python \
    "${DOCKER_TAG}" \
    /opt/app/validate_output.py \
    --input-dir "/input/images/${image_slug}" \
    --output-file /output/images/extended-head-angio-segmentation/output.mha
}

run_case interf0 head-mr-angio
run_case interf1 head-ct-angio

echo "Both CTA and MRA outputs passed geometry and label validation."
