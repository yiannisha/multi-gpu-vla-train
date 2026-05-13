#!/usr/bin/env bash
set -euo pipefail

uv run coffee-convert \
  --input-root "${INPUT_ROOT:-open_coffee_machine}" \
  --output-root "${DATASET_ROOT:-data/lerobot/open_coffee_machine}" \
  --repo-id "${DATASET_REPO_ID:-local/open_coffee_machine}" \
  "$@"
