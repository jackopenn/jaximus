#!/bin/bash
set -euo pipefail

# Configuration
ZONE="${ZONE:-us-central2-b}"
NODE="${NODE:-node-69}"
PROJECT="${PROJECT:-trm-jax}"
REF="${1:-HEAD}"

# Required env vars
: "${WANDB_API_KEY:?Set WANDB_API_KEY}"
: "${HF_TOKEN:?Set HF_TOKEN}"

COMMIT_SHA="$(git rev-parse --verify "${REF}^{commit}")"
if [ -z "$(git branch -r --contains "$COMMIT_SHA")" ]; then
    echo "Error: commit ${COMMIT_SHA} (${REF}) is not pushed to any remote branch" >&2
    exit 1
fi
echo "Sweeping commit: ${COMMIT_SHA}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMD_FILE="${SCRIPT_DIR}/sweep_cmds.txt"

# Filter out comments and empty lines, then run each command
while read -r args; do
    echo "Running: $args"
    gcloud compute tpus tpu-vm ssh --zone "$ZONE" "$NODE" --project "$PROJECT" --worker=all --command \
        "cd jaximus && git fetch origin && git checkout --detach ${COMMIT_SHA} && source .venv/bin/activate && WANDB_API_KEY=$WANDB_API_KEY PYTHONPATH=. JAX_MULTIHOST=1 HF_TOKEN=$HF_TOKEN python train.py --config experiments/structure/config.py $args" </dev/null || echo "Failed: $args"
done < <(grep -v '^#' "$CMD_FILE" | grep -v '^$')
