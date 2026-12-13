#!/bin/bash

# Configuration
ZONE="${ZONE:-us-central2-b}"
NODE="${NODE:-node-69}"
PROJECT="${PROJECT:-trm-jax}"

# Required env vars
: "${WANDB_API_KEY:?Set WANDB_API_KEY}"
: "${HF_TOKEN:?Set HF_TOKEN}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMD_FILE="${SCRIPT_DIR}/sweep_cmds.txt"

# Usage: run_sweep.sh [REF] (default: local HEAD). Workers check out this exact commit (detached).
SHA="$(git -C "$SCRIPT_DIR" rev-parse --verify "${1:-HEAD}^{commit}")" || exit 1
[ -n "$(git -C "$SCRIPT_DIR" branch -r --contains "$SHA")" ] || { echo "Commit $SHA is not pushed to a remote"; exit 1; }
echo "Sweeping commit: $SHA"

# Filter out comments and empty lines, then run each command
while read -r args; do
    echo "Running: $args"
    gcloud compute tpus tpu-vm ssh --zone "$ZONE" "$NODE" --project "$PROJECT" --worker=all --command \
        "cd jaximus && git fetch --quiet origin && git checkout --quiet --detach $SHA && source .venv/bin/activate && WANDB_API_KEY=$WANDB_API_KEY PYTHONPATH=. JAX_MULTIHOST=1 HF_TOKEN=$HF_TOKEN python train.py --config experiments/structure/config.py $args" </dev/null || echo "Failed: $args"
done < <(grep -v '^#' "$CMD_FILE" | grep -v '^$')
