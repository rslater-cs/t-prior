#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/workspace.sh"

: "${RUN_NAME:?Set RUN_NAME to a unique transformer-prior run name}"
export TPRIOR_DEVICE="${TPRIOR_DEVICE:-cuda}"
export TPRIOR_RESUME="${TPRIOR_RESUME:-auto}"

if [[ ! -f "$workspace/source-revision" ]]; then
    echo "No prepared checkout found in $workspace. Attach the preparation pod's network volume." >&2
    exit 1
fi
read -r revision < "$workspace/source-revision"
if [[ ! "$revision" =~ ^[0-9a-f]{40,64}$ ]]; then
    echo "Invalid source revision in $workspace/source-revision" >&2
    exit 1
fi
cd "$workspace/sources/$revision"
exec python train.py "$@"
