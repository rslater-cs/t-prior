#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/workspace.sh"

: "${REPO_URL:?Set REPO_URL to the transformer-prior Git repository}"
stop_pod="${STOP_POD_ON_SUCCESS:-}"
if [[ -z "$stop_pod" ]]; then
    stop_pod=0
    if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
        stop_pod=1
    fi
fi
if [[ "$stop_pod" == 1 ]]; then
    : "${RUNPOD_POD_ID:?Pod ID is required to stop the preparation pod}"
    : "${RUNPOD_API_KEY:?Provide an API key with permission to close this pod}"
    case "${RUNPOD_PREPARE_ACTION:-stop}" in
        stop|terminate) ;;
        *) echo "RUNPOD_PREPARE_ACTION must be stop or terminate" >&2; exit 1 ;;
    esac
fi

mkdir -p "$workspace/sources"
checkout="$(mktemp -d "$workspace/sources/.download-XXXXXX")"
revision_file="$(mktemp "$workspace/.source-revision-XXXXXX")"
trap 'rm -rf -- "$checkout"; rm -f -- "$revision_file"' EXIT
git -C "$checkout" init --quiet
git -C "$checkout" fetch --depth 1 -- "$REPO_URL" "${REPO_REF:-HEAD}"
git -C "$checkout" checkout --quiet --detach FETCH_HEAD
revision="$(git -C "$checkout" rev-parse HEAD)"
source_dir="$workspace/sources/$revision"
rm -rf -- "$checkout/.git"
mv -T -n -- "$checkout" "$source_dir"
rm -rf -- "$checkout"

cd "$source_dir"
python train.py --prepare
printf '%s\n' "$revision" > "$revision_file"
mv -T -- "$revision_file" "$workspace/source-revision"

if [[ "$stop_pod" == 1 ]]; then
    python - <<'PY'
import json
import os
from urllib.parse import quote
from urllib.request import Request, urlopen

pod_id = quote(os.environ["RUNPOD_POD_ID"], safe="")
action = os.getenv("RUNPOD_PREPARE_ACTION", "stop")
request = Request(
    f"https://api.runpod.io/v2/pods/{pod_id}/action",
    data=json.dumps({"action": action}).encode(),
    headers={
        "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}",
        "Content-Type": "application/json",
    },
    method="POST",
)
with urlopen(request, timeout=30):
    print(f"Runpod accepted the {action} request.", flush=True)
PY
fi
