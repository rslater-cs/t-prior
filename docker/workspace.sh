# Shared paths on the volume attached to both Pods.
workspace="${TPRIOR_WORKSPACE:-/workspace/transformer-prior}"
export HF_HOME="${HF_HOME:-$workspace/huggingface}"
export TPRIOR_RUNS_DIR="${TPRIOR_RUNS_DIR:-$workspace/runs}"
export TPRIOR_CONFIG="${TPRIOR_CONFIG:-config/runpod.yaml}"
