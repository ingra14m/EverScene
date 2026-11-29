#!/usr/bin/env bash
# Launch a training config with torchrun.
#
# Usage: scripts/training/train.sh <config.yaml>
#
# Environment (default):
#   NNODES (1)  NPROC_PER_NODE (8)  NODE_RANK (0)  MASTER_ADDR (127.0.0.1)  MASTER_PORT (29500)
#   TRAINER (memento.training.train_4d)  PYTHON (python)
#
# Multi-node: run the same command on every node, with that node's NODE_RANK and the
# address of node 0 as MASTER_ADDR. output_dir must be on a filesystem shared by all
# nodes: rank 0 writes the checkpoints and every rank resumes from the same
# <output_dir>/ckpt/latest.pt.
#
# Relative paths inside the configs (data/, cache/, checkpoints/, outputs/) resolve
# against the repository root, which this script makes the working directory.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <config.yaml>" >&2
  exit 2
fi
if [[ ! -f "$1" ]]; then
  echo "config not found: $1" >&2
  exit 2
fi
CONFIG="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
shift

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# The 2DGS stages peak at tens of GB per GPU (up to ~80 GB for the dense stages); expandable segments avoid fragmentation OOMs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
TRAINER="${TRAINER:-memento.training.train_4d}"

echo "[train] ${TRAINER} --config ${CONFIG} on ${NNODES} node(s) x ${NPROC_PER_NODE} GPU(s)," \
     "node rank ${NODE_RANK}, master ${MASTER_ADDR}:${MASTER_PORT}"
exec "${PYTHON:-python}" -m torch.distributed.run \
  --nnodes "${NNODES}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  -m "${TRAINER}" --config "${CONFIG}" "$@"
