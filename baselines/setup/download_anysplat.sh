#!/usr/bin/env bash
# Fetch the released AnySplat weights (HF lhjiang/anysplat) for the static baseline.
# The destination is a plain directory, so it can be copied to another machine.
#
#   bash baselines/setup/download_anysplat.sh                      # checkpoints/anysplat_snapshot
#   bash baselines/setup/download_anysplat.sh /some/other/dir      # explicit destination
#
# The evaluator then wants:
#   --checkpoint <DEST>/model.safetensors  --config <DEST>/config.json

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${1:-$REPO_ROOT/checkpoints/anysplat_snapshot}"
REPO="lhjiang/anysplat"

echo "==> destination: $DEST"
mkdir -p "$DEST"

# Go through the Python API rather than the `hf` / `huggingface-cli` console scripts,
# so only an interpreter with huggingface_hub is required. PYTHON can be overridden if
# the default interpreter lacks huggingface_hub.
PYTHON="${PYTHON:-python}"
echo "==> using: $PYTHON + huggingface_hub.snapshot_download"
"$PYTHON" - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
print("downloaded to", snapshot_download(repo_id=repo, local_dir=dest))
PY

echo
echo "==> verifying the two files the evaluator needs"
missing=0
for f in model.safetensors config.json; do
  if [[ -s "$DEST/$f" ]]; then
    printf '    OK   %-20s %s\n' "$f" "$(du -h "$DEST/$f" | cut -f1)"
  else
    printf '    MISSING %s\n' "$f"
    missing=1
  fi
done

if [[ "$missing" -ne 0 ]]; then
  echo
  echo "Some files are missing. List what the repo actually contains with:"
  echo "  python -c \"from huggingface_hub import list_repo_files; print(list_repo_files('$REPO'))\""
  exit 1
fi

echo
echo "Done. Evaluate with:"
cat <<EOF

  export PYTHONPATH="\$PWD/third_party/AnySplat"
  export HF_HUB_OFFLINE=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

  CUDA_VISIBLE_DEVICES=0 "\${PYTHON:-python}" baselines/anysplat/eval_anysplat.py \\
    --checkpoint $DEST/model.safetensors \\
    --config $DEST/config.json \\
    --datasets tum dycheck --lpips --lpips_both \\
    --head_chunk 1 --render_chunk 1 --metric_chunk 1 \\
    --output outputs/baselines/anysplat --overwrite

EOF
