#!/usr/bin/env bash
# Clone the inference code of the NoPo4D and FSM baselines into third_party/.
#
# The other baseline adapters expect their upstream code under third_party/ as well
# (4DGT, AnySplat, CUT3R, dggt, MoVieS, NeoVerse, StreamSplat, shape-of-motion);
# clone those from their official repositories. Weights are fetched separately by
# baselines/setup/download_weights.sh.
#
#   bash baselines/setup/clone_baselines.sh               # into third_party/
#   bash baselines/setup/clone_baselines.sh /other/dir    # explicit destination

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${1:-$REPO_ROOT/third_party}"
mkdir -p "$DEST"
cd "$DEST"

clone () {  # clone <url> <dir> <why>
  local url=$1 dir=$2 why=$3
  # Presence must be judged by SOURCE, not by the directory existing:
  # download_weights.sh mkdir -p's <dir>/ckpt before any clone happens, so a
  # bare -d test reports "already present" for a directory that holds only weights.
  if [ -n "$(find "$dir" -maxdepth 2 -name '*.py' 2>/dev/null | head -1)" ]; then
    echo "==> $dir already has source, skipping"
    return
  fi
  echo "==> $dir  ($why)"
  if [ -d "$dir" ]; then
    # Weights already landed here. Clone beside it and merge, so the download is kept.
    local tmp="${dir}.src.$$"
    git clone --depth 1 "$url" "$tmp"
    (shopt -s dotglob; mv -n "$tmp"/* "$dir"/)
    rmdir "$tmp" 2>/dev/null || echo "    note: leftovers in $tmp"
  else
    git clone --depth 1 "$url" "$dir"
  fi
}

clone https://github.com/bralani/NoPo4D.git NoPo4D \
  "4DGS with velocity split into image-plane shift + depth change; MIT; weights on HF bralani01/nopo4d"

clone https://github.com/Mars-tin/fast-spatial-mem.git fast-spatial-mem \
  "ships BOTH 4D-LRM (4D Gaussians) and 4D-LVSM (ray regression -> target view directly); see the repository for licence terms"

echo
echo "Done. Weights are fetched separately:"
echo "  bash baselines/setup/download_weights.sh"
