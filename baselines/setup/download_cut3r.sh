#!/usr/bin/env bash
# Fetch the released CUT3R weights (cut3r_512_dpt_4_64.pth).
#
# The official release points at Google Drive. Several HF mirrors carry the identical
# 3027 MB file; blanchon/CUT3R is the one used here, and the download is checked
# against the sha256 below, so a wrong or truncated mirror fails loudly instead of
# silently producing a garbage baseline. curl resumes interrupted transfers (-C -).
#
#   bash baselines/setup/download_cut3r.sh                 # third_party/CUT3R/src/ckpt
#   bash baselines/setup/download_cut3r.sh /some/other/dir

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${1:-$REPO_ROOT/third_party/CUT3R/src/ckpt}"
FILE=cut3r_512_dpt_4_64.pth
URL="https://huggingface.co/blanchon/CUT3R/resolve/main/$FILE"
SHA256=45f7e98a0a64dbeb54901ae2b878cd8cd125f20a4497316483f0bd6f109f8103

mkdir -p "$DEST"
echo "==> $URL"
echo "==> $DEST/$FILE"
curl -fL --retry 5 --retry-delay 5 -C - -o "$DEST/$FILE" "$URL"

echo "==> verifying sha256"
actual=$(sha256sum "$DEST/$FILE" | cut -d' ' -f1)
if [[ "$actual" != "$SHA256" ]]; then
  echo "    MISMATCH: got $actual, expected $SHA256" >&2
  exit 1
fi
echo "    OK  $(du -h "$DEST/$FILE" | cut -f1)"

# The RGB tower is what makes CUT3R an NVS baseline at all, and model.py loads
# with strict=False — a checkpoint missing dpt_rgb.* would initialize it randomly
# and render garbage without ever raising. Refuse to leave that undetected.
echo "==> checking the checkpoint actually carries the RGB head"
python - "$DEST/$FILE" <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = sd.get("model", sd)
rgb = [k for k in sd if "dpt_rgb" in k]
ray = [k for k in sd if "ray_map" in k]
print(f"    dpt_rgb tensors:  {len(rgb)}  e.g. {rgb[:2]}")
print(f"    ray-map tensors:  {len(ray)}  e.g. {ray[:2]}")
if not rgb:
    sys.exit("    NO RGB HEAD IN CHECKPOINT — CUT3R cannot be an NVS baseline")
if not ray:
    sys.exit("    NO RAY-MAP ENCODER — the camera-only query path is unavailable")
PY
