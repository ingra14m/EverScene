#!/usr/bin/env bash
# Fetch the released weights for the feed-forward dynamic-NVS baselines from
# HuggingFace into third_party/<Repo>/ckpt/. Downloads use resumable curl. The
# inference code itself is cloned separately (baselines/setup/clone_baselines.sh).
#
#   bash baselines/setup/download_weights.sh            # all
#   bash baselines/setup/download_weights.sh movies fsm # a subset

set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HF=https://huggingface.co

# name | hf repo | file | destination (relative to third_party)
ENTRIES=(
  "movies|chenguolin/MoVieS|movies_ckpt.safetensors|MoVieS/ckpt/movies_ckpt.safetensors"
  "nopo4d|bralani01/nopo4d|model.safetensors|NoPo4D/ckpt/model.safetensors"
  "nopo4d_cfg|bralani01/nopo4d|config.json|NoPo4D/ckpt/config.json"
  # NeoVerse: the reconstructor is a SEPARATE 5.62 GB file from the six Wan2.1
  # diffusion shards. Only the reconstructor is fetched -- scoring the diffusion
  # branch would measure a video generator, not a 4D reconstructor.
  "neoverse|Yuppie1204/NeoVerse|reconstructor.ckpt|NeoVerse/ckpt/reconstructor.ckpt"
  # FSM ships both families; 4D-LVSM is the one whose API matches the harness
  # (give it a target camera + time, get pixels back), 4D-LRM is the Gaussian one.
  # NOTE the HF org is `marstin`, while the GitHub org is `Mars-tin` -- they differ,
  # and using the GitHub spelling here returns 401/RepositoryNotFound.
  "fsm|marstin/fast-spatial-mem|lvsm_checkpoints/fsm_4dlvsm_patch8_res256.pth|fast-spatial-mem/ckpt/fsm_4dlvsm_patch8_res256.pth"
  "fsm|marstin/fast-spatial-mem|lrm_checkpoints/fsm_4dlrm_patch8_res256.pth|fast-spatial-mem/ckpt/fsm_4dlrm_patch8_res256.pth"
  # DGGT is driving-trained on three logs; waymo is the closest to a hand-held
  # forward-facing camera. The DGGT weights are licensed CC-BY-NC-4.0 (non-commercial).
  "dggt|xiaomi-research/dggt|model_latest_waymo.pt|dggt/ckpt/model_latest_waymo.pt"
)

want=("$@")
selected () { [ ${#want[@]} -eq 0 ] && return 0; for w in "${want[@]}"; do [ "$w" = "$1" ] && return 0; done; return 1; }

fail=0
for entry in "${ENTRIES[@]}"; do
  IFS='|' read -r name repo file dest <<< "$entry"
  selected "$name" || continue
  out="$REPO/third_party/$dest"
  if [ -s "$out" ]; then echo "==> have $dest ($(du -h "$out" | cut -f1))"; continue; fi
  mkdir -p "$(dirname "$out")"
  echo "==> $repo :: $file"
  if curl -fL --retry 5 --retry-delay 5 -C - -o "$out" "$HF/$repo/resolve/main/$file"; then
    echo "    OK $(du -h "$out" | cut -f1)"
  else
    echo "    FAILED (file may have moved; check $HF/$repo/tree/main)" >&2
    rm -f "$out"; fail=1
  fi
done
exit $fail
