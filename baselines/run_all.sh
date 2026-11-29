#!/usr/bin/env bash
# Runs the feed-forward dynamic-NVS baselines listed in ROWS on the TUM/DyCheck protocol.
# 4DGT, AnySplat and the reduced-density NeoVerse row run separately (see baselines/README.md)
# with --output outputs/baselines/<method>; collect_results.py reads all of them.
#
# Shared setting for every row below:
#   - 4DGT's 128-frame window: 64 even camera-0 frames in, 64 odd frames scored
#   - all 10 clips: TUM desk/talk/rotate + DyCheck teddy/space-out/block/apple/
#     paper-windmill/spin/wheel
#   - held-out-VIEW targets dropped; camera-0 novel time only
#   - PSNR, SSIM (3DGS-identical), LPIPS under BOTH AlexNet and VGG
#   - metrics computed after PNG-8 quantization, and the dumped PNG is that exact pixel
#   - per clip: peak VRAM, primitive count (None where the method emits none),
#     and the self-query control (re-render an already-ingested input view)
#   - renders/ gt/ compare/ written under each output directory
#
# Rows run serially on one GPU (several need 20-40 GB). Each row is independent, so a
# failure is logged and the sweep continues. Results land in outputs/baselines/<name>.
#
# Interpreters (override via environment):
#   CORE_PY   main environment (gsplat 1.4.0): CUT3R, FSM, MoVieS, DGGT
#   BENCH_PY  environment with gsplat >= 1.5: NoPo4D, NeoVerse
#   BENCH_CUDA_HOME, BENCH_TORCH_EXTENSIONS_DIR, BENCH_CUDA_ARCH_LIST
#             CUDA toolkit / extension cache / arch list for the BENCH_PY rows, whose
#             gsplat JIT build must not share an extension cache with gsplat 1.4.0
#
#   bash baselines/run_all.sh              # everything not already done
#   bash baselines/run_all.sh cut3r fsm    # a subset
#   FORCE=1 bash baselines/run_all.sh      # redo rows that already have a summary

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

CORE_PY=${CORE_PY:-python}
BENCH_PY=${BENCH_PY:-python}
BENCH_CUDA_HOME=${BENCH_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}
BENCH_TORCH_EXTENSIONS_DIR=${BENCH_TORCH_EXTENSIONS_DIR:-/tmp/torch_extensions_gsplat15}
BENCH_CUDA_ARCH_LIST=${BENCH_CUDA_ARCH_LIST:-8.0+PTX}
LOGS=${LOGS:-outputs/baselines/logs}; mkdir -p "$LOGS"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--datasets tum dycheck --lpips --lpips_both --device cuda:0 --overwrite"
BENCH_ENV="CUDA_HOME=$BENCH_CUDA_HOME TORCH_EXTENSIONS_DIR=$BENCH_TORCH_EXTENSIONS_DIR TORCH_CUDA_ARCH_LIST=$BENCH_CUDA_ARCH_LIST"

# name | interpreter | script | extra env | extra args
ROWS=(
  "cut3r|$CORE_PY|baselines/cut3r/eval_cut3r.py||"
  "fsm|$CORE_PY|baselines/fsm/eval_fsm.py||"
  "movies|$CORE_PY|baselines/movies/eval_movies.py||"
  # NoPo4D, like NeoVerse, needs BATCHED gsplat (>= 1.5): Decoder4DGS passes
  # [chunk,G,3] means with [chunk,1,4,4] viewmats, which gsplat 1.4.0 cannot express.
  "nopo4d|$BENCH_PY|baselines/nopo4d/eval_nopo4d.py|$BENCH_ENV|"
  "dggt|$CORE_PY|baselines/dggt/eval_dggt.py||"
  # NeoVerse needs gsplat >= 1.5 (its rasterizer passes with_eval3d=), which 1.4.0
  # rejects.
  "neoverse|$BENCH_PY|baselines/neoverse/eval_neoverse.py|$BENCH_ENV|"
)

want=("$@")
selected () { [ ${#want[@]} -eq 0 ] && return 0; for w in "${want[@]}"; do [ "$w" = "$1" ] && return 0; done; return 1; }

printf '%s\n' "=== baseline sweep $(date '+%F %T') ==="
for row in "${ROWS[@]}"; do
  IFS='|' read -r name py script extra args <<< "$row"
  selected "$name" || continue
  out="outputs/baselines/${name}"
  if [ ! -f "$script" ]; then
    echo "SKIP  $name: $script not found"; continue
  fi
  if [ -s "$out/summary.json" ] && [ -z "${FORCE:-}" ]; then
    echo "HAVE  $name: $out/summary.json (FORCE=1 to redo)"; continue
  fi
  echo "RUN   $name -> $out   ($(basename "$py"))"
  # A row can set extra environment variables (e.g. CUDA_HOME) via its extra-env field.
  start=$SECONDS
  # shellcheck disable=SC2086
  env $extra "$py" "$script" $COMMON $args --output "$out" \
      > "$LOGS/$name.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "      OK in $((SECONDS-start))s"
    grep -E "^(tum|dycheck) " "$LOGS/$name.log" | sed 's/^/        /'
  else
    echo "      FAILED rc=$rc -- last lines:"
    grep -viE "warn|autocast" "$LOGS/$name.log" | tail -6 | sed 's/^/        /'
  fi
done

echo
echo "=== combined table ==="
"$CORE_PY" baselines/collect_results.py 2>/dev/null || \
  echo "(collect_results.py failed; run it directly to see the error)"
