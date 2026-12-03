#!/usr/bin/env bash
# Segment a dense cloud with FF3D on a thinned copy, then label every original point.
#
#   tools/postprocess/run_thinned.sh <input.ply> <out_dir> [name]
#
# Steps: thin to one original point per VOXEL -> run_docker_locally.sh on the thinned
# copy -> propagate_labels.py back onto the full-resolution input. Optionally also
# labels the uncleaned map (RAW_PCD + CROP_JSON) with label_raw_map.py.
#
# Environment (all optional):
#   VOXEL=0.03            thinning voxel in metres (0 = no thinning, run full resolution)
#   GPU_ID=0              GPU to run on; also picks container name and ssh port
#   IMAGE_NAME=...        FF3D image (default: run_docker_locally.sh's default)
#   RAW_PCD=map.pcd       uncleaned map to label as well (needs CROP_JSON)
#   CROP_JSON=crop_polygon.json
#
# Outputs in <out_dir>: <name>_ff3d.ply (input + semantic_pred/instance_pred/score),
# <name>_results.zip (raw FF3D output), log_<name>.txt, and <name>_raw_ff3d.ply if RAW_PCD is set.
#
# Needs docker access (docker group, or run with sudo). The python steps run inside the
# FF3D image, so the host needs no python packages. Two runs at once need two copies of
# the repo (runs write intermediate data under ff3d_forestsens/data) and different GPU_IDs.
set -euo pipefail

[[ $# -ge 2 ]] || { sed -n '2,25p' "$0"; exit 1; }
IN=$(realpath "$1"); OUT=$(realpath -m "$2"); NAME=${3:-$(basename "${IN%.*}")}
NAME=${NAME//bluepoints/bp}                       # the pipeline uses "bluepoints" internally
VOXEL=${VOXEL:-0.03}; GPU_ID=${GPU_ID:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
FF3D=$(cd "$HERE/../.." && pwd)                   # .../ff3d_forestsens
REPO=$(cd "$FF3D/.." && pwd)
BIN="$REPO/FF3D_oracle/bucket_in_folder"; BOUT="$REPO/FF3D_oracle/bucket_out_folder"
IMG=${IMAGE_NAME:-$(sed -n 's/^IMAGE_NAME="\${IMAGE_NAME:-\(.*\)}"$/\1/p' "$FF3D/run_docker_locally.sh")}
mkdir -p "$OUT" "$BIN" "$BOUT"

# Run a python helper inside the image, with every path involved mounted at the same location.
py () {
  local mounts=() d
  for d in "$HERE" "$(dirname "$IN")" "$OUT" ${RAW_PCD:+"$(dirname "$(realpath "$RAW_PCD")")"} ${CROP_JSON:+"$(dirname "$(realpath "$CROP_JSON")")"}; do
    mounts+=(-v "$d:$d")
  done
  docker run --rm --entrypoint python "${mounts[@]}" "$IMG" -I "$@"
}

log () { echo "[$(date -u +%H:%M:%S)] $*"; }

# The FF3D container runs as root, so files it leaves in the bucket folders are
# root-owned and cannot be removed from the host without sudo. Clean them through
# the image instead, and hand the folders (and results) back to the calling user.
buckets_as_root () {
  docker run --rm -v "$BIN:/in" -v "$BOUT:/out" --entrypoint bash "$IMG" -c "$1"
}
give_back="chown -R $(id -u):$(id -g) /in /out"

# Clear previous inputs and outputs (placeholder .txt files are kept).
buckets_as_root "find /in -maxdepth 1 -type f \( -iname '*.ply' -o -iname '*.las' -o -iname '*.laz' -o -iname '*.zip' \) -delete;
  find /out -mindepth 1 -maxdepth 1 ! -name output_folder_bucket.txt -exec rm -rf {} +; $give_back"

log "$NAME: input $IN"
if [[ "$VOXEL" == 0 ]]; then
  cp "$IN" "$BIN/$NAME.ply.tmp"
else
  py "$HERE/thin.py" "$IN" "$OUT/${NAME}_thin.ply" "$VOXEL"
  mv "$OUT/${NAME}_thin.ply" "$BIN/$NAME.ply.tmp"
fi
mv "$BIN/$NAME.ply.tmp" "$BIN/$NAME.ply"

log "$NAME: running FF3D on GPU $GPU_ID (log: $OUT/log_$NAME.txt)"
( cd "$FF3D" && GPU_ID=$GPU_ID CONTAINER_NAME="ff3d-gpu$GPU_ID" HOST_SSH_PORT=$((49220 + GPU_ID)) IMAGE_NAME="$IMG" \
    REBUILD_IMAGE=never RECREATE_CONTAINER=always SKIP_PROVISION=true SKIP_PREPROCESS=true \
    HOST_BUCKET_IN="$BIN" HOST_BUCKET_OUT="$BOUT" bash run_docker_locally.sh ) > "$OUT/log_$NAME.txt" 2>&1 || true
buckets_as_root "$give_back"
ZIP=$(ls "$BOUT"/*.zip 2>/dev/null | head -1 || true)
if [[ -z "$ZIP" ]] || grep -q Traceback "$OUT/log_$NAME.txt"; then
  log "$NAME: FF3D FAILED, see $OUT/log_$NAME.txt"; exit 2
fi
cp "$ZIP" "$OUT/${NAME}_results.zip"
rm -rf "$OUT/$NAME" && mkdir -p "$OUT/$NAME" && (cd "$OUT/$NAME" && python3 -m zipfile -e "$OUT/${NAME}_results.zip" .)
PRED=$(find "$OUT/$NAME" -name '*.ply' | head -1)

log "$NAME: copying labels to every input point"
py "$HERE/propagate_labels.py" "$IN" "$PRED" "$OUT/${NAME}_ff3d.ply"

if [[ -n "${RAW_PCD:-}" ]]; then
  [[ -n "${CROP_JSON:-}" ]] || { log "RAW_PCD needs CROP_JSON"; exit 1; }
  log "$NAME: labelling uncleaned map $RAW_PCD"
  RAW=$(realpath "$RAW_PCD"); RAWPLY="$OUT/${NAME}_raw.ply"
  case "$RAW" in *.pcd) py "$HERE/pcd_to_ply.py" "$RAW" "$RAWPLY" ;; *) RAWPLY=$RAW ;; esac
  py "$HERE/label_raw_map.py" "$RAWPLY" "$(realpath "$CROP_JSON")" "$OUT/${NAME}_ff3d.ply" "$OUT/${NAME}_raw_ff3d.ply"
  [[ "$RAWPLY" == "$OUT/${NAME}_raw.ply" ]] && rm -f "$RAWPLY"
fi
log "$NAME: done -> $OUT/${NAME}_ff3d.ply"
