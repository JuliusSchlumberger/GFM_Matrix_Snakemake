#!/bin/bash
# Run the SFINCS calibration for ONE tile: inputs -> SFINCS model -> flood-model runs
# -> SFINCS run -> downscale -> calibration_result.json.
# The model is built, run and downscaled on node-local scratch ($TMPDIR); the tile folder keeps only
# what a later step reads (tile_steps.py), and its inputs are hardlinks to production's, its same-hop
# partners' second lake/river surfaces included (copies where linking fails; production replaces an
# input instead of editing it, so a link never changes under us).
# Each step records what it was made from (outputs/stamps/<step>.json: input sizes and mtimes,
# settings) and runs again when that changes; the SFINCS run rebuilds the model on scratch first.
# A failure appends to outputs/calibration_run.failed (cleared on success) and exits 0 so the job's
# tile loop continues; the job fails after its loop when a tile is not done.
# calibration_run.done skips the tile; calibration_run.step holds the running step.
# SFINCS is forced sfincs.coast_offset_cells (config) cells seaward of the eikonal's coastline with
# its seed levels (docs/findings/sfincs_coast_boundary.md).
# Site values come from the exports of the tile job's header (generate_calibration_jobs.py).
# Usage: BASE_DIR_NAME=sfincs_comparison [SFINCS_THREADS=4] [ADOPT_SFINCS_FROM=<base dir>] bash run_final_tile.sh <tile_id>
set -uo pipefail

# The body is one function, which bash reads whole before running it: a `git pull` that replaces this
# file while a tile runs cannot cut the run off (bash otherwise reads a script as it goes).
main() {

TILE_ID="${1:?usage: run_final_tile.sh <tile_id>}"
BASE_DIR_NAME="${BASE_DIR_NAME:-sfincs_comparison}"
SFINCS_THREADS="${SFINCS_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"

for var in GFM_PY SFINCS_PY GFM_DATA_ROOT GFM_CODE_ROOT CONTAINER_CMD SFINCS_IMAGE SFINCS_TIMEOUT_S; do
  [ -n "${!var:-}" ] || { echo "run_final_tile.sh: $var is not set (exported by the tile job's header)" >&2; exit 1; }
done
BASE="$GFM_DATA_ROOT/$BASE_DIR_NAME"
CONFIG="$BASE/resolved_config.yml"
TILE_DIR="$BASE/$TILE_ID"
IN="$TILE_DIR/inputs"
SM="$TILE_DIR/sfincs_model"
OUT="$TILE_DIR/outputs"
DONE="$OUT/calibration_run.done"
FAILED="$OUT/calibration_run.failed"
STEP="$OUT/calibration_run.step"
SCRATCH="${TMPDIR:-/tmp}/sfincs_tile_${TILE_ID}_${SLURM_JOB_ID:-$$}"
WORK="$SCRATCH/sfincs_model"
trap 'rm -rf "$SCRATCH"' EXIT

fail() {
  echo "tile $TILE_ID: $1" >&2
  mkdir -p "$OUT"
  echo "$(date '+%Y-%m-%d %H:%M:%S') job ${SLURM_JOB_ID:-local}: $1" >> "$FAILED"
  rm -f "$STEP"
  exit 0  # never abort the job's tile loop
}
# The marker names the job too: check_calibration_progress.py shows a step whose job has ended as stopped.
step() { echo "$1 job ${SLURM_JOB_ID:-local}" > "$STEP"; echo "--- tile $TILE_ID: $1 $(date '+%H:%M:%S')"; }
tile_steps() { "$GFM_PY" tile_steps.py "$@"; }
# The settings a step's stamp records beside its inputs and config entries (tile_steps.py).
RUN_SETTINGS=(--setting "sfincs_image=$SFINCS_IMAGE")
current() {  # current STEP [--setting K=V ...]: whether the step's outputs and stamp are up to date
  local state
  state=$(tile_steps state "$1" --tile-dir "$TILE_DIR" --config "$CONFIG" "${@:2}") || fail "checking step $1 failed"
  [ "$state" = current ]
}
record() { tile_steps record "$1" --tile-dir "$TILE_DIR" --config "$CONFIG" "${@:2}" || fail "recording step $1 failed"; }

echo "=== tile $TILE_ID: final calibration run starting $(date '+%H:%M:%S') ==="
if [ -f "$DONE" ]; then
  echo "tile $TILE_ID: already done ($(cat "$DONE")) - skipping"
  exit 0
fi
mkdir -p "$IN" "$SM" "$OUT" || fail "cannot create $TILE_DIR"
cd "$GFM_CODE_ROOT/sfincs_tiles" || fail "cannot cd to $GFM_CODE_ROOT/sfincs_tiles"

step "link_inputs"
SRC=$(tile_steps inputs-dir --config "$CONFIG" --tile-id "$TILE_ID") || fail "cannot locate the production inputs"
for f in tile_geometry.gpkg dem.tif mask.tif friction.tif boundaries.gpkg; do
  [ -f "$SRC/$f" ] || fail "missing $SRC/$f"
  tile_steps link "$SRC/$f" "$IN/$f" || fail "linking $f failed"
done
tile_steps link-same-hop --config "$CONFIG" --tile-id "$TILE_ID" --inputs-dir "$IN" \
  || fail "linking the same-hop partners' lake/river surfaces failed"

build_model() {  # build the model in $WORK (scratch), then put its kept files into $SM
  rm -rf "$WORK"; mkdir -p "$WORK" || fail "cannot create $WORK"
  step "build_elevation"
  "$SFINCS_PY" build_elevation.py --tile-id "$TILE_ID" --config "$CONFIG" --base-dir-name "$BASE_DIR_NAME" \
    --out "$WORK/elevation_combined.tif" || fail "build_elevation.py failed"
  step "build_roughness"
  "$SFINCS_PY" build_roughness.py --tile-id "$TILE_ID" --config "$CONFIG" --base-dir-name "$BASE_DIR_NAME" \
    --out "$WORK/manning_n.tif" || fail "build_roughness.py failed"
  step "build_sfincs_tile"
  "$SFINCS_PY" build_sfincs_tile.py --tile-id "$TILE_ID" --base-dir-name "$BASE_DIR_NAME" --model-dir "$WORK" \
    --config "$CONFIG" || fail "build_sfincs_tile.py failed"
  step "install_model"
  tile_steps install "$WORK" "$SM" || fail "installing the model's kept files failed"
}

# ADOPT_SFINCS_FROM (a base dir under GFM_DATA_ROOT, set by generate_calibration_jobs.py run and rp-test): take that
# calibration's SFINCS model, run and downscale of this tile where they were made from the same inputs and
# settings (adopt_sfincs_run.py), so the steps below skip them.
if [ -n "${ADOPT_SFINCS_FROM:-}" ] && ! current sfincs_run "${RUN_SETTINGS[@]}"; then
  step "adopt_sfincs"
  "$GFM_PY" adopt_sfincs_run.py --tile-dir "$TILE_DIR" --config "$CONFIG" \
    --from-tile-dir "$GFM_DATA_ROOT/$ADOPT_SFINCS_FROM/$TILE_ID" \
    --from-config "$GFM_DATA_ROOT/$ADOPT_SFINCS_FROM/resolved_config.yml" "${RUN_SETTINGS[@]}" \
    || fail "adopt_sfincs_run.py failed"
fi

# The SFINCS run needs the whole model, which exists on scratch only: built there before the model runs,
# so that they and SFINCS see the same kept files.
if ! current build || ! current sfincs_run "${RUN_SETTINGS[@]}"; then
  build_model
  record build
fi

# Runs missing from the sweep grid are added; all are redone when their inputs or settings changed.
step "models"
models_args=(--tile-id "$TILE_ID" --config "$CONFIG" --base-dir-name "$BASE_DIR_NAME")
current models || models_args+=(--overwrite)
"$GFM_PY" run_calibration_models.py "${models_args[@]}" || fail "run_calibration_models.py failed"
record models

if ! current sfincs_run "${RUN_SETTINGS[@]}"; then
  step "sfincs_run"
  [ -f "$WORK/sfincs.inp" ] || fail "no model on scratch to run"
  rm -f "$WORK"/elevation_combined*.tif "$WORK"/manning_n*.tif  # prep rasters, not SFINCS inputs
  export OMP_NUM_THREADS="$SFINCS_THREADS"
  echo "tile $TILE_ID: starting sfincs with $OMP_NUM_THREADS threads (timeout ${SFINCS_TIMEOUT_S}s)"
  ( cd "$WORK" && timeout "$SFINCS_TIMEOUT_S" "$CONTAINER_CMD" exec -B "$WORK":/mnt/data "$SFINCS_IMAGE" sfincs ) 2>&1 \
    | tee "$WORK/sfincs_hpc_run.log" | grep -v "% complete"
  run_rc=${PIPESTATUS[0]}
  cp -f "$WORK/sfincs_hpc_run.log" "$SM/" 2>/dev/null
  if [ "$run_rc" -ne 0 ] || [ ! -f "$WORK/sfincs_map.nc" ]; then
    fail "sfincs run failed (exit $run_rc) or produced no sfincs_map.nc"
  fi
  cp -f "$WORK/sfincs.log" "$SM/" 2>/dev/null
  { cp -f "$WORK/sfincs_map.nc" "$SM/.sfincs_map.nc.tmp" && mv -f "$SM/.sfincs_map.nc.tmp" "$SM/sfincs_map.nc"; } \
    || fail "copying sfincs_map.nc back failed"
  record sfincs_run "${RUN_SETTINGS[@]}"
fi

if ! current downscale; then
  step "downscale"
  "$SFINCS_PY" run_sfincs_tile.py --tile-id "$TILE_ID" --config "$CONFIG" --base-dir-name "$BASE_DIR_NAME" \
    || fail "run_sfincs_tile.py downscaling failed"
  record downscale
fi
if ! current result; then
  step "calibration_result"
  "$SFINCS_PY" compute_calibration_result.py --tile-id "$TILE_ID" --config "$CONFIG" --base-dir-name "$BASE_DIR_NAME" \
    || fail "compute_calibration_result.py failed"
  record result
fi

rm -f "$FAILED" "$STEP"
date '+%Y-%m-%d %H:%M:%S' > "$DONE"
echo "=== tile $TILE_ID: done $(date '+%H:%M:%S') ==="
}

main "$@"; exit $?
