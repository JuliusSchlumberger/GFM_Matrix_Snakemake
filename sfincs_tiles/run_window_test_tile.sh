#!/bin/bash
# Rerun SFINCS for ONE finished calibration tile with another simulated window (hours on the
# forcing time axis, peak at 74.5): copied inputs -> model build -> SFINCS run -> hmax_subgrid.tif
# in BASE_DIR_NAME/<window>/<tile>. Skips a finished window; exits 1 on failure.
# Reads SOURCE_BASE_DIR_NAME, never writes to it. Site values come from the job header
# (generate_window_test_jobs.py).
# Usage: SOURCE_BASE_DIR_NAME=... BASE_DIR_NAME=... bash run_window_test_tile.sh <tile_id> <window> <start_hr> <end_hr>
set -uo pipefail
unset PROJ_LIB PROJ_DATA GDAL_DATA

TILE_ID="${1:?tile id}"; WINDOW="${2:?window name}"; START_HR="${3:?start hour}"; END_HR="${4:?end hour}"
for var in SFINCS_PY GFM_DATA_ROOT GFM_CODE_ROOT CONTAINER_CMD SFINCS_IMAGE SFINCS_TIMEOUT_S SOURCE_BASE_DIR_NAME BASE_DIR_NAME; do
  [ -n "${!var:-}" ] || { echo "run_window_test_tile.sh: $var is not set" >&2; exit 1; }
done
[ "$SOURCE_BASE_DIR_NAME" != "$BASE_DIR_NAME" ] || { echo "run_window_test_tile.sh: output base is the source base" >&2; exit 1; }
COAST_OFFSET_CELLS="${SFINCS_COAST_OFFSET_CELLS:-3}"
# The job's cores; not overridable, so a value in the submitting shell cannot leak in through sbatch.
SFINCS_THREADS="${SLURM_CPUS_PER_TASK:?run inside a SLURM job}"

SRC="$GFM_DATA_ROOT/$SOURCE_BASE_DIR_NAME/$TILE_ID"
CONFIG="$GFM_DATA_ROOT/$SOURCE_BASE_DIR_NAME/resolved_config.yml"
NAME="$BASE_DIR_NAME/$WINDOW"
TILE_DIR="$GFM_DATA_ROOT/$NAME/$TILE_ID"
IN="$TILE_DIR/inputs"
SM="$TILE_DIR/sfincs_model"

fail() { echo "tile $TILE_ID window $WINDOW: $1" >&2; exit 1; }

echo "=== tile $TILE_ID window $WINDOW ($START_HR-$END_HR h): start $(date '+%H:%M:%S') ==="
if [ -f "$SM/hmax_subgrid.tif" ]; then
  echo "already done - skipping"
  exit 0
fi
mkdir -p "$IN" "$SM" "$TILE_DIR/outputs" || fail "cannot create $TILE_DIR"
for f in tile_geometry.gpkg model_bbox.json dem.tif mask.tif friction.tif boundaries_RP100_SLR_0.gpkg; do
  /bin/cp -f --remove-destination "$SRC/inputs/$f" "$IN/$f" </dev/null || fail "copying inputs/$f failed"
done
for f in elevation_combined.tif manning_n.tif; do
  /bin/cp -f --remove-destination "$SRC/sfincs_model/$f" "$SM/$f" </dev/null || fail "copying sfincs_model/$f failed"
done

cd "$GFM_CODE_ROOT/sfincs_tiles" || fail "cannot cd to $GFM_CODE_ROOT/sfincs_tiles"
if [ ! -f "$SM/sfincs.inp" ] || [ ! -f "$SM/subgrid/dep_subgrid.tif" ]; then
  "$SFINCS_PY" build_sfincs_tile.py --tile-id "$TILE_ID" --base-dir-name "$NAME" --config "$CONFIG" \
    --boundary-mode coast --coast-offset-cells "$COAST_OFFSET_CELLS" --window-hr "$START_HR" "$END_HR" \
    </dev/null || fail "build_sfincs_tile.py failed"
fi

if [ ! -f "$SM/sfincs_map.nc" ]; then
  LOCAL_DIR="${TMPDIR:-/tmp}/sfincs_window_${TILE_ID}_${WINDOW}_${SLURM_JOB_ID:-$$}"
  rm -rf "${LOCAL_DIR:?}"; mkdir -p "$LOCAL_DIR"
  cp -rL "$SM"/. "$LOCAL_DIR"/ </dev/null || { rm -rf "${LOCAL_DIR:?}"; fail "staging to node-local scratch failed"; }
  rm -f "${LOCAL_DIR:?}"/elevation_combined*.tif "${LOCAL_DIR:?}"/manning_n*.tif  # prep rasters, not SFINCS inputs
  # The job header sets 1 thread; APPTAINERENV_ hands the count into the container whatever its env setup.
  export OMP_NUM_THREADS="$SFINCS_THREADS" APPTAINERENV_OMP_NUM_THREADS="$SFINCS_THREADS"
  echo "starting sfincs with $OMP_NUM_THREADS threads (timeout ${SFINCS_TIMEOUT_S}s)"
  ( cd "$LOCAL_DIR" && timeout "$SFINCS_TIMEOUT_S" "$CONTAINER_CMD" exec -B "$LOCAL_DIR":/mnt/data "$SFINCS_IMAGE" sfincs ) \
    </dev/null 2>&1 | tee "$LOCAL_DIR/sfincs_hpc_run.log" | grep -v "% complete"
  run_rc=${PIPESTATUS[0]}
  cp -f "$LOCAL_DIR/sfincs_hpc_run.log" "$SM/" 2>/dev/null
  if [ "$run_rc" -ne 0 ] || [ ! -f "$LOCAL_DIR/sfincs_map.nc" ]; then
    rm -rf "${LOCAL_DIR:?}"
    fail "sfincs run failed (exit $run_rc) or produced no sfincs_map.nc"
  fi
  cp -f "$LOCAL_DIR/sfincs.log" "$SM/" 2>/dev/null
  used=$(grep -o "Using *[0-9]* of" "$LOCAL_DIR/sfincs.log" | grep -o "[0-9]*" | head -1)
  echo "sfincs used ${used:-?} of $SFINCS_THREADS threads"
  [ "${used:-0}" = "$SFINCS_THREADS" ] || echo "WARNING: tile $TILE_ID window $WINDOW: sfincs used ${used:-?} threads, expected $SFINCS_THREADS" >&2
  # Renamed once complete: a cut-off copy must not pass for a finished run on resubmission.
  cp -f "$LOCAL_DIR/sfincs_map.nc" "$SM/sfincs_map.nc.part" && mv -f "$SM/sfincs_map.nc.part" "$SM/sfincs_map.nc" \
    || { rm -rf "${LOCAL_DIR:?}"; fail "copying sfincs_map.nc back failed"; }
  rm -rf "${LOCAL_DIR:?}"
  export OMP_NUM_THREADS=1
  unset APPTAINERENV_OMP_NUM_THREADS
fi

"$SFINCS_PY" run_sfincs_tile.py --tile-id "$TILE_ID" --config "$CONFIG" --skip-run --base-dir-name "$NAME" \
  </dev/null || { rm -f "${SM:?}/hmax_subgrid.tif"; fail "run_sfincs_tile.py postprocessing failed"; }
echo "=== tile $TILE_ID window $WINDOW: done $(date '+%H:%M:%S') ==="
