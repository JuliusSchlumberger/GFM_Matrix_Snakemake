#!/usr/bin/env python3
"""
Resample the NRW Wales LIDAR composite DTM from 1m to 2m native resolution.

Unlike England (preparation/ea_coastal_dtm.py), NRW distributes Wales as one
already-mosaicked 45GB COG rather than per-tile downloads, and there is no
separate NRW-published 2m product to fetch - so the 2m version is produced
here by resampling the 1m COG with gdalwarp (-r average), not downloaded.

Usage:
  python wales_resample_2m_dem.py --in /path/to/wales_dtm_32bit_cog.tif --out /path/to/wales_dtm_2m_cog.tif
  python run_preparation.py wales_resample_2m_dem --config snakemake_workflow/config/config.yml
"""
import argparse
import subprocess
import sys
from pathlib import Path

NODATA = -9999  # catalog-asserted value (wales_lidar_dem); NOT embedded as a GeoTIFF
# tag in the source COG (confirmed via gdalinfo - no NoData Value line, global
# min -5.83) - passed explicitly on both sides rather than relying on
# auto-detection, which would silently average any such sentinel into real
# coastal elevations if it ever occurs.


def resample(src: Path, dst: Path) -> None:
    """gdalwarp 1m -> 2m, area-average, -tap aligned, written as a COG.

    -r average deliberately smooths narrow (1-2 cell) features like sea-wall
    and embankment crests into the surrounding land - this is not corrected
    for (e.g. via a max-resample crest burn-in): the point of this product is
    to test whether a coarser DEM that can no longer resolve real coastal
    defences reproduces the same local-input-vs-undefended-benchmark bias
    flip already confirmed for England (docs/findings/local_input_validation.md).
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gdalwarp",
        "-tr", "2", "2", "-tap", "-r", "average",
        "-srcnodata", str(NODATA), "-dstnodata", str(NODATA),
        "-of", "COG",
        "-co", "COMPRESS=DEFLATE", "-co", "PREDICTOR=FLOATING_POINT",
        "-co", "NUM_THREADS=ALL_CPUS", "-co", "BIGTIFF=YES",  # IF_NEEDED doesn't
        # trigger in time for the COG driver's internal write - output is
        # ~95500x116500 Float32, well over the 4GB classic-TIFF limit regardless.
        "-multi", "-wo", "NUM_THREADS=ALL_CPUS",
        str(src), str(dst),
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def run(config: dict) -> None:
    root = Path(config["paths"]["root"])
    src = root / "inputs" / "validation" / "Wales" / "new_inputs" / "lidar_dem" / "wales_dtm_32bit_cog.tif"
    dst = root / "inputs" / "validation" / "Wales" / "new_inputs" / "lidar_dem_2m" / "wales_dtm_2m_cog.tif"
    if dst.exists():
        print(f"{dst} already exists - skipping.")
        return
    resample(src, dst)
    print(f"{src} (1m) -> {dst} (2m)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        print(f"{args.out} already exists - skipping.")
        sys.exit(0)
    resample(args.in_path, args.out)


if __name__ == "__main__":
    main()
