"""Build a GDAL VRT mosaic of all chunk waterdepth outputs for one SLR scenario."""

from osgeo import gdal

gdal.UseExceptions()

# strict: a chunk GDAL cannot open fails the build instead of leaving a hole in the mosaic.
vrt = gdal.BuildVRT(
    str(snakemake.output.waterdepth_vrt),  # noqa: F821
    [str(p) for p in snakemake.input.waterdepth],  # noqa: F821
    options=gdal.BuildVRTOptions(strict=True),
)
vrt.FlushCache()
del vrt
