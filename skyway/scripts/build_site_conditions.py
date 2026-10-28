import argparse
from pathlib import Path

import pandas as pd

from skyway.configs.paths import workspace
from skyway.data.preprocessing import preprocess_fits
from skyway.data.site_conditions import build_site_conditions
from skyway.io.logger_utils import configure_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the site-conditions timeline from raw DECam observations."
    )
    parser.add_argument(
        "--fits_path", type=Path, default=workspace().des_fits,
        help="Path to the raw DECam exposures FITS file",
    )
    parser.add_argument(
        "-o", "--out_path", type=Path, default=workspace().site_conditions,
        help="Timeline file to write. Defaults to workspace().site_conditions",
    )
    parser.add_argument(
        "--start", type=str, default=None,
        help="First night to include (YYYY-MM-DD, evening date). Defaults to the first night in the FITS file.",
    )
    parser.add_argument(
        "--end", type=str, default=None,
        help="Last night to include (YYYY-MM-DD, evening date). Defaults to the last night in the FITS file.",
    )
    args = parser.parse_args()

    logger = configure_logger(level="info", log_to_stdout=True, log_to_file=False)

    logger.info(f"Reading {args.fits_path}...")
    d = preprocess_fits(args.fits_path)
    night = pd.to_datetime(d["night"])
    in_range = night >= pd.Timestamp(args.start or night.min())
    in_range &= night <= pd.Timestamp(args.end or night.max())
    measurements, gaps = build_site_conditions(d[in_range], args.out_path, source_fits=args.fits_path.name)

    logger.info(f"Wrote {args.out_path}")
    logger.info(f"nights: {measurements['night'].nunique()}, measurements: {len(measurements)}")
    for band, n in measurements["band"].value_counts().items():
        logger.info(f"  {band}: {n}")
    logger.info(f"gaps: {len(gaps)}")
    for kind, g in gaps.groupby("kind"):
        logger.info(f"  {kind}: {len(g)}, {(g['end'] - g['start']).sum() / 3600:.1f} h")


if __name__ == "__main__":
    main()
