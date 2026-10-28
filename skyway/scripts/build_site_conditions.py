import argparse
import logging
from pathlib import Path

import pandas as pd

from skyway.configs.paths import workspace
from skyway.data.features.glob_features import get_night_boundaries
from skyway.data.preprocessing import preprocess_fits
from skyway.data.site_conditions import build_site_conditions
from skyway.io.logger_utils import configure_logger
from skyway.survey.profiles import DES

# Proposal ID of DES exposures; a DES night has at least one on-sky DES exposure
_DES_PROPID = "2012B-0001"


def _report(logger: logging.Logger, d: pd.DataFrame, measurements: pd.DataFrame, gaps: pd.DataFrame,
            sun_el_limit: float) -> None:
    """
    Log the build's aggregates: nights with and without measurements, measurements per band and
    per year, gap counts and hours by kind and position, and each gap kind's share of dark time on
    DES nights. Logs no rows.

    Parameters
    ----------
    logger : logging.Logger
        Logger to write to.
    d : pd.DataFrame
        Exposure table the timeline was built from, with 'night', 'exptime', and 'propid'.
    measurements : pd.DataFrame
        Measurements table returned by build_site_conditions.
    gaps : pd.DataFrame
        Gap table returned by build_site_conditions.
    sun_el_limit : float
        Sun elevation of the night's bounds the timeline was built with (in degrees).
    """
    nights = pd.DatetimeIndex(sorted(set(measurements["night"]) | set(gaps["night"])))
    with_measurements = nights.isin(measurements["night"])
    logger.info(f"nights with on-sky exposures: {len(nights)}, with measurements: {with_measurements.sum()}, "
                f"without: {(~with_measurements).sum()}")

    logger.info(f"measurements: {len(measurements)}")
    for band, n in measurements["band"].value_counts().items():
        logger.info(f"  {band}: {n}")
    for year, n in measurements["night"].dt.year.value_counts().sort_index().items():
        logger.info(f"  {year}: {n}")

    gaps = gaps.assign(hours=(gaps["end"] - gaps["start"]) / 3600)
    logger.info(f"gaps: {len(gaps)}, {gaps['hours'].sum():.1f} h")
    for (kind, position), g in gaps.groupby(["kind", "position"]):
        logger.info(f"  {kind} {position}: {len(g)}, {g['hours'].sum():.1f} h")

    is_des = (d["propid"].astype(str).str.strip() == _DES_PROPID) & (d["exptime"].to_numpy(dtype=float) > 0)
    des_nights = nights[nights.isin(pd.to_datetime(d.loc[is_des, "night"]))]
    bounds = [get_night_boundaries(night.date(), sun_el_limit) for night in des_nights]
    dark_hours = sum(dawn - dusk for dusk, dawn in bounds) / 3600
    logger.info(f"DES nights: {len(des_nights)}, dark time (sun below {sun_el_limit} deg): {dark_hours:.0f} h")
    for kind, g in gaps[gaps["night"].isin(des_nights)].groupby("kind"):
        logger.info(f"  {kind}-gap share of dark time: {g['hours'].sum() / dark_hours:.3f} ({g['hours'].sum():.0f} h)")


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
        help="First night to include (YYYY-MM-DD, evening date). Defaults to the first night in the FITS file; "
             "the build drops every night before 2013-11-01.",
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
    measurements, gaps = build_site_conditions(d[in_range], args.out_path, source_fits=args.fits_path.name,
                                               sun_el_limit=DES.sun_el_limit)

    logger.info(f"Wrote {args.out_path}")
    _report(logger, d[in_range], measurements, gaps, DES.sun_el_limit)


if __name__ == "__main__":
    main()
