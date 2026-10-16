import numpy as np


from skyway.configs.constants import *
import logging

logger = logging.getLogger(__name__)

import pandas as pd


def read_schedule_csv(path) -> pd.DataFrame:
    """Read a schedule CSV (columns timestamp, field_id, filter_idx, filter, bin_id, reward).

    Strips the `agent_` column prefix written by older runs.

    Parameters
    ----------
    path : str or Path
        Schedule CSV path.

    Returns
    -------
    pd.DataFrame
        One row per scheduled exposure.
    """
    return pd.read_csv(path).rename(columns=lambda c: c.removeprefix('agent_'))


# -------------------------------------------------------------- #
# -------------------- FITS <-> PD.DATAFRAME -------------------- #
# ------------------------------------------------------------ #

import fitsio
import pandas as pd

import pandas as pd


def fits_to_df(fits_path):
    d = fitsio.read(fits_path)
    df = pd.DataFrame(d.astype(d.dtype.newbyteorder('='))) # Big-endian/little-endian error
    return df

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.time import Time


def sispi2opsim(fits_path: str | Path) -> Path:
    """
    Convert a DECam/SISPI exposure FITS table to an opsim sqlite database.
    Condensed from Neilsen's convert_sispi_to_opsim.ipynb.

    Parameters
    ----------
    fits_path : str or Path
        Path to the DECam/SISPI exposure FITS file.

    Returns
    -------
    Path
        Path to the written sqlite database.
    """
    fits_path = Path(fits_path)
    opsim_db = fits_path.with_suffix('.db')

    decam_exposures = Table.read(fits_path, format='fits')

    for column in ('propid', 'program', 'filter', 'object'):
        decam_exposures.replace_column(column, [''.join(c) for c in decam_exposures[column]])

    def fix_timestring(s):
        if len(s) > 10:
            return s[:10] + 'T' + s[10:] + 'Z'
        else:
            return None

    decam_exposures.replace_column('datetime', [fix_timestring(''.join(c)) for c in decam_exposures['datetime']])

    obs = decam_exposures.to_pandas()
    obs = obs.loc[obs['datetime'].notnull(), :]
    obs = obs.loc[obs['teff'] > 0.01, :]

    sispi_opsim_mapping = {
        'expnum': 'observationId',
        'ra': 'fieldRA',
        'dec': 'fieldDec',
        'exptime': 'visitExposureTime',
        'qc_fwhm': 'seeingFwhmGeom',
        'az': 'azimuth',
        'alt': 'altitude',
        'object': 'target_name',
        'propid': 'observation_reason',
        'program': 'science_program',
    }
    obs.rename(columns=sispi_opsim_mapping, inplace=True)

    obs['observationStartMJD'] = Time(obs['datetime'].to_list(), format='isot').mjd
    obs['band'] = obs['filter']

    obs.loc[obs['filter'] == 'Y', 'filter'] = 'y'
    obs = obs.loc[obs['filter'].isin(list('ugrizy')), :]

    obs['rotSkyPos'] = 0.0
    obs['numExposures'] = 1

    m10_ref = pd.Series(
        {
            'u': 0.0,
            'g': 23.41,
            'r': 23.09,
            'i': 22.49,
            'z': 21.82,
            'y': 20.35,
        }
    )
    m5_ref = m10_ref + 2.5*(np.log10(5) - 1)
    obs['fiveSigmaDepth'] = obs.band.map(m5_ref) + 2.5 * np.log10(obs['teff'])

    opsim_columns = ('observationId', 'fieldRA', 'fieldDec', 'observationStartMJD', 'flush_by_mjd', 'visitExposureTime', 'band', 'filter', 'rotSkyPos', 'rotSkyPos_desired', 'numExposures',
                     'airmass', 'seeingFwhm500', 'seeingFwhmEff', 'seeingFwhmGeom', 'skyBrightness', 'night', 'slewTime', 'visitTime', 'slewDistance', 'fiveSigmaDepth', 'altitude', 'azimuth', 'paraAngle',
                     'pseudoParaAngle', 'cloud', 'moonAlt', 'sunAlt', 'scheduler_note', 'target_name', 'observationStartLST', 'rotTelPos', 'rotTelPos_backup', 'moonAz', 'sunAz', 'sunRA', 'sunDec',
                     'moonRA', 'moonDec', 'moonDistance', 'solarElong', 'moonPhase', 'cummTelAz', 'target_id', 'observation_reason', 'science_program')
    obs = obs.loc[:, [c for c in opsim_columns if c in obs.columns]]

    with sqlite3.connect(opsim_db) as con:
        obs.to_sql("observations", con)

    return opsim_db
