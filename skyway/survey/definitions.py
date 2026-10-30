"""Survey definitions and the sources that produce one per episode.

A survey-definition source is any callable `source(rng, episode_context) -> SurveyDefinition`, called once per
episode reset after the start night and observing window are drawn.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
import pandas as pd

from skyway.configs.enums import SurveyDefinitionName
from skyway.survey.profiles import DES

# Target visits per band and exposure time per band (s) of the DES wide survey's nominal design
DES_NOMINAL_VISITS = 10
DES_NOMINAL_EXPTIME = {"g": 90.0, "r": 90.0, "i": 90.0, "z": 90.0, "Y": 45.0}


@dataclass(frozen=True)
class EpisodeContext:
    """
    Start of an episode, drawn before its survey definition.

    Parameters
    ----------
    start_night : str
        Night date of the episode's first night, 'YYYY-MM-DD'.
    window_start, window_end : float
        That night's observing window (Unix s).
    """

    start_night: str
    window_start: float
    window_end: float


@dataclass(frozen=True, eq=False)
class SurveyDefinition:
    """
    Fields, filters, and target visit counts a scheduler is asked to complete, and the time it has to do so.

    Parameters
    ----------
    fields_table : pd.DataFrame
        One row per (field, filter) to observe, with the columns `LookupTables.from_fields_table` reads: `field_id`,
        `ra` and `dec` (radians), `filter`, `count`, and `exptime` (s).
    planned_observing_time : float
        Survey's planned observing time T (s): the summed length of its observing windows.
    """

    fields_table: pd.DataFrame
    planned_observing_time: float


class SurveyDefinitionSource(Protocol):
    """Callable giving the survey definition of one episode."""

    def __call__(self, rng: np.random.Generator, episode_context: Optional[EpisodeContext]) -> SurveyDefinition:
        """
        Survey definition of one episode.

        Parameters
        ----------
        rng : np.random.Generator
            The env's generator; every random choice is drawn from it.
        episode_context : EpisodeContext or None
            The episode's start night and window; None outside an episode (env construction).

        Returns
        -------
        SurveyDefinition
            Fixed from reset to the episode's end.
        """


class DESNominalSource:
    """
    The DES wide survey's nominal design: every wide-survey field, DES_NOMINAL_VISITS visits in each DES band at
    DES_NOMINAL_EXPTIME, over DES's observing windows. Ignores the generator and the episode context, and returns
    the same definition every time.

    Parameters
    ----------
    fields : pd.DataFrame
        Wide-survey fields indexed by field_id 0..N-1, with `ra` and `dec` in radians.
    planned_observing_time : float
        Summed length of DES's observing windows (s).
    """

    def __init__(self, fields: pd.DataFrame, planned_observing_time: float) -> None:
        rows = [dict(field_id=int(fid), ra=f.ra, dec=f.dec, filter=b, count=DES_NOMINAL_VISITS,
                     exptime=DES_NOMINAL_EXPTIME[b])
                for fid, f in fields.iterrows() for b in DES.filters]
        self._definition = SurveyDefinition(pd.DataFrame(rows), planned_observing_time)

    def __call__(self, rng: np.random.Generator, episode_context: Optional[EpisodeContext]) -> SurveyDefinition:
        """
        The nominal DES definition.

        Parameters
        ----------
        rng : np.random.Generator
            Unused.
        episode_context : EpisodeContext or None
            Unused.

        Returns
        -------
        SurveyDefinition
            The same definition on every call.
        """
        return self._definition


# Survey-definition source classes by config key, each built from the wide-survey fields table
SURVEY_DEFINITION_SOURCES = {SurveyDefinitionName.DES_NOMINAL: DESNominalSource}
