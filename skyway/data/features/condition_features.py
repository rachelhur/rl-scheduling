"""Condition features of the observation (seeing, per-band sky residual, cloud, and their ages), each from a
replaceable forecaster."""
from __future__ import annotations

from typing import Optional, Protocol

from skyway.configs.enums import ConditionForecasterName
from skyway.experiment.schema import ConditionForecastersConfig
from skyway.survey.profiles import DES, SurveyProfile

# Condition quantities, in ConditionForecastersConfig's field order
CONDITION_QUANTITIES = ("seeing", "sky", "cloud")


class ConditionForecaster(Protocol):
    """Forecast of one condition quantity at a time, with the age of the measurement it rests on."""

    def forecast(self, timestamp: float, band: Optional[str] = None) -> tuple[float, float]:
        """
        Forecast value and age at a time.

        Parameters
        ----------
        timestamp : float
            Unix time of the forecast.
        band : str, optional
            Band of a per-band quantity (sky residual); None for pooled quantities.

        Returns
        -------
        tuple of float
            Value, and the age of its latest measurement (s).
        """
        ...


class NominalForecaster:
    """
    Forecaster that returns the nominal value with age 0.

    Parameters
    ----------
    nominal : float
        Nominal value of the quantity.
    """

    def __init__(self, nominal: float):
        self._nominal = float(nominal)

    def forecast(self, timestamp: float, band: Optional[str] = None) -> tuple[float, float]:
        """Nominal value and age 0 at any time and band."""
        return self._nominal, 0.0


CONDITION_FORECASTERS = {ConditionForecasterName.NOMINAL: NominalForecaster}


def build_condition_forecasters(config: ConditionForecastersConfig,
                                nominal: dict[str, float]) -> dict[str, ConditionForecaster]:
    """
    One forecaster per condition quantity, as the config names them.

    Parameters
    ----------
    config : ConditionForecastersConfig
        Forecaster name of each quantity.
    nominal : dict
        Nominal value of each quantity in CONDITION_QUANTITIES: delivered i-band zenith FWHM (arcsec), sky
        residual (mag), and cloud (mag).

    Returns
    -------
    dict
        Quantity -> forecaster.
    """
    return {q: CONDITION_FORECASTERS[getattr(config, q)](nominal[q]) for q in CONDITION_QUANTITIES}


def compute_condition_features(forecasters: dict[str, ConditionForecaster], timestamp: float,
                               survey: SurveyProfile = DES) -> dict:
    """
    Condition features at a time: `fwhm`, `fwhm_age`, `sky_residual_<b>`, `sky_residual_age_<b>`, `cloud`,
    `cloud_age`, with ages in minutes.

    Parameters
    ----------
    forecasters : dict
        Output of build_condition_forecasters.
    timestamp : float
        Unix time the features describe.
    survey : SurveyProfile
        Survey whose filters the sky features are per.

    Returns
    -------
    dict
        Feature name -> value.
    """
    features = {}
    features["fwhm"], age = forecasters["seeing"].forecast(timestamp)
    features["fwhm_age"] = age / 60.0
    for b in survey.filters:
        features[f"sky_residual_{b}"], age = forecasters["sky"].forecast(timestamp, b)
        features[f"sky_residual_age_{b}"] = age / 60.0
    features["cloud"], age = forecasters["cloud"].forecast(timestamp)
    features["cloud_age"] = age / 60.0
    return features
