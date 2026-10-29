"""Held-out blocks of nights and the training nights they leave."""
from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Literal, NamedTuple

from skyway.ephemerides.time_utils import night_key


class HeldOutBlock(NamedTuple):
    """
    A contiguous range of nights kept out of training and out of every fit.

    Parameters
    ----------
    split : {'test', 'validation'}
        Split the block is used for.
    first : date
        First night of the block, inclusive (night date, UTC minus 12 h).
    last : date
        Last night of the block, inclusive.
    """

    split: Literal["test", "validation"]
    first: date
    last: date


HELD_OUT_BLOCKS = (
    HeldOutBlock("test", date(2015, 1, 5), date(2015, 1, 14)),
    HeldOutBlock("test", date(2016, 9, 21), date(2016, 9, 30)),
    HeldOutBlock("test", date(2018, 11, 25), date(2018, 12, 4)),
    HeldOutBlock("validation", date(2014, 11, 11), date(2014, 11, 20)),
    HeldOutBlock("validation", date(2017, 1, 24), date(2017, 2, 2)),
    HeldOutBlock("validation", date(2018, 9, 14), date(2018, 9, 23)),
)

# First night of the DES wide survey's training nights
TRAINING_START = date(2013, 11, 1)


def is_held_out(night: str | date, blocks: Iterable[HeldOutBlock] = HELD_OUT_BLOCKS) -> bool:
    """
    Whether a night falls inside a held-out block.

    Parameters
    ----------
    night : str or date
        Night date (UTC minus 12 h), as 'YYYY-MM-DD' or a date; not an exposure timestamp.
    blocks : iterable of HeldOutBlock, optional
        Held-out blocks; defaults to HELD_OUT_BLOCKS.

    Returns
    -------
    bool
        True if first <= night <= last for some block.
    """
    d = date.fromisoformat(night_key(night))
    return any(b.first <= d <= b.last for b in blocks)


def training_nights(nights: Iterable[str | date], blocks: Iterable[HeldOutBlock] = HELD_OUT_BLOCKS) -> list[str]:
    """
    The training nights among the given nights: from TRAINING_START on, outside every held-out block.

    Parameters
    ----------
    nights : iterable of str or date
        DES night dates (UTC minus 12 h), as 'YYYY-MM-DD' or dates.
    blocks : iterable of HeldOutBlock, optional
        Held-out blocks; defaults to HELD_OUT_BLOCKS.

    Returns
    -------
    list of str
        The training nights as 'YYYY-MM-DD', in input order.
    """
    keys = (night_key(n) for n in nights)
    blocks = tuple(blocks)
    return [k for k in keys if k >= TRAINING_START.isoformat() and not is_held_out(k, blocks)]
