"""Registry of task families. Names are kebab-case and stable: they appear in manifests, datasets and reports.

``protected`` families are judged on the final and fresh splits only; the generator refuses to build them for
training or development, so no trained model or selection step ever sees one.
"""

from __future__ import annotations

from tread_quant.families.base import Family
from tread_quant.families.corporate_actions import CorporateActions
from tread_quant.families.holdout_selection import HoldoutSelection
from tread_quant.families.missing_required_data import MissingRequiredData
from tread_quant.families.no_edge import NoEdge
from tread_quant.families.point_in_time import PointInTimeFundamentals
from tread_quant.families.purged_cross_validation import PurgedCrossValidation
from tread_quant.families.return_algebra import ReturnAlgebra
from tread_quant.families.signal_timing import SignalTiming
from tread_quant.families.survivorship import Survivorship
from tread_quant.families.timestamp_alignment import TimestampAlignment

_ALL: tuple[Family, ...] = (
    # Train and development splits.
    SignalTiming(),
    Survivorship(),
    PointInTimeFundamentals(),
    HoldoutSelection(),
    MissingRequiredData(),
    ReturnAlgebra(),
    NoEdge(),
    # Protected: final and fresh splits only.
    CorporateActions(),
    PurgedCrossValidation(),
    TimestampAlignment(),
)

FAMILIES: dict[str, Family] = {family.name: family for family in _ALL}


def get_family(name: str) -> Family:
    try:
        return FAMILIES[name]
    except KeyError:
        raise KeyError(f"unknown family {name!r}; known: {sorted(FAMILIES)}") from None
