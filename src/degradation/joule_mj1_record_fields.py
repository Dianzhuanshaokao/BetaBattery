"""Read nested acceptance flags from mappings or frozen record objects.

Job 40341 stopped after the RPT500 batch-18 steps returned because
``AccessibleDomainBoundaryUpdate`` is a frozen dataclass. Calling ``.get`` on
that object raised ``AttributeError`` before the diagnostic could record
whether the batch was accepted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def nested_flag(record: Mapping[str, Any] | Any, key: str, flag: str) -> bool:
    """Return True only when ``record[key].flag`` is the boolean True.

    Mappings use ``.get``. Other objects use ``getattr``. Missing containers
    and missing flags are False, so a dataclass and a dict share one check.
    """
    if not isinstance(record, Mapping):
        return False
    value = record.get(key)
    if isinstance(value, Mapping):
        return value.get(flag) is True
    return getattr(value, flag, None) is True
