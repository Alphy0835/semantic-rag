"""Cheap deterministic language tag for RU/EN/mixed (metadata + answer locale)."""
from __future__ import annotations

import re

_CYR = re.compile(r"[а-яё]", re.IGNORECASE)
_LAT = re.compile(r"[a-z]", re.IGNORECASE)


def detect_lang(text: str) -> str:
    cyr = len(_CYR.findall(text))
    lat = len(_LAT.findall(text))
    if cyr == 0 and lat == 0:
        return "unknown"
    if cyr and lat and min(cyr, lat) / max(cyr, lat) > 0.25:
        return "mixed"
    return "ru" if cyr >= lat else "en"
