import re
from typing import Optional

import pycountry


INVALID_COUNTRY_VALUES = {
    "",
    "nan",
    "none",
    "null",
    "unknown",
    "error",
    "notfound",
    "lowconfidence",
}


ALIASES_TO_ISO2 = {
    "england": "GB",
    "scotland": "GB",
    "wales": "GB",
    "northern ireland": "GB",
    "united kingdom": "GB",
    "great britain": "GB",
    "uk": "GB",
    "u.k.": "GB",
    "united states": "US",
    "united states of america": "US",
    "u.s.": "US",
    "usa": "US",
    "people's republic of china": "CN",
    "prc": "CN",
    "russia": "RU",
    "south korea": "KR",
    "north korea": "KP",
    "taiwan": "TW",
    "czech republic": "CZ",
    "uae": "AE",
    "u.a.e.": "AE",
    "vietnam": "VN",
    "slovakia": "SK",
    "hong kong": "HK",
    "macau": "MO",
    "iran": "IR",
}


def _clean(value: str) -> str:
    value = value.strip()
    value = re.sub(r"\s+", " ", value)
    return value


def normalize_country_to_iso2(value: object) -> Optional[str]:
    if value is None:
        return None
    s = _clean(str(value))
    if not s:
        return None

    low = s.lower()
    if low in INVALID_COUNTRY_VALUES:
        return None

    if re.fullmatch(r"[A-Z]{2}", s):
        return s

    if low in ALIASES_TO_ISO2:
        return ALIASES_TO_ISO2[low]

    try:
        c = pycountry.countries.get(alpha_2=s.upper())
        if c:
            return c.alpha_2
    except Exception:
        pass

    try:
        c = pycountry.countries.get(alpha_3=s.upper())
        if c:
            return c.alpha_2
    except Exception:
        pass

    try:
        matches = pycountry.countries.search_fuzzy(s)
        if matches:
            return matches[0].alpha_2
    except Exception:
        pass

    return None
