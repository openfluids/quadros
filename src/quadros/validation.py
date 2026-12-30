"""Checks shared by render and camera JSON files."""

import json
import math
from collections.abc import Collection, Mapping
from difflib import get_close_matches
from pathlib import Path
from typing import Never, TypeAlias

JsonObject: TypeAlias = dict[str, object]


def boolean(value: object) -> bool:
    raw = str(value).strip().lower()
    if raw in {"0", "false", "off", "none", "no"} and value is not None:
        return False
    if raw in {"1", "true", "on", "yes"}:
        return True
    raise ValueError(f"Expected a boolean, got {value!r}")


def check_keys(data: Mapping[str, object], allowed: Collection[str], location: str) -> None:
    for key in data:
        if key not in allowed:
            matches = get_close_matches(key, allowed, n=1)
            hint = f" Did you mean {matches[0]!r}?" if matches else ""
            raise ValueError(f"Unknown key {location}.{key}.{hint}")


def _unique_object(pairs: list[tuple[str, object]]) -> JsonObject:
    result: JsonObject = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_number(value: object) -> Never:
    raise ValueError(f"Expected a finite JSON number, got {value}")


def finite_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        _invalid_number(value)
    try:
        result = float(value)
    except (ValueError, OverflowError):
        _invalid_number(value)
    if not math.isfinite(result):
        _invalid_number(value)
    return result


def read_object(path: Path) -> JsonObject:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_invalid_number,
        parse_float=finite_number,
    )
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data
