"""Checks shared by render and camera JSON files."""

import json
from collections.abc import Collection
from difflib import get_close_matches
from pathlib import Path


def boolean(value: object) -> bool:
    raw = str(value).strip().lower()
    if raw in {"0", "false", "off", "none", "no"} and value is not None:
        return False
    if raw in {"1", "true", "on", "yes"}:
        return True
    raise ValueError(f"Expected a boolean, got {value!r}")


def check_keys(data: dict, allowed: Collection[str], location: str) -> None:
    for key in data:
        if key not in allowed:
            matches = get_close_matches(key, allowed, n=1)
            hint = f" Did you mean {matches[0]!r}?" if matches else ""
            raise ValueError(f"Unknown key {location}.{key}.{hint}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_number(value: str) -> None:
    raise ValueError(f"Expected a finite JSON number, got {value}")


def read_object(path: Path) -> dict:
    data = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_number
    )
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data
