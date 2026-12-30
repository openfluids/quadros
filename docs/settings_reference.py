"""Regenerate from the project root with the project dependencies installed.

PYTHONPATH=src python docs/settings_reference.py > docs/settings.md
"""

import json
from collections.abc import Iterable
from dataclasses import fields

from quadros.settings import GRADIENT_KEYS, OPTION_GROUPS, OPTIONS


def table(title: str, keys: Iterable[str]) -> None:
    print(f"\n## {title}\n")
    print("| JSON key | Default | Environment variable |")
    print("| --- | --- | --- |")
    for key in sorted(keys):
        variable, default = OPTIONS[key]
        print(f"| `{key}` | `{json.dumps(default)}` | `{variable}` |")


if __name__ == "__main__":
    print("""# Render settings

Put these keys in the `settings` object of a [render configuration](configuration.md).
Scene values take precedence over settings. Settings take precedence over environment variables.

For a single top-level `field` and `iso` or a simple `--field` and `--iso` request, the
defaults are `"iso"` and `"fullhd"`. The tables show the defaults for legacy batches.

<!-- Generated with PYTHONPATH=src python docs/settings_reference.py > docs/settings.md -->""")
    titles = ("Scene defaults and geometry", "Image output", "Contour extraction", "Surface smoothing", "Appearance")
    for title, group in zip(titles, OPTION_GROUPS, strict=True):
        table(title, [item.name for item in fields(group) if "env" in item.metadata])
    table("Gradient averaging", GRADIENT_KEYS)
