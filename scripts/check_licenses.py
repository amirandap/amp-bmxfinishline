"""Fail when an installed Python package has a license that doesn't fit Apache-2.0.

    python scripts/check_licenses.py

Looks at what the packages declare about themselves. It can't judge model weights.
"""

from __future__ import annotations

import re
import sys
from importlib.metadata import Distribution, distributions

FORBIDDEN = re.compile(r"\bAGPL|\bAffero|(?<!L)\bGPL|(?<!Lesser )General Public License|Non-?Commercial|\bSSPL", re.I)
# "MIT OR GPL-2.0" leaves the choice to us, and the LGPL allows use as an unmodified library
ACCEPTED = re.compile(r"\bOR\b|\bLGPL|Lesser General Public|Library or Lesser", re.I)


def declared_license(package: Distribution) -> str:
    """What the package says, in short: some put the whole license text in the field."""
    meta = package.metadata
    expression = meta.get("License-Expression")
    if expression:
        return expression
    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    first_line = (meta.get("License") or "").strip().split("\n")[0][:100]
    return "; ".join(filter(None, [first_line, *classifiers]))


def is_forbidden(license_text: str) -> bool:
    return bool(FORBIDDEN.search(license_text)) and not (
        ACCEPTED.search(license_text) and not re.search(r"AGPL|Affero", license_text, re.I)
    )


def main() -> None:
    licenses = {p.metadata["Name"]: declared_license(p) for p in distributions()}
    for name in sorted(n for n, text in licenses.items() if not text):
        print(f"note: {name} doesn't declare a license")
    bad = {name: text for name, text in sorted(licenses.items()) if is_forbidden(text)}
    for name, text in bad.items():
        print(f"{name}: {text}", file=sys.stderr)
    if bad:
        sys.exit("These licenses don't fit Apache-2.0. See THIRD_PARTY_NOTICES.md.")
    print(f"{len(licenses)} packages checked")


if __name__ == "__main__":
    main()
