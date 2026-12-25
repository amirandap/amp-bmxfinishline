"""The check that keeps packages out that don't fit the project's license."""

from __future__ import annotations

import pytest

from scripts.check_licenses import is_forbidden


@pytest.mark.parametrize("text,forbidden", [
    ("AGPL-3.0", True),
    ("GNU Affero General Public License v3 or later (AGPLv3+)", True),
    ("GPL-3.0-only", True),
    ("GNU General Public License v2 (GPLv2)", True),
    ("CC-BY-NC-4.0 Non-Commercial", True),
    ("AGPL-3.0 OR LicenseRef-Enterprise", True),
    ("MIT", False),
    ("Apache-2.0 AND BSD-3-Clause", False),
    ("LGPL-3.0-only", False),
    ("GNU Library or Lesser General Public License (LGPL)", False),
    ("GNU Lesser General Public License v3 (LGPLv3)", False),
    ("MIT OR GPL-2.0-or-later", False),
])
def test_is_forbidden(text, forbidden):
    assert is_forbidden(text) == forbidden
