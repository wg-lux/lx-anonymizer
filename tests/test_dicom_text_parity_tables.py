"""The generated Python-``re`` parity tables of ``lx-dicom-text`` must not drift.

``rust/crates/lx-dicom-text/src/generated.rs`` is produced from CPython's own
regex parser and Unicode database. The committed table pins CPython 3.12
semantics across supported runtimes. Regenerate it with CPython 3.12 when a
pattern changes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

GENERATOR = (
    Path(__file__).resolve().parents[1]
    / "rust"
    / "crates"
    / "lx-dicom-text"
    / "tools"
    / "gen_python_parity.py"
)


@pytest.mark.skipif(
    sys.version_info[:2] != (3, 12),
    reason="the native text contract pins the CPython 3.12 Unicode and regex tables",
)
def test_generated_parity_tables_are_current() -> None:
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--check"],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
