"""Thin root launcher delegating to ``src/fireline/cli.py``.

Unconditionally places ``src/`` ahead of the repo root so this script never
shadows the ``fireline`` package.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path = [str(SRC)] + [p for p in sys.path if p not in (str(SRC), str(ROOT), "")]

from fireline.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
