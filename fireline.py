#!/usr/bin/env python
"""Fireline launcher: ``python fireline.py <command>``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if __name__ == "fireline":
    # This file shares the package's name, so tools started from the repo root (uvicorn,
    # python -m fireline...) import it first. Point them at the real package.
    __path__ = [str(SRC / "fireline")]
else:
    sys.path = [str(SRC)] + [p for p in sys.path if p not in (str(SRC), str(ROOT), "")]

if __name__ == "__main__":
    from fireline.cli import main

    raise SystemExit(main())
