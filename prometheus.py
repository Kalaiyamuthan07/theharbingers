#!/usr/bin/env python
"""Prometheus launcher: ``python prometheus.py <command>``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if __name__ == "prometheus":
    # This file shares the package's name, so tools started from the repo root (uvicorn,
    # python -m prometheus...) import it first. Point them at the real package.
    __path__ = [str(SRC / "prometheus")]
else:
    sys.path = [str(SRC)] + [p for p in sys.path if p not in (str(SRC), str(ROOT), "")]

if __name__ == "__main__":
    from prometheus.cli import main

    raise SystemExit(main())
