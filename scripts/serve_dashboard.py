"""Thin entry point to launch the offline Streamlit dashboard."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    dash = Path(__file__).resolve().parents[1] / "src" / "fireline" / "viz" / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dash)], check=True)


if __name__ == "__main__":
    main()
