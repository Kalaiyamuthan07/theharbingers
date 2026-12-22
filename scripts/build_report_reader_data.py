"""Generate strictly SYNTHETIC radio-message / JSON-label pairs for Adaption report reader.

Never reads or uploads organiser data (`data/01_raw/`, `BLIND01`, `BLIND02`).
Outputs ``data/processed/report_reader_synthetic.csv`` with columns:
  - ``prompt``: templated radio message with varied phrasing
  - ``completion``: deterministic JSON label generated from code (not from an LLM)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

SOURCES = ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A")
STATES = ("burning", "burned", "unburned", "suppressed")
DIRS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

TEMPLATES = {
    "burning": (
        "{src} reports active flames at {cell} step {step} moving {dir}, {conf}% confidence",
        "{src}: smoke and glow spotted near {cell}, spreading {dir}, step {step} ({conf}%)",
        "Hotspot confirmed by {src} at {cell} step {step}, heading {dir}, conf {conf}%",
    ),
    "burned": (
        "{src} observes blackened ground at {cell} step {step}, {conf}% confidence",
        "{src}: charred area logged at {cell}, step {step} ({conf}%)",
    ),
    "unburned": (
        "{src} confirms no fire at {cell} step {step}, {conf}% confidence",
        "{src}: {cell} is clear and cold at step {step} ({conf}%)",
    ),
    "suppressed": (
        "{src} reports fire contained at {cell} step {step}, {conf}% confidence",
        "{src}: hotspot knocked down at {cell}, step {step} ({conf}%)",
    ),
}


def generate_synthetic_reader_csv(
    out_path: str | Path = "data/processed/report_reader_synthetic.csv",
    n_rows: int = 1200,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt", "completion"])
        for _ in range(n_rows):
            src = rng.choice(SOURCES)
            state = rng.choice(STATES)
            cell = f"C{rng.randint(0, 4095):04d}"
            step = rng.randint(0, 72)
            direction = rng.choice(DIRS) if state == "burning" else None
            conf = rng.choice((45, 60, 75, 85, 90, 95))
            tmpl = rng.choice(TEMPLATES[state])
            prompt = tmpl.format(src=src, cell=cell, step=step, dir=direction or "", conf=conf)
            label = {
                "cell_id": cell,
                "state": state,
                "source_id": src,
                "direction": direction,
                "event_step": step,
                "confidence": round(conf / 100.0, 2),
            }
            writer.writerow([prompt, json.dumps(label)])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic radio-report training CSV for Adaption.")
    p.add_argument("--out", default="data/processed/report_reader_synthetic.csv")
    p.add_argument("--n-rows", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = generate_synthetic_reader_csv(args.out, args.n_rows, args.seed)
    print(f"Generated {args.n_rows} synthetic report-reader rows -> {out}")


if __name__ == "__main__":
    main()
