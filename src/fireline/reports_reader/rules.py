"""Deterministic offline rules parser for field radio / text wildfire reports.

Strict safeguards (per Fireline 2 Build Plan section 7):
- Output always matches a fixed JSON schema.
- Unknown locations stay blank (``None``) — never guessed or hallucinated.
- ``needs_confirmation`` is ALWAYS ``True``; no parsed report enters the
  estimator until the operator explicitly confirms it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_CELL_RE = re.compile(r"\b(C\d{1,4})\b", re.IGNORECASE)
_STEP_RE = re.compile(r"\bstep\s*(\d{1,2})\b", re.IGNORECASE)
_CONF_PCT_RE = re.compile(r"\b(\d{1,3})\s*%")

_SOURCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("DRONE_A", re.compile(r"\bdrone[\s_-]?a\b", re.IGNORECASE)),
    ("DRONE_B", re.compile(r"\bdrone[\s_-]?b\b", re.IGNORECASE)),
    ("SAT_A", re.compile(r"\b(sat(?:ellite)?[\s_-]?a?)\b", re.IGNORECASE)),
    ("GROUND_A", re.compile(r"\b(ground[\s_-]?a?|crew|ranger|tower|watch)\b", re.IGNORECASE)),
)

_DIR_MAP: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NE", re.compile(r"\b(northeast|north[- ]east|ne)\b", re.IGNORECASE)),
    ("NW", re.compile(r"\b(northwest|north[- ]west|nw)\b", re.IGNORECASE)),
    ("SE", re.compile(r"\b(southeast|south[- ]east|se)\b", re.IGNORECASE)),
    ("SW", re.compile(r"\b(southwest|south[- ]west|sw)\b", re.IGNORECASE)),
    ("N", re.compile(r"\b(north|northward)\b", re.IGNORECASE)),
    ("S", re.compile(r"\b(south|southward)\b", re.IGNORECASE)),
    ("E", re.compile(r"\b(east|eastward)\b", re.IGNORECASE)),
    ("W", re.compile(r"\b(west|westward)\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class ParsedFieldReport:
    raw_text: str
    cell_id: str | None
    state: str | None
    source_id: str | None
    direction: str | None
    event_step: int | None
    confidence: float | None
    missing_fields: tuple[str, ...]
    needs_confirmation: bool = True
    parser: str = "rules_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "cell_id": self.cell_id,
            "state": self.state,
            "source_id": self.source_id,
            "direction": self.direction,
            "event_step": self.event_step,
            "confidence": self.confidence,
            "missing_fields": list(self.missing_fields),
            "needs_confirmation": self.needs_confirmation,
            "parser": self.parser,
        }


def _normalize_cell(raw: str) -> str | None:
    digits = raw.upper().lstrip("C")
    if not digits.isdigit():
        return None
    idx = int(digits)
    if 0 <= idx < 4096:
        return f"C{idx:04d}"
    return None


def parse_report_rules(text: str) -> ParsedFieldReport:
    """Parse a free-text radio message using deterministic offline rules."""
    raw = str(text).strip()
    low = raw.lower()

    # Cell ID (leave None if absent or invalid — never guess)
    m_cell = _CELL_RE.search(raw)
    cell_id = _normalize_cell(m_cell.group(1)) if m_cell else None

    # State
    state: str | None = None
    if any(k in low for k in ("no fire", "no smoke", "clear", "unburned", "cold", "out")):
        state = "unburned"
    elif any(k in low for k in ("contained", "suppressed", "doused", "knocked down")):
        state = "suppressed"
    elif any(k in low for k in ("burned", "blackened", "ash", "charred")):
        state = "burned"
    elif any(k in low for k in ("flame", "fire", "burning", "spot", "hotspot", "smoke", "glow")):
        state = "burning"

    # Source ID
    source_id: str | None = None
    for sid, pat in _SOURCE_PATTERNS:
        if pat.search(raw):
            source_id = sid
            break

    # Direction (spread/movement direction if mentioned)
    direction: str | None = None
    for dlabel, pat in _DIR_MAP:
        if pat.search(raw):
            direction = dlabel
            break

    # Event step
    m_step = _STEP_RE.search(raw)
    event_step = int(m_step.group(1)) if m_step else None

    # Confidence
    confidence: float | None = None
    m_conf = _CONF_PCT_RE.search(raw)
    if m_conf:
        pct = max(0, min(100, int(m_conf.group(1))))
        confidence = round(pct / 100.0, 2)
    elif any(k in low for k in ("possible", "maybe", "unconfirmed", "low confidence", "faint")):
        confidence = 0.45
    elif any(k in low for k in ("confirmed", "direct visual", "certain", "high confidence")):
        confidence = 0.90

    missing: list[str] = []
    if cell_id is None:
        missing.append("cell_id")
    if state is None:
        missing.append("state")
    if source_id is None:
        missing.append("source_id")

    return ParsedFieldReport(
        raw_text=raw,
        cell_id=cell_id,
        state=state,
        source_id=source_id,
        direction=direction,
        event_step=event_step,
        confidence=confidence,
        missing_fields=tuple(missing),
        needs_confirmation=True,
        parser="rules_v1",
    )
