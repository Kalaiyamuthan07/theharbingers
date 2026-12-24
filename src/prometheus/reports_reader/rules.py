"""Deterministic offline rules parser for field radio / text wildfire reports.

Strict safeguards (per Prometheus Build Plan section 7):
- Output always matches a fixed JSON schema.
- Unknown locations stay blank (``None``) — never guessed or hallucinated.
- Ambiguous/missing states return ``"unknown"``.
- ``needs_confirmation`` is ALWAYS ``True``; no parsed report enters the
  estimator until the operator explicitly confirms it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_CELL_RE = re.compile(r"\b(C\d{1,4})\b", re.IGNORECASE)
_ROWCOL_RE = re.compile(
    r"\b(?:row|r)\s*[:=]?\s*(\d{1,2})\s*[,;/\s]+(?:col(?:umn)?|c)\s*[:=]?\s*(\d{1,2})\b",
    re.IGNORECASE,
)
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

_NEGATED_FIRE_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:active\s+)?(?:fire|flames?|smoke|glow|hotspots?|burning)|"
    r"not\s+(?:burning|on\s+fire|active)|"
    r"no\s+longer\s+burning|"
    r"fire\s+(?:is\s+)?out|"
    r"all\s+clear|"
    r"clear|unburned|cold"
    r")\b",
    re.IGNORECASE,
)
_NEGATED_CONTAINED_RE = re.compile(r"\bnot\s+(?:yet\s+)?(?:contained|suppressed)\b", re.IGNORECASE)
_SUPPRESSED_RE = re.compile(r"\b(?:contained|suppressed|doused|knocked\s+down)\b", re.IGNORECASE)
_BURNED_RE = re.compile(r"\b(?:burned|blackened|ash|charred|burnt)\b", re.IGNORECASE)
_BURNING_RE = re.compile(
    r"\b(?:flames?|fire|burning|spot|hotspots?|smoke|glow|active\s+front)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class ParsedFieldReport:
    raw_text: str
    cell_id: str | None
    cell_ids: tuple[str, ...]
    state: str
    source_id: str | None
    direction: str | None
    event_step: int | None
    confidence: float | None
    missing_fields: tuple[str, ...]
    needs_confirmation: bool = True
    parser: str = "rules_v2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "cell_id": self.cell_id,
            "cell_ids": list(self.cell_ids),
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


def _extract_cells(raw: str) -> tuple[str, ...]:
    found: list[str] = []
    for m in _CELL_RE.finditer(raw):
        cid = _normalize_cell(m.group(1))
        if cid and cid not in found:
            found.append(cid)
    for m in _ROWCOL_RE.finditer(raw):
        r, c = int(m.group(1)), int(m.group(2))
        if 0 <= r < 64 and 0 <= c < 64:
            cid = f"C{r * 64 + c:04d}"
            if cid not in found:
                found.append(cid)
    return tuple(found)


def _extract_state(raw: str) -> str:
    if _NEGATED_CONTAINED_RE.search(raw):
        return "burning"
    if _NEGATED_FIRE_RE.search(raw):
        return "unburned"
    if _SUPPRESSED_RE.search(raw):
        return "suppressed"
    if _BURNED_RE.search(raw):
        return "burned"
    if _BURNING_RE.search(raw):
        return "burning"
    return "unknown"


def parse_report_rules(text: str) -> ParsedFieldReport:
    """Parse a free-text radio message using deterministic offline rules."""
    raw = str(text).strip()
    low = raw.lower()

    cell_ids = _extract_cells(raw)
    cell_id = cell_ids[0] if cell_ids else None
    state = _extract_state(raw)

    source_id: str | None = None
    for sid, pat in _SOURCE_PATTERNS:
        if pat.search(raw):
            source_id = sid
            break

    direction: str | None = None
    for dlabel, pat in _DIR_MAP:
        if pat.search(raw):
            direction = dlabel
            break

    m_step = _STEP_RE.search(raw)
    event_step = int(m_step.group(1)) if m_step else None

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
    if state == "unknown":
        missing.append("state")
    if source_id is None:
        missing.append("source_id")

    return ParsedFieldReport(
        raw_text=raw,
        cell_id=cell_id,
        cell_ids=cell_ids,
        state=state,
        source_id=source_id,
        direction=direction,
        event_step=event_step,
        confidence=confidence,
        missing_fields=tuple(missing),
        needs_confirmation=True,
        parser="rules_v2",
    )
