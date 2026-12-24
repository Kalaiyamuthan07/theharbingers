"""Phase 3: Source reliability estimation and anomaly flagging for Blackout sensors."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from prometheus.blackout.packets import PacketStream, ThermalPacket, visible_packets


@dataclass(frozen=True)
class SourceStats:
    """Estimated error rates for one sensor source."""

    source_id: str
    false_alarm_rate: float
    miss_rate: float
    n_obs: int
    flagged_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "false_alarm_rate": round(self.false_alarm_rate, 4),
            "miss_rate": round(self.miss_rate, 4),
            "n_obs": self.n_obs,
            "flagged_count": self.flagged_count,
        }


def default_equal_reliability(
    source_ids: tuple[str, ...] = ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"),
    false_alarm_rate: float = 0.12,
    miss_rate: float = 0.18,
) -> dict[str, SourceStats]:
    """Uniform reliability profile for ablation variant A3 (all sources trusted equally)."""
    return {
        sid: SourceStats(
            source_id=sid,
            false_alarm_rate=false_alarm_rate,
            miss_rate=miss_rate,
            n_obs=0,
            flagged_count=0,
        )
        for sid in source_ids
    }


def summarize_flags(packets: list[ThermalPacket]) -> dict[str, Any]:
    """Count every packet flag so anomalous data is visible and never dropped silently."""
    counts: Counter[str] = Counter()
    by_source: dict[str, Counter[str]] = {}
    for p in packets:
        sc = by_source.setdefault(p.source_id, Counter())
        for fl in p.flags:
            counts[fl] += 1
            sc[fl] += 1
    return {
        "total_packets": len(packets),
        "valid_packets": sum(1 for p in packets if p.is_valid_value),
        "flagged_packets": sum(1 for p in packets if len(p.flags) > 0),
        "flag_counts": dict(counts),
        "by_source": {sid: dict(c) for sid, c in by_source.items()},
    }


def fit_source_reliability(
    stream: PacketStream,
    truth_by_cutoff: dict[int, dict[str, np.ndarray]],
    fit_cutoffs: tuple[int, ...] = (18, 30, 42),
    thermal_threshold: float = 0.5,
) -> dict[str, SourceStats]:
    """Learn starting false-alarm & miss rates per source strictly on earlier CAL01 cutoffs."""
    tp_counts: Counter[str] = Counter()
    fn_counts: Counter[str] = Counter()
    fp_counts: Counter[str] = Counter()
    tn_counts: Counter[str] = Counter()
    obs_counts: Counter[str] = Counter()
    flagged_counts: Counter[str] = Counter()

    all_sources: set[str] = set()
    for cutoff in fit_cutoffs:
        if cutoff not in truth_by_cutoff:
            continue
        burn_truth = truth_by_cutoff[cutoff]["burning_now"]
        vis_t, _ = visible_packets(stream, cutoff)
        for p in vis_t:
            all_sources.add(p.source_id)
            if p.event_step != cutoff:
                continue
            if not p.is_valid_value or p.thermal_value is None:
                flagged_counts[p.source_id] += 1
                continue
            obs_counts[p.source_id] += 1
            obs_pos = p.thermal_value >= thermal_threshold
            tru_pos = burn_truth[p.row, p.col] >= 0.5
            if tru_pos and obs_pos:
                tp_counts[p.source_id] += 1
            elif tru_pos and not obs_pos:
                fn_counts[p.source_id] += 1
            elif not tru_pos and obs_pos:
                fp_counts[p.source_id] += 1
            else:
                tn_counts[p.source_id] += 1

    # Laplace smoothing so rates stay safely inside (0.01, 0.90)
    stats: dict[str, SourceStats] = {}
    for sid in sorted(all_sources):
        pos = tp_counts[sid] + fn_counts[sid]
        neg = fp_counts[sid] + tn_counts[sid]
        fa = (fp_counts[sid] + 1.0) / (neg + 2.0)
        miss = (fn_counts[sid] + 1.0) / (pos + 2.0)
        stats[sid] = SourceStats(
            source_id=sid,
            false_alarm_rate=float(np.clip(fa, 0.01, 0.65)),
            miss_rate=float(np.clip(miss, 0.01, 0.75)),
            n_obs=int(obs_counts[sid]),
            flagged_count=int(flagged_counts[sid]),
        )
    return stats
