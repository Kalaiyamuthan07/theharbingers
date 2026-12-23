"""Phase 1: Blackout data loaders, packet models, cleaning flags, and availability gate.

All observation reads MUST go through ``visible_packets(checkpoint)`` which
returns only packets with ``available_step <= checkpoint``. Flagged packets
(missing values, ``-999`` sentinels, out-of-range measurements, long delays)
are kept with explicit ``flags`` metadata and never dropped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RAW_DIR = Path("data/01_raw")
GRID_H = 64
GRID_W = 64
FT_TO_M = 0.3048
KMH_TO_MPS = 1.0 / 3.6
SENTINEL_VALUE = -999.0
LONG_DELAY_STEPS = 8


def cell_id_to_rc(cell_id: str, width: int = GRID_W) -> tuple[int, int]:
    """Convert ``C0000``..``C4095`` to row-major ``(row, col)``."""
    s = str(cell_id).strip().upper()
    if s.startswith("C"):
        s = s[1:]
    idx = int(s)
    if idx < 0 or idx >= GRID_H * width:
        raise ValueError(f"cell_id out of bounds for {GRID_H}x{width} grid: {cell_id!r}")
    return idx // width, idx % width


def rc_to_cell_id(row: int, col: int, width: int = GRID_W) -> str:
    """Convert ``(row, col)`` to canonical ``C0000``..``C4095``."""
    if not (0 <= row < GRID_H and 0 <= col < width):
        raise ValueError(f"(row, col)=({row}, {col}) out of bounds for {GRID_H}x{width}")
    return f"C{row * width + col:04d}"


@dataclass(frozen=True)
class ThermalPacket:
    packet_id: str
    scenario_id: str
    source_id: str
    cell_id: str
    row: int
    col: int
    event_step: int
    available_step: int
    thermal_value: float | None
    quality_hint: float
    raw_unit: str
    flags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_valid_value(self) -> bool:
        return (
            self.thermal_value is not None
            and "missing" not in self.flags
            and "sentinel_-999" not in self.flags
            and "out_of_range" not in self.flags
        )


@dataclass(frozen=True)
class WeatherPacket:
    packet_id: str
    scenario_id: str
    station_id: str
    event_step: int
    available_step: int
    x_m: float
    y_m: float
    wind_speed_mps: float | None
    wind_from_deg: float | None
    temp_c: float | None
    humidity_frac: float | None
    raw_speed_unit: str
    flags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_valid_wind(self) -> bool:
        return (
            self.wind_speed_mps is not None
            and self.wind_from_deg is not None
            and "wind_speed_invalid" not in self.flags
            and "wind_dir_invalid" not in self.flags
        )


@dataclass(frozen=True)
class PacketStream:
    """Scenario packet container enforcing the single ``available_step <= checkpoint`` gate."""

    scenario_id: str
    thermal: tuple[ThermalPacket, ...]
    weather: tuple[WeatherPacket, ...]
    duplicates_removed: dict[str, int] = field(default_factory=dict)

    def visible_thermal(self, checkpoint: int) -> list[ThermalPacket]:
        return [p for p in self.thermal if p.available_step <= checkpoint]

    def visible_weather(self, checkpoint: int) -> list[WeatherPacket]:
        return [p for p in self.weather if p.available_step <= checkpoint]

    def visible_packets(self, checkpoint: int) -> tuple[list[ThermalPacket], list[WeatherPacket]]:
        """Single availability gate: return only packets with ``available_step <= checkpoint``."""
        return self.visible_thermal(checkpoint), self.visible_weather(checkpoint)


def visible_packets(
    stream: PacketStream, checkpoint: int
) -> tuple[list[ThermalPacket], list[WeatherPacket]]:
    """Module-level availability gate delegating to ``stream.visible_packets(checkpoint)``."""
    return stream.visible_packets(checkpoint)


def _is_sentinel(val: Any) -> bool:
    if val is None or pd.isna(val):
        return False
    try:
        return float(val) == SENTINEL_VALUE
    except (TypeError, ValueError):
        return False


def _clean_thermal_row(row: Any) -> ThermalPacket:
    pid = str(row["packet_id"])
    sid = str(row["scenario_id"])
    src = str(row["source_id"])
    cid = str(row["cell_id"])
    rr, cc = cell_id_to_rc(cid)
    ev = int(row["event_step"])
    av = int(row["available_step"])
    unit = str(row["thermal_unit"]).strip().lower()
    qh = float(row["quality_hint"]) if not pd.isna(row["quality_hint"]) else 0.0
    raw_val = row["thermal_value"]

    flags: list[str] = []
    if av - ev >= LONG_DELAY_STEPS:
        flags.append("long_delay")
    if av < ev:
        flags.append("negative_latency")

    cleaned: float | None
    if pd.isna(raw_val):
        flags.append("missing")
        cleaned = None
    elif _is_sentinel(raw_val):
        flags.append("sentinel_-999")
        cleaned = None
    else:
        v = float(raw_val)
        if unit in ("pct", "percent", "%"):
            if v < 0.0 or v > 100.0:
                flags.append("out_of_range")
            cleaned = float(np.clip(v / 100.0, 0.0, 1.0)) if "out_of_range" not in flags else None
        elif unit in ("fraction", "frac", ""):
            if v < 0.0 or v > 1.0:
                flags.append("out_of_range")
            cleaned = float(np.clip(v, 0.0, 1.0)) if "out_of_range" not in flags else None
        else:
            flags.append(f"unknown_unit:{unit}")
            cleaned = None

    return ThermalPacket(
        packet_id=pid,
        scenario_id=sid,
        source_id=src,
        cell_id=cid,
        row=rr,
        col=cc,
        event_step=ev,
        available_step=av,
        thermal_value=cleaned,
        quality_hint=qh,
        raw_unit=unit,
        flags=tuple(flags),
    )


def _clean_weather_row(row: Any) -> WeatherPacket:
    pid = str(row["packet_id"])
    sid = str(row["scenario_id"])
    st = str(row["station_id"])
    ev = int(row["event_step"])
    av = int(row["available_step"])
    x_m = float(row["x_m"])
    y_m = float(row["y_m"])
    unit = str(row["speed_unit"]).strip().lower()

    flags: list[str] = []
    if av - ev >= LONG_DELAY_STEPS:
        flags.append("long_delay")
    if av < ev:
        flags.append("negative_latency")

    # Wind speed -> m/s
    ws_raw = row["wind_speed"]
    ws_mps: float | None
    if pd.isna(ws_raw) or _is_sentinel(ws_raw):
        flags.append("wind_speed_invalid")
        flags.append("sentinel_-999" if _is_sentinel(ws_raw) else "wind_speed_missing")
        ws_mps = None
    else:
        v = float(ws_raw)
        if unit in ("km/h", "kmh", "kph"):
            ws_mps = v * KMH_TO_MPS
        elif unit in ("m/s", "mps"):
            ws_mps = v
        else:
            flags.append(f"unknown_speed_unit:{unit}")
            ws_mps = None
        if ws_mps is not None and (ws_mps < 0.0 or ws_mps > 60.0):
            flags.append("wind_speed_invalid")
            flags.append("out_of_range_wind_speed")
            ws_mps = None

    # Wind direction (FROM deg in [0, 360))
    wd_raw = row["wind_from_deg"]
    wd_deg: float | None
    if pd.isna(wd_raw) or _is_sentinel(wd_raw):
        flags.append("wind_dir_invalid")
        flags.append("sentinel_-999" if _is_sentinel(wd_raw) else "wind_dir_missing")
        wd_deg = None
    else:
        d = float(wd_raw)
        if d < 0.0 or d >= 360.0:
            flags.append("wind_dir_invalid")
            flags.append("out_of_range_wind_dir")
            wd_deg = None
        else:
            wd_deg = d

    # Temperature C
    t_raw = row["temp_c"]
    temp_c: float | None
    if pd.isna(t_raw) or _is_sentinel(t_raw):
        flags.append("temp_invalid")
        temp_c = None
    else:
        tc = float(t_raw)
        if tc < -20.0 or tc > 65.0:
            flags.append("temp_invalid")
            flags.append("out_of_range_temp")
            temp_c = None
        else:
            temp_c = tc

    # Humidity -> fraction [0, 1]
    h_raw = row["humidity_pct"]
    hum: float | None
    if pd.isna(h_raw) or _is_sentinel(h_raw):
        flags.append("humidity_invalid")
        hum = None
    else:
        hv = float(h_raw)
        if hv < 0.0 or hv > 100.0:
            flags.append("humidity_invalid")
            flags.append("out_of_range_humidity")
            hum = None
        else:
            hum = hv / 100.0

    return WeatherPacket(
        packet_id=pid,
        scenario_id=sid,
        station_id=st,
        event_step=ev,
        available_step=av,
        x_m=x_m,
        y_m=y_m,
        wind_speed_mps=ws_mps,
        wind_from_deg=wd_deg,
        temp_c=temp_c,
        humidity_frac=hum,
        raw_speed_unit=unit,
        flags=tuple(sorted(set(flags))),
    )


def load_scenarios(raw_dir: str | Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(raw_dir) / "scenario_catalog.csv")


def load_checkpoints(
    raw_dir: str | Path = DEFAULT_RAW_DIR, scenario_id: str | None = None
) -> pd.DataFrame:
    df = pd.read_csv(Path(raw_dir) / "checkpoints.csv")
    if scenario_id is not None:
        df = df[df["scenario_id"] == scenario_id].reset_index(drop=True)
    return df


def load_sensor_sources(raw_dir: str | Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(raw_dir) / "sensor_sources.csv")


def load_resources(raw_dir: str | Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    df = pd.read_csv(Path(raw_dir) / "core_reference" / "resources.csv")
    rc = [cell_id_to_rc(c) for c in df["start_cell"]]
    df["start_row"] = [r for r, _ in rc]
    df["start_col"] = [c for _, c in rc]
    return df


def load_terrain(raw_dir: str | Path = DEFAULT_RAW_DIR) -> dict[str, Any]:
    """Load and clean ``core_reference/terrain.csv`` into ``[64, 64]`` arrays."""
    df = pd.read_csv(Path(raw_dir) / "core_reference" / "terrain.csv")
    n_raw = len(df)
    df = df.drop_duplicates(subset=["cell_id"], keep="first").copy()
    n_dups = n_raw - len(df)

    # Convert elevation ft -> m
    elev = df["elevation"].astype(float).to_numpy()
    is_ft = df["elevation_unit"].astype(str).str.strip().str.lower().to_numpy() == "ft"
    elev = np.where(is_ft, elev * FT_TO_M, elev)
    df["elevation_m"] = elev

    # Mask -999 sentinel in fuel_density and impute missing with land_cover median
    fd = df["fuel_density"].astype(float).replace(SENTINEL_VALUE, np.nan)
    n_fd_sentinel = int(df["fuel_density"].astype(float).eq(SENTINEL_VALUE).sum())
    df["fuel_density_clean"] = fd.fillna(
        df.groupby("land_cover")["fuel_density"].transform(
            lambda s: s.replace(SENTINEL_VALUE, np.nan).median()
        )
    ).fillna(0.0)

    fm = df["fuel_moisture"].astype(float)
    n_fm_null = int(fm.isna().sum())
    df["fuel_moisture_clean"] = fm.fillna(fm.median())

    elev_grid = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    fuel_grid = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    moist_grid = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    burnable_grid = np.ones((GRID_H, GRID_W), dtype=bool)
    land_cover_grid = np.empty((GRID_H, GRID_W), dtype=object)

    for rec in df.to_dict(orient="records"):
        r, c = cell_id_to_rc(rec["cell_id"])
        elev_grid[r, c] = float(rec["elevation_m"])
        fuel_grid[r, c] = float(np.clip(rec["fuel_density_clean"], 0.0, 1.0))
        moist_grid[r, c] = float(np.clip(rec["fuel_moisture_clean"], 0.01, 0.99))
        lc = str(rec["land_cover"]).strip().lower()
        land_cover_grid[r, c] = lc
        if lc == "rock" or fuel_grid[r, c] <= 0.0:
            burnable_grid[r, c] = False

    return {
        "elevation_m": elev_grid,
        "fuel_density": fuel_grid,
        "fuel_moisture": moist_grid,
        "burnable": burnable_grid,
        "land_cover": land_cover_grid,
        "quality": {
            "rows_raw": n_raw,
            "duplicates_removed": n_dups,
            "ft_rows_converted": int(is_ft.sum()),
            "fuel_density_sentinels": n_fd_sentinel,
            "fuel_moisture_imputed": n_fm_null,
        },
    }


def load_calibration_truth(
    raw_dir: str | Path = DEFAULT_RAW_DIR, scenario_id: str = "CAL01"
) -> dict[int, dict[str, np.ndarray]]:
    """Load labelled truth grids keyed by ``cutoff_step``."""
    df = pd.read_csv(Path(raw_dir) / "calibration_truth.csv")
    df = df[df["scenario_id"] == scenario_id]
    if df.empty:
        raise ValueError(f"No calibration truth found for scenario_id={scenario_id!r}")

    out: dict[int, dict[str, np.ndarray]] = {}
    cols = ("burning_now", "affected_now", "new_affected_3", "new_affected_6", "burnable")
    for cutoff, grp in df.groupby("cutoff_step"):
        grids = {k: np.zeros((GRID_H, GRID_W), dtype=np.float32) for k in cols}
        for rec in grp.to_dict(orient="records"):
            r, c = cell_id_to_rc(rec["cell_id"])
            for k in cols:
                grids[k][r, c] = float(rec[k])
        out[int(cutoff)] = grids
    return out


def load_thermal_packets(
    raw_dir: str | Path = DEFAULT_RAW_DIR, scenario_id: str | None = None
) -> tuple[list[ThermalPacket], int]:
    """Load, deduplicate, and flag thermal packets. Returns ``(packets, duplicates_removed)``."""
    df = pd.read_csv(Path(raw_dir) / "thermal_packets.csv")
    if scenario_id is not None:
        df = df[df["scenario_id"] == scenario_id]
    n_raw = len(df)
    df = df.drop_duplicates(subset=["packet_id"], keep="first")
    n_dups = n_raw - len(df)
    packets = [_clean_thermal_row(rec) for rec in df.to_dict(orient="records")]
    return packets, n_dups


def load_weather_packets(
    raw_dir: str | Path = DEFAULT_RAW_DIR, scenario_id: str | None = None
) -> tuple[list[WeatherPacket], int]:
    """Load, deduplicate, and flag weather packets. Returns ``(packets, duplicates_removed)``."""
    df = pd.read_csv(Path(raw_dir) / "weather_packets.csv")
    if scenario_id is not None:
        df = df[df["scenario_id"] == scenario_id]
    n_raw = len(df)
    df = df.drop_duplicates(subset=["packet_id"], keep="first")
    n_dups = n_raw - len(df)
    packets = [_clean_weather_row(rec) for rec in df.to_dict(orient="records")]
    return packets, n_dups


def load_packet_stream(scenario_id: str, raw_dir: str | Path = DEFAULT_RAW_DIR) -> PacketStream:
    """Load the full cleaned ``PacketStream`` for a scenario."""
    tp, t_dups = load_thermal_packets(raw_dir=raw_dir, scenario_id=scenario_id)
    wp, w_dups = load_weather_packets(raw_dir=raw_dir, scenario_id=scenario_id)
    return PacketStream(
        scenario_id=scenario_id,
        thermal=tuple(tp),
        weather=tuple(wp),
        duplicates_removed={"thermal": t_dups, "weather": w_dups},
    )
