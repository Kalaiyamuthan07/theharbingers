"""Phase 1 tests: Blackout loaders, unit normalization, flagging, and no-leakage gate."""

from __future__ import annotations

import pandas as pd
import pytest

from prometheus.blackout.packets import (
    DEFAULT_RAW_DIR,
    PacketStream,
    ThermalPacket,
    WeatherPacket,
    cell_id_to_rc,
    load_calibration_truth,
    load_checkpoints,
    load_packet_stream,
    load_resources,
    load_terrain,
    rc_to_cell_id,
    visible_packets,
)

_HAS_RAW_DATA = (
    (DEFAULT_RAW_DIR / "core_reference" / "terrain.csv").exists()
    and (DEFAULT_RAW_DIR / "core_reference" / "resources.csv").exists()
    and (DEFAULT_RAW_DIR / "thermal_packets.csv").exists()
)


def test_cell_id_matches_terrain_coordinates() -> None:
    assert cell_id_to_rc("C0000") == (0, 0)
    assert cell_id_to_rc("C0063") == (0, 63)
    assert cell_id_to_rc("C2015") == (31, 31)
    assert rc_to_cell_id(31, 31) == "C2015"
    assert cell_id_to_rc("C4095") == (63, 63)

    if not _HAS_RAW_DATA:
        pytest.skip("Organiser data/01_raw/ not present")
    df = pd.read_csv(DEFAULT_RAW_DIR / "core_reference" / "terrain.csv").drop_duplicates("cell_id")
    sample = df.head(50)
    for rec in sample.to_dict(orient="records"):
        r, c = cell_id_to_rc(rec["cell_id"])
        assert int(rec["x_m"]) == c * 100
        assert int(rec["y_m"]) == r * 100


@pytest.mark.skipif(not _HAS_RAW_DATA, reason="Organiser data/01_raw/ not present")
def test_terrain_loader_cleans_and_converts_units() -> None:
    terr = load_terrain(DEFAULT_RAW_DIR)
    assert terr["elevation_m"].shape == (64, 64)
    assert terr["fuel_density"].shape == (64, 64)
    assert terr["burnable"].shape == (64, 64)
    assert terr["quality"]["duplicates_removed"] == 90
    assert terr["quality"]["ft_rows_converted"] > 0
    assert float(terr["elevation_m"].max()) < 3000.0  # ft converted to m
    assert float(terr["fuel_density"].min()) >= 0.0  # -999 sentinel cleaned


@pytest.mark.skipif(not _HAS_RAW_DATA, reason="Organiser data/01_raw/ not present")
def test_resources_and_checkpoints_and_truth() -> None:
    res = load_resources(DEFAULT_RAW_DIR)
    assert len(res) == 6
    assert list(res["unit_id"]) == ["U1", "U2", "U3", "U4", "U5", "U6"]

    ck = load_checkpoints(DEFAULT_RAW_DIR, "CAL01")
    assert list(ck["cutoff_step"]) == [18, 30, 42, 54, 66]

    truth = load_calibration_truth(DEFAULT_RAW_DIR, "CAL01")
    assert set(truth.keys()) == {18, 30, 42, 54, 66}
    assert truth[18]["burning_now"].sum() == pytest.approx(94.0)


@pytest.mark.skipif(not _HAS_RAW_DATA, reason="Organiser data/01_raw/ not present")
def test_visible_packets_blocks_future_leakage() -> None:
    stream = load_packet_stream("CAL01", DEFAULT_RAW_DIR)
    assert stream.duplicates_removed["thermal"] > 0
    assert stream.duplicates_removed["weather"] > 0

    cutoff = 30
    base_t, base_w = visible_packets(stream, cutoff)
    assert all(p.available_step <= cutoff for p in base_t)
    assert all(p.available_step <= cutoff for p in base_w)

    # Inject fake future packets with event_step <= cutoff BUT available_step > cutoff
    fake_t = ThermalPacket(
        packet_id="FAKE-FUTURE-T1",
        scenario_id="CAL01",
        source_id="SAT_A",
        cell_id="C0001",
        row=0,
        col=1,
        event_step=10,
        available_step=cutoff + 1,
        thermal_value=0.99,
        quality_hint=1.0,
        raw_unit="fraction",
        flags=(),
    )
    fake_w = WeatherPacket(
        packet_id="FAKE-FUTURE-W1",
        scenario_id="CAL01",
        station_id="S01",
        event_step=10,
        available_step=cutoff + 5,
        x_m=100.0,
        y_m=100.0,
        wind_speed_mps=20.0,
        wind_from_deg=180.0,
        temp_c=40.0,
        humidity_frac=0.1,
        raw_speed_unit="m/s",
        flags=(),
    )
    augmented = PacketStream(
        scenario_id=stream.scenario_id,
        thermal=stream.thermal + (fake_t,),
        weather=stream.weather + (fake_w,),
        duplicates_removed=stream.duplicates_removed,
    )
    aug_t, aug_w = visible_packets(augmented, cutoff)
    assert aug_t == base_t
    assert aug_w == base_w

    # Confirm the fake packets ARE visible once checkpoint reaches their available_step
    later_t, later_w = visible_packets(augmented, cutoff + 5)
    assert any(p.packet_id == "FAKE-FUTURE-T1" for p in later_t)
    assert any(p.packet_id == "FAKE-FUTURE-W1" for p in later_w)


@pytest.mark.skipif(not _HAS_RAW_DATA, reason="Organiser data/01_raw/ not present")
def test_flagged_sentinels_are_kept_not_silently_dropped() -> None:
    stream = load_packet_stream("CAL01", DEFAULT_RAW_DIR)
    sentinels = [p for p in stream.thermal if "sentinel_-999" in p.flags]
    out_of_range = [p for p in stream.thermal if "out_of_range" in p.flags]
    assert len(sentinels) > 0
    assert len(out_of_range) > 0
    assert all(p.thermal_value is None and not p.is_valid_value for p in sentinels)
    assert all(p.thermal_value is None and not p.is_valid_value for p in out_of_range)
