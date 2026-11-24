"""实车电池工况画像测试(小型 CSV fixture)."""

from __future__ import annotations

import json

from v2g.data_battery import find_battery_csv, profile_vehicle_csv, write_profile_json


def _write_csv(tmp_path):
    path = tmp_path / "vin_test.csv"
    lines = [
        "terminaltime,soc,speed,totalodometer,chargestatus,totalvoltage,totalcurrent,minvoltagebattery,maxvoltagebattery,mintemperaturevalue,maxtemperaturevalue,batteryvoltage,probetemperatures",
        "0,50,30,100,3,350,50,3.6,3.7,20,25,3.6,25",
        "10,60,30,101,3,350,50,3.6,3.7,20,25,3.6,25",
        "20,50,30,102,3,350,50,3.6,3.7,20,25,3.6,25",
        "30,127,0,102,3,350,0,3.6,3.7,20,25,3.6,25",
        "40,40,0,102,255,0,-1000,-40,-40,-40,-40,0,-40",
        "50,45,0,102,1,350,-30,3.6,3.7,25,30,3.6,27",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_profile_counts_and_cycles(tmp_path) -> None:
    path = _write_csv(tmp_path)
    profile = profile_vehicle_csv(path, capacity_kwh=60.0)
    assert profile["rows"] == 6
    assert profile["valid_rows"] == 4
    assert profile["invalid_rows"] == 1
    assert profile["soc_anomalies"] == 1
    assert profile["soc_min"] == 45.0
    assert profile["soc_max"] == 60.0
    assert profile["odometer_km"] == 2.0
    assert profile["rainflow_cycles"] >= 1.0
    assert profile["dod_median"] is not None
    assert profile["dod_median"] > 0
    assert profile["equivalent_full_cycles"] > 0
    assert profile["temperature_max_c"] == 30.0


def test_find_and_write(tmp_path) -> None:
    path = _write_csv(tmp_path)
    assert find_battery_csv(tmp_path) == path
    profile = profile_vehicle_csv(path)
    out = write_profile_json(profile, tmp_path / "profile.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["rows"] == 6
    assert "dod_hist" in data
