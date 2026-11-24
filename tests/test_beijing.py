"""北京公共充电数据加载器测试(离线 fixture)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from v2g.config import BatteryConfig
from v2g.data_beijing import (
    build_fleet_from_beijing,
    derive_price_profile,
    load_orders,
    station_session_counts,
)
from v2g.tariff import load_tariff


def _orders() -> pd.DataFrame:
    rows = [
        {
            "transaction_date": dt.date(2025, 1, 15),
            "equipment_classification": "交流设备",
            "rated_gun_power_kw": 7.0,
            "station_id": "ST1",
            "pile_id": "P1",
            "charge_start_time": pd.Timestamp("2025-01-15 09:00:00"),
            "charge_end_time": pd.Timestamp("2025-01-15 12:00:00"),
            "total_elec_kwh": 20.0,
            "total_elec_fee": 14.0,
            "total_service_fee": 6.0,
            "total_fee": 20.0,
        },
        {
            "transaction_date": dt.date(2025, 1, 15),
            "equipment_classification": "交流设备",
            "rated_gun_power_kw": 7.0,
            "station_id": "ST1",
            "pile_id": "P2",
            "charge_start_time": pd.Timestamp("2025-01-15 13:00:00"),
            "charge_end_time": pd.Timestamp("2025-01-15 17:00:00"),
            "total_elec_kwh": 26.0,
            "total_elec_fee": 18.0,
            "total_service_fee": 8.0,
            "total_fee": 26.0,
        },
        {
            "transaction_date": dt.date(2025, 1, 15),
            "equipment_classification": "直流设备",
            "rated_gun_power_kw": 120.0,
            "station_id": "ST1",
            "pile_id": "P3",
            "charge_start_time": pd.Timestamp("2025-01-15 14:00:00"),
            "charge_end_time": pd.Timestamp("2025-01-15 15:00:00"),
            "total_elec_kwh": 40.0,
            "total_elec_fee": 30.0,
            "total_service_fee": 10.0,
            "total_fee": 40.0,
        },
    ]
    df = pd.DataFrame(rows)
    df["duration_min"] = (
        df["charge_end_time"] - df["charge_start_time"]
    ).dt.total_seconds() / 60.0
    return df


def _station() -> pd.Series:
    return pd.Series(
        {
            "station_id": "ST1",
            "construction_site": "公共机构",
            "station_total_power_kw": 100.0,
            "charging_gun_num": 10.0,
            "ac_charging_gun_num": 8.0,
        }
    )


def test_derive_price_profile() -> None:
    tariff, info = derive_price_profile(_orders(), day_start_hour=8)
    assert len(tariff.charge_price_24) == 24
    assert len(tariff.feedin_price_24) == 24
    assert all(x > 0 for x in tariff.charge_price_24)
    assert info["rows_used"] == 3
    assert info["day_start_hour"] == 8


def test_build_fleet_ac_only_and_time_shift() -> None:
    tariff, _ = derive_price_profile(_orders(), day_start_hour=8)
    fleet = build_fleet_from_beijing(
        _orders(),
        _station(),
        tariff,
        date="2025-01-15",
        battery=BatteryConfig(),
        n_vehicles=10,
        seed=3,
        ac_only=True,
        day_start_hour=8,
    )
    assert len(fleet.vehicles) == 2  # 直流会话被排除
    assert fleet.n_evse == 10
    assert fleet.validate() == []
    arrivals = sorted(v.arrival_step for v in fleet.vehicles)
    assert arrivals == [4, 20]  # 09:00 / 13:00, 以 08:00 为 0
    assert all(v.e_req_declared_kwh >= v.e0_kwh - 1e-9 for v in fleet.vehicles)
    assert fleet.metadata["day_start_hour"] == 8


def test_include_dc_sessions() -> None:
    tariff, _ = derive_price_profile(_orders(), day_start_hour=8)
    fleet = build_fleet_from_beijing(
        _orders(),
        _station(),
        tariff,
        date="2025-01-15",
        battery=BatteryConfig(),
        n_vehicles=10,
        seed=3,
        ac_only=False,
    )
    assert len(fleet.vehicles) == 3
    assert fleet.validate() == []


def test_station_session_counts() -> None:
    stations = pd.DataFrame([_station()])
    counts = station_session_counts(_orders(), stations, ac_only=True, min_sessions=1)
    assert len(counts) == 1
    assert counts.iloc[0]["ac_sessions"] == 2


def test_load_orders_filters(tmp_path) -> None:
    orders = _orders()
    orders.to_parquet(tmp_path / "orders_2025-01_public.parquet", index=False)
    loaded = load_orders(
        tmp_path / "orders_2025-01_public.parquet",
        date="2025-01-15",
        station_id="ST1",
    )
    assert len(loaded) == 3
    loaded_other = load_orders(
        tmp_path / "orders_2025-01_public.parquet",
        date="2025-01-15",
        station_id="ST2",
    )
    assert loaded_other.empty
