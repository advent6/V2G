"""真实数据加载器测试(离线 fixture, 不访问网络)."""

from __future__ import annotations

import pandas as pd
import pytest

from v2g.config import BatteryConfig
from v2g.data_acn import (
    AcnDataError,
    _extract_sessions,
    build_fleet_from_acn,
    clean_acn_sessions,
    fetch_acn_sessions,
)
from v2g.data_elaad import build_fleet_from_elaad, load_elaad_sessions
from v2g.tariff import load_tariff


def test_acn_clean_and_build() -> None:
    raw = pd.DataFrame(
        [
            {
                "sessionID": "s1",
                "siteID": "caltech",
                "userID": "u1",
                "connectionTime": "Mon, 01 Jul 2019 16:00:00 GMT",
                "disconnectTime": "Mon, 01 Jul 2019 23:00:00 GMT",
                "kWhDelivered": 20.0,
                "timezone": "America/Los_Angeles",
                "userInputs": [
                    {
                        "kWhRequested": 22.0,
                        "requestedDeparture": "Mon, 01 Jul 2019 22:30:00 GMT",
                        "modifiedAt": "Mon, 01 Jul 2019 16:05:00 GMT",
                    }
                ],
            }
        ]
    )
    clean = clean_acn_sessions(raw, site="caltech")
    assert len(clean) == 1
    assert clean.iloc[0]["claimed"]
    assert clean.iloc[0]["arrival"].hour == 9  # 16:00 UTC -> 09:00 PDT
    fleet = build_fleet_from_acn(
        clean,
        load_tariff("gd_2026"),
        battery=BatteryConfig(),
        n_vehicles=1,
        n_evse=1,
        date="2019-07-01",
    )
    assert len(fleet.vehicles) == 1
    assert fleet.vehicles[0].source == "acn"
    assert fleet.vehicles[0].e_req_declared_kwh >= fleet.vehicles[0].e0_kwh
    assert fleet.validate() == []


def test_acn_requires_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ACN_TOKEN", raising=False)
    with pytest.raises(AcnDataError):
        fetch_acn_sessions("caltech", max_pages=1)


def test_elaad_load_and_build(tmp_path) -> None:
    csv = tmp_path / "elaad.csv"
    pd.DataFrame(
        [
            {
                "EV_id_x": "EV1",
                "start_datetime": "2023-03-01 08:00:00",
                "end_datetime": "2023-03-01 17:00:00",
                "total_energy": 20.0,
                "evse_uid": "E1",
                "capacity_kwh": 60.0,
            }
        ]
    ).to_csv(csv, index=False, sep=";")
    sessions = load_elaad_sessions(csv)
    assert len(sessions) == 1
    assert sessions.iloc[0]["local_date"] == "2023-03-01"
    fleet = build_fleet_from_elaad(
        sessions,
        load_tariff("gd_2026"),
        battery=BatteryConfig(),
        n_vehicles=1,
        n_evse=1,
        date="2023-03-01",
    )
    assert len(fleet.vehicles) == 1
    assert fleet.vehicles[0].source == "elaad"
    assert fleet.vehicles[0].e_req_declared_kwh >= fleet.vehicles[0].e0_kwh
    assert fleet.validate() == []


def test_acn_extract_items() -> None:
    assert _extract_sessions({"_items": [{"sessionID": "s1"}]}) == [{"sessionID": "s1"}]
    assert _extract_sessions({"_embedded": {"sessions": [{"sessionID": "s2"}]}}) == [
        {"sessionID": "s2"}
    ]


def test_acn_pagination_uses_items_and_urljoin(monkeypatch: pytest.MonkeyPatch) -> None:
    import v2g.data_acn as mod

    calls: list[tuple[str, dict | None]] = []

    class FakeResponse:
        def __init__(self, payload: dict) -> None:
            self.payload = payload
            self.status_code = 200

        def json(self) -> dict:
            return self.payload

    class FakeSession:
        def __init__(self) -> None:
            self.auth = None
            self.headers: dict = {}

        def get(self, url, params=None, timeout=None):
            calls.append((url, params))
            if len(calls) == 1:
                return FakeResponse(
                    {
                        "_items": [{"sessionID": "1"}],
                        "_links": {"next": {"href": "/sessions/caltech?page=2"}},
                    }
                )
            return FakeResponse({"_items": [{"sessionID": "2"}]})

    monkeypatch.setattr(mod.requests, "Session", lambda: FakeSession())
    monkeypatch.setattr(mod.time, "sleep", lambda _x: None)
    df = mod.fetch_acn_sessions(token="x", max_pages=5)
    assert len(df) == 2
    assert calls[1][0].startswith(
        "https://ev.caltech.edu/api/v1/sessions/caltech?page=2"
    )
