"""电价表测试."""

from __future__ import annotations

import numpy as np
import pytest

from v2g.tariff import Tariff, list_tariffs, load_tariff


def test_all_tariffs_are_24_points() -> None:
    names = list_tariffs()
    assert "gd_2026" in names
    for name in names:
        tariff = load_tariff(name)
        assert len(tariff.charge_price_24) == 24
        assert len(tariff.feedin_price_24) == 24
        assert tariff.charge_96.shape == (96,)
        assert tariff.feedin_96.shape == (96,)


def test_expansion_repeats_each_hour() -> None:
    tariff = load_tariff("flat")
    assert np.allclose(tariff.charge_96[:4], tariff.charge_price_24[0])
    assert np.allclose(tariff.charge_96[4:8], tariff.charge_price_24[1])


def test_charge_and_feedin_are_separate() -> None:
    tariff = load_tariff("gd_2026")
    assert tariff.feedin_96[8] < tariff.charge_96[8]
    assert tariff.feedin_96[10 * 4] > tariff.feedin_96[0]


def test_invalid_length_raises() -> None:
    with pytest.raises(ValueError):
        Tariff(
            name="bad",
            charge_price_24=tuple([0.5] * 23),
            feedin_price_24=tuple([0.3] * 24),
        )


def test_valley_mask() -> None:
    tariff = load_tariff("gd_2026")
    mask = tariff.is_valley()
    assert mask.shape == (96,)
    assert mask[0]
    assert not mask[40]
