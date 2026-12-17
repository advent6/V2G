"""数据路径发现, LFS 指针检测与 ModelScope 同步测试(离线)."""

from __future__ import annotations

import sys
import types
import zipfile
from pathlib import Path

import pandas as pd
import pytest

import v2g.data_paths as dp
from v2g.data_beijing import BeijingDataError, find_order_file, load_orders, load_stations
from v2g.data_elaad import ElaadDataError, load_elaad_sessions

LFS_TEXT = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:" + "0" * 64 + "\nsize 123456\n"
)

ENV_VARS = (
    "V2G_DATA_DIR",
    "V2G_BEIJING_DIR",
    "V2G_ELAAD_DIR",
    "V2G_ACN_FILE",
    "V2G_MODELSCOPE_DATASET",
    "V2G_MODELSCOPE_REVISION",
    "V2G_MODELSCOPE_STUDIO",
    "V2G_MODELSCOPE_BRANCH",
    "V2G_MODELSCOPE_TOKEN",
    "MODELSCOPE_API_TOKEN",
    "MODELSCOPE_STUDIO_ID",
    "SPACE_ID",
)


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(dp, "REPO_ROOT", root)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    return root


def _write_beijing(d: Path, lfs: bool = False) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for name in ("orders_2025-01_public.parquet", "stations_public.parquet"):
        if lfs:
            (d / name).write_text(LFS_TEXT)
        else:
            pd.DataFrame({"a": [1, 2, 3]}).to_parquet(d / name)


def test_is_lfs_pointer(tmp_path: Path) -> None:
    p = tmp_path / "x.csv"
    p.write_text(LFS_TEXT)
    assert dp.is_lfs_pointer(p)
    p.write_text("a;b\n1;2\n")
    assert not dp.is_lfs_pointer(p)
    assert not dp.is_lfs_pointer(tmp_path / "missing")


def test_beijing_default_missing(_isolated: Path) -> None:
    st = dp.diagnose_beijing_data()
    assert st.status == "missing"
    assert dp.resolve_beijing_dir() is None


def test_beijing_default_location(_isolated: Path) -> None:
    d = _isolated / "data" / "raw" / "other" / "beijing_public_charging"
    _write_beijing(d)
    assert dp.resolve_beijing_dir() == d


def test_beijing_nested_v2g_folder(_isolated: Path) -> None:
    d = _isolated / "V2G" / "data" / "raw" / "other" / "beijing_public_charging"
    _write_beijing(d)
    assert dp.resolve_beijing_dir() == d


def test_beijing_flat_data_dir(_isolated: Path) -> None:
    d = _isolated / "data" / "beijing_public_charging"
    _write_beijing(d)
    assert dp.resolve_beijing_dir() == d


def test_beijing_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "mount" / "bj"
    _write_beijing(d)
    monkeypatch.setenv("V2G_BEIJING_DIR", str(d))
    assert dp.resolve_beijing_dir() == d
    monkeypatch.setenv("V2G_BEIJING_DIR", str(tmp_path / "nowhere"))
    assert dp.diagnose_beijing_data().status == "missing"


def test_beijing_data_dir_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "mount" / "other" / "beijing_public_charging"
    _write_beijing(d)
    monkeypatch.setenv("V2G_DATA_DIR", str(tmp_path / "mount"))
    assert dp.resolve_beijing_dir() == d


def test_beijing_lfs_pointer(_isolated: Path) -> None:
    d = _isolated / "data" / "raw" / "other" / "beijing_public_charging"
    _write_beijing(d, lfs=True)
    st = dp.diagnose_beijing_data()
    assert st.status == "lfs_pointer"
    with pytest.raises(BeijingDataError, match="LFS"):
        find_order_file("2025-01-15", d)
    with pytest.raises(BeijingDataError, match="LFS"):
        load_stations(d)
    with pytest.raises(BeijingDataError, match="LFS"):
        load_orders(d / "orders_2025-01_public.parquet", date="2025-01-15")


def test_beijing_zip_only(_isolated: Path) -> None:
    other = _isolated / "data" / "raw" / "other"
    other.mkdir(parents=True)
    with zipfile.ZipFile(other / "beijing_public_charging.zip", "w") as zf:
        zf.writestr("a.txt", "x")
    assert dp.diagnose_beijing_data().status == "zip_only"


def test_elaad_default_and_nested(_isolated: Path) -> None:
    assert dp.diagnose_elaad_data().status == "missing"
    d = _isolated / "V2G" / "data" / "raw" / "elaad"
    d.mkdir(parents=True)
    (d / "e.csv").write_text("a;b\n1;2\n")
    assert dp.resolve_elaad_file() == d / "e.csv"


def test_elaad_env_file_and_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv = tmp_path / "m" / "e.csv"
    csv.parent.mkdir()
    csv.write_text("a;b\n1;2\n")
    monkeypatch.setenv("V2G_ELAAD_DIR", str(csv))
    assert dp.resolve_elaad_file() == csv
    monkeypatch.setenv("V2G_ELAAD_DIR", str(csv.parent))
    assert dp.resolve_elaad_file() == csv


def test_elaad_zip_autoextract(_isolated: Path) -> None:
    d = _isolated / "data" / "raw" / "elaad"
    d.mkdir(parents=True)
    with zipfile.ZipFile(d / "elaad_sessions.zip", "w") as zf:
        zf.writestr("sub/data.csv", "a;b\n1;2\n")
    path = dp.resolve_elaad_file()
    assert path is not None and path.name == "data.csv" and path.exists()


def test_elaad_lfs_pointer(_isolated: Path) -> None:
    d = _isolated / "data" / "raw" / "elaad"
    d.mkdir(parents=True)
    (d / "e.csv").write_text(LFS_TEXT)
    st = dp.diagnose_elaad_data()
    assert st.status == "lfs_pointer"
    with pytest.raises(ElaadDataError, match="LFS"):
        load_elaad_sessions(d / "e.csv")


def test_demo_fallback_and_raw_priority(_isolated: Path) -> None:
    demo_bj = _isolated / "data" / "demo" / "beijing_public_charging"
    demo_el = _isolated / "data" / "demo" / "elaad"
    _write_beijing(demo_bj)
    demo_el.mkdir(parents=True)
    (demo_el / "e.csv").write_text("a;b\n1;2\n")
    # 无 data/raw 时回退到 data/demo
    assert dp.resolve_beijing_dir() == demo_bj
    assert dp.resolve_elaad_file() == demo_el / "e.csv"
    # 同时存在 data/raw 时优先使用 data/raw
    raw_bj = _isolated / "data" / "raw" / "other" / "beijing_public_charging"
    raw_el = _isolated / "data" / "raw" / "elaad"
    _write_beijing(raw_bj)
    raw_el.mkdir(parents=True)
    (raw_el / "r.csv").write_text("a;b\n1;2\n")
    assert dp.resolve_beijing_dir() == raw_bj
    assert dp.resolve_elaad_file() == raw_el / "r.csv"


def test_acn_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert dp.resolve_acn_file() is None
    f = tmp_path / "acn.csv"
    f.write_text("a\n1\n")
    monkeypatch.setenv("V2G_ACN_FILE", str(f))
    assert dp.resolve_acn_file() == f


def test_sync_modelscope_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict = {}

    def fake_download(**kwargs):
        calls.update(kwargs)
        return kwargs["local_dir"]

    fake = types.ModuleType("modelscope")
    fake.snapshot_download = fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modelscope", fake)
    dest = dp.sync_modelscope_dataset("u/ds", target_dir=tmp_path / "out", revision="v1")
    assert dest == tmp_path / "out"
    assert calls["repo_type"] == "dataset"
    assert calls["repo_id"] == "u/ds"
    assert calls["revision"] == "v1"


def test_sync_requires_dataset_id_and_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="V2G_MODELSCOPE_DATASET"):
        dp.sync_modelscope_dataset()
    monkeypatch.setitem(sys.modules, "modelscope", None)  # 触发 ImportError
    with pytest.raises(RuntimeError, match="modelscope"):
        dp.sync_modelscope_dataset("u/ds", target_dir=tmp_path / "o")


def test_parse_lfs_pointer(tmp_path: Path) -> None:
    p = tmp_path / "ptr.parquet"
    p.write_text(LFS_TEXT)
    info = dp.parse_lfs_pointer(p)
    assert info is not None
    assert info["size"] == 123456
    assert info["oid"] == "0" * 64


def test_cache_data_dir_discovered(_isolated: Path) -> None:
    # 仓库内为 LFS 指针时, 缓存目录中的实体文件应被发现
    raw_el = _isolated / "data" / "raw" / "elaad"
    raw_el.mkdir(parents=True)
    (raw_el / "e.csv").write_text(LFS_TEXT)
    cache_el = dp.get_cache_data_dir() / "elaad"
    cache_el.mkdir(parents=True)
    (cache_el / "e.csv").write_text("start_datetime;end_datetime;total_energy\n")
    assert dp.resolve_elaad_file() == cache_el / "e.csv"

    raw_bj = _isolated / "data" / "raw" / "other" / "beijing_public_charging"
    _write_beijing(raw_bj, lfs=True)
    cache_bj = dp.get_cache_data_dir() / "beijing_public_charging"
    _write_beijing(cache_bj, lfs=False)
    assert dp.resolve_beijing_dir() == cache_bj


def test_detect_modelscope_studio(_isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert dp.detect_modelscope_studio() is None
    git_dir = _isolated / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text(
        '[remote "origin"]\n\turl = https://www.modelscope.cn/studios/u1/s1.git\n'
    )
    assert dp.detect_modelscope_studio() == "u1/s1"
    monkeypatch.setenv("V2G_MODELSCOPE_STUDIO", "u2/s2")
    assert dp.detect_modelscope_studio() == "u2/s2"


def test_materialize_lfs_prefers_demo_and_http_resolve(
    _isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"start_datetime;end_datetime;total_energy\n" + b"2023-01-01 08:00:00;2023-01-01 12:00:00;10\n" * 40
    ptr_text = (
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{'a' * 64}\nsize {len(payload)}\n"
    )
    raw_csv = _isolated / "data" / "raw" / "elaad" / "e.csv"
    demo_csv = _isolated / "data" / "demo" / "elaad" / "e.csv"
    raw_csv.parent.mkdir(parents=True)
    demo_csv.parent.mkdir(parents=True)
    raw_csv.write_text(ptr_text)
    demo_csv.write_text(ptr_text)

    st = dp.diagnose_elaad_data()
    assert st.status == "lfs_pointer"
    assert demo_csv in st.lfs_candidates and raw_csv in st.lfs_candidates

    seen_urls: list[str] = []

    class FakeResp:
        def __init__(self, body: bytes, status: int = 200) -> None:
            self._body = body
            self.status_code = status

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_content(self, chunk_size: int = 65536):
            yield self._body

    monkeypatch.setenv("V2G_MODELSCOPE_STUDIO", "owner/studio")

    # HTML 响应应被拒绝
    monkeypatch.setattr(dp.requests, "get", lambda url, **kw: FakeResp(b"<!DOCTYPE html><html></html>"))
    ok, _msg = dp.materialize_lfs_targets(list(st.lfs_candidates), dataset_kind="elaad")
    assert not ok
    assert dp.is_lfs_pointer(demo_csv)

    # 正确字节流应优先实体化 data/demo
    def fake_get(url, **kw):
        seen_urls.append(url)
        return FakeResp(payload)

    monkeypatch.setattr(dp.requests, "get", fake_get)
    ok, _msg = dp.materialize_lfs_targets(list(st.lfs_candidates), dataset_kind="elaad")
    assert ok
    assert seen_urls == ["https://www.modelscope.cn/studios/owner/studio/resolve/master/data/demo/elaad/e.csv"]
    assert dp.resolve_elaad_file() == demo_csv
    assert dp.is_lfs_pointer(raw_csv)


def test_download_elaad_overwrites_lfs_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import v2g.data_elaad as de

    elaad_dir = tmp_path / "elaad"
    elaad_dir.mkdir()
    ptr = elaad_dir / "202410DatasetEVOfficeParking_v0.csv"
    ptr.write_text(LFS_TEXT)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("202410DatasetEVOfficeParking_v0.csv", "start_datetime;end_datetime;total_energy\n")
    zip_bytes = buf.getvalue()

    class FakeResp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_content(self, chunk_size: int = 65536):
            yield zip_bytes

    monkeypatch.setattr(de.requests, "get", lambda *a, **kw: FakeResp())
    out = de.download_elaad(dest_dir=elaad_dir)
    assert out == ptr
    assert not dp.is_lfs_pointer(out)
    assert "start_datetime" in out.read_text()
