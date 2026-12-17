"""数据目录发现, Git LFS 指针检测与 ModelScope 数据集同步.

部署到 ModelScope 创空间等环境时, 数据可能出现在多种位置:
- 仓库内 `data/raw/` (默认)
- 整夹上传导致多嵌套一层 `V2G/data/raw/`
- 环境变量指定的挂载目录 (`V2G_DATA_DIR` 等)
- 通过 `modelscope` SDK 从数据集仓库同步的目录

本模块只负责"找到数据"与"解释为什么没找到", 不做数据清洗.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import requests

from .config import REPO_ROOT

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"

Status = Literal["ready", "missing", "lfs_pointer", "zip_only"]


@dataclass
class DataStatus:
    """数据发现结果."""

    status: Status
    path: Path | None
    searched: tuple[Path, ...]
    detail: str = ""
    lfs_candidates: tuple[Path, ...] = ()


def parse_lfs_pointer(path: str | Path) -> dict[str, str | int] | None:
    """解析 Git LFS 指针文件, 返回 {'oid': ..., 'size': int}; 非指针返回 None."""
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size > 1024:
            return None
        raw = p.read_bytes()
    except OSError:
        return None
    if not raw.startswith(LFS_POINTER_PREFIX):
        return None
    info: dict[str, str | int] = {}
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        if line.startswith("oid sha256:"):
            info["oid"] = line.split(":", 1)[1].strip()
        elif line.startswith("size "):
            try:
                info["size"] = int(line.split(" ", 1)[1].strip())
            except ValueError:
                pass
    return info


def is_lfs_pointer(path: str | Path) -> bool:
    """判断文件是否为未拉取实体的 Git LFS 指针文件."""
    return parse_lfs_pointer(path) is not None


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


def _dedup(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def get_cache_data_dir() -> Path:
    """可写缓存数据目录 (当仓库目录只读或用于存放拉取实体时)."""
    cache = os.environ.get("MODELSCOPE_CACHE", "").strip()
    base = Path(cache) if cache else Path.home() / ".cache" / "v2g_data"
    return base / "raw"


def get_modelscope_sync_dir() -> Path:
    """ModelScope 数据集同步的目标目录."""
    env = _env_path("V2G_DATA_DIR")
    if env is not None:
        return env
    return get_writable_data_dir() / "modelscope_dataset"


def get_data_roots() -> list[Path]:
    """按优先级返回去重后的候选数据根目录."""
    roots: list[Path] = []
    env = _env_path("V2G_DATA_DIR")
    if env is not None:
        roots.append(env)
        if (env / "raw").is_dir():
            roots.append(env / "raw")
    roots.append(REPO_ROOT / "data" / "raw")
    # 仓库自带的精简演示快照: 云端缺 data/raw 时自动回退
    roots.append(REPO_ROOT / "data" / "demo")
    roots.append(REPO_ROOT / "data")
    # 兼容网页整夹上传导致多嵌套一层 V2G/ 的情况
    roots.append(REPO_ROOT / "V2G" / "data" / "raw")
    roots.append(REPO_ROOT / "V2G" / "data" / "demo")
    roots.append(REPO_ROOT / "V2G" / "data")
    roots.append(REPO_ROOT)
    cwd_raw = Path.cwd() / "data" / "raw"
    roots.append(cwd_raw)
    cache_raw = get_cache_data_dir()
    if cache_raw.exists():
        roots.append(cache_raw)
    if os.environ.get("V2G_MODELSCOPE_DATASET", "").strip():
        sync_dir = get_modelscope_sync_dir()
        if sync_dir.exists():
            roots.append(sync_dir)
            if (sync_dir / "raw").is_dir():
                roots.append(sync_dir / "raw")
    return _dedup(roots)


def _is_special_root(root: Path) -> bool:
    """根目录来自环境变量, 缓存目录或同步目录时, 也检查其本身."""
    env = _env_path("V2G_DATA_DIR")
    if env is not None and (root == env or root == env / "raw"):
        return True
    if root == get_cache_data_dir():
        return True
    if os.environ.get("V2G_MODELSCOPE_DATASET", "").strip():
        sync_dir = get_modelscope_sync_dir()
        if root == sync_dir or root == sync_dir / "raw":
            return True
    return False


def get_writable_data_dir() -> Path:
    """返回第一个可创建且可写的数据目录, 用于下载与解压."""
    candidates: list[Path] = []
    env = _env_path("V2G_DATA_DIR")
    if env is not None:
        candidates.append(env)
    candidates.append(REPO_ROOT / "data" / "raw")
    candidates.append(get_cache_data_dir())
    for p in candidates:
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if os.access(p, os.W_OK):
            return p
    return candidates[-1]


# ----------------------------------------------------------------------
# 北京公共充电订单
# ----------------------------------------------------------------------
def _beijing_candidates(base_dir: str | Path | None) -> list[Path]:
    if base_dir is not None:
        return [Path(base_dir)]
    env = _env_path("V2G_BEIJING_DIR")
    if env is not None:
        return _dedup([env, env / "beijing_public_charging"])
    cands: list[Path] = []
    for root in get_data_roots():
        cands.append(root / "other" / "beijing_public_charging")
        cands.append(root / "beijing_public_charging")
        if _is_special_root(root):
            cands.append(root)
    return _dedup(cands)


def diagnose_beijing_data(base_dir: str | Path | None = None) -> DataStatus:
    """诊断北京数据目录是否可用."""
    candidates = _beijing_candidates(base_dir)
    lfs_dirs: list[Path] = []
    partial: Path | None = None
    for d in candidates:
        if not d.is_dir():
            continue
        orders = sorted(d.glob("orders_*_public.parquet"))
        if not orders:
            continue
        real_orders = [p for p in orders if not is_lfs_pointer(p)]
        stations = d / "stations_public.parquet"
        if real_orders and stations.exists() and not is_lfs_pointer(stations):
            return DataStatus("ready", d, tuple(candidates))
        if len(real_orders) < len(orders) or (stations.exists() and is_lfs_pointer(stations)):
            lfs_dirs.append(d)
        elif not stations.exists():
            partial = partial or d
    if lfs_dirs:
        return DataStatus(
            "lfs_pointer",
            lfs_dirs[0],
            tuple(candidates),
            "检测到 Git LFS 指针文件, 未拉取实体 parquet 数据",
            lfs_candidates=tuple(lfs_dirs),
        )
    if partial is not None:
        return DataStatus(
            "missing", partial, tuple(candidates), f"目录 {partial} 缺少 stations_public.parquet"
        )
    for root in get_data_roots():
        for z in (
            root / "other" / "beijing_public_charging.zip",
            root / "beijing_public_charging.zip",
        ):
            if z.is_file() and not is_lfs_pointer(z):
                return DataStatus(
                    "zip_only", z, tuple(candidates), "仅检测到压缩包 beijing_public_charging.zip, 尚未解压"
                )
    return DataStatus(
        "missing",
        None,
        tuple(candidates),
        "未找到包含 orders_*_public.parquet 与 stations_public.parquet 的目录",
    )


def resolve_beijing_dir(base_dir: str | Path | None = None) -> Path | None:
    st = diagnose_beijing_data(base_dir)
    return st.path if st.status == "ready" else None


# ----------------------------------------------------------------------
# ElaadNL
# ----------------------------------------------------------------------
def _extract_zip_csv(zip_path: Path, target_dir: Path) -> Path | None:
    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.infolist() if m.filename.lower().endswith(".csv")]
            if not members:
                return None
            member = members[0]
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / Path(member.filename).name
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
            return target
    except (zipfile.BadZipFile, OSError):
        return None


def diagnose_elaad_data(
    base_dir: str | Path | None = None, *, auto_extract_zip: bool = True
) -> DataStatus:
    """诊断 ElaadNL CSV 是否可用, 必要时自动解压 zip."""
    explicit = Path(base_dir) if base_dir is not None else _env_path("V2G_ELAAD_DIR")
    cands: list[Path] = []
    if explicit is not None:
        if explicit.is_file():
            if is_lfs_pointer(explicit):
                return DataStatus(
                    "lfs_pointer",
                    explicit,
                    (explicit,),
                    "检测到 Git LFS 指针文件",
                    lfs_candidates=(explicit,),
                )
            return DataStatus("ready", explicit, (explicit,))
        cands = [explicit] if base_dir is not None else _dedup([explicit, explicit / "elaad"])
    else:
        for root in get_data_roots():
            cands.append(root / "elaad")
            if _is_special_root(root):
                cands.append(root)
        cands = _dedup(cands)

    lfs_paths: list[Path] = []
    for d in cands:
        if not d.is_dir():
            continue
        for csv in sorted(d.glob("*.csv")):
            if is_lfs_pointer(csv):
                lfs_paths.append(csv)
            elif csv.stat().st_size > 0:
                return DataStatus("ready", csv, tuple(cands))
        for z in sorted(d.glob("*.zip")):
            if is_lfs_pointer(z):
                lfs_paths.append(z)
                continue
            if not auto_extract_zip:
                continue
            extracted = _extract_zip_csv(z, d)
            if extracted is None:
                extracted = _extract_zip_csv(z, get_writable_data_dir() / "elaad")
            if extracted is not None:
                return DataStatus("ready", extracted, tuple(cands))
    if lfs_paths:
        return DataStatus(
            "lfs_pointer",
            lfs_paths[0],
            tuple(cands),
            "检测到 Git LFS 指针文件, 未拉取实体数据",
            lfs_candidates=tuple(lfs_paths),
        )
    return DataStatus("missing", None, tuple(cands), "未找到 ElaadNL CSV")


def resolve_elaad_file(base_dir: str | Path | None = None) -> Path | None:
    st = diagnose_elaad_data(base_dir)
    return st.path if st.status == "ready" else None


# ----------------------------------------------------------------------
# ACN
# ----------------------------------------------------------------------
def resolve_acn_file() -> Path | None:
    env = _env_path("V2G_ACN_FILE")
    if env is not None:
        if env.is_file() and not is_lfs_pointer(env):
            return env
        if env.is_dir():
            for c in sorted(env.glob("*.csv")):
                if not is_lfs_pointer(c):
                    return c
        return None
    for root in get_data_roots():
        for c in (root / "acn_sessions.csv", root / "acn" / "acn_sessions.csv"):
            if c.is_file() and not is_lfs_pointer(c):
                return c
        acn_dir = root / "acn"
        if acn_dir.is_dir():
            for c in sorted(acn_dir.glob("*.csv")):
                if not is_lfs_pointer(c):
                    return c
    return None


# ----------------------------------------------------------------------
# ModelScope 数据集同步
# ----------------------------------------------------------------------
def sync_modelscope_dataset(
    dataset_id: str | None = None,
    *,
    target_dir: Path | None = None,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """从 ModelScope 数据集仓库同步到本地目录, 返回目标目录."""
    dataset_id = dataset_id or os.environ.get("V2G_MODELSCOPE_DATASET", "").strip()
    if not dataset_id:
        raise RuntimeError("未配置 ModelScope 数据集; 请设置环境变量 V2G_MODELSCOPE_DATASET")
    revision = revision or os.environ.get("V2G_MODELSCOPE_REVISION", "").strip() or None
    token = (
        token
        or os.environ.get("V2G_MODELSCOPE_TOKEN", "").strip()
        or os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
        or None
    )
    dest = Path(target_dir) if target_dir is not None else get_modelscope_sync_dir()
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from modelscope import snapshot_download
    except ImportError as exc:
        raise RuntimeError("未安装 modelscope 依赖; 请在运行环境安装 modelscope 后重试") from exc
    if token:
        try:
            from modelscope.hub.api import HubApi

            HubApi().login(token)
        except ImportError as exc:
            raise RuntimeError("未安装 modelscope 依赖; 请在运行环境安装 modelscope 后重试") from exc
    kwargs: dict = {"repo_id": dataset_id, "repo_type": "dataset", "local_dir": str(dest)}
    if revision:
        kwargs["revision"] = revision
    snapshot_download(**kwargs)
    return dest


# ----------------------------------------------------------------------
# Git LFS 指针自动实体化 (git lfs pull / ModelScope 创空间直链)
# ----------------------------------------------------------------------
_STUDIO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_STUDIO_URL_RE = re.compile(r"modelscope\.cn/studios/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?(?:[\s/\"']|$)")


def detect_modelscope_studio() -> str | None:
    """从环境变量或 .git/config 检测 ModelScope 创空间标识 owner/studio."""
    for name in ("V2G_MODELSCOPE_STUDIO", "MODELSCOPE_STUDIO_ID", "SPACE_ID"):
        val = os.environ.get(name, "").strip().strip("/")
        if _STUDIO_SLUG_RE.match(val):
            return val
    git_cfg = REPO_ROOT / ".git" / "config"
    if git_cfg.is_file():
        try:
            text = git_cfg.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        m = _STUDIO_URL_RE.search(text)
        if m:
            return m.group(1)
    return None


def _is_under_demo(path: Path) -> bool:
    parts = path.parts
    for i in range(len(parts) - 1):
        if parts[i] == "data" and parts[i + 1] == "demo":
            return True
    return False


def _collect_lfs_files(target: Path, dataset_kind: Literal["beijing", "elaad"]) -> list[Path]:
    if target.is_file():
        return [target] if is_lfs_pointer(target) else []
    if not target.is_dir():
        return []
    if dataset_kind == "beijing":
        files = sorted(target.glob("orders_*_public.parquet"))
        st_file = target / "stations_public.parquet"
        if st_file.exists():
            files.append(st_file)
        return [p for p in files if is_lfs_pointer(p)]
    return [p for p in sorted(target.glob("*.csv")) if is_lfs_pointer(p)]


def _rel_to_repo(path: Path) -> str | None:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return None


def _download_studio_resolve(
    studio: str,
    branch: str,
    rel_posix: str,
    pointer_path: Path,
    *,
    dataset_kind: Literal["beijing", "elaad"],
    timeout: float,
) -> tuple[bool, str]:
    info = parse_lfs_pointer(pointer_path) or {}
    expected_size = info.get("size")
    url = f"https://www.modelscope.cn/studios/{studio}/resolve/{branch}/{rel_posix}"
    headers: dict[str, str] = {}
    token = (
        os.environ.get("V2G_MODELSCOPE_TOKEN", "").strip()
        or os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
    )
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # 优先原地替换; 若原目录只读则写入可写缓存目录
    dest = pointer_path
    use_cache = not os.access(pointer_path.parent, os.W_OK)
    if use_cache:
        subdir = "beijing_public_charging" if dataset_kind == "beijing" else "elaad"
        cache_target_dir = get_cache_data_dir() / subdir
        cache_target_dir.mkdir(parents=True, exist_ok=True)
        dest = cache_target_dir / pointer_path.name
    tmp = dest.with_suffix(dest.suffix + ".lfs_tmp")

    try:
        req_timeout = (min(5.0, timeout), timeout)
        with requests.get(url, headers=headers, stream=True, timeout=req_timeout) as resp:
            if resp.status_code >= 400:
                return False, f"HTTP {resp.status_code} ({url})"
            written = 0
            head = b""
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if not chunk:
                        continue
                    if len(head) < 128:
                        head += chunk[: 128 - len(head)]
                    f.write(chunk)
                    written += len(chunk)
    except (requests.RequestException, OSError) as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False, f"直链下载失败: {exc}"

    head_low = head.lstrip().lower()
    if (
        head.startswith(LFS_POINTER_PREFIX)
        or head_low.startswith(b"<!doctype")
        or head_low.startswith(b"<html")
    ):
        tmp.unlink(missing_ok=True)
        return False, f"直链返回非实体内容 ({url})"
    if isinstance(expected_size, int) and expected_size > 0:
        if written != expected_size:
            tmp.unlink(missing_ok=True)
            return False, f"下载字节数不匹配 ({written} != {expected_size})"
    elif written <= 1024:
        tmp.unlink(missing_ok=True)
        return False, f"下载文件过小 ({written} B)"

    try:
        tmp.replace(dest)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        return False, f"写入目标文件失败: {exc}"

    # 若写入缓存目录, 把同目录已有的非指针伴随文件 (如 stations_public.parquet) 一并复制
    if use_cache and dataset_kind == "beijing":
        st_src = pointer_path.parent / "stations_public.parquet"
        st_dst = dest.parent / "stations_public.parquet"
        if st_src.is_file() and not is_lfs_pointer(st_src) and not st_dst.exists():
            try:
                shutil.copy2(st_src, st_dst)
            except OSError:
                pass
    return True, "ok"


def materialize_lfs_targets(
    targets: list[Path],
    *,
    dataset_kind: Literal["beijing", "elaad"],
    timeout: float = 20.0,
) -> tuple[bool, str]:
    """尝试将 Git LFS 指针拉取为实体文件, 优先处理体积更小的 data/demo."""
    if not targets:
        return False, "未提供待拉取的 LFS 路径"
    ordered = sorted(targets, key=lambda p: (0 if _is_under_demo(p) else 1))
    chosen = ordered[0]
    lfs_files = _collect_lfs_files(chosen, dataset_kind)
    if not lfs_files:
        return True, "无需拉取"

    reasons: list[str] = []
    rel_map = {p: _rel_to_repo(p) for p in lfs_files}
    valid_rels = [r for r in rel_map.values() if r is not None]

    # 途径 1: git lfs pull
    if (REPO_ROOT / ".git").exists() and shutil.which("git") and valid_rels:
        include_arg = ",".join(valid_rels)
        try:
            proc = subprocess.run(
                ["git", "lfs", "pull", f"--include={include_arg}"],
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if all(not is_lfs_pointer(p) and p.stat().st_size > 0 for p in lfs_files):
                return True, "已通过 git lfs pull 拉取实体文件"
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            reasons.append(f"git lfs pull 未生效: {err_tail[-1] if err_tail else f'code={proc.returncode}'}")
        except (subprocess.SubprocessError, OSError) as exc:
            reasons.append(f"git lfs pull 异常: {exc}")
    else:
        reasons.append("容器无 .git 或 git 命令, 跳过 git lfs pull")

    # 途径 2: ModelScope 创空间直链 resolve
    studio = detect_modelscope_studio()
    if studio:
        branch = os.environ.get("V2G_MODELSCOPE_BRANCH", "").strip() or "master"
        all_ok = True
        for p in lfs_files:
            if not is_lfs_pointer(p):
                continue
            rel = rel_map.get(p)
            if rel is None:
                all_ok = False
                reasons.append(f"{p} 不在仓库目录下")
                continue
            ok, msg = _download_studio_resolve(
                studio, branch, rel, p, dataset_kind=dataset_kind, timeout=timeout
            )
            if not ok:
                all_ok = False
                reasons.append(msg)
        if all_ok:
            return True, f"已从 ModelScope 创空间 ({studio}) 拉取实体文件"
    else:
        reasons.append("未检测到创空间标识 (可设置环境变量 V2G_MODELSCOPE_STUDIO=用户名/创空间名)")

    return False, "; ".join(reasons)
