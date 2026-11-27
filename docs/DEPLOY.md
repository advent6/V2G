# 部署说明

## 1. 本地运行

```bash
cd /root/projects/V2G
source .venv/bin/activate
streamlit run app.py
```

默认地址 `http://localhost:8501`. 离线演示使用合成车队, 不需要网络.

## 1.1 Streamlit Community Cloud

- 仓库根目录必须包含 `requirements.txt`, 云端优先走 pip; 否则会因 `pyproject.toml` 误用 Poetry 并安装根包失败.
- `app.py` 已用 `sys.path` 指向 `src`, 不需要在云端安装 `v2g-fleet`.
- 云端默认只能跑合成车队; `data/raw` 被 `.gitignore`, 不会随仓库上传. 需要真实数据时用云服务器方案.
- 免费资源有限, 30 辆 MILP 可能较慢; 建议演示时选较小车队或预计算.
- Cloud 可能默认 Python 3.14; 若报 `AttributeError: 'NoneType' object has no attribute '__dict__'` 或 `KeyError: 'v2g.xxx'`, 优先在 Advanced settings 选择 Python 3.12 重新部署. 代码中的 dataclass 模块已去掉 `from __future__ import annotations` 作为兼容, 但 Python 3.12 更稳.

## 2. 云服务器

推荐配置: 2 vCPU / 4 GB 内存, 轻量云服务器约 200-300 元/年.

- 2C4G: 实测 20-30 辆在线求解较稳妥; 60 辆仅建议离线/precomputed.
- 2C2G: 只建议预计算/<=20 辆, 单 worker, 关闭多余缓存.
- 安装系统依赖: `apt install -y libgomp1 nginx`.
- 验证 HiGHS: `.venv/bin/python -c "import highspy; print(highspy.__version__)"`.

### 2.1 systemd

`/etc/systemd/system/v2g.service`:

```ini
[Unit]
Description=V2G Streamlit
After=network.target

[Service]
User=v2g
WorkingDirectory=/opt/v2g
Environment="ACN_TOKEN="
ExecStart=/opt/v2g/.venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
Restart=always
MemoryMax=3500M

[Install]
WantedBy=multi-user.target
```

### 2.2 Nginx 反向代理

```nginx
server {
    listen 80;
    server_name example.com;
    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 300s;
    }
}
```

生产环境请配置 HTTPS(Let's Encrypt)与 Basic Auth; 不要把 8501 直接暴露到公网.

### 2.3 Streamlit 配置

参考 `deploy/streamlit-config.toml`:

```toml
[server]
headless = true
address = "127.0.0.1"
port = 8501
enableCORS = true
enableXsrfProtection = true
maxUploadSize = 20
maxMessageSize = 50

[browser]
gatherUsageStats = false

[theme]
base = "light"
primaryColor = "#0f766e"
```

复制到项目 `.streamlit/config.toml` 后重启.

## 3. 大陆网络与备案

- 大陆节点绑定域名并提供 80/443 服务通常需要 ICP 备案, 周期约 7-25 天.
- 未备案可选香港/新加坡节点, 或只通过 SSH 隧道演示.
- 仅用 IP + 非标准端口也可能被拦截; 演示前先确认.

## 4. 安全

- 仅监听 `127.0.0.1`, 由 Nginx 反代.
- 开启 CORS/XSRF; 关闭错误详情; 限制上传大小.
- `ACN_TOKEN` 只放环境变量或 secrets, 不写入仓库.
- 公网演示建议 Basic Auth 或 OIDC; 不需要多用户时不要引入复杂登录.
- 定期更新依赖; 不在服务器保存原始 ACN/ElaadNL 数据.

## 5. 预算

| 项目 | 预算 | 说明 |
|---|---:|---|
| 软件/数据库 | 0 元 | Pyomo, HiGHS, Streamlit, Plotly, SQLite/Parquet 全开源 |
| 云服务器 | 200-300 元/年 | 2C4G 轻量, 覆盖演示与轻量求解 |
| 域名/备份/应急 | 200-300 元 | 与服务器合计不超过 500 元 |
| 合计 | <=500 元 | 商业数据授权另列, 不含在内 |

离线实验建议在本机或按量抢占式 8 vCPU 上跑, 不占用 Web 服务器.

## 6. 复现检查

```bash
pytest -q
python -m v2g.cli verify
python -m v2g.cli demo --vehicles 30 --days 1
python -m v2g.cli experiments --config config/experiments/demo.toml
```

结果写入 `results/`, 不进入 git. 交付时附带配置, 种子, 求解器版本与数据快照说明.
