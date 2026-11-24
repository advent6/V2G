"""ElaadNL 公开数据下载脚本的薄封装."""

from __future__ import annotations

import sys

from v2g.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["fetch-elaad", *sys.argv[1:]]))
