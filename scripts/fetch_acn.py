"""ACN-Data 拉取脚本的薄封装. 需要 ACN_TOKEN."""

from __future__ import annotations

import sys

from v2g.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["fetch-acn", *sys.argv[1:]]))
