#!/usr/bin/env bash
# 一键建环境 + 冒烟测试。可重复运行。
# 步骤：uv sync → import 检查 → pytest → Baostock 联网检查（失败只警告）。
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/4 建环境（uv sync）"
command -v uv >/dev/null || { echo "缺少 uv"; exit 1; }
uv sync --quiet
mkdir -p data/raw data/processed outputs scripts

echo "== 2/4 import 检查"
uv run python -c "import pandas, numpy, scipy, matplotlib, baostock, pyarrow, momentum; print('python', __import__('sys').version.split()[0], '| pandas', pandas.__version__)"

echo "== 3/4 pytest"
uv run pytest -q -m "not network"

echo "== 4/4 Baostock 联网检查（只拉 sh.600000 五天，不写文件）"
if uv run python - <<'EOF'
import sys
import baostock as bs
lg = bs.login()
if lg.error_code != "0":
    print("登录失败:", lg.error_msg); sys.exit(1)
rs = bs.query_history_k_data_plus("sh.600000", "date,code,close", start_date="2024-01-02", end_date="2024-01-08")
rows = []
while rs.error_code == "0" and rs.next():
    rows.append(rs.get_row_data())
bs.logout()
if rs.error_code != "0" or not rows:
    print("查询失败:", rs.error_msg); sys.exit(1)
print(f"ok，{len(rows)} 行，首行 {rows[0]}")
EOF
then
  echo "Baostock 可用"
else
  echo "警告：Baostock 联网检查失败（不影响本地环境）"
fi

echo "== 完成"
