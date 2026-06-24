#!/usr/bin/env bash
# ============================================================
# CART — 价值投资分析工具 一键运行脚本
#
# 用法:
#   ./run.sh AAPL           # 美股全量分析
#   ./run.sh AAPL pdf        # 导出 PDF
#   ./run.sh 600036          # A股分析
#   ./run.sh AAPL json       # JSON 输出
#   ./run.sh AAPL full       # Markdown 输出到终端
# ============================================================
set -euo pipefail

TICKER="${1:-}"
FORMAT="${2:-full}"
PYTHON=""

# Find the best available Python
for py in python3.14 python3.13 python3.12 python3.11 python3.10 python3.9 python3; do
    if command -v "$py" &>/dev/null; then
        PYTHON="$py"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "错误: 未找到 Python 3.9+，请安装后重试。"
    exit 1
fi

echo "使用 Python: $($PYTHON --version)"

cd "$(dirname "$0")"

case "$FORMAT" in
    pdf)
        echo "=== 生成 $TICKER PDF 报告 ==="
        $PYTHON -m src.cart --ticker "$TICKER" --pdf --output "${TICKER}_report.pdf"
        ;;
    json)
        echo "=== 生成 $TICKER JSON 报告 ==="
        $PYTHON -m src.cart --ticker "$TICKER" --report-type json --output "${TICKER}_report.json"
        ;;
    *)
        echo "=== 分析 $TICKER ==="
        $PYTHON -m src.cart --ticker "$TICKER"
        ;;
esac
