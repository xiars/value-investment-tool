#!/usr/bin/env python3
"""
Company Analysis & Investment Research Tool (CART)

CLI entry point for analyzing stocks using fundamental analysis and valuation models.

Usage:
    python -m src.cart --ticker AAPL
    python -m src.cart --ticker 600036            # A股（自动识别）
    python -m src.cart --ticker AAPL --pdf         # 导出PDF
    python -m src.cart --ticker AAPL -o report.pdf # 按扩展名自动选格式
    python -m src.cart --ticker AAPL --wacc 0.10 --growth 0.06
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .data_fetcher import (
    fetch_business_description,
    fetch_financial_statements,
    fetch_market_data,
    fetch_peer_market_data,
    is_cn_ticker,
)
from .quality_check import analyze_company_quality
from .reporter import generate_report, to_json, to_markdown, to_pdf
from .valuation import analyze_valuation

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="cart",
        description="价值投资分析工具 (CART) — 支持 A股/美股 自动识别",
        epilog=(
            "示例:\n"
            "  python -m src.cart --ticker AAPL               # 美股分析\n"
            "  python -m src.cart --ticker 600036             # A股分析\n"
            "  python -m src.cart --ticker AAPL --pdf         # 导出 PDF\n"
            "  python -m src.cart --ticker AAPL -o report.md  # 保存到文件\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--ticker", "-t",
        required=True,
        type=str,
        help="股票代码 (美股: AAPL, TSLA; A股: 600036, 000001)",
    )
    parser.add_argument(
        "--report-type", "-r",
        choices=["full", "quality", "valuation", "json", "pdf"],
        default="full",
        help="报告类型 (default: full; pdf 直接导出 PDF)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="输出文件路径 (.md / .json / .pdf 自动识别格式)",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="生成 PDF 报告（等价于 --report-type pdf）",
    )
    parser.add_argument(
        "--wacc",
        type=float,
        default=None,
        help="手动指定 WACC（折现率），如 --wacc 0.10",
    )
    parser.add_argument(
        "--growth",
        type=float,
        default=None,
        help="手动指定增长率假设，如 --growth 0.06",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="禁用缓存，强制重新获取数据",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="启用详细日志输出",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    ticker = args.ticker.strip()
    cn = is_cn_ticker(ticker)
    market_label = "A股" if cn else "美股"

    print(f" 正在分析 {market_label}: {ticker} ...", file=sys.stderr)

    try:
        # ---- Step 1: Fetch data ----
        use_cache = not args.no_cache
        print(" 获取财报数据…", file=sys.stderr)
        statements = fetch_financial_statements(ticker, use_cache=use_cache)
        print(f"   已获取 {len(statements)} 期年报", file=sys.stderr)

        print(" 获取市场数据…", file=sys.stderr)
        market = fetch_market_data(ticker, use_cache=use_cache)

        # ---- Step 2: Quality analysis ----
        quality_report = None
        if args.report_type in ("full", "quality", "pdf"):
            print(" 分析公司质量…", file=sys.stderr)
            business_desc = fetch_business_description(ticker)
            quality_report = analyze_company_quality(ticker, statements, business_desc)

        # ---- Step 3: Valuation ----
        valuation_result = None
        if args.report_type in ("full", "valuation", "pdf"):
            print(" 运行估值模型…", file=sys.stderr)
            peers = fetch_peer_market_data(ticker, use_cache=use_cache)
            valuation_result = analyze_valuation(
                ticker=ticker,
                statements=statements,
                market=market,
                peers=peers,
                wacc_override=args.wacc,
                growth_override=args.growth,
            )

        # ---- Step 4: Generate report ----
        company_name = market.sector or ticker
        report = generate_report(
            ticker=ticker,
            company_name=company_name,
            market=market,
            quality=quality_report,
            valuation=valuation_result,
        )

        # ---- Step 5: Output ----
        report_type = "pdf" if args.pdf else args.report_type
        output_path = args.output

        # Auto-detect format from file extension
        if output_path:
            ext = Path(output_path).suffix.lower()
            if ext == ".pdf":
                report_type = "pdf"
            elif ext == ".json":
                report_type = "json"

        if report_type == "json":
            output = to_json(report)
            if output_path:
                Path(output_path).write_text(output, encoding="utf-8")
                print(f" 报告已保存: {output_path}", file=sys.stderr)
            else:
                print(output)
        elif report_type == "pdf":
            path = output_path or f"{ticker}_report.pdf"
            result = to_pdf(report, path)
            print(f" 报告已保存: {result}", file=sys.stderr)
        else:
            output = to_markdown(report)
            if output_path:
                Path(output_path).write_text(output, encoding="utf-8")
                print(f" 报告已保存: {output_path}", file=sys.stderr)
            else:
                print(output)

        return 0

    except ValueError as exc:
        print(f" 数据错误: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Unexpected error during analysis")
        print(f" 错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
