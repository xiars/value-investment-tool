"""
Report Generator Module

Aggregates analysis results into structured JSON, human-readable Markdown
reports (with metric interpretations), and PDF export.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np

from .models import (
    FinancialStatement,
    InvestmentReport,
    MarketData,
    QualityReport,
    ValuationResult,
)


def generate_report(
    ticker: str,
    company_name: str,
    market: MarketData,
    quality: QualityReport | None = None,
    valuation: ValuationResult | None = None,
) -> InvestmentReport:
    """Build the complete InvestmentReport data structure."""
    return InvestmentReport(
        ticker=ticker,
        company_name=company_name,
        market_data=market,
        quality=quality,
        valuation=valuation,
    )


def to_json(report: InvestmentReport, indent: int = 2) -> str:
    """Serialize the report to JSON string."""
    return json.dumps(report.model_dump(), indent=indent, default=str, ensure_ascii=False)


# ===================================================================
# Markdown Report with Interpretations
# ===================================================================


def to_markdown(report: InvestmentReport) -> str:
    """Render the report as a human-readable Markdown document with metric interpretations."""
    lines: list[str] = []
    m = report.market_data
    t = report.ticker

    # ── Header ──
    lines.append(f"# 投资研究报告: {t}")
    if report.company_name:
        lines.append(f"**{report.company_name}**")
    lines.append(f"*生成日期: {report.generated_at}*")
    lines.append("")

    # ── Disclaimer ──
    lines.append("---")
    lines.append("### 免责声明")
    lines.append(report.disclaimer)
    lines.append("---")
    lines.append("")

    # ── Executive Summary ──
    lines.append("## 0. 摘要 (Executive Summary)")
    lines.append("")
    if report.quality and report.valuation:
        qs = report.quality.score.overall
        vl = report.valuation.valuation_label
        mos = report.valuation.margin_of_safety
        low, high = report.valuation.intrinsic_value_range
        lines.append(f"| 指标 | 结论 |")
        lines.append(f"|------|------|")
        lines.append(f"| 公司质量 | **{_quality_label(qs)}** ({qs:.0f}/100) |")
        lines.append(f"| 估值判断 | **{vl}** |")
        lines.append(f"| 安全边际 | {mos*100:.1f}% |")
        lines.append(f"| 内在价值区间 | {_ymt_fmt(low)} – {_ymt_fmt(high)} |")
        lines.append(f"| 当前价格 | {_ymt_fmt(m.price)} |")
        lines.append("")
        lines.append(_investment_advice(report))
    else:
        lines.append("数据不足，无法生成摘要。")
    lines.append("")

    # ── Reading Guide ──
    lines.append("## 阅读指南")
    lines.append("")
    lines.append(_READING_GUIDE)
    lines.append("")

    # ── 1. Market Overview ──
    lines.append("## 1. 市场概况 (Market Overview)")
    lines.append("")
    lines.append("| 指标 | 数值 | 解读 |")
    lines.append("|------|------|------|")
    _row3(lines, "当前价格", _ymt_fmt(m.price), "—")
    _row3(lines, "总市值", _fmt_big(m.market_cap), "公司规模指标，越大通常越稳定")
    _row3(lines, "市盈率 (P/E)", _fmt_opt(m.pe_ratio), _pe_explain(m.pe_ratio))
    _row3(lines, "市净率 (P/B)", _fmt_opt(m.pb_ratio), _pb_explain(m.pb_ratio))
    _row3(lines, "PEG 比率", _fmt_opt(m.peg_ratio), _peg_explain(m.peg_ratio))
    _row3(lines, "股息率", _fmt_pct(m.dividend_yield), "分红回报率，高于 3% 为高股息")
    _row3(lines, "Beta", _fmt_opt(m.beta), _beta_explain(m.beta))
    _row3(lines, "52周范围", _range_fmt(m), "近一年价格波动区间")
    _row3(lines, "行业", m.sector or "N/A", "行业归属")
    lines.append("")

    # ── 2. Quality Analysis ──
    lines.append("## 2. 公司质量分析 (Quality Analysis)")
    lines.append("")
    if report.quality and report.quality.score.overall > 0:
        q = report.quality
        s = q.score
        lines.append(f"### 综合质量评分: **{s.overall:.0f}/100** ({_quality_label(s.overall)})")
        lines.append("")
        lines.append("| 维度 | 分数 | 权重 | 解读 |")
        lines.append("|------|------|------|------|")
        lines.append(f"| 盈利能力 | {s.profitability:.0f}/100 | 30% | 衡量资本回报率(ROE/ROIC)，反映公司用股东资金赚钱的能力 |")
        lines.append(f"| 财务健康 | {s.financial_health:.0f}/100 | 25% | 综合负债水平、流动性和现金流质量 |")
        lines.append(f"| 增长一致性 | {s.growth_consistency:.0f}/100 | 20% | 营收和利润增长的稳定性与趋势 |")
        lines.append(f"| 护城河强度 | {s.moat_strength:.0f}/100 | 25% | 毛利率稳定性+品牌/专利/网络效应等竞争优势 |")
        lines.append("")

        # Key metrics with interpretations
        lines.append("### 关键财务指标")
        lines.append("")
        lines.append("| 指标 | 最新值 | 均值 | 理想区间 | 评价 |")
        lines.append("|------|--------|------|----------|------|")
        mtr = q.metrics
        # Check if SBC materially distorts earnings
        sbc_intensity = 0.0
        if mtr.sbc_to_revenue_ratio:
            sbc_vals = [v for v in mtr.sbc_to_revenue_ratio if abs(v) < 50]
            if sbc_vals:
                sbc_intensity = np.mean(sbc_vals)
        show_adjusted = sbc_intensity > 0.10

        if mtr.roe:
            l, a = _latest_avg(mtr.roe)
            lines.append(f"| ROE | {l:.1%} | {a:.1%} | >15% | {_rate(l, 0.15, 0.10)} |")
            if show_adjusted and mtr.roe_adjusted:
                la, aa = _latest_avg(mtr.roe_adjusted)
                lines.append(f"| ROE (调整后) | {la:.1%} | {aa:.1%} | >15% | {_rate(la, 0.15, 0.10)} |")
        if mtr.roic:
            l, a = _latest_avg(mtr.roic)
            lines.append(f"| ROIC | {l:.1%} | {a:.1%} | >10% | {_rate(l, 0.10, 0.07)} |")
            if show_adjusted and mtr.roic_adjusted:
                la, aa = _latest_avg(mtr.roic_adjusted)
                lines.append(f"| ROIC (调整后) | {la:.1%} | {aa:.1%} | >10% | {_rate(la, 0.10, 0.07)} |")
        if mtr.gross_margin:
            l, a = _latest_avg(mtr.gross_margin)
            lines.append(f"| 毛利率 | {l:.1%} | {a:.1%} | >30% | {_rate(l, 0.30, 0.20)} |")
        if mtr.debt_to_equity:
            l, a = _latest_avg(mtr.debt_to_equity)
            label_d = "优秀" if l < 0.5 else ("健康" if l < 1.0 else ("偏高" if l < 1.5 else "危险"))
            lines.append(f"| 负债权益比 | {l:.2f} | {a:.2f} | <1.0 | {label_d} |")
        if mtr.fcf_conversion:
            l, a = _latest_avg(mtr.fcf_conversion)
            lines.append(f"| 自由现金流转化率 | {l:.1%} | {a:.1%} | >80% | {_rate(l, 0.80, 0.60)} |")
        if mtr.revenue_growth_yoy:
            l, a = _latest_avg(mtr.revenue_growth_yoy)
            lines.append(f"| 收入增长率 | {l:.1%} | {a:.1%} | >5% | {_rate(l, 0.05, 0.02)} |")
        if mtr.earnings_growth_yoy:
            l, a = _latest_avg(mtr.earnings_growth_yoy)
            lines.append(f"| 盈利增长率 | {l:.1%} | {a:.1%} | >7% | {_rate(l, 0.07, 0.03)} |")
        lines.append("")
        lines.append("> **指标解读说明:**")
        lines.append(_METRIC_EXPLAIN)
        if show_adjusted:
            lines.append("")
            lines.append("> **非 GAAP 调整说明:** 该公司股权激励（SBC）占收入比重较大（"
                         f"{sbc_intensity*100:.0f}%），属于非现金支出。")
            lines.append("> 「调整后」指标将 SBC 加回净利润，更真实反映经营性盈利能力。质量评分已使用调整后指标。")
            if sbc_intensity > 0.30:
                lines.append("> DCF 模型亦使用收入×15% 作为 FCF 基准（而非财报 FCF），以剔除 SBC 对现金流的粉饰效应。")
        lines.append("")

        # Summary
        if q.summary:
            lines.append("### 质量分析总结")
            lines.append(q.summary)
            lines.append("")

        # Red flags
        if s.red_flags:
            lines.append("### ⚠ 风险警示 (Red Flags)")
            for flag in s.red_flags:
                lines.append(f"- {flag}")
            lines.append("")
    else:
        lines.append("数据不足，无法完成质量分析。")
        lines.append("")

    # ── 3. Valuation ──
    lines.append("## 3. 估值分析 (Valuation Analysis)")
    lines.append("")
    if report.valuation:
        v = report.valuation
        lines.append(f"### 估值结论: **{_val_label_cn(v.valuation_label)}**")
        lines.append("")

        lines.append("| 估值模型 | 每股内在价值 | 方法说明 |")
        lines.append("|----------|------------|----------|")
        lines.append(f"| DCF (现金流折现) | {_ymt_fmt(v.dcf_value)} | 预测未来5年自由现金流并折现至当前 |")
        lines.append(f"| Owner's Earnings | {_ymt_fmt(v.owner_earnings_value)} | 巴菲特风格：净利润+折旧-资本支出 |")
        lines.append(f"| 相对估值 (低) | {_ymt_fmt(v.relative_value_range[0])} | 与同行业公司 PE/PB 对比 |")
        lines.append(f"| 相对估值 (高) | {_ymt_fmt(v.relative_value_range[1])} | 与同行业公司 PE/PB 对比 |")
        lines.append("")

        low, high = v.intrinsic_value_range
        mid = (low + high) / 2
        lines.append(f"| 参数 | 数值 |")
        lines.append(f"|------|------|")
        lines.append(f"| 内在价值区间 | {_ymt_fmt(low)} – {_ymt_fmt(high)} |")
        lines.append(f"| 内在价值中值 | {_ymt_fmt(mid)} |")
        lines.append(f"| 当前价格 | {_ymt_fmt(v.current_price)} |")
        lines.append(f"| 安全边际 | {v.margin_of_safety*100:.1f}% |")
        lines.append("")

        # Buy zone
        if v.margin_of_safety > 0 and mid > 0:
            buy_zone = mid * 0.80
            lines.append(f"**建仓区间建议:** 低于 {_ymt_fmt(buy_zone)}（内在价值中值的 80%）")
        elif mid > 0:
            buy_at = mid * 0.70
            lines.append(f"**建仓区间建议:** 等待回调至 {_ymt_fmt(buy_at)} 以下再考虑（内在价值中值的 70%）")
        lines.append("")

        # Sensitivity
        if v.sensitivity:
            lines.append("### 敏感性分析 (Sensitivity Analysis)")
            lines.append("")
            lines.append("> 展示关键假设变化时，内在价值的变动范围。帮助你理解估值的脆弱性。")
            lines.append("")
            for row in v.sensitivity:
                lines.append(f"**{row.variable}** (基准: {row.base_value:.1%})")
                lines.append("")
                lines.append("| 假设值 | 对应内在价值 |")
                lines.append("|--------|------------|")
                for val, iv in zip(row.variant_values, row.intrinsic_values):
                    lines.append(f"| {val:.1%} | {_ymt_fmt(iv)} |")
                lines.append("")
    else:
        lines.append("数据不足，无法完成估值分析。")
        lines.append("")

    # ── 4. Conclusion ──
    lines.append("## 4. 投资结论 (Investment Conclusion)")
    lines.append("")
    if report.quality and report.valuation:
        lines.append(_investment_advice(report))
    else:
        lines.append("数据不足，无法形成投资结论。")
    lines.append("")

    # ── 5. Appendix ──
    lines.append("## 附录: 估值模型说明")
    lines.append("")
    lines.append(_APPENDIX_MODELS)
    lines.append("")

    return "\n".join(lines)


# ===================================================================
# PDF Export
# ===================================================================


def to_pdf(report: InvestmentReport, output_path: str | Path) -> str:
    """
    Export the investment report as a PDF file.

    Requires fpdf2: pip install fpdf2
    """
    from fpdf import FPDF

    output_path = Path(output_path)
    lines: list[str] = []

    m = report.market_data
    t = report.ticker

    # Title
    lines.append(f"投资研究报告: {t}")
    lines.append(f"{report.company_name}")
    lines.append(f"生成: {report.generated_at}")
    lines.append("")

    # Disclaimer
    lines.append("【免责声明】")
    lines.append(_wrap_text(report.disclaimer, width=80))
    lines.append("")

    # Executive Summary
    lines.append("━━━ 摘要 ━━━")
    if report.quality and report.valuation:
        qs = report.quality.score.overall
        vl = _val_label_cn(report.valuation.valuation_label)
        mos = report.valuation.margin_of_safety
        lines.append(f"质量评分: {qs:.0f}/100 ({_quality_label(qs)})")
        lines.append(f"估值判断: {vl}")
        lines.append(f"安全边际: {mos*100:.1f}%")
        lines.append(f"当前价格: {_ymt_fmt(m.price)}")
    lines.append("")

    # Market
    lines.append("━━━ 1. 市场概况 ━━━")
    lines.append(f"  价格: {_ymt_fmt(m.price)}  市值: {_fmt_big(m.market_cap)}")
    lines.append(f"  P/E: {_fmt_opt(m.pe_ratio)}  P/B: {_fmt_opt(m.pb_ratio)}  行业: {m.sector or 'N/A'}")
    lines.append("")

    # Quality
    lines.append("━━━ 2. 质量分析 ━━━")
    if report.quality and report.quality.score.overall > 0:
        s = report.quality.score
        lines.append(f"  总分: {s.overall:.0f}/100 | 盈利能力:{s.profitability:.0f} 财务健康:{s.financial_health:.0f} 增长:{s.growth_consistency:.0f} 护城河:{s.moat_strength:.0f}")
        # Key metrics (simplified for PDF)
        mtr = report.quality.metrics
        roe_str = f"ROE: {_pct_single(mtr.roe)}" if mtr.roe else "ROE: N/A"
        roic_str = f"ROIC: {_pct_single(mtr.roic)}" if mtr.roic else "ROIC: N/A"
        lines.append(f"  {roe_str}  |  {roic_str}")
        lines.append(f"  毛利率: {_pct_fmt(mtr.gross_margin)}  D/E: {_avg_fmt(mtr.debt_to_equity)}  FCF转化: {_pct_fmt(mtr.fcf_conversion)}")
        # Red flags
        if s.red_flags:
            lines.append("  风险警示:")
            for flag in s.red_flags:
                lines.append(f"    - {_wrap_text(flag, width=70)}")
    else:
        lines.append("  数据不足")
    lines.append("")

    # Valuation
    lines.append("━━━ 3. 估值分析 ━━━")
    if report.valuation:
        v = report.valuation
        lines.append(f"  结论: {_val_label_cn(v.valuation_label)}")
        lines.append(f"  DCF: {_ymt_fmt(v.dcf_value)}  Owner's Earnings: {_ymt_fmt(v.owner_earnings_value)}")
        lines.append(f"  相对估值: {_ymt_fmt(v.relative_value_range[0])} - {_ymt_fmt(v.relative_value_range[1])}")
        lines.append(f"  内在价值区间: {_ymt_fmt(v.intrinsic_value_range[0])} - {_ymt_fmt(v.intrinsic_value_range[1])}")
        lines.append(f"  安全边际: {v.margin_of_safety*100:.1f}%")
    lines.append("")

    # Conclusion
    lines.append("━━━ 4. 投资结论 ━━━")
    if report.quality and report.valuation:
        lines.append(_wrap_text(_investment_advice_plain(report), width=80))
    lines.append("")

    lines.append("━━━━━━━━━━━━━━━━━━")
    lines.append("免责声明: 本工具仅供教育目的，不构成投资建议。")

    # Build PDF
    pdf = FPDF()
    pdf.add_page()
    # Try to use a CJK font
    font_path = _find_cjk_font()
    if font_path:
        pdf.add_font("CJK", "", font_path, uni=True)
        pdf.set_font("CJK", "", 10)
    else:
        pdf.set_font("Helvetica", "", 10)

    for line in lines:
        # Handle text that might be too long
        encoded = line.encode("latin-1", errors="replace").decode("latin-1")
        if len(encoded) > 95:
            pdf.set_font_size(8)
        else:
            pdf.set_font_size(10)
        try:
            pdf.cell(0, 6, encoded, new_x="LMARGIN", new_y="NEXT")
        except Exception:
            # Fallback for characters that can't be rendered
            pdf.cell(0, 6, encoded[:80], new_x="LMARGIN", new_y="NEXT")

    pdf.output(str(output_path))
    return str(output_path)


def _find_cjk_font() -> Optional[str]:
    """Try to find a CJK-capable TTF font on the system."""
    candidates = [
        # macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        # Linux
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        # Windows
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


# ===================================================================
# Interpretation text blocks
# ===================================================================

_READING_GUIDE = """
**如何阅读本报告：**

本报告基于价值投资框架，回答两个核心问题：
1. **这是一家好公司吗？**（第 2 章：质量分析）— 通过四大维度 0-100 分评分
2. **当前价格合适吗？**（第 3 章：估值分析）— 通过三种模型计算内在价值

分值越高越好。80+ 为优秀，65-80 为良好，50-65 为中等，<50 需谨慎。
安全边际 >20% 表示显著低估，0%-20% 为合理估值，负值表示高估。
"""

_METRIC_EXPLAIN = """
- **ROE (净资产收益率):** 巴菲特最看重的指标。>15% 表示公司能用股东资金高效赚钱。连续多年 >15% 是优质公司的标志。
- **ROIC (投入资本回报率):** 比 ROE 更全面（含负债）。>10% 表示公司整体资本运作效率高。
- **毛利率:** 反映定价权和成本控制能力。>40% 通常意味着强大的竞争优势。
- **负债权益比 (D/E):** <1.0 较为健康；>1.5 提示杠杆风险。
- **自由现金流转化率 (FCF/NI):** >80% 表示利润真实转化为现金，而非"纸上利润"。
- **收入/盈利增长率:** 持续正增长是优秀公司的特征。注意增速趋势变化。
"""

_APPENDIX_MODELS = """
**DCF 模型 (现金流折现):** 预测未来 5 年自由现金流，按 WACC 折现，加上终值。假设永续增长率 2.5%。

**Owner's Earnings 模型:** 巴菲特的方法 — 净利润 + 折旧摊销 - 资本支出 = "所有者盈余"。要求更高回报率（通常 12-15%）。

**相对估值:** 比较同行业公司的市盈率 (PE) 和市净率 (PB)，给出估值参考区间。

**安全边际 (Margin of Safety):** 本杰明·格雷厄姆的核心概念。安全边际 = 1 - 当前价格/内在价值中值。正值且 >20% 才具备足够的安全垫。
"""


def _investment_advice(report: InvestmentReport) -> str:
    """Generate Chinese investment advice based on quality + valuation."""
    if not report.quality or not report.valuation:
        return "数据不足，无法给出投资建议。"
    qs = report.quality.score.overall
    vl = report.valuation.valuation_label
    mos = report.valuation.margin_of_safety
    t = report.ticker

    if qs >= 65 and vl == "Undervalued":
        return f"**{t}** 是一家**高质量、低估值的公司**，是价值投资者理想的候选标的。建议深入研究后考虑建仓。"
    elif qs >= 65 and vl == "Fairly Valued":
        return f"**{t}** 质量优秀但价格合理。可纳入观察名单，等待市场回调时逢低吸纳。"
    elif qs >= 50 and vl == "Undervalued":
        return f'**{t}** 估值偏低但质量一般。可能存在「价值陷阱」，需谨慎分析业绩下滑是否为结构性原因。'
    elif vl == "Overvalued":
        return f"**{t}** 当前价格已反映甚至透支了乐观预期。建议耐心等待更好的入场时机，或寻找同行业更低估值标的。"
    elif vl == "Undervalued" and qs < 50:
        return f"**{t}** 估值看似便宜但质量问题严重，不建议介入。"
    else:
        return f"**{t}** 质量和价格均未达到理想标准。建议继续观察。"


def _investment_advice_plain(report: InvestmentReport) -> str:
    """Plain text investment advice (no markdown)."""
    return _investment_advice(report).replace("**", "")


# ===================================================================
# Formatting helpers
# ===================================================================


def _row3(lines: list[str], col1: str, col2: str, col3: str) -> None:
    lines.append(f"| {col1} | {col2} | {col3} |")


def _row(lines: list[str], col1: str, col2: str) -> None:
    lines.append(f"| {col1} | {col2} |")


def _ymt_fmt(value: float | None) -> str:
    """Chinese Yuan / Dollar format."""
    if value is None:
        return "N/A"
    if abs(value) >= 1e8:
        return f"{value/1e8:.2f}亿"
    return f"{value:.2f}"


def _fmt_big(value: float | None) -> str:
    if value is None:
        return "N/A"
    if abs(value) >= 1e12:
        return f"{value / 1e12:.2f}T"
    if abs(value) >= 1e9:
        return f"{value / 1e9:.2f}B"
    if abs(value) >= 1e6:
        return f"{value / 1e6:.2f}M"
    return f"{value:.2f}"


def _fmt_opt(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "N/A"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%" if abs(value) < 1 else f"{value:.2f}%"


def _range_fmt(m: MarketData) -> str:
    if m.fifty_two_week_low and m.fifty_two_week_high:
        return f"{_ymt_fmt(m.fifty_two_week_low)} – {_ymt_fmt(m.fifty_two_week_high)}"
    return "N/A"


def _quality_label(score: float) -> str:
    if score >= 80:
        return "优秀"
    elif score >= 65:
        return "良好"
    elif score >= 50:
        return "中等"
    elif score >= 35:
        return "较差"
    return "差"


def _val_label_cn(label: str) -> str:
    mapping = {"Undervalued": "低估", "Fairly Valued": "合理估值", "Overvalued": "高估"}
    return mapping.get(label, label)


def _rate(value: float, good: float, ok: float) -> str:
    if value >= good:
        return "优秀"
    elif value >= ok:
        return "良好"
    elif value > 0:
        return "需关注"
    return "负面"


def _pe_explain(pe: float | None) -> str:
    if pe is None:
        return "市盈率=股价/每股收益；越低越便宜"
    if pe < 10:
        return f"{pe:.1f}x — 极低，可能是价值陷阱或周期股"
    elif pe < 20:
        return f"{pe:.1f}x — 合理偏低"
    elif pe < 30:
        return f"{pe:.1f}x — 中等水平"
    elif pe < 50:
        return f"{pe:.1f}x — 偏高，需高增长支撑"
    else:
        return f"{pe:.1f}x — 极高，市场预期极度乐观"


def _pb_explain(pb: float | None) -> str:
    if pb is None:
        return "市净率=股价/每股净资产"
    if pb < 1:
        return f"{pb:.2f}x — 破净，极度低估"
    elif pb < 2:
        return f"{pb:.2f}x — 合理偏低"
    elif pb < 5:
        return f"{pb:.2f}x — 中等"
    else:
        return f"{pb:.2f}x — 较高，常见于轻资产/品牌公司"


def _peg_explain(peg: float | None) -> str:
    if peg is None:
        return "PEG=PE/增长率；<1 表示低估"
    if peg < 1:
        return f"{peg:.2f}x — 低估（增长率覆盖了PE）"
    elif peg < 2:
        return f"{peg:.2f}x — 合理"
    else:
        return f"{peg:.2f}x — 偏高，增长不足以支撑估值"


def _beta_explain(beta: float | None) -> str:
    if beta is None:
        return "波动性指标；<1 比大盘更稳定"
    if beta < 0.8:
        return f"{beta:.2f} — 低波动，防御型"
    elif beta < 1.2:
        return f"{beta:.2f} — 与大盘同步"
    else:
        return f"{beta:.2f} — 高波动，进攻型"


def _pct_fmt(values: list[float]) -> str:
    clean = [v for v in values if abs(v) < 50]
    if not clean:
        return "N/A"
    l, a = _latest_avg(values)
    return f"{l:.1%} (avg {a:.1%})"


def _pct_single(values: list[float]) -> str:
    """Single percentage value (latest only)."""
    clean = [v for v in values if abs(v) < 50]
    if not clean:
        return "N/A"
    return f"{clean[-1]:.1%}"


def _avg_fmt(values: list[float]) -> str:
    clean = [v for v in values if abs(v) < 50]
    if not clean:
        return "N/A"
    return f"{np.mean(clean):.2f}"


def _latest_avg(values: list[float]) -> tuple[float, float]:
    clean = [v for v in values if abs(v) < 50]
    if not clean:
        return 0.0, 0.0
    return clean[-1], np.mean(clean)


def _wrap_text(text: str, width: int = 80) -> str:
    """Simple text wrapper for PDF."""
    if len(text) <= width:
        return text
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 <= width:
            current = (current + " " + word).strip()
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)
