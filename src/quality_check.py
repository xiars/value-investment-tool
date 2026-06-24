"""
Quality Analyzer Module

Evaluates company quality through financial metrics, MOAT criteria,
growth consistency, and red-flag detection. Produces a 0-100 composite score.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .models import (
    FinancialStatement,
    QualityMetrics,
    QualityReport,
    QualityScore,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds (inspired by Buffett / Greenblatt / Lynch criteria)
# ---------------------------------------------------------------------------

ROE_EXCELLENT = 0.20
ROE_GOOD = 0.15
ROE_ADEQUATE = 0.10

ROIC_EXCELLENT = 0.15
ROIC_GOOD = 0.10

GROSS_MARGIN_EXCELLENT = 0.50
GROSS_MARGIN_GOOD = 0.30

DEBT_TO_EQUITY_LOW = 0.50   # conservative
DEBT_TO_EQUITY_HIGH = 1.50  # risky

CURRENT_RATIO_HEALTHY = 1.5  # above this = good

FCF_CONVERSION_HEALTHY = 0.80  # FCF / NI >= 80%


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_company_quality(
    ticker: str,
    statements: list[FinancialStatement],
    business_description: str = "",
) -> QualityReport:
    """
    Compute quality metrics, score, and red-flag report for a company.

    Args:
        ticker: Stock symbol.
        statements: Annual financial statements (sorted newest-first).
        business_description: Qualitative description of the business.

    Returns:
        QualityReport with metrics, scores, and summary.
    """
    if not statements or len(statements) < 2:
        return _empty_report(ticker, "Insufficient data – need at least 2 years of statements.")

    # Ensure chronological order (oldest first) for trend calculations
    stmts = sorted(statements, key=lambda s: s.fiscal_year)

    # Compute raw metrics
    metrics = _compute_metrics(stmts)

    # Score each dimension
    profitability = _score_profitability(metrics)
    financial_health = _score_financial_health(metrics, stmts)
    growth_consistency = _score_growth(metrics)
    moat_strength = _score_moat(metrics, business_description)

    # Red flags
    red_flags = _detect_red_flags(metrics, stmts)

    overall = round(
        max(0.0,
            0.30 * profitability
            + 0.25 * financial_health
            + 0.20 * growth_consistency
            + 0.25 * moat_strength),
        1,
    )

    score = QualityScore(
        overall=overall,
        profitability=round(profitability, 1),
        financial_health=round(financial_health, 1),
        growth_consistency=round(growth_consistency, 1),
        moat_strength=round(moat_strength, 1),
        red_flags=red_flags,
    )

    summary = _generate_summary(ticker, score, metrics, stmts)

    return QualityReport(ticker=ticker, metrics=metrics, score=score, summary=summary)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def _compute_metrics(stmts: list[FinancialStatement]) -> QualityMetrics:
    """Derive all quality metrics from a time-series of financial statements."""

    def _safe_div(a: float, b: float) -> float:
        return a / b if b != 0 else 0.0

    roe: list[float] = []
    roic: list[float] = []
    roe_adj: list[float] = []
    roic_adj: list[float] = []
    sbc_ratio: list[float] = []
    gross_margin: list[float] = []
    net_margin: list[float] = []
    debt_to_equity: list[float] = []
    current_ratio: list[float] = []
    fcf_conversion: list[float] = []
    rev_growth: list[float] = []
    earn_growth: list[float] = []
    buyback: list[float] = []

    for i, s in enumerate(stmts):
        sbc = s.stock_based_compensation
        # Non-GAAP adjusted NI — add back non-cash SBC
        adj_ni = s.net_income + sbc

        # ROE = Net Income / Total Equity
        roe.append(_safe_div(s.net_income, s.total_equity))
        roe_adj.append(_safe_div(adj_ni, s.total_equity))

        # ROIC = (Operating Income * (1 - tax_rate)) / (Total Equity + Total Debt)
        # Tax-rate simplified as 0.21 (average corporate rate)
        nopat = s.operating_income * (1 - 0.21) if s.operating_income else s.net_income
        adj_nopat = (s.operating_income + sbc) * (1 - 0.21) if s.operating_income else adj_ni
        invested_capital = s.total_equity + s.total_debt
        roic.append(_safe_div(nopat, invested_capital))
        roic_adj.append(_safe_div(adj_nopat, invested_capital))

        # SBC intensity
        sbc_ratio.append(_safe_div(sbc, s.revenue))

        # Margins
        gross_margin.append(_safe_div(s.gross_profit, s.revenue))
        net_margin.append(_safe_div(s.net_income, s.revenue))

        # D/E
        debt_to_equity.append(_safe_div(s.total_debt, s.total_equity))

        # Current ratio
        current_ratio.append(_safe_div(s.current_assets, s.current_liabilities))

        # FCF conversion — cap extreme outliers (IPO year working-capital anomalies etc.)
        fcf_conv = _safe_div(s.free_cash_flow, s.net_income)
        fcf_conversion.append(max(-5.0, min(fcf_conv, 2.0)))

        # YoY growth (available from index 1 onward)
        if i > 0:
            rev_growth.append(_safe_div(s.revenue - stmts[i - 1].revenue, abs(stmts[i - 1].revenue)))
            earn_growth.append(_safe_div(s.net_income - stmts[i - 1].net_income, abs(stmts[i - 1].net_income)))
            buyback.append(
                _safe_div(stmts[i - 1].shares_outstanding - s.shares_outstanding, stmts[i - 1].shares_outstanding)
            )

    return QualityMetrics(
        roe=roe,
        roic=roic,
        roe_adjusted=roe_adj,
        roic_adjusted=roic_adj,
        sbc_to_revenue_ratio=sbc_ratio,
        gross_margin=gross_margin,
        net_margin=net_margin,
        debt_to_equity=debt_to_equity,
        current_ratio=current_ratio,
        fcf_conversion=fcf_conversion,
        revenue_growth_yoy=rev_growth,
        earnings_growth_yoy=earn_growth,
        shares_buyback_rate=buyback,
    )


# ---------------------------------------------------------------------------
# Scoring functions (0-100 each)
# ---------------------------------------------------------------------------


def _score_profitability(m: QualityMetrics) -> float:
    """Score based on ROE and ROIC levels.

    When SBC materially distorts earnings (>10% of revenue), non-GAAP adjusted
    metrics are used to better reflect operational profitability.
    """
    if not m.roe:
        return 0.0

    # Determine whether SBC is a material distortion
    sbc_intensity = np.mean([r for r in m.sbc_to_revenue_ratio if not np.isnan(r) and abs(r) < 5.0]) if m.sbc_to_revenue_ratio else 0.0
    use_adjusted = sbc_intensity > 0.10

    roe_vals = m.roe_adjusted if use_adjusted and m.roe_adjusted else m.roe
    roic_vals = m.roic_adjusted if use_adjusted and m.roic_adjusted else m.roic

    avg_roe = np.mean([r for r in roe_vals if not np.isnan(r)]) if roe_vals else 0.0
    avg_roic = np.mean([r for r in roic_vals if not np.isnan(r)]) if roic_vals else 0.0

    roe_score = max(0.0, min(100.0, (avg_roe / ROE_EXCELLENT) * 50.0))
    roic_score = max(0.0, min(100.0, (avg_roic / ROIC_EXCELLENT) * 50.0))
    return round(min(100.0, roe_score + roic_score), 1)


def _score_financial_health(m: QualityMetrics, stmts: list[FinancialStatement]) -> float:
    """Score based on debt levels, liquidity, and FCF conversion."""
    if not m.debt_to_equity:
        return 0.0

    avg_de = np.mean([d for d in m.debt_to_equity if not np.isnan(d)]) if m.debt_to_equity else 0.0
    avg_cr = np.mean([c for c in m.current_ratio if not np.isnan(c)]) if m.current_ratio else 0.0
    avg_fcf = np.mean([f for f in m.fcf_conversion if not np.isnan(f)]) if m.fcf_conversion else 0.0

    # Debt score: 0 = DE > 1.5, 100 = DE < 0.5
    debt_score = max(0.0, 40.0 * (1 - avg_de / DEBT_TO_EQUITY_HIGH))
    # Liquidity score
    liquidity_score = max(0.0, min(30.0, (avg_cr / CURRENT_RATIO_HEALTHY) * 30.0))
    # FCF conversion score
    fcf_score = max(0.0, min(30.0, (avg_fcf / FCF_CONVERSION_HEALTHY) * 30.0))

    return round(debt_score + liquidity_score + fcf_score, 1)


def _score_growth(m: QualityMetrics) -> float:
    """Score based on revenue and earnings growth consistency."""
    rev_g = [r for r in m.revenue_growth_yoy if not np.isnan(r) and abs(r) < 5.0]
    earn_g = [e for e in m.earnings_growth_yoy if not np.isnan(e) and abs(e) < 5.0]

    if not rev_g and not earn_g:
        return 50.0  # neutral if no enough data

    # Average growth
    avg_rev = np.mean(rev_g) if rev_g else 0.0
    avg_earn = np.mean(earn_g) if earn_g else 0.0

    # Penalise negative growth
    rev_score = max(0.0, min(50.0, (avg_rev + 0.20) * 125.0))  # 20% decline -> 0; 20% growth -> 50
    earn_score = max(0.0, min(50.0, (avg_earn + 0.20) * 125.0))

    # Consistency bonus: lower std dev = higher score
    if rev_g and len(rev_g) > 1:
        rev_std = np.std(rev_g)
        consistency = max(0.0, 20.0 * (1.0 - rev_std / 0.30))
    else:
        consistency = 10.0

    return round(max(0.0, min(100.0, rev_score + earn_score + consistency)), 1)


def _score_moat(m: QualityMetrics, business_desc: str) -> float:
    """Score economic moat based on gross margin stability and qualitative cues."""
    gm = [g for g in m.gross_margin if not np.isnan(g)]
    if not gm:
        return 30.0  # baseline

    avg_gm = np.mean(gm)
    # High and stable gross margins indicate pricing power
    gm_level_score = max(0.0, min(60.0, (avg_gm / GROSS_MARGIN_GOOD) * 60.0))

    # Stability
    if len(gm) > 1:
        gm_std = np.std(gm)
        gm_stability = max(0.0, 20.0 * (1.0 - gm_std / 0.15))
    else:
        gm_stability = 10.0

    # Qualitative bonus based on business description keywords
    qual_bonus = _qualitative_moat_score(business_desc)

    return round(gm_level_score + gm_stability + qual_bonus, 1)


def _qualitative_moat_score(business_desc: str) -> float:
    """Heuristic keyword-based moat strength from business description."""
    if not business_desc:
        return 5.0

    desc_lower = business_desc.lower()
    score = 5.0  # baseline

    moat_keywords = {
        "patent": 5.0,
        "proprietary": 5.0,
        "brand": 3.0,
        "network effect": 5.0,
        "switching cost": 5.0,
        "scale": 3.0,
        "market leader": 4.0,
        "dominant": 3.0,
        "subscription": 3.0,
        "recurring": 3.0,
        "regulatory": 2.0,
        "license": 2.0,
        "ecosystem": 3.0,
    }

    for keyword, bonus in moat_keywords.items():
        if keyword in desc_lower:
            score += bonus

    return min(20.0, score)


# ---------------------------------------------------------------------------
# Red-flag detection
# ---------------------------------------------------------------------------


def _detect_red_flags(m: QualityMetrics, stmts: list[FinancialStatement]) -> list[str]:
    """Identify warning signs from financial data."""
    flags: list[str] = []

    # 1. Declining gross margin (2+ consecutive years)
    gm = [g for g in m.gross_margin if not np.isnan(g)]
    if len(gm) >= 3:
        if all(gm[i] < gm[i - 1] - 0.02 for i in range(len(gm) - 2, len(gm))):
            flags.append("Gross margin declining for 2+ consecutive years – possible competitive pressure.")

    # 2. High and rising debt
    de = [d for d in m.debt_to_equity if not np.isnan(d)]
    if de and de[-1] > DEBT_TO_EQUITY_HIGH:
        flags.append(f"Debt-to-equity ratio is high ({de[-1]:.2f}) – elevated financial risk.")

    # 3. Negative FCF
    fcf_conv = [f for f in m.fcf_conversion if not np.isnan(f)]
    if fcf_conv and any(f < 0 for f in fcf_conv[-3:]):
        flags.append("Negative free cash flow in recent periods – weak cash generation.")

    # 4. Share dilution
    buybacks = [b for b in m.shares_buyback_rate if not np.isnan(b)]
    if buybacks and any(b < -0.03 for b in buybacks[-3:]):
        flags.append("Significant share dilution (>3%) in recent years.")

    # 5. Inconsistent earnings
    earn_g = [e for e in m.earnings_growth_yoy if not np.isnan(e) and abs(e) < 5.0]
    if earn_g and len(earn_g) >= 3:
        positive_count = sum(1 for e in earn_g if e > 0)
        if positive_count < len(earn_g) * 0.6:
            flags.append("Earnings growth inconsistent – more declines than increases.")

    # 6. Extreme ROE (possible financial engineering)
    roe_vals = [r for r in m.roe if not np.isnan(r)]
    if roe_vals and np.mean(roe_vals) > 0.50 and de and de[-1] > 1.0:
        flags.append("Extremely high ROE driven by leverage rather than operational excellence.")

    return flags


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------


def _generate_summary(
    ticker: str,
    score: QualityScore,
    metrics: QualityMetrics,
    stmts: list[FinancialStatement],
) -> str:
    """Generate a human-readable quality summary."""
    parts: list[str] = []

    # Overall rating
    if score.overall >= 80:
        rating = "Excellent"
    elif score.overall >= 65:
        rating = "Good"
    elif score.overall >= 50:
        rating = "Average"
    elif score.overall >= 35:
        rating = "Below Average"
    else:
        rating = "Poor"

    parts.append(f"**{ticker} Quality Rating: {rating} ({score.overall}/100)**")

    # Revenue trend
    rev = [s.revenue for s in stmts if s.revenue > 0]
    if len(rev) >= 2:
        cagr = (rev[-1] / rev[0]) ** (1 / (len(rev) - 1)) - 1
        parts.append(f"- Revenue CAGR: {cagr * 100:.1f}% over {len(rev)} years")

    # ROE
    if metrics.roe:
        avg_roe = np.mean([r for r in metrics.roe if not np.isnan(r)])
        parts.append(f"- Average ROE: {avg_roe * 100:.1f}%")

    # Gross margin
    if metrics.gross_margin:
        avg_gm = np.mean([g for g in metrics.gross_margin if not np.isnan(g)])
        parts.append(f"- Average Gross Margin: {avg_gm * 100:.1f}%")

    # Red flags
    if score.red_flags:
        parts.append("\n**Red Flags:**")
        for flag in score.red_flags:
            parts.append(f"- {flag}")

    # Final verdict
    if score.overall >= 65:
        parts.append(f"\n**Verdict:** {ticker} demonstrates strong quality characteristics. Worth further valuation analysis.")
    elif score.overall >= 50:
        parts.append(f"\n**Verdict:** {ticker} shows moderate quality. Proceed with caution and deeper due diligence.")
    else:
        parts.append(f"\n**Verdict:** {ticker} has significant quality concerns. Investment not recommended without compelling turnaround evidence.")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _empty_report(ticker: str, reason: str) -> QualityReport:
    """Return an empty/default report when analysis cannot be performed."""
    return QualityReport(
        ticker=ticker,
        metrics=QualityMetrics(),
        score=QualityScore(
            overall=0.0,
            profitability=0.0,
            financial_health=0.0,
            growth_consistency=0.0,
            moat_strength=0.0,
            red_flags=[reason],
        ),
        summary=reason,
    )
