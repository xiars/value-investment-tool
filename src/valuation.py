"""
Valuation Engine Module

Implements multi-model valuation:
  - Discounted Cash Flow (DCF)
  - Owner's Earnings (Buffett-style)
  - Relative Valuation (Peer Comparison)

Produces intrinsic value range, margin of safety, and sensitivity analysis.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .models import (
    DCFAssumptions,
    FinancialStatement,
    MarketData,
    OwnerEarningsAssumptions,
    SensitivityRow,
    ValuationResult,
)

logger = logging.getLogger(__name__)

# Default WACC by industry (simplified)
DEFAULT_WACC: dict[str, float] = {
    "Technology": 0.10,
    "Financial Services": 0.08,
    "Healthcare": 0.09,
    "Consumer Cyclical": 0.10,
    "Consumer Defensive": 0.07,
    "Energy": 0.11,
    "Utilities": 0.06,
    "Real Estate": 0.07,
    "Communication Services": 0.09,
    "Industrials": 0.09,
    "Basic Materials": 0.10,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_valuation(
    ticker: str,
    statements: list[FinancialStatement],
    market: MarketData,
    peers: Optional[list[MarketData]] = None,
    wacc_override: Optional[float] = None,
    growth_override: Optional[float] = None,
) -> ValuationResult:
    """
    Run all valuation models and produce an aggregated result.

    Args:
        ticker: Stock symbol.
        statements: Annual financial statements (sorted newest-first).
        market: Current market data.
        peers: Peer market data for relative valuation.
        wacc_override: Manually override WACC.
        growth_override: Manually override growth rate.

    Returns:
        ValuationResult with intrinsic values, MOS, and sensitivity.
    """
    if not statements:
        return _empty_valuation(ticker, market.price, "No financial data available.")

    latest = statements[0]  # newest statement
    sector = market.sector or ""
    wacc = wacc_override or DEFAULT_WACC.get(sector, 0.09)

    # Estimate base FCF growth from historical
    base_growth = _estimate_growth_rate(statements)
    growth = growth_override or base_growth

    # ---- SBC distortion adjustment ----
    # When stock-based compensation dominates, reported FCF looks healthier than
    # it really is (SBC is non-cash so doesn't reduce OCF, but dilutes shareholders).
    # Use a conservative revenue-based FCF estimate instead.
    sbc_intensity = latest.stock_based_compensation / latest.revenue if latest.revenue > 0 else 0.0
    dcf_fcf = max(latest.free_cash_flow, 0)
    dcf_growth = growth

    if sbc_intensity > 0.30 and not growth_override:
        # Revenue-based FCF estimate: 15% margin is conservative for growth-stage SaaS
        rev_based_fcf = latest.revenue * 0.15
        dcf_fcf = min(dcf_fcf, rev_based_fcf) if dcf_fcf > 0 else rev_based_fcf
        # Cap growth at 20% — high-SBC companies rarely sustain >20% for 5 years
        dcf_growth = min(growth, 0.20)

    # ---- DCF Model ----
    dcf_assumptions = DCFAssumptions(
        free_cash_flow=dcf_fcf,
        growth_rate=dcf_growth,
        terminal_growth_rate=0.025,
        wacc=wacc,
        projection_years=5,
        shares_outstanding=latest.shares_outstanding,
    )
    dcf_value = _dcf_valuation(dcf_assumptions)

    # ---- Owner's Earnings Model ----
    oe_discount = min(wacc + 0.03, 0.15)  # higher required rate for margin of safety
    oe_growth = min(growth, oe_discount - 0.01)  # cap growth below discount rate
    oe_assumptions = OwnerEarningsAssumptions(
        net_income=latest.net_income,
        dda=_estimate_dda(statements),
        capex=latest.capital_expenditure,
        growth_rate=oe_growth,
        discount_rate=oe_discount,
        projection_years=10,
    )
    oe_value = _owner_earnings_valuation(oe_assumptions, latest.shares_outstanding)

    # ---- Relative Valuation ----
    relative_range = _relative_valuation(market, peers) if peers else (market.price * 0.8, market.price * 1.2)

    # ---- Aggregate ----
    intrinsic_low = min(
        dcf_value or float("inf"),
        oe_value or float("inf"),
        relative_range[0],
    )
    intrinsic_high = max(
        dcf_value or 0,
        oe_value or 0,
        relative_range[1],
    )
    intrinsic_mid = (intrinsic_low + intrinsic_high) / 2

    mos = (1 - market.price / intrinsic_mid) if intrinsic_mid > 0 else 0.0

    # Valuation label
    if mos >= 0.20:
        label = "Undervalued"
    elif mos >= 0.0:
        label = "Fairly Valued"
    else:
        label = "Overvalued"

    # ---- Sensitivity Analysis ----
    sensitivity = _run_sensitivity(dcf_assumptions, market.price)

    return ValuationResult(
        ticker=ticker,
        current_price=market.price,
        dcf_value=round(dcf_value, 2) if dcf_value else None,
        owner_earnings_value=round(oe_value, 2) if oe_value else None,
        relative_value_range=(round(relative_range[0], 2), round(relative_range[1], 2)),
        intrinsic_value_range=(round(intrinsic_low, 2), round(intrinsic_high, 2)),
        margin_of_safety=round(mos, 4),
        valuation_label=label,
        sensitivity=sensitivity,
    )


# ---------------------------------------------------------------------------
# DCF Valuation
# ---------------------------------------------------------------------------


def _dcf_valuation(assumptions: DCFAssumptions) -> float:
    """
    Discounted Cash Flow model.

    Projects FCF for N years + terminal value, discounted at WACC.
    Returns per-share intrinsic value.
    """
    fcf = assumptions.free_cash_flow
    g = assumptions.growth_rate
    tg = assumptions.terminal_growth_rate
    wacc = assumptions.wacc
    n = assumptions.projection_years
    shares = assumptions.shares_outstanding

    if fcf <= 0 or wacc <= tg:
        return 0.0

    present_value = 0.0

    # Project explicit period
    for t in range(1, n + 1):
        fcf_t = fcf * ((1 + g) ** t)
        pv = fcf_t / ((1 + wacc) ** t)
        present_value += pv

    # Terminal value (Gordon Growth)
    terminal_fcf = fcf * ((1 + g) ** n) * (1 + tg)
    terminal_value = terminal_fcf / (wacc - tg)
    pv_terminal = terminal_value / ((1 + wacc) ** n)

    enterprise_value = present_value + pv_terminal
    per_share = enterprise_value / shares if shares > 0 else 0.0
    return per_share


# ---------------------------------------------------------------------------
# Owner's Earnings (Buffett) Model
# ---------------------------------------------------------------------------


def _owner_earnings_valuation(assumptions: OwnerEarningsAssumptions, shares: float) -> float:
    """
    Owner's Earnings model (Buffett-style).

    Owner Earnings = Net Income + D&A - CapEx.
    Projects for `projection_years` at growth rate, then perpetuity.
    Discounts at the required rate of return.
    """
    ni = assumptions.net_income
    dda = assumptions.dda
    capex = assumptions.capex
    g = assumptions.growth_rate
    r = assumptions.discount_rate
    n = assumptions.projection_years

    owner_earnings = ni + dda - capex
    if owner_earnings <= 0 or r <= g:
        return 0.0

    pv = 0.0
    for t in range(1, n + 1):
        oe_t = owner_earnings * ((1 + g) ** t)
        pv += oe_t / ((1 + r) ** t)

    # Terminal: perpetuity with no growth (conservative)
    terminal_oe = owner_earnings * ((1 + g) ** n)
    terminal_value = terminal_oe / r
    pv_terminal = terminal_value / ((1 + r) ** n)

    total_value = pv + pv_terminal
    per_share = total_value / shares if shares > 0 else 0.0
    return per_share


# ---------------------------------------------------------------------------
# Relative Valuation
# ---------------------------------------------------------------------------


def _relative_valuation(market: MarketData, peers: list[MarketData]) -> tuple[float, float]:
    """
    Relative valuation: compare PE and PB to peer averages.

    Returns (low_estimate, high_estimate) of intrinsic value per share.
    """
    peer_pes = [p.pe_ratio for p in peers if p.pe_ratio and p.pe_ratio > 0]
    peer_pbs = [p.pb_ratio for p in peers if p.pb_ratio and p.pb_ratio > 0]

    estimates: list[float] = []

    # PE-based: average peer PE * our EPS
    if peer_pes and market.pe_ratio:
        avg_peer_pe = np.mean(peer_pes)
        eps = market.price / market.pe_ratio if market.pe_ratio else 0.0
        pe_estimate = avg_peer_pe * eps
        estimates.append(pe_estimate)

    # PB-based: average peer PB * our book value per share
    if peer_pbs and market.pb_ratio:
        avg_peer_pb = np.mean(peer_pbs)
        bvps = market.price / market.pb_ratio if market.pb_ratio else 0.0
        pb_estimate = avg_peer_pb * bvps
        estimates.append(pb_estimate)

    if not estimates:
        return (market.price * 0.8, market.price * 1.2)

    return (min(estimates) * 0.9, max(estimates) * 1.1)  # 10% margin


# ---------------------------------------------------------------------------
# Sensitivity Analysis
# ---------------------------------------------------------------------------


def _run_sensitivity(dcf_base: DCFAssumptions, current_price: float) -> list[SensitivityRow]:
    """Generate sensitivity rows for WACC and growth rate."""
    rows: list[SensitivityRow] = []

    # WACC sensitivity
    wacc_variants = [dcf_base.wacc - 0.02, dcf_base.wacc - 0.01, dcf_base.wacc,
                     dcf_base.wacc + 0.01, dcf_base.wacc + 0.02]
    wacc_values: list[float] = []
    for w in wacc_variants:
        if w <= dcf_base.terminal_growth_rate:
            wacc_values.append(0.0)
            continue
        a = DCFAssumptions(**{**dcf_base.model_dump(), "wacc": w})
        wacc_values.append(round(_dcf_valuation(a), 2))

    rows.append(SensitivityRow(
        variable="WACC",
        base_value=dcf_base.wacc,
        variant_values=wacc_variants,
        intrinsic_values=wacc_values,
    ))

    # Growth rate sensitivity
    g_base = max(0.0, dcf_base.growth_rate)
    g_variants = sorted(set([max(0.0, g_base - 0.02), max(0.0, g_base - 0.01),
                             g_base, g_base + 0.01, g_base + 0.02]))
    g_values: list[float] = []
    for g in g_variants:
        a = DCFAssumptions(**{**dcf_base.model_dump(), "growth_rate": g, "terminal_growth_rate": 0.025})
        g_values.append(round(_dcf_valuation(a), 2))

    rows.append(SensitivityRow(
        variable="Growth Rate",
        base_value=dcf_base.growth_rate,
        variant_values=g_variants,
        intrinsic_values=g_values,
    ))

    return rows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _estimate_growth_rate(statements: list[FinancialStatement]) -> float:
    """Estimate historical FCF/revenue growth rate from statements."""
    if len(statements) < 2:
        return 0.05  # default

    # Use FCF growth if available and reasonable
    fcf_values = [s.free_cash_flow for s in statements if s.free_cash_flow > 0]
    if len(fcf_values) >= 2:
        cagr = (fcf_values[0] / fcf_values[-1]) ** (1 / (len(fcf_values) - 1)) - 1
        if cagr > 0.05:
            return max(0.0, min(cagr, 0.30))  # cap at 30%

    # Fallback to revenue growth (better for young/growing companies)
    rev_values = [s.revenue for s in statements if s.revenue > 0]
    if len(rev_values) >= 2:
        cagr = (rev_values[0] / rev_values[-1]) ** (1 / (len(rev_values) - 1)) - 1
        return max(0.02, min(cagr, 0.30))  # floor at 2%, cap at 30%

    return 0.05


def _estimate_dda(statements: list[FinancialStatement]) -> float:
    """Estimate depreciation & amortisation (rough approximation)."""
    # D&A is typically embedded in operating cash flow vs net income difference
    latest = statements[0]
    # Rough estimate: OCF - NI (if positive) as proxy for non-cash charges
    dda = latest.operating_cash_flow - latest.net_income
    return max(0.0, dda)


def _empty_valuation(ticker: str, price: float, reason: str) -> ValuationResult:
    """Return an empty valuation result."""
    return ValuationResult(
        ticker=ticker,
        current_price=price,
        valuation_label="Unknown",
        intrinsic_value_range=(0.0, 0.0),
    )
