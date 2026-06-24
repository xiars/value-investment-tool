"""
Pydantic data models for the Company Analysis & Investment Research Tool (CART).

All data structures flowing between modules are defined here for type safety
and serialization consistency.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Fundamental data containers
# ---------------------------------------------------------------------------


class FinancialStatement(BaseModel):
    """A single period's financial statement snapshot."""

    period: str = Field(..., description="Period label, e.g. '2024Q4' or 'FY2024'")
    fiscal_year: int = Field(..., description="Fiscal year")
    revenue: float = Field(..., ge=0, description="Total revenue")
    net_income: float = Field(..., description="Net income")
    operating_income: float = Field(..., description="Operating income / EBIT")
    gross_profit: float = Field(..., description="Gross profit")
    total_assets: float = Field(..., ge=0, description="Total assets")
    total_equity: float = Field(..., description="Shareholders' equity")
    total_debt: float = Field(..., ge=0, description="Total debt")
    current_assets: float = Field(..., ge=0, description="Current assets")
    current_liabilities: float = Field(..., ge=0, description="Current liabilities")
    operating_cash_flow: float = Field(..., description="Operating cash flow")
    capital_expenditure: float = Field(..., ge=0, description="Capital expenditures")
    free_cash_flow: float = Field(..., description="Free cash flow")
    shares_outstanding: float = Field(..., ge=0, description="Shares outstanding (diluted)")
    eps: float = Field(..., description="Earnings per share")
    dividends_per_share: float = Field(default=0.0, description="Dividends per share")
    stock_based_compensation: float = Field(default=0.0, description="Stock-based compensation (non-cash)")

    @field_validator("free_cash_flow", mode="before")
    @classmethod
    def compute_fcf_if_missing(cls, v: Any, info: Any) -> float:
        if v is not None and v != 0.0:
            return float(v)
        ocf = info.data.get("operating_cash_flow", 0.0)
        capex = info.data.get("capital_expenditure", 0.0)
        return ocf - capex


class MarketData(BaseModel):
    """Current market and fundamental metrics for a ticker."""

    ticker: str = Field(..., description="Stock ticker symbol")
    price: float = Field(..., gt=0, description="Current stock price")
    market_cap: Optional[float] = Field(default=None, description="Market capitalisation")
    pe_ratio: Optional[float] = Field(default=None, description="Price-to-earnings ratio")
    pb_ratio: Optional[float] = Field(default=None, description="Price-to-book ratio")
    peg_ratio: Optional[float] = Field(default=None, description="PEG ratio")
    dividend_yield: Optional[float] = Field(default=None, description="Dividend yield (%)")
    beta: Optional[float] = Field(default=None, description="Beta (volatility)")
    sector: Optional[str] = Field(default=None, description="Industry sector")
    industry: Optional[str] = Field(default=None, description="Industry classification")
    fifty_two_week_low: Optional[float] = Field(default=None, description="52-week low")
    fifty_two_week_high: Optional[float] = Field(default=None, description="52-week high")
    volume: Optional[float] = Field(default=None, description="Average volume")
    timestamp: date = Field(default_factory=date.today, description="Data fetch date")


# ---------------------------------------------------------------------------
# Quality analysis models
# ---------------------------------------------------------------------------


class QualityMetrics(BaseModel):
    """Key financial health metrics computed from statements."""

    roe: list[float] = Field(default_factory=list, description="Return on Equity per period")
    roic: list[float] = Field(default_factory=list, description="Return on Invested Capital per period")
    gross_margin: list[float] = Field(default_factory=list, description="Gross margin per period")
    net_margin: list[float] = Field(default_factory=list, description="Net margin per period")
    debt_to_equity: list[float] = Field(default_factory=list, description="D/E ratio per period")
    current_ratio: list[float] = Field(default_factory=list, description="Current ratio per period")
    fcf_conversion: list[float] = Field(default_factory=list, description="FCF / Net Income per period")
    revenue_growth_yoy: list[float] = Field(default_factory=list, description="YoY revenue growth %")
    earnings_growth_yoy: list[float] = Field(default_factory=list, description="YoY earnings growth %")
    shares_buyback_rate: list[float] = Field(default_factory=list, description="Share count change %")
    roe_adjusted: list[float] = Field(default_factory=list, description="ROE adjusted for SBC (non-GAAP)")
    roic_adjusted: list[float] = Field(default_factory=list, description="ROIC adjusted for SBC (non-GAAP)")
    sbc_to_revenue_ratio: list[float] = Field(default_factory=list, description="SBC / Revenue per period")


class QualityScore(BaseModel):
    """Composite quality score with sub-scores."""

    overall: float = Field(..., ge=0, le=100, description="Overall quality score 0-100")
    profitability: float = Field(..., ge=0, le=100)
    financial_health: float = Field(..., ge=0, le=100)
    growth_consistency: float = Field(..., ge=0, le=100)
    moat_strength: float = Field(..., ge=0, le=100, description="Economic moat rating")
    red_flags: list[str] = Field(default_factory=list, description="Detected warning signs")


class QualityReport(BaseModel):
    """Full quality analysis output."""

    ticker: str
    metrics: QualityMetrics
    score: QualityScore
    summary: str = Field(default="", description="Human-readable summary")


# ---------------------------------------------------------------------------
# Valuation models
# ---------------------------------------------------------------------------


class DCFAssumptions(BaseModel):
    """Assumptions for Discounted Cash Flow model."""

    free_cash_flow: float = Field(..., description="Base year FCF")
    growth_rate: float = Field(default=0.05, description="Annual growth rate (5 years)")
    terminal_growth_rate: float = Field(default=0.025, description="Terminal/perpetual growth rate")
    wacc: float = Field(default=0.09, description="Weighted Average Cost of Capital")
    projection_years: int = Field(default=5, ge=3, le=10)
    shares_outstanding: float = Field(..., gt=0)


class OwnerEarningsAssumptions(BaseModel):
    """Assumptions for Owner's Earnings (Buffett) model."""

    net_income: float = Field(..., description="Trailing net income")
    dda: float = Field(default=0.0, description="Depreciation & Amortisation")
    capex: float = Field(..., ge=0, description="Capital expenditures")
    growth_rate: float = Field(default=0.04, description="Expected growth rate")
    discount_rate: float = Field(default=0.12, description="Required rate of return")
    projection_years: int = Field(default=10, ge=5, le=20)


class SensitivityRow(BaseModel):
    """A single row of sensitivity analysis."""

    variable: str = Field(..., description="Parameter name")
    base_value: float
    variant_values: list[float] = Field(default_factory=list)
    intrinsic_values: list[float] = Field(default_factory=list, description="Corresponding intrinsic values")


class ValuationResult(BaseModel):
    """Aggregated valuation output."""

    ticker: str
    current_price: float
    dcf_value: Optional[float] = None
    owner_earnings_value: Optional[float] = None
    relative_value_range: tuple[float, float] = Field(default=(0.0, 0.0), description="(low, high) from peers")
    intrinsic_value_range: tuple[float, float] = Field(default=(0.0, 0.0), description="Aggregated (low, high)")
    margin_of_safety: float = Field(default=0.0, description="MOS = 1 - price/intrinsic_mid")
    valuation_label: str = Field(default="Unknown", description="Overvalued / Fairly Valued / Undervalued")
    sensitivity: list[SensitivityRow] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Report model
# ---------------------------------------------------------------------------


class InvestmentReport(BaseModel):
    """Final structured investment report."""

    ticker: str
    company_name: str = ""
    generated_at: date = Field(default_factory=date.today)
    market_data: MarketData
    quality: Optional[QualityReport] = None
    valuation: Optional[ValuationResult] = None
    disclaimer: str = (
        "This tool is for educational purposes only and does not constitute financial advice. "
        "Past performance is not indicative of future results. Always conduct your own due diligence "
        "before making investment decisions."
    )


# ---------------------------------------------------------------------------
# Module initialisation helpers
# ---------------------------------------------------------------------------


def create_default_quality_score() -> QualityScore:
    """Return a zero-value quality score for error/empty states."""
    return QualityScore(overall=0.0, profitability=0.0, financial_health=0.0,
                        growth_consistency=0.0, moat_strength=0.0)
