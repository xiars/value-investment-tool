"""
Unit tests for CART calculation logic.

Run with: python -m pytest tests/ -v
"""

from __future__ import annotations

import math

import pytest

from src.models import (
    DCFAssumptions,
    FinancialStatement,
    MarketData,
    OwnerEarningsAssumptions,
    QualityMetrics,
    QualityReport,
    QualityScore,
    SensitivityRow,
)
from src.quality_check import analyze_company_quality, _compute_metrics, _detect_red_flags, _score_profitability
from src.reporter import generate_report, to_json, to_markdown
from src.valuation import (
    _dcf_valuation,
    _owner_earnings_valuation,
    _relative_valuation,
    analyze_valuation,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_stmt(
    year: int,
    revenue: float = 1000,
    net_income: float = 100,
    operating_income: float = 120,
    gross_profit: float = 500,
    total_assets: float = 2000,
    total_equity: float = 500,
    total_debt: float = 200,
    current_assets: float = 600,
    current_liabilities: float = 300,
    operating_cash_flow: float = 150,
    capex: float = 50,
    free_cash_flow: float = 100,
    shares: float = 100,
    eps: float = 1.0,
) -> FinancialStatement:
    return FinancialStatement(
        period=f"FY{year}",
        fiscal_year=year,
        revenue=revenue,
        net_income=net_income,
        operating_income=operating_income,
        gross_profit=gross_profit,
        total_assets=total_assets,
        total_equity=total_equity,
        total_debt=total_debt,
        current_assets=current_assets,
        current_liabilities=current_liabilities,
        operating_cash_flow=operating_cash_flow,
        capital_expenditure=capex,
        free_cash_flow=free_cash_flow,
        shares_outstanding=shares,
        eps=eps,
        dividends_per_share=0.0,
    )


@pytest.fixture
def good_company_stmts() -> list[FinancialStatement]:
    """Simulate a consistently growing, high-quality company (5 years)."""
    stmts = []
    for i, year in enumerate([2020, 2021, 2022, 2023, 2024]):
        factor = 1.0 + i * 0.15
        stmts.append(_make_stmt(
            year=year,
            revenue=1000 * factor,
            net_income=120 * factor,
            operating_income=150 * factor,
            gross_profit=550 * factor,
            total_assets=2000 * factor,
            total_equity=600 * factor,
            total_debt=100,  # constant low debt
            current_assets=600 * factor,
            current_liabilities=250 * factor,
            operating_cash_flow=160 * factor,
            capex=40,
            free_cash_flow=120 * factor,
            shares=100 * (1.0 - i * 0.01),  # mild buyback
            eps=1.2 * factor,
        ))
    return stmts


@pytest.fixture
def bad_company_stmts() -> list[FinancialStatement]:
    """Simulate a declining, debt-heavy company."""
    stmts = []
    for i, year in enumerate([2020, 2021, 2022, 2023, 2024]):
        factor = 1.0 - i * 0.10
        stmts.append(_make_stmt(
            year=year,
            revenue=1000 * factor,
            net_income=100 * factor - i * 20,
            operating_income=80 * factor,
            gross_profit=300 * factor,
            total_assets=2000 * factor,
            total_equity=max(50, 500 * factor - i * 100),
            total_debt=200 + i * 100,
            current_assets=400 * factor,
            current_liabilities=350 + i * 50,
            operating_cash_flow=80 * factor,
            capex=60,
            free_cash_flow=20 * factor,
            shares=100 + i * 5,  # dilution
            eps=0.5 * factor,
        ))
    return stmts


@pytest.fixture
def sample_market() -> MarketData:
    return MarketData(
        ticker="TEST",
        price=150.0,
        market_cap=1_500_000_000_000,
        pe_ratio=25.0,
        pb_ratio=5.0,
        peg_ratio=1.5,
        dividend_yield=0.005,
        beta=1.2,
        sector="Technology",
        industry="Consumer Electronics",
        fifty_two_week_low=120.0,
        fifty_two_week_high=180.0,
        volume=50_000_000,
    )


# ---------------------------------------------------------------------------
# Model validation tests
# ---------------------------------------------------------------------------


class TestFinancialStatement:
    def test_valid_statement(self) -> None:
        stmt = _make_stmt(2024)
        assert stmt.fiscal_year == 2024
        assert stmt.revenue == 1000

    def test_fcf_auto_compute(self) -> None:
        stmt = FinancialStatement(
            period="FY2024",
            fiscal_year=2024,
            revenue=1000,
            net_income=100,
            operating_income=120,
            gross_profit=500,
            total_assets=2000,
            total_equity=500,
            total_debt=200,
            current_assets=600,
            current_liabilities=300,
            operating_cash_flow=150,
            capital_expenditure=50,
            free_cash_flow=0.0,  # will be auto-computed
            shares_outstanding=100,
            eps=1.0,
        )
        assert stmt.free_cash_flow == 100.0  # OCF - CapEx

    def test_negative_revenue_raises(self) -> None:
        with pytest.raises(Exception):
            _make_stmt(2024, revenue=-100)


class TestMarketData:
    def test_market_data_valid(self, sample_market: MarketData) -> None:
        assert sample_market.price == 150.0
        assert sample_market.pe_ratio == 25.0

    def test_zero_price_raises(self) -> None:
        with pytest.raises(Exception):
            MarketData(ticker="BAD", price=0.0)


# ---------------------------------------------------------------------------
# Quality Check tests
# ---------------------------------------------------------------------------


class TestQualityMetricsComputation:
    def test_compute_metrics_good_company(self, good_company_stmts: list[FinancialStatement]) -> None:
        metrics = _compute_metrics(good_company_stmts)
        assert len(metrics.roe) == 5
        assert len(metrics.roic) == 5
        # Good company should have positive ROE
        assert all(r > 0 for r in metrics.roe)
        # Revenue growth should be positive
        assert all(g > 0 for g in metrics.revenue_growth_yoy)

    def test_compute_metrics_bad_company(self, bad_company_stmts: list[FinancialStatement]) -> None:
        metrics = _compute_metrics(bad_company_stmts)
        # Should have declining metrics
        assert metrics.roe[-1] < metrics.roe[0]


class TestQualityScoring:
    def test_good_company_score(self, good_company_stmts: list[FinancialStatement]) -> None:
        report = analyze_company_quality("GOOD", good_company_stmts, "A leading technology company with strong brand")
        assert report.score.overall >= 60
        assert report.score.profitability >= 50
        assert len(report.score.red_flags) == 0

    def test_bad_company_score(self, bad_company_stmts: list[FinancialStatement]) -> None:
        report = analyze_company_quality("BAD", bad_company_stmts, "")
        assert report.score.overall < 60
        assert len(report.score.red_flags) > 0

    def test_insufficient_data(self) -> None:
        report = analyze_company_quality("TINY", [_make_stmt(2024)])
        assert report.score.overall == 0.0

    def test_red_flags_detection(self, bad_company_stmts: list[FinancialStatement]) -> None:
        metrics = _compute_metrics(bad_company_stmts)
        flags = _detect_red_flags(metrics, bad_company_stmts)
        assert len(flags) > 0


# ---------------------------------------------------------------------------
# Valuation tests
# ---------------------------------------------------------------------------


class TestDCFValuation:
    def test_dcf_basic(self) -> None:
        assumptions = DCFAssumptions(
            free_cash_flow=100,
            growth_rate=0.05,
            terminal_growth_rate=0.025,
            wacc=0.09,
            projection_years=5,
            shares_outstanding=100,
        )
        value = _dcf_valuation(assumptions)
        assert value > 0
        assert math.isfinite(value)

    def test_dcf_zero_fcf(self) -> None:
        assumptions = DCFAssumptions(
            free_cash_flow=0,
            growth_rate=0.05,
            terminal_growth_rate=0.025,
            wacc=0.09,
            projection_years=5,
            shares_outstanding=100,
        )
        value = _dcf_valuation(assumptions)
        assert value == 0.0

    def test_dcf_higher_growth_increases_value(self) -> None:
        base = DCFAssumptions(free_cash_flow=100, growth_rate=0.03, terminal_growth_rate=0.025,
                              wacc=0.09, projection_years=5, shares_outstanding=100)
        high_growth = DCFAssumptions(free_cash_flow=100, growth_rate=0.08, terminal_growth_rate=0.025,
                                     wacc=0.09, projection_years=5, shares_outstanding=100)
        assert _dcf_valuation(high_growth) > _dcf_valuation(base)

    def test_dcf_higher_wacc_decreases_value(self) -> None:
        low_wacc = DCFAssumptions(free_cash_flow=100, growth_rate=0.05, terminal_growth_rate=0.025,
                                  wacc=0.07, projection_years=5, shares_outstanding=100)
        high_wacc = DCFAssumptions(free_cash_flow=100, growth_rate=0.05, terminal_growth_rate=0.025,
                                   wacc=0.12, projection_years=5, shares_outstanding=100)
        assert _dcf_valuation(low_wacc) > _dcf_valuation(high_wacc)

    def test_dcf_wacc_le_terminal_growth_returns_zero(self) -> None:
        assumptions = DCFAssumptions(
            free_cash_flow=100,
            growth_rate=0.05,
            terminal_growth_rate=0.10,
            wacc=0.09,
            projection_years=5,
            shares_outstanding=100,
        )
        assert _dcf_valuation(assumptions) == 0.0


class TestOwnerEarnings:
    def test_owner_earnings_basic(self) -> None:
        assumptions = OwnerEarningsAssumptions(
            net_income=100,
            dda=30,
            capex=50,
            growth_rate=0.04,
            discount_rate=0.12,
            projection_years=10,
        )
        value = _owner_earnings_valuation(assumptions, shares=100)
        assert value > 0

    def test_owner_earnings_negative_returns_zero(self) -> None:
        assumptions = OwnerEarningsAssumptions(
            net_income=50,
            dda=10,
            capex=100,  # capex > NI + DDA => negative owner earnings
            growth_rate=0.04,
            discount_rate=0.12,
            projection_years=10,
        )
        value = _owner_earnings_valuation(assumptions, shares=100)
        assert value == 0.0


class TestRelativeValuation:
    def test_relative_valuation(self, sample_market: MarketData) -> None:
        peers = [
            MarketData(ticker="P1", price=200, pe_ratio=20.0),
            MarketData(ticker="P2", price=300, pe_ratio=30.0),
            MarketData(ticker="P3", price=250, pe_ratio=25.0),
        ]
        low, high = _relative_valuation(sample_market, peers)
        assert low > 0
        assert high > low

    def test_relative_valuation_empty_peers(self, sample_market: MarketData) -> None:
        low, high = _relative_valuation(sample_market, [])
        assert low == sample_market.price * 0.8
        assert high == sample_market.price * 1.2


class TestAnalyzeValuation:
    def test_full_valuation(self, good_company_stmts: list[FinancialStatement], sample_market: MarketData) -> None:
        result = analyze_valuation("TEST", good_company_stmts, sample_market)
        assert result.ticker == "TEST"
        assert result.dcf_value is not None
        assert result.valuation_label in ("Undervalued", "Fairly Valued", "Overvalued")
        assert len(result.sensitivity) == 2  # WACC + Growth Rate

    def test_valuation_no_statements(self, sample_market: MarketData) -> None:
        result = analyze_valuation("TEST", [], sample_market)
        assert result.valuation_label == "Unknown"


# ---------------------------------------------------------------------------
# Report Generation tests
# ---------------------------------------------------------------------------


class TestReportGeneration:
    def test_generate_full_report(self, sample_market: MarketData, good_company_stmts: list[FinancialStatement]) -> None:
        quality = analyze_company_quality("TEST", good_company_stmts, "A leading technology company")
        valuation = analyze_valuation("TEST", good_company_stmts, sample_market)
        report = generate_report("TEST", "Test Company", sample_market, quality, valuation)

        assert report.ticker == "TEST"
        assert report.company_name == "Test Company"
        assert report.quality is not None
        assert report.valuation is not None

    def test_to_json(self, sample_market: MarketData, good_company_stmts: list[FinancialStatement]) -> None:
        quality = analyze_company_quality("TEST", good_company_stmts, "A leading technology company")
        valuation = analyze_valuation("TEST", good_company_stmts, sample_market)
        report = generate_report("TEST", "Test Company", sample_market, quality, valuation)
        json_str = to_json(report)
        assert "TEST" in json_str
        assert "disclaimer" in json_str

    def test_to_markdown(self, sample_market: MarketData, good_company_stmts: list[FinancialStatement]) -> None:
        quality = analyze_company_quality("TEST", good_company_stmts, "A leading technology company")
        valuation = analyze_valuation("TEST", good_company_stmts, sample_market)
        report = generate_report("TEST", "Test Company", sample_market, quality, valuation)
        md = to_markdown(report)
        assert "TEST" in md
        assert "质量分析" in md
        assert "估值分析" in md
        assert "免责声明" in md
        assert "educational purposes" in md

    def test_partial_report(self, sample_market: MarketData) -> None:
        """Report with only market data should not crash."""
        report = generate_report("TEST", "Test Co", sample_market, quality=None, valuation=None)
        md = to_markdown(report)
        assert "数据不足" in md


# ---------------------------------------------------------------------------
# Sensitivity Analysis tests
# ---------------------------------------------------------------------------

class TestSensitivity:
    def test_sensitivity_row_model(self) -> None:
        row = SensitivityRow(
            variable="WACC",
            base_value=0.09,
            variant_values=[0.07, 0.08, 0.09, 0.10, 0.11],
            intrinsic_values=[150.0, 140.0, 130.0, 120.0, 110.0],
        )
        assert len(row.variant_values) == 5
        assert len(row.intrinsic_values) == 5
