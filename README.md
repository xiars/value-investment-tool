# Value Investment Tool (CART)

**Company Analysis & Investment Research Tool** - A Python-based value investing analysis tool that answers two core questions:

1. **Is it a Good Company?** (Quality of Business)
2. **Is it a Good Price?** (Valuation & Margin of Safety)

## Architecture

```
value-investment-tool/
├── src/
│   ├── __init__.py
│   ├── models.py          # Pydantic data models
│   ├── data_fetcher.py    # Data ingestion (yfinance + caching)
│   ├── quality_check.py   # Quality scoring & red-flag detection
│   ├── valuation.py       # DCF, Owner's Earnings, Relative Valuation
│   ├── reporter.py        # JSON & Markdown report generation
│   └── cart.py            # CLI entry point
├── tests/
│   ├── __init__.py
│   └── test_core.py       # Unit tests
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Installation

```bash
cd value-investment-tool
pip install -r requirements.txt
```

For development (includes test dependencies):

```bash
pip install -e ".[dev]"
```

## Usage

### CLI

```bash
# Full analysis (quality + valuation)
python -m src.cart --ticker AAPL

# Quality report only
python -m src.cart --ticker MSFT --report-type quality

# Valuation only
python -m src.cart --ticker GOOGL --report-type valuation

# JSON output
python -m src.cart --ticker TSLA --report-type json

# Save to file
python -m src.cart --ticker AAPL --output aapl_report.md

# Custom assumptions
python -m src.cart --ticker NVDA --wacc 0.10 --growth 0.08

# Verbose logging
python -m src.cart --ticker AAPL --verbose
```

### Report Types

| Type | Description |
|------|-------------|
| `full` | Complete report with quality + valuation (default) |
| `quality` | Company quality analysis only |
| `valuation` | Valuation models only |
| `json` | Machine-readable JSON output |

## Modules

### Data Fetcher (`data_fetcher.py`)
Fetches financial statements (Income Statement, Balance Sheet, Cash Flow) and market data via `yfinance`. Includes:
- Retry logic with exponential backoff
- File-based caching (`~/.cart_cache/`)
- Peer group data for relative valuation

### Quality Analyzer (`quality_check.py`)
Computes a 0-100 quality score based on:
| Dimension | Weight | Key Metrics |
|-----------|--------|-------------|
| Profitability | 30% | ROE, ROIC |
| Financial Health | 25% | D/E, Current Ratio, FCF Conversion |
| Growth Consistency | 20% | Revenue & Earnings YoY Growth |
| Moat Strength | 25% | Gross Margin Stability, Qualitative Cues |

Red-flag detection includes: margin erosion, high leverage, negative FCF, share dilution, earnings inconsistency.

### Valuation Engine (`valuation.py`)
Three complementary valuation models:
- **DCF**: Discounted Cash Flow with terminal value (Gordon Growth)
- **Owner's Earnings**: Buffett-style (Net Income + D&A - CapEx)
- **Relative Valuation**: Peer PE/PB comparison

Outputs include:
- Intrinsic value range
- Margin of Safety
- Sensitivity analysis (WACC & growth rate)

### Report Generator (`reporter.py`)
Generates structured output in Markdown or JSON format. Reports include:
- Executive Summary with market overview
- Quality scores and key metrics
- Valuation conclusions with accumulation zones
- Regulatory disclaimer

## Testing

```bash
pip install pytest pytest-cov
python -m pytest tests/ -v
```

## Sample Output

See `samples/` directory for example reports.

## Disclaimer

**This tool is for educational purposes only and does not constitute financial advice.** Past performance is not indicative of future results. Always conduct your own due diligence before making investment decisions.
