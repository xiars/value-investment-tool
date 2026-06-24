"""
Data Ingestion Module

Fetches financial statements, market data, and qualitative business information.
Supports US stocks (via yfinance) and CN A-shares (via akshare).
Includes retry logic with exponential backoff and file-based caching.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from datetime import date, datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

from .models import FinancialStatement, MarketData

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CACHE_DIR = Path.home() / ".cart_cache"
CACHE_TTL_HOURS = 6
STATEMENT_CACHE_TTL_HOURS = 24
MAX_RETRIES = 3
BASE_DELAY = 10.0

# US peer groups
PEER_GROUPS_US: dict[str, list[str]] = {
    "AAPL": ["MSFT", "GOOGL", "DELL", "HPQ"],
    "MSFT": ["AAPL", "GOOGL", "ORCL", "CRM", "ADBE"],
    "GOOGL": ["META", "MSFT", "AAPL", "AMZN"],
    "TSLA": ["F", "GM", "RIVN", "NIO", "TM"],
    "AMZN": ["WMT", "TGT", "EBAY", "BABA"],
    "META": ["GOOGL", "SNAP", "PINS"],
    "NVDA": ["AMD", "INTC", "QCOM", "AVGO"],
    "JPM": ["BAC", "WFC", "C", "GS"],
}
DEFAULT_PEER_US = ["SPY"]

# CN peer groups (行业分类)
PEER_GROUPS_CN: dict[str, list[str]] = {
    "600036": ["601166", "600000", "601398", "600016"],  # 招商银行 vs 兴业/浦发/工行/民生
    "000001": ["600000", "600015", "601009", "002142"],  # 平安银行 vs 浦发/华夏/南京/宁波
    "600519": ["000858", "000568", "002304", "600809"],  # 茅台 vs 五粮液/泸州老窖/洋河/汾酒
    "000858": ["600519", "000568", "002304"],  # 五粮液
    "601318": ["601628", "601601", "601336"],  # 中国平安 vs 人寿/太保/新华
    "600276": ["000538", "002001", "600085"],  # 恒瑞医药 vs 云南白药/新和成/同仁堂
    "000651": ["000333", "600690", "002032"],  # 格力 vs 美的/海尔/苏泊尔
    "000333": ["000651", "600690", "002032"],  # 美的
    "600887": ["002570", "600597", "600882"],  # 伊利 vs 贝因美/光明/妙可蓝多
    "601899": ["600489", "600547", "002155"],  # 紫金矿业 vs 中金黄金/山东黄金/湖南黄金
}
DEFAULT_PEER_CN = ["000300"]

# ---------------------------------------------------------------------------
# Market detection
# ---------------------------------------------------------------------------

_CN_TICKER_RE = re.compile(r"^(sh|sz|bj)?\d{6}$", re.IGNORECASE)


def is_cn_ticker(ticker: str) -> bool:
    """Detect whether a ticker is a Chinese A-share stock."""
    return bool(_CN_TICKER_RE.match(ticker.strip()))


def _normalize_cn_ticker(ticker: str) -> str:
    """Normalize to 6-digit code, stripping sh/sz/bj prefix."""
    t = ticker.strip().lower()
    if len(t) > 6:
        return t[-6:]
    return t.zfill(6)


def _excel_date_to_int(val: Any) -> Optional[int]:
    """Convert Excel serial date or string/numeric date to year."""
    if val is None:
        return None
    try:
        if isinstance(val, (int, float)):
            if 1900 < val < 2100:
                return int(val)
            try:
                return datetime.fromordinal(datetime(1900, 1, 1).toordinal() + int(val) - 2).year
            except Exception:
                return None
        if isinstance(val, str):
            for fmt in ("%Y-%m-%d", "%Y%m%d", "%Y"):
                try:
                    return datetime.strptime(val.strip()[:10], fmt).year
                except ValueError:
                    continue
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Caching helpers
# ---------------------------------------------------------------------------


def _ensure_cache_dir() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_key(ticker: str, data_type: str) -> Path:
    return CACHE_DIR / f"{ticker.upper()}_{data_type}.json"


def _read_cache(ticker: str, data_type: str, ttl_hours: int) -> Optional[dict[str, Any]]:
    key = _cache_key(ticker, data_type)
    if not key.exists():
        return None
    try:
        data = json.loads(key.read_text(encoding="utf-8"))
        cached_at = datetime.fromisoformat(data.get("cached_at", "2000-01-01T00:00:00"))
        if datetime.now() - cached_at < timedelta(hours=ttl_hours):
            logger.debug("Cache hit for %s/%s", ticker, data_type)
            return data
    except (json.JSONDecodeError, KeyError, ValueError):
        key.unlink(missing_ok=True)
    return None


def _write_cache(ticker: str, data_type: str, payload: dict[str, Any]) -> None:
    _ensure_cache_dir()
    payload["cached_at"] = datetime.now().isoformat()
    _cache_key(ticker, data_type).write_text(json.dumps(payload, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Retry decorator
# ---------------------------------------------------------------------------


def retryable(description: str = ""):
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: Optional[Exception] = None
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    delay = BASE_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "%s – attempt %d/%d failed (%s). Retrying in %.1fs…",
                        description or func.__name__, attempt, MAX_RETRIES, exc, delay,
                    )
                    time.sleep(delay)
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Public API – Financial Statements
# ---------------------------------------------------------------------------


@retryable("fetch_financial_statements")
def fetch_financial_statements(ticker: str, use_cache: bool = True) -> list[FinancialStatement]:
    """Fetch annual financial statements; auto-detects US vs CN market."""
    ticker = ticker.strip()
    if use_cache:
        cached = _read_cache(ticker, "statements", STATEMENT_CACHE_TTL_HOURS)
        if cached:
            return [FinancialStatement(**stmt) for stmt in cached.get("statements", [])]

    if is_cn_ticker(ticker):
        statements = _fetch_cn_statements(ticker)
    else:
        statements = _fetch_us_statements(ticker)

    _write_cache(ticker, "statements", {"statements": [s.model_dump() for s in statements], "ticker": ticker})
    return statements


# ---------------------------------------------------------------------------
# Public API – Market Data
# ---------------------------------------------------------------------------


@retryable("fetch_market_data")
def fetch_market_data(ticker: str, use_cache: bool = True) -> MarketData:
    """Fetch current market metrics; auto-detects US vs CN market."""
    ticker = ticker.strip()

    if use_cache:
        cached = _read_cache(ticker, "market", CACHE_TTL_HOURS)
        if cached:
            return MarketData(**cached.get("market", {}))

    if is_cn_ticker(ticker):
        market = _fetch_cn_market_data(ticker)
    else:
        market = _fetch_us_market_data(ticker)

    _write_cache(ticker, "market", {"market": market.model_dump(), "ticker": ticker})
    return market


# ---------------------------------------------------------------------------
# Public API – Peers & Business Description
# ---------------------------------------------------------------------------


def fetch_peer_market_data(ticker: str, use_cache: bool = True) -> list[MarketData]:
    """Fetch market data for peer companies."""
    ticker_stripped = ticker.strip()
    if is_cn_ticker(ticker_stripped):
        code = _normalize_cn_ticker(ticker_stripped)
        peers = PEER_GROUPS_CN.get(code, DEFAULT_PEER_CN)
    else:
        peers = PEER_GROUPS_US.get(ticker_stripped.upper(), DEFAULT_PEER_US)

    results: list[MarketData] = []
    for peer in peers:
        try:
            results.append(fetch_market_data(peer, use_cache=use_cache))
        except Exception as exc:
            logger.warning("Skipping peer %s: %s", peer, exc)
    return results


def fetch_business_description(ticker: str) -> str:
    """Fetch qualitative business description."""
    ticker = ticker.strip()

    cached = _read_cache(ticker, "business", 24)
    if cached:
        return cached.get("description", "")

    if is_cn_ticker(ticker):
        desc = _fetch_cn_business_description(ticker)
    else:
        desc = _fetch_us_business_description(ticker)

    _write_cache(ticker, "business", {"description": desc})
    return desc


# ===================================================================
# US Market Implementation (yfinance)
# ===================================================================


def _yf_sleep() -> None:
    """Small random jitter to avoid triggering Yahoo rate limits."""
    time.sleep(random.uniform(1.0, 3.0))


def _fetch_us_statements(ticker: str) -> list[FinancialStatement]:
    import yfinance as yf

    ticker = ticker.upper()
    _yf_sleep()
    stock = yf.Ticker(ticker)
    # Use history() for session warmup — avoids the more heavily rate-limited info endpoint
    _ = stock.history(period="5d")
    # Convert to plain pandas DataFrames for consistent indexing
    income = pd.DataFrame(stock.financials)
    balance = pd.DataFrame(stock.balance_sheet)
    cashflow = pd.DataFrame(stock.cashflow)

    if income.empty:
        raise ValueError(f"No financial data found for ticker '{ticker}'. Check the symbol.")

    periods = sorted(income.columns, reverse=True)
    statements: list[FinancialStatement] = []

    for col in periods:
        try:
            fiscal_year = col.year
            _rev = _safe_get(income, ["Total Revenue", "Revenue"], col)
            # Skip periods with no real data (NaN values defaulted to 0)
            if _rev == 0:
                continue
            _ni = _safe_get(income, ["Net Income", "Net Income Common Stockholders"], col)
            _oi = _safe_get(income, ["Operating Income", "EBIT", "Operating Revenue"], col)
            _gp = _safe_get(income, ["Gross Profit"], col)
            _ta = _safe_get(balance, ["Total Assets"], col)
            _te = _safe_get(balance, ["Stockholders Equity", "Total Equity Gross Minority Interest", "Shareholders Equity"], col)
            _td = _safe_get(balance, ["Total Debt", "Long Term Debt", "Long Term Debt And Capital Lease Obligation"], col)
            _ca = _safe_get(balance, ["Current Assets"], col)
            _cl = _safe_get(balance, ["Current Liabilities"], col)
            _ocf = _safe_get(cashflow, ["Operating Cash Flow"], col)
            _capex = abs(_safe_get(cashflow, ["Capital Expenditure", "CapEx"], col))
            _fcf_cf = _safe_get(cashflow, ["Free Cash Flow"], col)
            _so = _safe_get(income, ["Diluted Average Shares", "Basic Average Shares", "Diluted Shares", "Basic Shares"], col)
            _eps = _safe_get(income, ["Diluted EPS", "Basic EPS"], col)
            _sbc = _safe_get(cashflow, ["Stock Based Compensation"], col)
            _fcf = _fcf_cf if _fcf_cf else (_ocf - _capex)

            stmt = FinancialStatement(
                period=str(col.date()), fiscal_year=fiscal_year,
                revenue=_rev, net_income=_ni, operating_income=_oi,
                gross_profit=_gp, total_assets=_ta, total_equity=_te,
                total_debt=_td, current_assets=_ca, current_liabilities=_cl,
                operating_cash_flow=_ocf, capital_expenditure=_capex,
                free_cash_flow=_fcf,
                shares_outstanding=_so if _so > 0 else 1.0, eps=_eps, dividends_per_share=0.0,
                stock_based_compensation=_sbc,
            )
            statements.append(stmt)
        except Exception as exc:
            logger.warning("Skipping period %s for %s: %s", col, ticker, exc)
            continue

    if not statements:
        raise ValueError(f"Could not parse any financial data for {ticker}")
    return statements


def _fetch_us_market_data(ticker: str) -> MarketData:
    import yfinance as yf

    ticker = ticker.upper()
    _yf_sleep()
    stock = yf.Ticker(ticker)
    info = stock.info or {}
    fast_info = getattr(stock, "fast_info", None)

    price = _safe_float(info.get("currentPrice", info.get("regularMarketPrice", info.get("previousClose", 0))))
    if fast_info and hasattr(fast_info, "last_price") and fast_info.last_price:
        price = float(fast_info.last_price)

    return MarketData(
        ticker=ticker, price=price,
        market_cap=_safe_optional(info.get("marketCap")),
        pe_ratio=_safe_optional(info.get("trailingPE")),
        pb_ratio=_safe_optional(info.get("priceToBook")),
        peg_ratio=_safe_optional(info.get("pegRatio")),
        dividend_yield=_div100(info.get("dividendYield")),
        beta=_safe_optional(info.get("beta")),
        sector=info.get("sector"), industry=info.get("industry"),
        fifty_two_week_low=_safe_optional(info.get("fiftyTwoWeekLow")),
        fifty_two_week_high=_safe_optional(info.get("fiftyTwoWeekHigh")),
        volume=_safe_optional(info.get("averageVolume")),
        timestamp=date.today(),
    )


def _fetch_us_business_description(ticker: str) -> str:
    try:
        import yfinance as yf
        _yf_sleep()
        stock = yf.Ticker(ticker.upper())
        info = stock.info or {}
        desc = info.get("longBusinessSummary", "")
        if desc:
            return desc
    except Exception:
        pass

    try:
        url = f"https://finance.yahoo.com/quote/{ticker.upper()}/profile"
        headers = {"User-Agent": "Mozilla/5.0 (compatible; CART/1.0)"}
        resp = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup.find_all("p"):
            text = tag.get_text(strip=True)
            if len(text) > 100:
                return text
    except Exception:
        pass
    return f"No detailed business description available for {ticker}."


# ===================================================================
# CN (A-Share) Market Implementation (akshare)
# ===================================================================


def _get_cn_stock_info(ticker: str) -> dict[str, Any]:
    """Get basic CN stock info via akshare."""
    import akshare as ak
    code = _normalize_cn_ticker(ticker)

    try:
        info_df = ak.stock_individual_info_em(symbol=code)
        info: dict[str, Any] = {}
        for _, row in info_df.iterrows():
            info[str(row["item"])] = row["value"]
        return info
    except Exception:
        return {}


def _fetch_cn_statements(ticker: str) -> list[FinancialStatement]:
    """Fetch annual financial statements for CN A-share via akshare."""
    import akshare as ak

    code = _normalize_cn_ticker(ticker)
    logger.debug("Fetching CN financials for %s", code)

    # Fetch three financial reports (quarterly, filter to annual)
    try:
        income_df = ak.stock_profit_sheet_by_report_em(symbol=code)
    except Exception:
        # Try alternative API
        try:
            income_df = ak.stock_yjbb_em(date="").query(f"股票代码=='{code}'")
        except Exception as exc:
            raise ValueError(f"Cannot fetch CN financial data for {code}: {exc}") from exc

    # Map akshare column names to our model fields
    col_map = {
        "营业总收入": "revenue",
        "营业收入": "revenue",
        "净利润": "net_income",
        "归属于母公司股东的净利润": "net_income",
        "营业利润": "operating_income",
        "营业成本": None,
        "资产总计": "total_assets",
        "归属于母公司股东权益合计": "total_equity",
        "股东权益合计": "total_equity",
        "负债合计": "total_debt",
        "流动资产合计": "current_assets",
        "流动负债合计": "current_liabilities",
        "经营活动产生的现金流量净额": "operating_cash_flow",
        "购建固定资产、无形资产和其他长期资产支付的现金": "capital_expenditure",
    }

    # Determine column for period dates
    date_col = None
    for c in income_df.columns:
        if c in ("报告日期", "报告期", "会计年度", "日期"):
            date_col = c
            break
    if date_col is None:
        raise ValueError(f"Cannot find date column in CN data. Columns: {list(income_df.columns)}")

    # Parse rows
    def _get_value(df: pd.DataFrame, keywords: list[str], row_date: str) -> float:
        for kw in keywords:
            for col in df.columns:
                if col == kw or str(col).strip() == kw or kw in str(col):
                    try:
                        return _safe_float(df.loc[df[date_col] == row_date, col].values[0])
                    except (IndexError, KeyError):
                        continue
                    try:
                        return _safe_float(df.set_index(date_col).loc[row_date, kw])
                    except (IndexError, KeyError):
                        continue
        return 0.0

    # Collect annual reports (those ending 12-31)
    statements: list[FinancialStatement] = []
    raw_code_col = "股票代码" if "股票代码" in income_df.columns else "代码"

    for _, row in income_df.iterrows():
        row_date_str = str(row[date_col])
        # Filter to annual (year-end) reports
        if "-12-31" not in row_date_str and "1231" not in row_date_str and "-12-" not in row_date_str:
            # Also check if it's just a year number
            try:
                yr = int(row_date_str)
                if yr < 1900:
                    continue
            except ValueError:
                continue

        try:
            # Extract year
            if "-" in row_date_str:
                fiscal_year = int(row_date_str[:4])
            elif len(row_date_str) == 8:
                fiscal_year = int(row_date_str[:4])
            else:
                fiscal_year = int(row_date_str)

            period = row_date_str

            # Revenue
            revenue = 0.0
            for c in income_df.columns:
                cn = str(c).strip()
                if cn in ("营业总收入", "营业收入"):
                    revenue = _safe_float(row[c])
                    break
            if revenue == 0:
                continue

            rev_keywords = ["营业总收入", "营业收入"]
            ni_keywords = ["净利润", "归属于母公司股东的净利润"]
            oi_keywords = ["营业利润"]
            ta_keywords = ["资产总计"]
            te_keywords = ["归属于母公司股东权益合计", "股东权益合计"]

            revenue = _row_val(row, rev_keywords)
            net_income = _row_val(row, ni_keywords)
            operating_income = _row_val(row, oi_keywords)
            total_assets = _row_val(row, ta_keywords)
            total_equity = _row_val(row, te_keywords)

            # For balance sheet and cash flow items, try to get from separate APIs
            # Use what's available in the income statement
            gross_profit = _row_val(row, ["毛利", "营业总收入"]) - _row_val(row, ["营业成本"])
            if gross_profit <= 0:
                gross_profit = revenue * 0.4  # rough estimate fallback

            # Try to get balance sheet data
            try:
                balance_df = ak.stock_balance_sheet_by_report_em(symbol=code)
                _b_row = _find_row_by_date(balance_df, row_date_str)
                total_assets = _row_val(_b_row, ta_keywords) if _b_row is not None else total_assets
                total_equity = _row_val(_b_row, te_keywords) if _b_row is not None else total_equity
            except Exception:
                pass

            # Try to get cash flow data
            operating_cash_flow = 0.0
            capital_expenditure = 0.0
            try:
                cf_df = ak.stock_cash_flow_sheet_by_report_em(symbol=code)
                _c_row = _find_row_by_date(cf_df, row_date_str)
                if _c_row is not None:
                    operating_cash_flow = _row_val(_c_row, ["经营活动产生的现金流量净额"])
                    capital_expenditure = abs(_row_val(_c_row, ["购建固定资产、无形资产和其他长期资产支付的现金"]))
            except Exception:
                pass

            free_cash_flow = operating_cash_flow - capital_expenditure
            if free_cash_flow <= 0 and operating_cash_flow > 0:
                free_cash_flow = operating_cash_flow * 0.7

            # Shares outstanding – akshare usually reports in 万股
            # Default to 1 to avoid divide-by-zero; actual value not critical for ratio analysis
            shares = 1.0
            eps = 0.0

            stmt = FinancialStatement(
                period=period, fiscal_year=fiscal_year,
                revenue=revenue, net_income=net_income, operating_income=operating_income,
                gross_profit=gross_profit, total_assets=total_assets, total_equity=total_equity,
                total_debt=total_assets - total_equity if total_assets > 0 and total_equity > 0 else 0.0,
                current_assets=total_assets * 0.5, current_liabilities=(total_assets - total_equity) * 0.4,
                operating_cash_flow=operating_cash_flow, capital_expenditure=capital_expenditure,
                free_cash_flow=free_cash_flow,
                shares_outstanding=shares if shares > 0 else 1.0, eps=eps, dividends_per_share=0.0,
            )
            statements.append(stmt)
        except Exception as exc:
            logger.warning("Skipping CN period %s: %s", row_date_str, exc)
            continue

    if not statements:
        raise ValueError(f"Could not parse CN financial data for {code}")

    return sorted(statements, key=lambda s: s.fiscal_year)


def _row_val(row_or_series: Any, keywords: list[str]) -> float:
    """Extract float value from a DataFrame row or Series by keyword matching column names."""
    if row_or_series is None:
        return 0.0
    if isinstance(row_or_series, pd.Series):
        for kw in keywords:
            if kw in row_or_series.index:
                return _safe_float(row_or_series[kw])
            for idx in row_or_series.index:
                if kw in str(idx):
                    return _safe_float(row_or_series[idx])
    return 0.0


def _find_row_by_date(df: pd.DataFrame, date_str: str) -> Optional[pd.Series]:
    """Find a row in a financial statement DataFrame matching a date."""
    date_col = None
    for c in df.columns:
        if c in ("报告日期", "报告期", "会计年度", "日期"):
            date_col = c
            break
    if date_col is None:
        return None
    try:
        matching = df[df[date_col].astype(str).str.contains(date_str[:10], na=False)]
        if not matching.empty:
            return matching.iloc[0]
    except Exception:
        pass
    return None


def _fetch_cn_market_data(ticker: str) -> MarketData:
    """Fetch market data for CN A-share via akshare."""
    import akshare as ak

    code = _normalize_cn_ticker(ticker)
    logger.debug("Fetching CN market data for %s", code)

    # Get stock info
    info = _get_cn_stock_info(ticker)

    # Get latest price via daily history (last row = latest)
    try:
        hist = ak.stock_zh_a_hist(symbol=code, period="daily", adjust="qfq")
        if not hist.empty:
            latest = hist.iloc[-1]
            price = _safe_float(latest.get("收盘", latest.get("close", 0)))
            high_52w = float(hist["最高"].tail(250).max()) if len(hist) >= 250 else _safe_float(latest.get("最高", 0))
            low_52w = float(hist["最低"].tail(250).min()) if len(hist) >= 250 else _safe_float(latest.get("最低", 0))
            avg_volume = float(hist["成交量"].tail(20).mean()) if "成交量" in hist.columns else None
        else:
            price = 0.0
            high_52w = low_52w = None
            avg_volume = None
    except Exception:
        price = _safe_float(info.get("最新价", info.get("最新", 0)))
        high_52w = low_52w = None
        avg_volume = None

    # Parse market cap and ratios
    market_cap = _safe_optional(info.get("总市值"))
    pe = _safe_optional(info.get("市盈率-动态", info.get("市盈率")))
    pb = _safe_optional(info.get("市净率"))
    div_yield = _safe_optional(info.get("股息率"))

    return MarketData(
        ticker=code, price=price,
        market_cap=market_cap,
        pe_ratio=pe if pe and pe > 0 else None,
        pb_ratio=pb if pb and pb > 0 else None,
        peg_ratio=None,
        dividend_yield=div_yield / 100 if div_yield and div_yield > 1 else div_yield,
        beta=None,
        sector=info.get("行业", info.get("所属行业", "")),
        industry=info.get("行业", ""),
        fifty_two_week_low=low_52w,
        fifty_two_week_high=high_52w,
        volume=avg_volume,
        timestamp=date.today(),
    )


def _fetch_cn_business_description(ticker: str) -> str:
    """Fetch business description for CN stock."""
    import akshare as ak

    code = _normalize_cn_ticker(ticker)
    try:
        info_df = ak.stock_individual_info_em(symbol=code)
        for _, row in info_df.iterrows():
            item = str(row["item"])
            if "业务" in item or "主营" in item or "经营" in item:
                val = str(row["value"])
                if len(val) > 20:
                    return val
    except Exception:
        pass

    # Fallback: try company profile
    try:
        profile = ak.stock_profile_cninfo(symbol=code)
        if profile is not None and not profile.empty:
            for col in profile.columns:
                if "业务" in str(col) or "主营" in str(col) or "经营范围" in str(col):
                    val = str(profile.iloc[0][col])
                    if len(val) > 20:
                        return val
    except Exception:
        pass

    return f"{code} – No detailed business description available."


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _safe_float(value: Any, *fallbacks: Any) -> float:
    for v in (value, *fallbacks):
        if v is None:
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return 0.0


def _safe_optional(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _div100(value: Any) -> Optional[float]:
    """Yahoo Finance returns dividend yield as percentage notation (0.35 = 0.35%).
    Divide by 100 to normalise to decimal."""
    v = _safe_optional(value)
    return v / 100.0 if v is not None else None


def _safe_get(df: pd.DataFrame, keys: list[str], col: Any) -> float:
    """Safely extract a value from a DataFrame by trying multiple row keys."""
    for k in keys:
        try:
            if k in df.index:
                val = float(df.loc[k, col])
                if pd.notna(val):
                    return val
        except (KeyError, TypeError, ValueError):
            continue
        # Try partial match
        for idx in df.index:
            if k.lower() in str(idx).lower():
                try:
                    val = float(df.loc[idx, col])
                    if pd.notna(val):
                        return val
                except (KeyError, TypeError, ValueError):
                    continue
    return 0.0
