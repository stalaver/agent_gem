"""
Alpha Vantage financial data tools with disk caching.

Caches responses to data/cache/ to avoid burning through the 25 req/day free limit.
yfinance is used as a fallback for price history when Alpha Vantage is unavailable.
"""

import json
import time
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from agent_gem.config import settings


# ---------------------------------------------------------------------------
# Internal cache helpers
# ---------------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    return settings.resolved_cache_path() / f"{key}.json"


def _read_cache(key: str) -> dict | None:
    p = _cache_path(key)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
        if time.time() - data.get("_cached_at", 0) < settings.cache_ttl_seconds:
            return data.get("payload")
    except (json.JSONDecodeError, KeyError):
        pass
    return None


def _write_cache(key: str, payload: Any) -> None:
    p = _cache_path(key)
    p.write_text(json.dumps({"_cached_at": time.time(), "payload": payload}))


def _av_request(function: str, params: dict) -> dict:
    """Make an Alpha Vantage API request with caching."""
    if not settings.has_alpha_vantage_key():
        return {"error": "Alpha Vantage API key not configured. Set ALPHA_VANTAGE_API_KEY in .env"}

    cache_key = f"av_{function}_{'_'.join(str(v) for v in params.values())}"
    cached = _read_cache(cache_key)
    if cached is not None:
        return cached

    import requests

    base_params = {
        "function": function,
        "apikey": settings.alpha_vantage_api_key,
        **params,
    }
    try:
        resp = requests.get(
            "https://www.alphavantage.co/query",
            params=base_params,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

        # Alpha Vantage rate-limit message
        if "Note" in data or "Information" in data:
            msg = data.get("Note") or data.get("Information", "")
            return {"error": f"Alpha Vantage rate limit: {msg}"}

        _write_cache(cache_key, data)
        return data
    except Exception as exc:
        return {"error": str(exc)}


def _format_overview(raw: dict) -> str:
    """Format OVERVIEW response into readable text."""
    if "error" in raw:
        return f"Error: {raw['error']}"
    if not raw:
        return "No data returned."

    fields = [
        ("Symbol", raw.get("Symbol", "N/A")),
        ("Name", raw.get("Name", "N/A")),
        ("Exchange", raw.get("Exchange", "N/A")),
        ("Sector", raw.get("Sector", "N/A")),
        ("Industry", raw.get("Industry", "N/A")),
        ("Market Cap", f"${int(raw.get('MarketCapitalization', 0)):,}" if raw.get("MarketCapitalization") else "N/A"),
        ("P/E Ratio (TTM)", raw.get("PERatio", "N/A")),
        ("Forward P/E", raw.get("ForwardPE", "N/A")),
        ("EPS (TTM)", raw.get("EPS", "N/A")),
        ("Dividend Yield", raw.get("DividendYield", "N/A")),
        ("52-Week High", raw.get("52WeekHigh", "N/A")),
        ("52-Week Low", raw.get("52WeekLow", "N/A")),
        ("Beta", raw.get("Beta", "N/A")),
        ("Analyst Target Price", raw.get("AnalystTargetPrice", "N/A")),
        ("Profit Margin", raw.get("ProfitMargin", "N/A")),
        ("Operating Margin TTM", raw.get("OperatingMarginTTM", "N/A")),
        ("Return on Equity TTM", raw.get("ReturnOnEquityTTM", "N/A")),
        ("Revenue TTM", f"${int(raw.get('RevenueTTM', 0)):,}" if raw.get("RevenueTTM") else "N/A"),
        ("Gross Profit TTM", f"${int(raw.get('GrossProfitTTM', 0)):,}" if raw.get("GrossProfitTTM") else "N/A"),
        ("Shares Outstanding", f"{int(raw.get('SharesOutstanding', 0)):,}" if raw.get("SharesOutstanding") else "N/A"),
        ("Description", raw.get("Description", "N/A")),
    ]

    lines = [f"## {raw.get('Name', '')} ({raw.get('Symbol', '')}) — Company Overview\n"]
    for label, value in fields:
        if label == "Description":
            lines.append(f"\n**Description:** {value}")
        else:
            lines.append(f"- **{label}:** {value}")
    return "\n".join(lines)


def _format_income_statement(raw: dict) -> str:
    if "error" in raw:
        return f"Error: {raw['error']}"
    reports = raw.get("annualReports", [])[:4]
    if not reports:
        return "No income statement data available."

    lines = ["## Income Statement (Annual, last 4 years)\n"]
    headers = ["Fiscal Year", "Total Revenue", "Gross Profit", "Operating Income", "Net Income", "EPS Diluted"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in reports:
        def fmt(val: str) -> str:
            try:
                n = int(val)
                return f"${n/1e9:.2f}B" if abs(n) >= 1e9 else f"${n/1e6:.1f}M"
            except (ValueError, TypeError):
                return val or "N/A"

        row = [
            r.get("fiscalDateEnding", "N/A")[:4],
            fmt(r.get("totalRevenue")),
            fmt(r.get("grossProfit")),
            fmt(r.get("operatingIncome")),
            fmt(r.get("netIncome")),
            r.get("reportedEPS") or "N/A",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_balance_sheet(raw: dict) -> str:
    if "error" in raw:
        return f"Error: {raw['error']}"
    reports = raw.get("annualReports", [])[:4]
    if not reports:
        return "No balance sheet data available."

    lines = ["## Balance Sheet (Annual, last 4 years)\n"]
    headers = ["Fiscal Year", "Total Assets", "Total Liabilities", "Total Equity", "Cash", "Long-Term Debt"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in reports:
        def fmt(val: str) -> str:
            try:
                n = int(val)
                return f"${n/1e9:.2f}B" if abs(n) >= 1e9 else f"${n/1e6:.1f}M"
            except (ValueError, TypeError):
                return val or "N/A"

        row = [
            r.get("fiscalDateEnding", "N/A")[:4],
            fmt(r.get("totalAssets")),
            fmt(r.get("totalLiabilities")),
            fmt(r.get("totalShareholderEquity")),
            fmt(r.get("cashAndCashEquivalentsAtCarryingValue")),
            fmt(r.get("longTermDebt")),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _format_cash_flow(raw: dict) -> str:
    if "error" in raw:
        return f"Error: {raw['error']}"
    reports = raw.get("annualReports", [])[:4]
    if not reports:
        return "No cash flow data available."

    lines = ["## Cash Flow Statement (Annual, last 4 years)\n"]
    headers = ["Fiscal Year", "Operating CF", "CapEx", "Free Cash Flow", "Dividends Paid"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for r in reports:
        def fmt(val: str) -> str:
            try:
                n = int(val)
                return f"${n/1e9:.2f}B" if abs(n) >= 1e9 else f"${n/1e6:.1f}M"
            except (ValueError, TypeError):
                return val or "N/A"

        ocf = r.get("operatingCashflow", "0") or "0"
        capex = r.get("capitalExpenditures", "0") or "0"
        try:
            fcf = int(ocf) - int(capex)
            fcf_str = f"${fcf/1e9:.2f}B" if abs(fcf) >= 1e9 else f"${fcf/1e6:.1f}M"
        except (ValueError, TypeError):
            fcf_str = "N/A"

        row = [
            r.get("fiscalDateEnding", "N/A")[:4],
            fmt(ocf),
            fmt(capex),
            fcf_str,
            fmt(r.get("dividendPayout")),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LangChain tools
# ---------------------------------------------------------------------------

@tool
def get_stock_overview(ticker: str) -> str:
    """
    Fetch a company overview from Alpha Vantage, including sector, industry,
    market cap, P/E ratio, EPS, dividend yield, 52-week range, profit margins,
    return on equity, and a business description.

    Use this as the first tool when a user asks about any company or stock ticker.

    Args:
        ticker: Stock ticker symbol, e.g. 'AAPL', 'MSFT', 'NVDA'
    """
    raw = _av_request("OVERVIEW", {"symbol": ticker.upper()})
    return _format_overview(raw)


@tool
def get_fundamentals(ticker: str) -> str:
    """
    Fetch detailed financial fundamentals for a company: income statement,
    balance sheet, and cash flow statement (last 4 annual periods).

    Use this to analyze revenue growth, profit margins, debt levels,
    and free cash flow generation.

    Args:
        ticker: Stock ticker symbol, e.g. 'AAPL', 'MSFT', 'NVDA'
    """
    ticker = ticker.upper()
    income = _av_request("INCOME_STATEMENT", {"symbol": ticker})
    balance = _av_request("BALANCE_SHEET", {"symbol": ticker})
    cashflow = _av_request("CASH_FLOW", {"symbol": ticker})

    return "\n\n".join([
        _format_income_statement(income),
        _format_balance_sheet(balance),
        _format_cash_flow(cashflow),
    ])


@tool
def get_price_history(ticker: str, period: str = "1y") -> str:
    """
    Fetch historical daily stock price data. Useful for answering questions like
    'what happened to the stock in October 2024?' or analyzing price trends.

    Uses yfinance (always free, no API key required).

    Args:
        ticker: Stock ticker symbol, e.g. 'AAPL', 'MSFT', 'NVDA'
        period: Time period to fetch. Options: '1mo', '3mo', '6mo', '1y', '2y', '5y'.
                Defaults to '1y'.
    """
    try:
        import yfinance as yf
        hist = yf.Ticker(ticker.upper()).history(period=period)
        if hist.empty:
            return f"No price history found for {ticker}."

        lines = [f"## {ticker.upper()} — Price History ({period})\n"]
        lines.append("Showing monthly summary (open/close/high/low/volume):\n")

        monthly = hist.resample("ME").agg({
            "Open": "first",
            "Close": "last",
            "High": "max",
            "Low": "min",
            "Volume": "mean",
        })

        lines.append("| Month | Open | Close | High | Low | Avg Vol | Change |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for date, row in monthly.iterrows():
            change = ((row["Close"] - row["Open"]) / row["Open"]) * 100
            lines.append(
                f"| {date.strftime('%b %Y')} "
                f"| ${row['Open']:.2f} "
                f"| ${row['Close']:.2f} "
                f"| ${row['High']:.2f} "
                f"| ${row['Low']:.2f} "
                f"| {int(row['Volume']/1e6):.1f}M "
                f"| {change:+.1f}% |"
            )
        return "\n".join(lines)
    except ImportError:
        return "yfinance is not installed. Run: pip install yfinance"
    except Exception as exc:
        return f"Error fetching price history for {ticker}: {exc}"


# Expose all financial tools as a list for easy import
FINANCIAL_TOOLS = [get_stock_overview, get_fundamentals, get_price_history]
