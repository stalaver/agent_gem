"""
News and web search tools using DuckDuckGo (no API key required).

Uses the `ddgs` library directly (the current name of the duckduckgo-search package)
rather than going through the langchain_community wrapper, giving us direct control
over retries, backoff, and rate limiting.

DuckDuckGo aggressively rate-limits rapid bursts of requests. The tools here add
retry logic with exponential backoff and surface clear error messages when rate
limits are hit rather than silently returning empty results.
"""

import time

from langchain_core.tools import tool

from agent_gem.config import settings

try:
    from ddgs import DDGS
    _DDGS_AVAILABLE = True
except ImportError:
    _DDGS_AVAILABLE = False

# Minimum seconds to wait between DuckDuckGo requests within a single session.
# DuckDuckGo rate-limits burst traffic; 1 second is enough for sequential calls.
_DDG_REQUEST_DELAY = 1.0


class _DdgThrottle:
    """Tracks last request time to enforce a minimum gap between DDG requests."""

    def __init__(self, delay: float) -> None:
        self._delay = delay
        self._last_request_time: float = 0.0

    def wait(self) -> None:
        """Sleep until the minimum inter-request gap has elapsed."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self._delay:
            time.sleep(self._delay - elapsed)
        self._last_request_time = time.time()


_throttle = _DdgThrottle(_DDG_REQUEST_DELAY)


def _ddg_search(
    query: str,
    source: str,  # "news" or "text"
    max_results: int,
    max_retries: int = 3,
) -> list[dict]:
    """
    Run a DuckDuckGo search with automatic retry and exponential backoff.

    Returns a list of result dicts. Raises RuntimeError on unrecoverable failure.
    """
    if not _DDGS_AVAILABLE:
        raise RuntimeError(
            "The `ddgs` package is not installed. Run: uv add ddgs  "
            "(or: pip install ddgs)"
        )

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            _throttle.wait()
            with DDGS() as ddgs:
                if source == "news":
                    raw = ddgs.news(query, max_results=max_results)
                else:
                    raw = ddgs.text(query, max_results=max_results)
            return list(raw) if raw else []
        except Exception as exc:
            last_exc = exc
            wait = 2 ** attempt  # 1s, 2s, 4s
            if attempt < max_retries - 1:
                time.sleep(wait)

    raise RuntimeError(
        f"DuckDuckGo search failed after {max_retries} attempts: {last_exc}"
    )


def _format_news_results(query: str, results: list[dict]) -> str:
    if not results:
        return (
            f"No news results found for: \"{query}\"\n\n"
            "This may be a DuckDuckGo rate limit. Try rephrasing the query or "
            "searching again in a few seconds."
        )
    lines = [f"## News results for: \"{query}\"\n"]
    for i, r in enumerate(results, 1):
        title = r.get("title", "No title")
        body = r.get("body", r.get("snippet", ""))
        url = r.get("url", r.get("link", ""))
        date = r.get("date", "")
        lines.append(f"**{i}. {title}**{' (' + date[:10] + ')' if date else ''}")
        if body:
            lines.append(body)
        if url:
            lines.append(f"Source: {url}")
        lines.append("")
    return "\n".join(lines)


def _format_web_results(query: str, results: list[dict]) -> str:
    if not results:
        return (
            f"No web results found for: \"{query}\"\n\n"
            "This may be a DuckDuckGo rate limit. Try rephrasing the query or "
            "searching again in a few seconds."
        )
    lines = [f"## Web results for: \"{query}\"\n"]
    for i, r in enumerate(results, 1):
        title = r.get("title", "No title")
        body = r.get("body", r.get("snippet", ""))
        url = r.get("href", r.get("url", r.get("link", "")))
        lines.append(f"**{i}. {title}**")
        if body:
            lines.append(body)
        if url:
            lines.append(f"Source: {url}")
        lines.append("")
    return "\n".join(lines)


@tool
def search_news(query: str, max_results: int | None = None) -> str:
    """
    Search for recent news articles about a company, stock, market event,
    or financial topic using DuckDuckGo News.

    Use this to gather current sentiment, identify recent catalysts, understand
    what happened during a specific time period, or find competitive intelligence.

    Good query examples:
    - "Apple AAPL Q4 2024 earnings results"
    - "NVDA stock October 2024 catalyst"
    - "Microsoft Azure cloud growth 2025"
    - "Tesla EV market share decline risks"
    - "Google Gemma 4 open source AI strategy 2025"

    Args:
        query: Search query. Include the ticker, company name, and time period.
        max_results: Number of articles to return (default: from settings).
    """
    n = max_results or settings.news_max_results
    try:
        results = _ddg_search(query, source="news", max_results=n)
        return _format_news_results(query, results)
    except RuntimeError as exc:
        return f"News search unavailable: {exc}"
    except Exception as exc:
        return f"Unexpected news search error: {exc}"


@tool
def search_web(query: str, max_results: int | None = None) -> str:
    """
    Search the web for general information about a company, industry, or topic
    using DuckDuckGo web search.

    Use this for broader research not strictly news-based — analyst commentary,
    industry background, business model explanations, competitive comparisons.

    Args:
        query: Web search query. Be specific and focused.
        max_results: Number of results to return (default: from settings).
    """
    n = max_results or settings.news_max_results
    try:
        results = _ddg_search(query, source="text", max_results=n)
        return _format_web_results(query, results)
    except RuntimeError as exc:
        return f"Web search unavailable: {exc}"
    except Exception as exc:
        return f"Unexpected web search error: {exc}"


NEWS_TOOLS = [search_news, search_web]
