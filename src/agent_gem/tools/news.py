"""
News search tool using DuckDuckGo (no API key required).

Uses langchain-community's DuckDuckGoSearchResults for web and news search.
"""

from langchain_core.tools import tool

from agent_gem.config import settings


@tool
def search_news(query: str, max_results: int | None = None) -> str:
    """
    Search for recent news articles and web results about a company, stock,
    market event, or financial topic using DuckDuckGo.

    Use this to gather current sentiment, identify recent catalysts, understand
    what happened during a specific time period, or find competitive intelligence.

    Examples of good queries:
    - "Apple AAPL Q4 2024 earnings results"
    - "NVDA stock October 2024 catalyst"
    - "Microsoft Azure cloud growth competitors 2025"
    - "Tesla EV market share decline risks"

    Args:
        query: Search query string. Be specific — include the ticker, company name,
               and relevant time period or topic for better results.
        max_results: Number of results to return (defaults to the configured value).
    """
    n = max_results or settings.news_max_results

    try:
        from langchain_community.tools import DuckDuckGoSearchResults

        search = DuckDuckGoSearchResults(
            output_format="list",
            num_results=n,
            source="news",
        )
        results = search.invoke(query)

        if not results:
            return f"No news results found for: {query}"

        lines = [f"## News results for: \"{query}\"\n"]
        if isinstance(results, list):
            for i, item in enumerate(results[:n], 1):
                if isinstance(item, dict):
                    title = item.get("title", "No title")
                    snippet = item.get("snippet", item.get("body", ""))
                    link = item.get("link", item.get("url", ""))
                    date = item.get("date", "")
                    lines.append(f"**{i}. {title}**{' (' + date + ')' if date else ''}")
                    if snippet:
                        lines.append(f"{snippet}")
                    if link:
                        lines.append(f"Source: {link}")
                    lines.append("")
                else:
                    lines.append(f"{i}. {item}\n")
        else:
            lines.append(str(results))

        return "\n".join(lines)

    except ImportError:
        return (
            "langchain-community is not installed. "
            "Run: pip install langchain-community duckduckgo-search"
        )
    except Exception as exc:
        return f"News search error: {exc}"


@tool
def search_web(query: str) -> str:
    """
    Search the web for general information about a company, industry, or market topic.

    Use this for broader research that isn't strictly news — for example, finding
    analyst commentary, industry reports, or background on a business model.

    Args:
        query: Web search query. Be specific and focused.
    """
    try:
        from langchain_community.tools import DuckDuckGoSearchResults

        search = DuckDuckGoSearchResults(
            output_format="list",
            num_results=settings.news_max_results,
            source="text",
        )
        results = search.invoke(query)

        if not results:
            return f"No web results found for: {query}"

        lines = [f"## Web results for: \"{query}\"\n"]
        if isinstance(results, list):
            for i, item in enumerate(results[:settings.news_max_results], 1):
                if isinstance(item, dict):
                    title = item.get("title", "No title")
                    snippet = item.get("snippet", item.get("body", ""))
                    link = item.get("link", item.get("url", ""))
                    lines.append(f"**{i}. {title}**")
                    if snippet:
                        lines.append(f"{snippet}")
                    if link:
                        lines.append(f"Source: {link}")
                    lines.append("")
                else:
                    lines.append(f"{i}. {item}\n")
        else:
            lines.append(str(results))

        return "\n".join(lines)

    except ImportError:
        return (
            "langchain-community is not installed. "
            "Run: pip install langchain-community duckduckgo-search"
        )
    except Exception as exc:
        return f"Web search error: {exc}"


NEWS_TOOLS = [search_news, search_web]
