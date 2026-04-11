from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # Full conversation history — add_messages handles merging/appending
    messages: Annotated[list[BaseMessage], add_messages]

    # Ticker symbols referenced so far in the session (e.g. ["AAPL", "MSFT"])
    tickers: list[str]

    # Names of documents ingested into the vector store this session
    documents_loaded: list[str]

    # Whether the user has explicitly asked for a structured analysis report
    wants_report: bool
