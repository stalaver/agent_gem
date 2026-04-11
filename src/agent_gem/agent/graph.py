"""
LangGraph agent graph definition.

Graph structure:
  START → agent → [tools | END]
           ↑         |
           └─────────┘

The agent node calls Gemma 4 e4b with all tools bound. If the model produces
tool calls, the graph routes to the tools node which executes them and returns
results to the agent node for another reasoning step. This repeats until the
model produces a final answer (no more tool calls).
"""

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent_gem.agent.prompts import SYSTEM_PROMPT
from agent_gem.agent.state import AgentState
from agent_gem.tools.documents import DOCUMENT_TOOLS
from agent_gem.tools.financial import FINANCIAL_TOOLS
from agent_gem.tools.news import NEWS_TOOLS

ALL_TOOLS = FINANCIAL_TOOLS + NEWS_TOOLS + DOCUMENT_TOOLS


def _build_llm():
    """Build the Ollama LLM with all tools bound."""
    from langchain_ollama import ChatOllama
    from agent_gem.config import settings

    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.1,  # Low temperature for analytical consistency
        num_ctx=8192,      # Generous context window for financial data
    )
    return llm.bind_tools(ALL_TOOLS)


# Lazy-load the LLM to avoid connecting to Ollama at import time
_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = _build_llm()
    return _llm


def agent_node(state: AgentState) -> dict:
    """Core reasoning node: sends messages to the LLM and returns its response."""
    from langchain_core.messages import SystemMessage

    llm = _get_llm()
    messages = state["messages"]

    # Inject the system prompt if this is the first turn
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)

    response = llm.invoke(messages)
    return {"messages": [response]}


def build_graph() -> StateGraph:
    """Construct and compile the LangGraph agent graph."""
    graph = StateGraph(AgentState)

    # Nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))

    # Edges
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        tools_condition,  # Routes to "tools" if there are tool calls, else END
    )
    graph.add_edge("tools", "agent")

    return graph.compile()


# Module-level compiled graph (lazy)
_graph = None


def get_graph():
    """Return the compiled agent graph (singleton)."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
