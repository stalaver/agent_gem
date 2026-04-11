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

from functools import lru_cache

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent_gem.agent.prompts import SYSTEM_PROMPT
from agent_gem.agent.state import AgentState
from agent_gem.config import settings
from agent_gem.tools.documents import DOCUMENT_TOOLS
from agent_gem.tools.financial import FINANCIAL_TOOLS
from agent_gem.tools.news import NEWS_TOOLS

ALL_TOOLS = FINANCIAL_TOOLS + NEWS_TOOLS + DOCUMENT_TOOLS


@lru_cache(maxsize=1)
def _get_llm():
    """Build and cache the Ollama LLM with all tools bound.

    Construction is deferred until first call so that importing this module
    does not attempt a connection to Ollama.
    """
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.1,  # Low temperature for analytical consistency
        num_ctx=8192,      # Generous context window for financial data
    )
    return llm.bind_tools(ALL_TOOLS)


def agent_node(state: AgentState) -> dict:
    """Core reasoning node: sends messages to the LLM and returns its response."""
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


@lru_cache(maxsize=1)
def get_graph():
    """Build and cache the compiled agent graph.

    Construction is deferred until first call so that importing this module
    does not attempt a connection to Ollama.
    """
    return build_graph()
