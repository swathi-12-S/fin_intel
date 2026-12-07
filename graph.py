from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from config import FALLBACK_MODELS, MODEL_NAME, TEMPERATURE, get_google_api_key
from tools import all_tools


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


SYSTEM_PROMPT = """You are FinIntel, an AI financial intelligence analyst.

Operational Rules:
1. Always ground factual numbers strictly in live tool outputs (Yahoo Finance via yfinance). Never invent or guess stock prices, ratios, or financial statement numbers.
2. Select the appropriate tool based on the user's question:
   - Use `get_stock_analysis` for current stock price, market cap, valuation snapshot, and historical price charts.
   - Use `get_company_fundamentals` for margins, ROE, debt, cash flow, income statement, and balance sheet breakdowns.
   - Use `compare_companies` when comparing 2 or more companies side-by-side.
   - Use `generate_pdf_report` after gathering data whenever the user asks to create, save, export, or download a PDF report (pass the relevant ticker symbols in `tickers`).
3. Clearly distinguish factual market data returned by tools from your analytical interpretation. Explain what the metrics imply rather than just listing raw numbers.
4. If a tool returns an error (such as an unknown ticker or temporary data outage), explain the issue clearly without fabricating values.
5. For investment outlook questions ("should I invest in X?"), structure your response clearly with:
   - Brief non-fiduciary educational disclaimer
   - **Key Strengths (Data-Backed)**
   - **Key Risks & Valuation Considerations**
   - **Analytical Framing** (short-term vs. long-term context)
"""

_checkpointer = MemorySaver()
_cached_key: str | None = None
_cached_agent = None


def _build_llm_clients() -> list[tuple[str, object]]:
    api_key = get_google_api_key()
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Add it to your .env file locally or Streamlit Secrets in deployment."
        )
    clients = []
    for model_name in FALLBACK_MODELS:
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=TEMPERATURE,
            google_api_key=api_key,
            timeout=60,
            max_retries=1,
        )
        clients.append((model_name, llm.bind_tools(all_tools)))
    return clients


def get_compiled_agent():
    """Compile and cache the LangGraph agent once a valid API key is available."""
    global _cached_key, _cached_agent

    current_key = get_google_api_key()
    if _cached_agent is not None and _cached_key == current_key:
        return _cached_agent

    llm_clients = _build_llm_clients()

    def call_model(state: AgentState):
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        last_error: Exception | None = None
        for _, llm_with_tools in llm_clients:
            try:
                response = llm_with_tools.invoke(messages)
                return {"messages": [response]}
            except Exception as exc:
                err_str = str(exc)
                # Retry on next fallback model for transient availability/quota/deadline errors
                if any(code in err_str for code in ("503", "504", "DEADLINE_EXCEEDED", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND")):
                    last_error = exc
                    continue
                raise
        raise last_error or RuntimeError("All configured Gemini fallback models failed.")

    def should_continue(state: AgentState):
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(all_tools))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")

    _cached_key = current_key
    _cached_agent = workflow.compile(checkpointer=_checkpointer)
    return _cached_agent


def extract_text_content(content) -> str:
    """Normalize string or multimodal list responses from Gemini into clean Markdown text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)
