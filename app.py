from __future__ import annotations

import html
import json
import os
import re
import uuid
from typing import Any

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from config import MODEL_NAME, REPORTS_DIR, get_google_api_key
from graph import extract_text_content, get_compiled_agent


st.set_page_config(
    page_title="FinIntel",
    layout="wide",
    initial_sidebar_state="auto",
)

CUSTOM_CSS = """
<style>
:root {
    --bg: #000000;
    --surface: #0A0A0A;
    --border: #242424;
    --border-hover: #4A4A4A;
    --text: #FFFFFF;
    --muted: #A1A1AA;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

[data-testid="stHeader"] {
    background-color: rgba(0, 0, 0, 0.85) !important;
    border-bottom: 1px solid #161616;
}

[data-testid="stSidebar"] {
    background-color: var(--bg) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

.fin-brand {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 2rem;
    font-weight: normal;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin: 0 0 0.25rem 0;
}

.fin-sidebar-brand {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.65rem;
    font-weight: normal;
    color: #FFFFFF;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border);
}

.fin-hero {
    max-width: 720px;
    margin: 4.5rem auto 2rem auto;
    text-align: center;
}

.fin-hero h1 {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 3.1rem;
    font-weight: normal;
    margin-bottom: 0.5rem;
    color: #FFFFFF;
}

.fin-hero p {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.55rem;
    color: #D4D4D8;
    margin: 0;
}

.fin-section-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin: 1rem 0 0.45rem 0;
}

.fin-badge-data {
    display: inline-block;
    font-size: 0.72rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #D4D4D8;
    border: 1px solid #333333;
    background: #0F0F0F;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}

.fin-badge-ai {
    display: inline-block;
    font-size: 0.72rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #A1A1AA;
    border: 1px solid #262626;
    background: #050505;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    margin: 0.6rem 0 0.5rem 0;
}

.fin-data-box {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    margin: 0.45rem 0 0.85rem 0;
}

.fin-metric-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.35rem 0 0.85rem 0;
}

.fin-metric-card {
    background-color: #060606;
    border: 1px solid #222222;
    border-radius: 8px;
    padding: 0.6rem 0.75rem;
}

.fin-metric-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #A1A1AA;
    margin-bottom: 0.2rem;
}

.fin-metric-value {
    font-size: 1.08rem;
    font-weight: 600;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

@media (max-width: 900px) {
    .fin-metric-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.stButton > button {
    background-color: #090909 !important;
    color: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    font-size: 0.86rem !important;
    transition: border-color 0.2s ease, background-color 0.2s ease !important;
}

.stButton > button:hover {
    border-color: var(--border-hover) !important;
    background-color: #141414 !important;
}

[data-testid="stBottom"] {
    background-color: var(--bg) !important;
    border-top: 1px solid #181818;
}

[data-testid="stChatInput"] {
    background-color: #090909 !important;
    border: 1px solid #333333 !important;
    border-radius: 28px !important;
    padding: 0.15rem 0.45rem !important;
}

[data-testid="stChatInput"] textarea {
    color: #FFFFFF !important;
    background-color: transparent !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #71717A !important;
    opacity: 1 !important;
}

[data-testid="stChatInputSubmitButton"] {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border-radius: 50% !important;
}

[data-testid="stChatInputSubmitButton"] svg {
    fill: #000000 !important;
    color: #000000 !important;
}

[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    background-color: #141414 !important;
    color: #FFFFFF !important;
    border: 1px solid #2E2E2E !important;
}

[data-testid="stChatMessage"] {
    background-color: transparent !important;
    border-bottom: 1px solid #141414;
    padding-top: 0.85rem;
    padding-bottom: 0.85rem;
    overflow-wrap: anywhere;
}

[data-testid="stMetric"] {
    background-color: #050505;
    border: 1px solid #1F1F1F;
    border-radius: 8px;
    padding: 0.55rem 0.75rem;
}

@media (max-width: 768px) {
    .fin-hero {
        margin-top: 2rem;
    }
    .fin-hero h1 {
        font-size: 2.3rem;
    }
    .fin-hero p {
        font-size: 1.2rem;
    }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

QUICK_PROMPTS = [
    ("Analyze NVDA", "Analyze NVDA stock price, 6-month trend, and key fundamentals."),
    ("Compare AAPL & MSFT", "Compare AAPL and MSFT on valuation, margins, and 6-month performance."),
    ("TSLA Fundamentals", "Break down TSLA profitability, debt, and annual financial statements."),
    ("GOOGL PDF Report", "Analyze GOOGL and generate a downloadable PDF financial report."),
]

TRENDING_TICKERS = ["NVDA", "AAPL", "MSFT", "TSLA", "RELIANCE.NS"]


def _init_state() -> None:
    if "conversations" not in st.session_state:
        first_id = str(uuid.uuid4())
        st.session_state.conversations = {
            first_id: {
                "title": "New conversation",
                "messages": [],
            }
        }
        st.session_state.active_chat_id = first_id

    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _create_new_chat() -> None:
    new_id = str(uuid.uuid4())
    st.session_state.conversations[new_id] = {
        "title": "New conversation",
        "messages": [],
    }
    st.session_state.active_chat_id = new_id


def _parse_tool_artifacts(messages: list[Any], start_idx: int) -> dict[str, Any]:
    """Extract verified Yahoo Finance payloads, chart paths, and PDF outputs from new ToolMessages."""
    artifacts: dict[str, Any] = {
        "market_snapshots": [],
        "charts": [],
        "pdf_path": None,
        "pdf_name": None,
    }
    seen_charts: set[str] = set()

    for msg in messages[start_idx:]:
        if not isinstance(msg, ToolMessage):
            continue
        raw = msg.content if isinstance(msg.content, str) else extract_text_content(msg.content)
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue

        if data.get("data_source") == "Yahoo Finance (yfinance)":
            artifacts["market_snapshots"].append(data)

        chart_path = data.get("chart_path")
        if chart_path and os.path.exists(chart_path) and chart_path not in seen_charts:
            artifacts["charts"].append(chart_path)
            seen_charts.add(chart_path)

        if data.get("status") == "success" and data.get("filename"):
            candidate_pdf = os.path.join(str(REPORTS_DIR), data["filename"])
            if os.path.exists(candidate_pdf):
                artifacts["pdf_path"] = candidate_pdf
                artifacts["pdf_name"] = data["filename"]

    return artifacts


def _escape_currency_dollars(text: str) -> str:
    """Prevent Streamlit Markdown from treating currency $ pairs as LaTeX math."""
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def _render_metric_grid(items: list[tuple[str, str]]) -> None:
    cards = "".join(
        f'<div class="fin-metric-card">'
        f'<div class="fin-metric-label">{html.escape(label)}</div>'
        f'<div class="fin-metric-value">{html.escape(value)}</div>'
        f"</div>"
        for label, value in items
    )
    st.markdown(f'<div class="fin-metric-grid">{cards}</div>', unsafe_allow_html=True)


def _render_market_snapshots(snapshots: list[dict[str, Any]]) -> None:
    for snap in snapshots:
        retrieved = snap.get("retrieved_at_utc", "")
        st.markdown(
            f'<div class="fin-badge-data">Verified Market Data · Yahoo Finance · {html.escape(str(retrieved))}</div>',
            unsafe_allow_html=True,
        )

        # Single-stock price snapshot
        if "ticker" in snap and "current_price" in snap:
            currency = snap.get("currency", "USD")
            price = snap.get("current_price")
            ret = snap.get("period_return_pct")
            pe = snap.get("trailing_pe")
            _render_metric_grid(
                [
                    (f"{snap['ticker']} Price", f"{price} {currency}" if price is not None else "N/A"),
                    ("Market Cap", str(snap.get("market_cap", "N/A"))),
                    ("Trailing P/E", str(pe) if pe is not None else "N/A"),
                    (f"{snap.get('period', '6mo').upper()} Return", f"{ret}%" if ret is not None else "N/A"),
                ]
            )

        # Multi-company comparison table
        elif "companies" in snap and isinstance(snap["companies"], list):
            rows = []
            for c in snap["companies"]:
                if "error" in c:
                    rows.append({"Ticker": c.get("ticker"), "Status": f"Error: {c['error']}"})
                else:
                    rows.append(
                        {
                            "Ticker": c.get("ticker"),
                            "Price": f"{c.get('current_price')} {c.get('currency', '')}".strip(),
                            "Market Cap": c.get("market_cap"),
                            "P/E": c.get("trailing_pe"),
                            "Op. Margin %": c.get("operating_margin_pct"),
                            "ROE %": c.get("roe_pct"),
                            "Return %": c.get("period_return_pct"),
                        }
                    )
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Fundamentals summary
        elif "profitability" in snap:
            prof = snap.get("profitability", {})
            bal = snap.get("balance_sheet_and_cash_flow", {})
            _render_metric_grid(
                [
                    ("Operating Margin", f"{prof.get('operating_margin_pct')}%" if prof.get("operating_margin_pct") is not None else "N/A"),
                    ("ROE", f"{prof.get('return_on_equity_pct')}%" if prof.get("return_on_equity_pct") is not None else "N/A"),
                    ("Debt / Equity", str(bal.get("debt_to_equity")) if bal.get("debt_to_equity") is not None else "N/A"),
                    ("Free Cash Flow", str(bal.get("free_cash_flow", "N/A"))),
                ]
            )


def _render_assistant_message(msg: dict[str, Any], key_prefix: str) -> None:
    if msg.get("is_error"):
        st.error(msg["content"])
        return

    snapshots = msg.get("market_snapshots") or []
    if snapshots:
        _render_market_snapshots(snapshots)

    for chart_path in msg.get("charts") or []:
        if os.path.exists(chart_path):
            st.image(chart_path, use_container_width=True)

    st.markdown(f'<div class="fin-badge-ai">AI Analysis · {MODEL_NAME}</div>', unsafe_allow_html=True)
    st.markdown(_escape_currency_dollars(msg["content"]))

    pdf_path = msg.get("pdf_path")
    if pdf_path and os.path.exists(pdf_path):
        pdf_name = msg.get("pdf_name") or os.path.basename(pdf_path)
        with open(pdf_path, "rb") as f:
            st.download_button(
                label=f"Download {pdf_name}",
                data=f.read(),
                file_name=pdf_name,
                mime="application/pdf",
                key=f"{key_prefix}_pdf_dl",
            )


def _run_user_prompt(prompt: str) -> None:
    chat_id = st.session_state.active_chat_id
    chat = st.session_state.conversations[chat_id]

    if chat["title"] == "New conversation":
        clean_title = " ".join(prompt.split())
        chat["title"] = clean_title[:34] + ("..." if len(clean_title) > 34 else "")

    chat["messages"].append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving live market data and running analysis..."):
            try:
                agent = get_compiled_agent()
                config = {"configurable": {"thread_id": chat_id}}
                existing_state = agent.get_state(config)
                existing_msgs = list(existing_state.values.get("messages", [])) if existing_state and existing_state.values else []

                if existing_msgs:
                    input_payload = {"messages": [HumanMessage(content=prompt)]}
                else:
                    # Rehydrate conversation if server restarted while session stayed open
                    prior_lc_msgs = []
                    for m in chat["messages"][:-1]:
                        if m["role"] == "user":
                            prior_lc_msgs.append(HumanMessage(content=m["content"]))
                        elif m["role"] == "assistant" and not m.get("is_error"):
                            prior_lc_msgs.append(AIMessage(content=m["content"]))
                    prior_lc_msgs.append(HumanMessage(content=prompt))
                    input_payload = {"messages": prior_lc_msgs}

                start_idx = len(existing_msgs)
                output = agent.invoke(input_payload, config=config)
                all_msgs = output["messages"]

                assistant_reply = extract_text_content(all_msgs[-1].content)
                artifacts = _parse_tool_artifacts(all_msgs, start_idx)

                entry = {
                    "role": "assistant",
                    "content": assistant_reply,
                    "market_snapshots": artifacts["market_snapshots"],
                    "charts": artifacts["charts"],
                    "pdf_path": artifacts["pdf_path"],
                    "pdf_name": artifacts["pdf_name"],
                }
                chat["messages"].append(entry)
                _render_assistant_message(entry, key_prefix=f"{chat_id}_{len(chat['messages'])}")
            except ValueError as cfg_err:
                error_msg = f"Configuration required: {cfg_err}"
                st.error(error_msg)
                chat["messages"].append({"role": "assistant", "content": error_msg, "is_error": True})
            except Exception as exc:
                error_msg = f"Unable to complete analysis right now: {exc}"
                st.error(error_msg)
                chat["messages"].append({"role": "assistant", "content": error_msg, "is_error": True})


_init_state()

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.markdown('<div class="fin-sidebar-brand">FinIntel</div>', unsafe_allow_html=True)

    if st.button("+ New Chat", use_container_width=True):
        _create_new_chat()
        st.rerun()

    st.markdown('<div class="fin-section-label">Recent Trends</div>', unsafe_allow_html=True)
    trend_cols = st.columns(2)
    for idx, ticker in enumerate(TRENDING_TICKERS):
        col = trend_cols[idx % 2]
        if col.button(ticker, key=f"trend_{ticker}", use_container_width=True):
            st.session_state.pending_prompt = f"Analyze {ticker} stock price, 6-month trend, and fundamentals."
            st.rerun()

    st.markdown('<div class="fin-section-label">Previous Chats</div>', unsafe_allow_html=True)
    chat_ids = list(reversed(list(st.session_state.conversations.keys())))
    for cid in chat_ids[:10]:
        c_title = st.session_state.conversations[cid]["title"]
        prefix = "> " if cid == st.session_state.active_chat_id else ""
        if st.button(f"{prefix}{c_title}", key=f"chat_{cid}", use_container_width=True):
            st.session_state.active_chat_id = cid
            st.rerun()

    st.markdown('<div class="fin-section-label">PDF Reports</div>', unsafe_allow_html=True)
    pdf_files = sorted(
        [f for f in os.listdir(REPORTS_DIR) if f.endswith(".pdf")],
        reverse=True,
    ) if os.path.exists(REPORTS_DIR) else []

    if pdf_files:
        selected_pdf = st.selectbox("Select report", pdf_files, label_visibility="collapsed")
        selected_path = os.path.join(REPORTS_DIR, selected_pdf)
        with open(selected_path, "rb") as pdf_file:
            st.download_button(
                label="Download Report",
                data=pdf_file.read(),
                file_name=selected_pdf,
                mime="application/pdf",
                use_container_width=True,
            )
        if st.button("Delete Selected Report", use_container_width=True):
            os.remove(selected_path)
            st.rerun()
    else:
        st.caption("No PDF reports generated yet.")

# -----------------------------
# Main Canvas
# -----------------------------
if not get_google_api_key():
    st.warning(
        "GOOGLE_API_KEY is not configured. Add it to `.env` locally or Streamlit Secrets before querying the AI agent."
    )

active_chat = st.session_state.conversations[st.session_state.active_chat_id]
messages = active_chat["messages"]

if not messages and not st.session_state.pending_prompt:
    st.markdown(
        """
        <div class="fin-hero">
            <h1>FinIntel</h1>
            <p>What's on your mind today?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for row_start in range(0, len(QUICK_PROMPTS), 2):
        q_cols = st.columns(2)
        for col_idx, (label, prompt_text) in enumerate(QUICK_PROMPTS[row_start : row_start + 2]):
            idx = row_start + col_idx
            if q_cols[col_idx].button(label, key=f"quick_{idx}", use_container_width=True):
                st.session_state.pending_prompt = prompt_text
                st.rerun()
else:
    st.markdown('<div class="fin-brand">FinIntel</div>', unsafe_allow_html=True)
    for idx, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_assistant_message(msg, key_prefix=f"{st.session_state.active_chat_id}_{idx}")

user_input = st.chat_input("Ask about stocks, fundamentals, comparisons, or PDF reports...")
prompt_to_run = user_input or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if prompt_to_run:
    _run_user_prompt(prompt_to_run)
