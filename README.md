# FinIntel — Financial Intelligence AI Agent

FinIntel is an interactive financial analysis assistant built with **LangGraph**, **Google Gemini**, **Yahoo Finance (`yfinance`)**, **Matplotlib**, **FPDF2**, and **Streamlit**. It routes natural-language equity queries to live market data tools, renders dark-themed price and comparison charts, and generates downloadable PDF financial reports while keeping retrieved market metrics visually separate from AI-generated commentary.

## Live Demo

- **Live App:** [https://finintel-fherg7yaqcvgeejx9bbzhn.streamlit.app/](https://finintel-fherg7yaqcvgeejx9bbzhn.streamlit.app/)

## Application Preview

![FinIntel Dark Minimalist Interface](assets/finintel_demo.png)

## Features

- **Conditional LangGraph Tool Routing:** Uses a LangGraph `StateGraph` with `ToolNode` and `MemorySaver` to select between live price/chart retrieval, company fundamentals, multi-company comparison, and PDF report export.
- **Live Market Data Grounding (`yfinance`):** Fetches real-time equity prices, market capitalization, P/E and P/B ratios, profitability margins, ROE, debt-to-equity, cash flow, and annual financial statement highlights with UTC retrieval timestamps.
- **Interactive Charts (`matplotlib`):** Generates 6-month (or configurable period) closing price charts with 50-day simple moving average (SMA) overlays and indexed-to-100 multi-company performance comparisons.
- **PDF Report Export (`fpdf2`):** Compiles structured PDF reports containing a live Yahoo Finance snapshot, AI analysis summary, embedded charts, and an educational disclaimer.
- **Minimalist Dark UI (`streamlit`):** Black minimalist interface with a collapsible sidebar (`New Chat`, `Recent Trends`, `Previous Chats`, `PDF Reports`), landing quick-prompts, and multi-turn session history.
- **Clear Data vs. AI Separation:** Displays verified Yahoo Finance metrics and charts in dedicated blocks above Gemini's analytical commentary.

## Architecture

```text
User Query (Streamlit app.py)
   │
   ▼
LangGraph StateGraph (graph.py + MemorySaver checkpointer)
   │
   ├──► Gemini Model Node (gemini-3.5-flash-lite with automatic fallback)
   │         │
   │         ├── tool_calls? ──► ToolNode (tools.py)
   │         │                      ├── get_stock_analysis
   │         │                      ├── get_company_fundamentals
   │         │                      ├── compare_companies
   │         │                      └── generate_pdf_report
   │         │                           │
   │         └◄──── JSON tool results ─────┘
   │
   ▼
Streamlit UI renders:
  1. Verified Market Data cards/tables + Matplotlib PNG chart
  2. Gemini AI analytical summary
  3. Downloadable FPDF2 report (if generated)
```

## Tech Stack

- **Agent Orchestration:** LangGraph, LangChain Core, `langchain-google-genai`
- **LLM:** Google Gemini (`gemini-3.5-flash-lite` default, configurable via `GEMINI_MODEL`, with automatic fallback to `gemini-3.5-flash` and `gemini-flash-latest`)
- **Market Data & Analytics:** `yfinance`, Pandas, NumPy
- **Visualization & Reporting:** Matplotlib, FPDF2
- **Frontend:** Streamlit (dark minimalist custom CSS)

## Project Structure

```text
fin_intel/
├── .streamlit/
│   └── config.toml          # Streamlit dark theme configuration
├── assets/
│   └── finintel_demo.png    # Verified application screenshot
├── charts/                  # Runtime-generated chart PNGs (git-ignored)
├── reports/                 # Runtime-generated PDF reports (git-ignored)
├── tests/
│   └── test_fin_intel.py    # Unit and integration tests
├── .env.example             # Environment variable template
├── .gitignore
├── app.py                   # Streamlit frontend and session management
├── config.py                # Paths, model settings, and API key loader
├── graph.py                 # LangGraph StateGraph workflow and checkpointer
├── requirements.txt
├── tools.py                 # yfinance, matplotlib, and fpdf2 agent tools
└── README.md
```

## Installation & Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/swathi-12-S/fin_intel.git
   cd fin_intel
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Set your Google Gemini API key inside `.env`:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

5. **Run the application:**
   ```bash
   streamlit run app.py
   ```

6. **Run tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (`swathi-12-S/fin_intel`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app**, select `swathi-12-S/fin_intel`, branch `main`, and main file `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GOOGLE_API_KEY = "your_gemini_api_key_here"
   ```
5. Deploy and verify the public URL.

## Known Limitations

- Market data relies on Yahoo Finance (`yfinance`), which is an unofficial feed and can occasionally rate-limit or omit specific fundamental fields for non-US tickers.
- Conversation history (`MemorySaver` and `st.session_state`) is stored in-memory for the active session rather than an external database.
- Generated outputs are strictly for educational analysis and do not constitute fiduciary or personalized financial advice.
