from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
from fpdf import FPDF, XPos, YPos

from config import ALLOWED_PERIODS, CHARTS_DIR, DEFAULT_HISTORY_PERIOD, MODEL_NAME, REPORTS_DIR, SHORT_MA


UNICODE_REPLACEMENTS = {
    "\u2014": "--",
    "\u2013": "-",
    "\u2022": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u20b9": "INR ",
    "\u20ac": "EUR ",
    "\u00a3": "GBP ",
    "\u00a5": "JPY ",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _clean_ticker(raw_ticker: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9.\-=^]", "", (raw_ticker or "").strip().upper())
    return cleaned


def _safe_float(value: Any, digits: int = 2) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _safe_pct(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return round(float(value) * 100.0, 2)
    except (TypeError, ValueError):
        return None


def format_market_cap(value: Any) -> str:
    """Convert raw market cap or monetary value into a compact readable string."""
    if value is None or pd.isna(value):
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"

    sign = "-" if num < 0 else ""
    num = abs(num)
    if num >= 1_000_000_000_000:
        return f"{sign}${num / 1_000_000_000_000:.2f} T"
    if num >= 1_000_000_000:
        return f"{sign}${num / 1_000_000_000:.2f} B"
    if num >= 1_000_000:
        return f"{sign}${num / 1_000_000:.2f} M"
    return f"{sign}${num:,.0f}"


def sanitize_latin1(text: str) -> str:
    """Normalize common Unicode symbols before FPDF latin-1 encoding."""
    for src, dst in UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def _style_dark_axis(ax: plt.Axes, fig: plt.Figure) -> None:
    fig.patch.set_facecolor("#0A0A0A")
    ax.set_facecolor("#0A0A0A")
    ax.tick_params(colors="#A1A1AA", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#2A2A2A")
    ax.grid(True, linestyle="--", alpha=0.25, color="#52525B")


_SNAPSHOT_CACHE: dict[str, dict[str, Any]] = {}


def _get_safe_info(stock: yf.Ticker) -> dict[str, Any]:
    """Fetch ticker info and supplement missing fields from fast_info (cloud-resilient)."""
    try:
        info = dict(stock.info or {})
    except Exception:
        info = {}

    try:
        fast = stock.fast_info
        if fast:
            if not info.get("currentPrice") and not info.get("regularMarketPrice"):
                info["currentPrice"] = fast.get("lastPrice") or fast.get("previousClose")
            if not info.get("marketCap"):
                info["marketCap"] = fast.get("marketCap")
            if not info.get("currency"):
                info["currency"] = fast.get("currency") or "USD"
            if not info.get("fiftyTwoWeekHigh"):
                info["fiftyTwoWeekHigh"] = fast.get("yearHigh")
            if not info.get("fiftyTwoWeekLow"):
                info["fiftyTwoWeekLow"] = fast.get("yearLow")
    except Exception:
        pass

    return info


def _latest_stmt_num(df: pd.DataFrame | None, candidates: list[str]) -> float | None:
    if df is None or df.empty or len(df.columns) == 0:
        return None
    col = df.columns[0]
    for name in candidates:
        if name in df.index:
            val = df.loc[name, col]
            if not pd.isna(val):
                try:
                    return float(val)
                except (TypeError, ValueError):
                    return None
    return None


def _extract_statement_rows(df: pd.DataFrame, row_candidates: list[tuple[str, list[str]]]) -> dict[str, dict[str, str]]:
    """Extract the two most recent annual periods for selected statement line items."""
    if df is None or df.empty:
        return {}

    result: dict[str, dict[str, str]] = {}
    columns = list(df.columns[:2])
    for label, candidates in row_candidates:
        matched_row = next((name for name in candidates if name in df.index), None)
        if matched_row is None:
            continue
        period_values: dict[str, str] = {}
        for col in columns:
            period_label = str(col.date()) if hasattr(col, "date") else str(col)
            period_values[period_label] = format_market_cap(df.loc[matched_row, col])
        if period_values:
            result[label] = period_values
    return result


def get_stock_analysis(ticker: str, period: str = DEFAULT_HISTORY_PERIOD) -> str:
    """
    Fetch live stock price, valuation summary, and generate a historical price chart.

    Use this tool when the user asks about a company's current stock price,
    price trend, 52-week range, market cap, or requests a stock chart.
    """
    symbol = _clean_ticker(ticker)
    if not symbol:
        return json.dumps({"error": "Please provide a valid stock ticker symbol (for example, AAPL or NVDA)."})

    chosen_period = period.strip().lower() if period else DEFAULT_HISTORY_PERIOD
    if chosen_period not in ALLOWED_PERIODS:
        chosen_period = DEFAULT_HISTORY_PERIOD

    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(period=chosen_period)
        info = _get_safe_info(stock)

        if hist.empty and not info.get("currentPrice") and not info.get("regularMarketPrice"):
            return json.dumps({"error": f"No market data found for ticker '{symbol}'. Verify the symbol and try again."})

        current_price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
        if current_price is None and not hist.empty:
            current_price = _safe_float(hist["Close"].iloc[-1])

        period_return_pct = None
        sma_50 = None
        chart_path = ""

        if not hist.empty and len(hist["Close"].dropna()) > 0:
            closes = hist["Close"].dropna()
            if len(closes) >= 2 and closes.iloc[0] != 0:
                period_return_pct = round(((closes.iloc[-1] - closes.iloc[0]) / closes.iloc[0]) * 100.0, 2)
            if len(closes) >= SHORT_MA:
                sma_series = closes.rolling(SHORT_MA).mean()
                sma_50 = _safe_float(sma_series.iloc[-1])
            else:
                sma_series = None

            fig, ax = plt.subplots(figsize=(7.2, 3.4))
            _style_dark_axis(ax, fig)
            ax.plot(closes.index, closes.values, color="#FFFFFF", linewidth=1.8, label="Close Price")
            if sma_series is not None and sma_series.notna().any():
                ax.plot(sma_series.index, sma_series.values, color="#71717A", linewidth=1.3, linestyle="--", label="50-Day SMA")

            ax.set_title(f"{symbol} | {chosen_period.upper()} Closing Price", color="#FFFFFF", fontsize=10, fontweight="bold", pad=10)
            ax.set_ylabel(f"Price ({info.get('currency', 'USD')})", color="#A1A1AA", fontsize=8)
            ax.legend(frameon=False, labelcolor="#D4D4D8", fontsize=8, loc="upper left")
            plt.xticks(rotation=30)
            plt.tight_layout()

            chart_filename = f"{symbol}_chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            saved_path = CHARTS_DIR / chart_filename
            plt.savefig(saved_path, dpi=160, facecolor=fig.get_facecolor())
            plt.close(fig)
            chart_path = str(saved_path)

        payload = {
            "data_source": "Yahoo Finance (yfinance)",
            "retrieved_at_utc": _utc_now(),
            "ticker": symbol,
            "company": info.get("longName") or info.get("shortName") or symbol,
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "currency": info.get("currency", "USD"),
            "current_price": current_price,
            "market_cap": format_market_cap(info.get("marketCap")),
            "trailing_pe": _safe_float(info.get("trailingPE")),
            "forward_pe": _safe_float(info.get("forwardPE")),
            "price_to_book": _safe_float(info.get("priceToBook")),
            "fifty_two_week_high": _safe_float(info.get("fiftyTwoWeekHigh")),
            "fifty_two_week_low": _safe_float(info.get("fiftyTwoWeekLow")),
            "beta": _safe_float(info.get("beta")),
            "period": chosen_period,
            "period_return_pct": period_return_pct,
            "sma_50": sma_50,
            "business_summary": (info.get("longBusinessSummary") or "N/A")[:450],
            "chart_path": chart_path,
        }
        _SNAPSHOT_CACHE[symbol] = payload
        return json.dumps(payload, indent=2)
    except Exception as exc:
        return json.dumps({"error": f"Failed to retrieve market data for '{symbol}': {exc}"})


def get_company_fundamentals(ticker: str) -> str:
    """
    Retrieve company profitability, leverage, cash flow metrics, and annual financial statement highlights.

    Use this tool when the user asks about fundamentals, margins, ROE, debt,
    balance sheet strength, revenue, net income, or financial health.
    """
    symbol = _clean_ticker(ticker)
    if not symbol:
        return json.dumps({"error": "Please provide a valid stock ticker symbol."})

    try:
        stock = yf.Ticker(symbol)
        info = _get_safe_info(stock)
        income_stmt = stock.income_stmt
        balance_sheet = stock.balance_sheet
        try:
            cashflow_stmt = stock.cashflow
        except Exception:
            cashflow_stmt = None

        if not info and (income_stmt is None or income_stmt.empty) and (balance_sheet is None or balance_sheet.empty):
            return json.dumps({"error": f"No fundamental data available for '{symbol}'."})

        # Fallback computations directly from financial statements if info is throttled
        rev = _latest_stmt_num(income_stmt, ["Total Revenue", "Operating Revenue"])
        gp = _latest_stmt_num(income_stmt, ["Gross Profit"])
        op_inc = _latest_stmt_num(income_stmt, ["Operating Income", "EBIT"])
        net_inc = _latest_stmt_num(income_stmt, ["Net Income", "Net Income Common Stockholders"])
        total_debt = _latest_stmt_num(balance_sheet, ["Total Debt"])
        equity = _latest_stmt_num(balance_sheet, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
        fcf_stmt = _latest_stmt_num(cashflow_stmt, ["Free Cash Flow"])
        ocf_stmt = _latest_stmt_num(cashflow_stmt, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])

        gross_margin = _safe_pct(info.get("grossMargins"))
        if gross_margin is None and rev and gp is not None:
            gross_margin = round((gp / rev) * 100.0, 2)

        op_margin = _safe_pct(info.get("operatingMargins"))
        if op_margin is None and rev and op_inc is not None:
            op_margin = round((op_inc / rev) * 100.0, 2)

        net_margin = _safe_pct(info.get("profitMargins"))
        if net_margin is None and rev and net_inc is not None:
            net_margin = round((net_inc / rev) * 100.0, 2)

        roe = _safe_pct(info.get("returnOnEquity"))
        if roe is None and equity and net_inc is not None:
            roe = round((net_inc / equity) * 100.0, 2)

        debt_to_eq = _safe_float(info.get("debtToEquity"))
        if debt_to_eq is None and equity and total_debt is not None:
            debt_to_eq = round((total_debt / equity) * 100.0, 2)

        fcf_val = info.get("freeCashflow") if info.get("freeCashflow") is not None else fcf_stmt
        ocf_val = info.get("operatingCashflow") if info.get("operatingCashflow") is not None else ocf_stmt

        income_highlights = _extract_statement_rows(
            income_stmt,
            [
                ("Total Revenue", ["Total Revenue", "Operating Revenue"]),
                ("Operating Income", ["Operating Income", "EBIT"]),
                ("Net Income", ["Net Income", "Net Income Common Stockholders"]),
            ],
        )
        balance_highlights = _extract_statement_rows(
            balance_sheet,
            [
                ("Total Assets", ["Total Assets"]),
                ("Total Liabilities", ["Total Liabilities Net Minority Interest", "Total Liabilities"]),
                ("Total Debt", ["Total Debt"]),
                ("Cash & Equivalents", ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]),
            ],
        )

        payload = {
            "data_source": "Yahoo Finance (yfinance)",
            "retrieved_at_utc": _utc_now(),
            "ticker": symbol,
            "company": info.get("longName") or info.get("shortName") or symbol,
            "valuation_and_growth": {
                "trailing_pe": _safe_float(info.get("trailingPE")),
                "forward_pe": _safe_float(info.get("forwardPE")),
                "price_to_book": _safe_float(info.get("priceToBook")),
                "price_to_sales_ttm": _safe_float(info.get("priceToSalesTrailing12Months")),
                "revenue_growth_pct": _safe_pct(info.get("revenueGrowth")),
                "earnings_growth_pct": _safe_pct(info.get("earningsGrowth")),
            },
            "profitability": {
                "gross_margin_pct": gross_margin,
                "operating_margin_pct": op_margin,
                "net_margin_pct": net_margin,
                "return_on_equity_pct": roe,
                "return_on_assets_pct": _safe_pct(info.get("returnOnAssets")),
            },
            "balance_sheet_and_cash_flow": {
                "debt_to_equity": debt_to_eq,
                "current_ratio": _safe_float(info.get("currentRatio")),
                "free_cash_flow": format_market_cap(fcf_val),
                "operating_cash_flow": format_market_cap(ocf_val),
            },
            "annual_income_statement": income_highlights,
            "annual_balance_sheet": balance_highlights,
        }
        return json.dumps(payload, indent=2)
    except Exception as exc:
        return json.dumps({"error": f"Failed to retrieve fundamentals for '{symbol}': {exc}"})


def compare_companies(tickers: str, period: str = DEFAULT_HISTORY_PERIOD) -> str:
    """
    Compare 2 to 4 companies side-by-side on valuation, profitability, and indexed price performance.

    Pass tickers separated by commas or spaces, e.g. 'AAPL, MSFT' or 'NVDA AMD'.
    """
    raw_parts = [p for p in re.split(r"[\s,;]+", (tickers or "").strip()) if p]
    symbols = []
    for part in raw_parts:
        sym = _clean_ticker(part)
        if sym and sym not in symbols:
            symbols.append(sym)

    if len(symbols) < 2:
        return json.dumps({"error": "Provide at least two valid tickers to compare (for example, 'AAPL, MSFT')."})
    symbols = symbols[:4]

    chosen_period = period.strip().lower() if period else DEFAULT_HISTORY_PERIOD
    if chosen_period not in ALLOWED_PERIODS:
        chosen_period = DEFAULT_HISTORY_PERIOD

    companies: list[dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    _style_dark_axis(ax, fig)
    palette = ["#FFFFFF", "#60A5FA", "#34D399", "#FBBF24"]
    plotted = 0

    for idx, symbol in enumerate(symbols):
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period=chosen_period)
            info = _get_safe_info(stock)
            closes = hist["Close"].dropna() if not hist.empty else pd.Series(dtype=float)

            current_price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
            if current_price is None and not closes.empty:
                current_price = _safe_float(closes.iloc[-1])

            period_return = None
            if len(closes) >= 2 and closes.iloc[0] != 0:
                indexed = (closes / closes.iloc[0]) * 100.0
                period_return = round(float(indexed.iloc[-1] - 100.0), 2)
                ax.plot(indexed.index, indexed.values, color=palette[idx % len(palette)], linewidth=1.8, label=symbol)
                plotted += 1

            companies.append(
                {
                    "ticker": symbol,
                    "company": info.get("shortName") or info.get("longName") or symbol,
                    "currency": info.get("currency", "USD"),
                    "current_price": current_price,
                    "market_cap": format_market_cap(info.get("marketCap")),
                    "trailing_pe": _safe_float(info.get("trailingPE")),
                    "price_to_book": _safe_float(info.get("priceToBook")),
                    "operating_margin_pct": _safe_pct(info.get("operatingMargins")),
                    "roe_pct": _safe_pct(info.get("returnOnEquity")),
                    "period_return_pct": period_return,
                }
            )
        except Exception as exc:
            companies.append({"ticker": symbol, "error": str(exc)})

    chart_path = ""
    if plotted >= 2:
        ax.set_title(f"Indexed Performance (Base = 100, {chosen_period.upper()})", color="#FFFFFF", fontsize=10, fontweight="bold", pad=10)
        ax.set_ylabel("Indexed Value", color="#A1A1AA", fontsize=8)
        ax.legend(frameon=False, labelcolor="#D4D4D8", fontsize=8, loc="upper left")
        plt.xticks(rotation=30)
        plt.tight_layout()
        filename = f"compare_{'_'.join(symbols)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        saved_path = CHARTS_DIR / filename
        plt.savefig(saved_path, dpi=160, facecolor=fig.get_facecolor())
        chart_path = str(saved_path)
    plt.close(fig)

    return json.dumps(
        {
            "data_source": "Yahoo Finance (yfinance)",
            "retrieved_at_utc": _utc_now(),
            "period": chosen_period,
            "companies": companies,
            "chart_path": chart_path,
        },
        indent=2,
    )


class _FinIntelPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(70, 70, 70)
        self.cell(0, 7, "FinIntel | Financial Intelligence Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(210, 210, 210)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(115, 115, 115)
        self.cell(
            0,
            8,
            f"Page {self.page_no()} | Educational analysis only - not personalized or fiduciary financial advice.",
            align="C",
        )


def _find_relevant_charts(tickers: str) -> list[str]:
    symbols = [_clean_ticker(p) for p in re.split(r"[\s,;]+", tickers or "") if p.strip()]
    all_pngs = sorted(CHARTS_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not all_pngs:
        return []

    if symbols:
        matched: list[str] = []
        for sym in symbols:
            for png in all_pngs:
                if png.name.startswith(f"{sym}_chart_") or f"_{sym}_" in png.name:
                    matched.append(str(png))
                    break
        if matched:
            return matched[:2]

    return [str(all_pngs[0])]


def generate_pdf_report(title: str, report_summary: str, tickers: str = "") -> str:
    """
    Generate a formatted PDF report combining live Yahoo Finance snapshots, charts, and AI analysis.

    Always call this tool after collecting live metrics when the user asks to export,
    create, save, or download a PDF report.
    """
    try:
        clean_title = sanitize_latin1((title or "FinIntel Financial Analysis Report").strip())
        clean_summary = sanitize_latin1((report_summary or "No summary provided.").strip())
        clean_summary = re.sub(r"[*_`#]+", "", clean_summary)

        pdf = _FinIntelPDF()
        pdf.set_auto_page_break(auto=True, margin=18)
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 16)
        pdf.set_text_color(15, 15, 15)
        pdf.multi_cell(0, 8, clean_title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 6, f"Generated: {_utc_now()}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

        # Live Market Snapshot table for requested tickers
        symbols = [_clean_ticker(p) for p in re.split(r"[\s,;]+", tickers or "") if p.strip()][:4]
        if symbols:
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(20, 20, 20)
            pdf.cell(0, 7, "1. Live Market Data Snapshot (Source: Yahoo Finance)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(1)
            pdf.set_font("Helvetica", "", 9.5)
            for sym in symbols:
                try:
                    cached = _SNAPSHOT_CACHE.get(sym)
                    if cached:
                        line = (
                            f"{sym} ({sanitize_latin1(str(cached.get('company') or sym))}): "
                            f"Price={cached.get('current_price', 'N/A')} {cached.get('currency', 'USD')} | "
                            f"Market Cap={cached.get('market_cap', 'N/A')} | "
                            f"P/E={cached.get('trailing_pe', 'N/A')} | P/B={cached.get('price_to_book', 'N/A')}"
                        )
                    else:
                        info = _get_safe_info(yf.Ticker(sym))
                        price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
                        mcap = format_market_cap(info.get("marketCap"))
                        pe = _safe_float(info.get("trailingPE"))
                        pb = _safe_float(info.get("priceToBook"))
                        line = (
                            f"{sym} ({sanitize_latin1(str(info.get('shortName') or sym))}): "
                            f"Price={price if price is not None else 'N/A'} {info.get('currency', 'USD')} | "
                            f"Market Cap={mcap} | P/E={pe if pe is not None else 'N/A'} | P/B={pb if pb is not None else 'N/A'}"
                        )
                    pdf.multi_cell(0, 5.5, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                except Exception:
                    pdf.multi_cell(0, 5.5, f"{sym}: Live snapshot unavailable.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(4)

        # AI-Generated Analysis section
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(20, 20, 20)
        section_heading = f"2. AI-Generated Analysis ({MODEL_NAME})" if symbols else f"AI-Generated Analysis ({MODEL_NAME})"
        pdf.cell(0, 7, section_heading, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(35, 35, 35)
        pdf.multi_cell(0, 5.8, clean_summary, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(5)

        # Embed matching charts without deleting them (keeps chat UI intact)
        for chart_file in _find_relevant_charts(tickers):
            if os.path.exists(chart_file):
                if pdf.get_y() > 195:
                    pdf.add_page()
                pdf.image(chart_file, x=14, w=182)
                pdf.ln(4)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"financial_report_{timestamp}.pdf"
        filepath = REPORTS_DIR / filename
        pdf.output(str(filepath))

        return json.dumps(
            {
                "status": "success",
                "filename": filename,
                "generated_at_utc": _utc_now(),
            },
            indent=2,
        )
    except Exception as exc:
        return json.dumps({"status": "error", "error": f"Failed to generate PDF report: {exc}"})


all_tools = [
    get_stock_analysis,
    get_company_fundamentals,
    compare_companies,
    generate_pdf_report,
]
