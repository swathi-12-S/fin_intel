import json
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import HumanMessage

from config import REPORTS_DIR
from graph import extract_text_content, get_compiled_agent
from tools import (
    _clean_ticker,
    compare_companies,
    format_market_cap,
    generate_pdf_report,
    get_company_fundamentals,
    get_stock_analysis,
    sanitize_latin1,
)


class FinIntelTests(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual(_clean_ticker(" nvda "), "NVDA")
        self.assertEqual(_clean_ticker("reliance.ns"), "RELIANCE.NS")
        self.assertEqual(format_market_cap(None), "N/A")
        self.assertEqual(format_market_cap(2_500_000_000_000), "$2.50 T")
        self.assertEqual(sanitize_latin1("₹1,000 — test"), "INR 1,000 -- test")

    def test_invalid_and_empty_tickers(self):
        empty_res = json.loads(get_stock_analysis(""))
        self.assertIn("error", empty_res)

        bad_res = json.loads(get_stock_analysis("INVALIDTICKERXYZ999"))
        self.assertIn("error", bad_res)

        bad_cmp = json.loads(compare_companies("AAPL"))
        self.assertIn("error", bad_cmp)

    def test_live_stock_fundamentals_compare_and_pdf(self):
        stock_res = json.loads(get_stock_analysis("AAPL", period="6mo"))
        self.assertNotIn("error", stock_res)
        self.assertEqual(stock_res["ticker"], "AAPL")
        self.assertIsNotNone(stock_res["current_price"])
        self.assertTrue(os.path.exists(stock_res["chart_path"]))

        fund_res = json.loads(get_company_fundamentals("AAPL"))
        self.assertNotIn("error", fund_res)
        self.assertIn("profitability", fund_res)

        cmp_res = json.loads(compare_companies("AAPL, MSFT", period="6mo"))
        self.assertEqual(len(cmp_res["companies"]), 2)
        self.assertTrue(os.path.exists(cmp_res["chart_path"]))

        pdf_res = json.loads(
            generate_pdf_report(
                title="AAPL Test Report",
                report_summary="Educational test summary with ₹ symbol — verified.",
                tickers="AAPL",
            )
        )
        self.assertEqual(pdf_res["status"], "success")
        pdf_path = REPORTS_DIR / pdf_res["filename"]
        self.assertTrue(pdf_path.exists())
        self.assertGreater(pdf_path.stat().st_size, 1000)

    def test_langgraph_multiturn_agent(self):
        agent = get_compiled_agent()
        config = {"configurable": {"thread_id": "test_thread_multiturn"}}

        turn1 = agent.invoke(
            {"messages": [HumanMessage(content="Give me the current stock price and 6-month trend for AAPL.")]},
            config=config,
        )
        reply1 = extract_text_content(turn1["messages"][-1].content)
        self.assertTrue(len(reply1) > 40)

        turn2 = agent.invoke(
            {"messages": [HumanMessage(content="Now check its operating margin and debt to equity.")]},
            config=config,
        )
        reply2 = extract_text_content(turn2["messages"][-1].content)
        self.assertTrue(len(reply2) > 40)


if __name__ == "__main__":
    unittest.main()
