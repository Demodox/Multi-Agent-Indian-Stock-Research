"""
Market Brief Service.
Fetches NIFTY/SENSEX data, top gainers/losers, and generates the daily brief.
"""

from __future__ import annotations

from datetime import date, timedelta

import requests

from tools.indianapi_tool import fetch_historical_data
from tools.news_rss_tool import fetch_market_news
from prompts.sector_prompt import build_market_brief_prompt
from services.llm_service import generate_text
from logging_config import logger

_NIFTY50_TICKER  = "^NSEI"
_SENSEX_TICKER   = "^BSESN"
_TIGZIG_URL = "https://yfin-h.tigzig.com/v1/get-adj-close/"

# Top 20 NIFTY stocks to scan for gainers/losers
_NIFTY_SAMPLE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS",
    "BAJFINANCE.NS", "WIPRO.NS", "TATAMOTORS.NS", "SUNPHARMA.NS", "ONGC.NS",
    "TECHM.NS", "MARUTI.NS", "TATASTEEL.NS", "HCLTECH.NS", "NTPC.NS",
]


def _fetch_indices_data() -> tuple[dict, dict]:
    """
    Fetch the latest NIFTY 50 and SENSEX closing prices
    using the free Tigzig historical-data API.
    """
    start_date = date.today() - timedelta(days=7)
    end_date = date.today()

    params = {
        "tickers": f"{_NIFTY50_TICKER},{_SENSEX_TICKER}",
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
    }

    try:
        response = requests.get(
            _TIGZIG_URL,
            params=params,
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict):
            raise ValueError("Unexpected index API response format.")

        def calculate_change(ticker: str) -> dict:
            values = []

            for trading_date, prices in data.items():
                if not isinstance(prices, dict):
                    continue

                price = prices.get(ticker)

                if price is not None:
                    values.append((trading_date, float(price)))

            values.sort(key=lambda item: item[0])

            if len(values) < 2:
                return {
                    "ticker": ticker,
                    "close": None,
                    "prev_close": None,
                    "change_pct": None,
                }

            prev_close = values[-2][1]
            last_close = values[-1][1]

            if prev_close == 0:
                raise ValueError(f"Previous closing price is zero for {ticker}.")

            change_pct = ((last_close - prev_close) / prev_close) * 100

            return {
                "ticker": ticker,
                "close": round(last_close, 2),
                "prev_close": round(prev_close, 2),
                "change_pct": round(change_pct, 2),
            }

        nifty_data = calculate_change(_NIFTY50_TICKER)
        sensex_data = calculate_change(_SENSEX_TICKER)

        logger.info("[MarketBrief] Successfully fetched index data from Tigzig.")

        return nifty_data, sensex_data

    except Exception as e:
        logger.warning(f"[MarketBrief] Index data fetch failed: {e}")

        empty_data = {
            "close": None,
            "prev_close": None,
            "change_pct": None,
        }

        return (
            {"ticker": _NIFTY50_TICKER, **empty_data},
            {"ticker": _SENSEX_TICKER, **empty_data},
        )


def _fetch_movers(tickers: list[str]) -> tuple[list[dict], list[dict]]:
    """
    Identify the top 5 gainers and losers using IndianAPI historical data.
    """
    movers: list[dict] = []

    for ticker in tickers:
        try:
            hist = fetch_historical_data(
                ticker,
                period="1y",
                interval="1d",
            )

            if hist.empty or len(hist) < 2:
                logger.warning(f"[MarketBrief] Insufficient data for {ticker}")
                continue

            prev_close = float(hist["Close"].iloc[-2])
            last_close = float(hist["Close"].iloc[-1])

            if prev_close <= 0:
                continue

            change_pct = ((last_close - prev_close) / prev_close) * 100

            movers.append({
                "symbol": ticker.replace(".NS", ""),
                "change_pct": round(change_pct, 2),
                "close": round(last_close, 2),
            })

        except Exception as e:
            logger.warning(
                f"[MarketBrief] Failed to fetch data for {ticker}: {e}"
            )

    gainers = sorted(
        [m for m in movers if m["change_pct"] > 0],
        key=lambda x: -x["change_pct"],
    )

    losers = sorted(
        [m for m in movers if m["change_pct"] < 0],
        key=lambda x: x["change_pct"],
    )

    logger.info(
        f"[MarketBrief] Found {len(gainers)} gainers and {len(losers)} losers."
    )

    return gainers[:5], losers[:5]


def generate_market_brief() -> dict:
    """
    Generate the daily Indian market brief using the configured LLM provider.

    Returns:
        Dictionary containing date, report_markdown, index changes,
        top gainers, and top losers.
    """
    logger.info("[MarketBrief] Generating daily market brief...")

    today = date.today().isoformat()

    # Fetch NIFTY 50 and SENSEX data
    nifty_data, sensex_data = _fetch_indices_data()

    # Fetch top stock gainers and losers
    gainers, losers = _fetch_movers(_NIFTY_SAMPLE)

    # Fetch latest market news
    news = fetch_market_news(max_articles=15)

    # Build the prompt for the LLM
    prompt = build_market_brief_prompt(
        nifty_data,
        sensex_data,
        gainers,
        losers,
        news,
    )

    try:
        report_md = generate_text(prompt)

    except Exception as e:
        logger.error(f"[MarketBrief] AI report generation failed: {e}")

        report_md = (
            f"# Indian Market Brief — {today}\n\n"
            f"Market data was fetched, but AI report generation failed: {e}"
        )

    return {
        "date": today,
        "report_markdown": report_md,
        "nifty_change_pct": nifty_data.get("change_pct"),
        "sensex_change_pct": sensex_data.get("change_pct"),
        "top_gainers": gainers,
        "top_losers": losers,
    }