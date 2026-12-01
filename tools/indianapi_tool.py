
"""
Market and financial data tools using Indian API.

Currently supports:
- Daily NSE historical price and volume data.
- Company financial information and key metrics.
"""

from __future__ import annotations

import os

import pandas as pd
import requests
from dotenv import load_dotenv

from logging_config import logger
from schemas.analysis_schemas import FinancialMetrics


load_dotenv()

HISTORICAL_API_URL = "https://stock.indianapi.in/historical_data"
STOCK_API_URL = "https://stock.indianapi.in/stock"


def fetch_historical_data(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Fetch daily historical price and volume data.

    Returns a DataFrame containing Close and Volume.
    The API does not provide separate Open, High, and Low values.
    """

    api_key = os.getenv("INDIANAPI_KEY")

    if not api_key:
        logger.error("INDIANAPI_KEY is not configured.")
        return pd.DataFrame()

    if interval != "1d":
        logger.warning("Indian API tool currently supports daily data only.")
        return pd.DataFrame()

    stock_name = (
        ticker.upper()
        .replace(".NS", "")
        .replace(".BO", "")
    )

    api_period = {
        "1y": "1yr",
        "1yr": "1yr",
    }.get(period, period)

    try:
        response = requests.get(
            HISTORICAL_API_URL,
            params={
                "stock_name": stock_name,
                "period": api_period,
                "filter": "default",
            },
            headers={"X-Api-Key": api_key},
            timeout=30,
        )

        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict) or "datasets" not in data:
            logger.warning(f"Invalid historical response for {ticker}")
            return pd.DataFrame()

        price_data = []
        volume_data = []

        for dataset in data["datasets"]:
            metric = dataset.get("metric")
            values = dataset.get("values", [])

            if metric == "Price":
                price_data = values

            elif metric == "Volume":
                volume_data = values

        if not price_data:
            logger.warning(f"No historical prices returned for {ticker}")
            return pd.DataFrame()

        df = pd.DataFrame(
            price_data,
            columns=["Date", "Close"],
        )

        df["Date"] = pd.to_datetime(df["Date"])
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.set_index("Date")

        if volume_data:
            volume_df = pd.DataFrame(
                volume_data,
                columns=["Date", "Volume", "Delivery"],
            )

            volume_df["Date"] = pd.to_datetime(volume_df["Date"])
            volume_df["Volume"] = pd.to_numeric(
                volume_df["Volume"],
                errors="coerce",
            )
            volume_df = volume_df.set_index("Date")

            df = df.join(volume_df[["Volume"]], how="left")

        df = df.sort_index().dropna(subset=["Close"])

        logger.info(
            f"[IndianAPI] Retrieved {len(df)} historical rows for {ticker}"
        )

        return df

    except requests.RequestException as e:
        logger.error(f"[IndianAPI] Request failed for {ticker}: {e}")
        return pd.DataFrame()

    except (ValueError, KeyError, TypeError) as e:
        logger.error(f"[IndianAPI] Invalid response for {ticker}: {e}")
        return pd.DataFrame()


def fetch_stock_info_indianapi(company_name: str) -> dict:
    """
    Fetch company profile and financial information.

    Args:
        company_name: Company name accepted by Indian API,
                      e.g. 'Reliance', 'TCS', or 'Infosys'.

    Returns:
        Dictionary containing company information.
        Returns an empty dictionary if the request fails.
    """

    api_key = os.getenv("INDIANAPI_KEY")

    if not api_key:
        logger.error("INDIANAPI_KEY is not configured.")
        return {}

    try:
        response = requests.get(
            STOCK_API_URL,
            params={"name": company_name},
            headers={"X-Api-Key": api_key},
            timeout=30,
        )

        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict) or not data:
            logger.warning(
                f"[IndianAPI] Invalid stock information for {company_name}"
            )
            return {}

        logger.info(
            f"[IndianAPI] Retrieved financial information for {company_name}"
        )

        return data

    except requests.RequestException as e:
        logger.error(
            f"[IndianAPI] Stock information request failed "
            f"for {company_name}: {e}"
        )
        return {}

    except ValueError as e:
        logger.error(
            f"[IndianAPI] Invalid JSON response for {company_name}: {e}"
        )
        return {}


def extract_indianapi_financial_metrics(data: dict) -> FinancialMetrics:
    """
    Convert Indian API keyMetrics into the existing FinancialMetrics model.

    Percentage values are converted into decimal fractions because
    the Financial Agent's scoring thresholds expect decimal values.

    Monetary fields are temporarily left as None until their units
    are verified.
    """

    if not isinstance(data, dict):
        return FinancialMetrics()

    # Collect metrics from all categories into one dictionary.
    all_metrics = {}

    key_metrics = data.get("keyMetrics", {})

    if isinstance(key_metrics, dict):
        for category_metrics in key_metrics.values():

            if not isinstance(category_metrics, list):
                continue

            for metric in category_metrics:

                if not isinstance(metric, dict):
                    continue

                key = metric.get("key")
                value = metric.get("value")

                if key:
                    all_metrics[key] = value

    def safe_float(value) -> float | None:
        """Convert a value into float safely."""

        try:
            if value is None:
                return None

            return float(value)

        except (TypeError, ValueError):
            return None

    def get_metric(key: str) -> float | None:
        """Retrieve a financial metric by its API key."""

        return safe_float(all_metrics.get(key))

    def get_percentage(key: str) -> float | None:
        """Convert percentage values such as 9.01 into 0.0901."""

        value = get_metric(key)

        return value / 100 if value is not None else None

    # Current market price: prefer NSE, then BSE.
    current_price_data = data.get("currentPrice", {})

    current_price = None

    if isinstance(current_price_data, dict):
        current_price = safe_float(
            current_price_data.get("NSE")
        )

        if current_price is None:
            current_price = safe_float(
                current_price_data.get("BSE")
            )

    return FinancialMetrics(
        current_price=current_price,

        # Monetary units are not yet verified.
        market_cap=None,
        revenue=None,
        free_cash_flow=None,

        revenue_growth=get_percentage(
            "revenueChangePercentTTMPOverTTM"
        ),

        eps=get_metric(
            "earningsPerShareNormalizedExcludingExtraordinaryItemsAvgDilutedSharesOutstandingTTM"
        ),

        pe_ratio=get_metric(
            "pPerEBasicExcludingExtraordinaryItemsTTM"
        ),

        roe=get_percentage(
            "returnOnAverageEquityTrailing12Month"
        ),

        profit_margin=get_percentage(
            "netProfitMarginPercentTrailing12Month"
        ),

        debt_to_equity=get_metric(
            "totalDebtPerTotalEquityMostRecentQuarter"
        ),

        dividend_yield=get_percentage(
            "currentDividendYieldCommonStockPrimaryIssueLTM"
        ),

        fifty_two_week_high=get_metric("52WeekHigh"),
        fifty_two_week_low=get_metric("52WeekLow"),

        beta=get_metric("beta"),
    )
