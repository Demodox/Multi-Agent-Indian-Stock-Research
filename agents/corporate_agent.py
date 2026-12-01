
"""
Corporate Actions Agent

Analyses dividends, stock splits, bonus issues, rights issues,
board meetings, and promoter/institutional shareholding using IndianAPI.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from logging_config import logger
from schemas.analysis_schemas import CorporateOutput, CorporateAction
from tools.indianapi_tool import fetch_stock_info_indianapi
from services.ticker_resolver import resolve_ticker, get_company_name


_LOOKBACK_DAYS = 365
_SPLIT_LOOKBACK_DAYS = 730

_INDIAN_API_NAMES = {
    "RELIANCE.NS": "Reliance",
    "TCS.NS": "TCS",
    "INFY.NS": "Infosys",
    "HCLTECH.NS": "HCL Technologies",
    "WIPRO.NS": "Wipro",
    "TECHM.NS": "Tech Mahindra",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "AXISBANK.NS": "Axis Bank",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "SBIN.NS": "State Bank of India",
    "ONGC.NS": "ONGC",
    "BPCL.NS": "Bharat Petroleum",
    "IOC.NS": "Indian Oil",
    "SUNPHARMA.NS": "Sun Pharmaceutical",
    "DRREDDY.NS": "Dr. Reddy's Laboratories",
    "CIPLA.NS": "Cipla",
    "DIVISLAB.NS": "Divi's Laboratories",
    "LUPIN.NS": "Lupin",
    "TATAMOTORS.NS": "Tata Motors",
    "MARUTI.NS": "Maruti Suzuki",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "ITC.NS": "ITC",
    "TATASTEEL.NS": "Tata Steel",
    "JSWSTEEL.NS": "JSW Steel",
    "HINDALCO.NS": "Hindalco",
}


def run_corporate_agent(ticker: str) -> CorporateOutput:
    """Fetch and analyse corporate actions using IndianAPI."""

    resolved_ticker = resolve_ticker(ticker).upper()
    company_name = _INDIAN_API_NAMES.get(
        resolved_ticker,
        get_company_name(resolved_ticker),
    )

    logger.info(
        f"[CorporateAgent] Starting for {company_name} ({resolved_ticker})"
    )

    info = fetch_stock_info_indianapi(company_name)

    if not info:
        logger.warning(
            f"[CorporateAgent] No company data received for {resolved_ticker}"
        )

        return CorporateOutput(
            stock=ticker.upper(),
            corporate_actions=[],
            impact="Neutral",
            summary=f"Corporate action data is currently unavailable for {ticker.upper()}.",
        )

    actions = _parse_indianapi_corporate_data(info)
    actions = _sort_actions(actions)

    overall_impact = _score_overall_impact(actions)
    summary = _build_summary(ticker, actions, overall_impact)

    output = CorporateOutput(
        stock=ticker.upper(),
        corporate_actions=actions,
        impact=overall_impact,
        summary=summary,
    )

    logger.info(
        f"[CorporateAgent] Done for {resolved_ticker} — "
        f"{len(actions)} actions found, overall_impact={overall_impact}"
    )

    return output


# ---------------------------------------------------------------------
# Main IndianAPI parser
# ---------------------------------------------------------------------

def _parse_indianapi_corporate_data(info: dict) -> list[CorporateAction]:
    """Convert IndianAPI corporate-action and shareholding data."""

    result = []

    corporate_data = info.get("stockCorporateActionData") or {}

    result.extend(_parse_dividends(corporate_data.get("dividend", [])))
    result.extend(_parse_splits(corporate_data.get("splits", [])))
    result.extend(_parse_bonus(corporate_data.get("bonus", [])))
    result.extend(_parse_rights(corporate_data.get("rights", [])))
    result.extend(_parse_board_meetings(corporate_data.get("boardMeetings", [])))
    result.extend(_parse_shareholding(info.get("shareholding", [])))

    return result


# ---------------------------------------------------------------------
# Date helper
# ---------------------------------------------------------------------

def _is_within_lookback(date_str: str | None, days: int) -> bool:
    """Check whether a YYYY-MM-DD date falls within the lookback window."""

    if not date_str:
        return False

    try:
        event_date = datetime.strptime(str(date_str)[:10], "%Y-%m-%d").date()
        cutoff = (datetime.now() - timedelta(days=days)).date()

        return cutoff <= event_date <= datetime.now().date()

    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------
# Dividend parser
# ---------------------------------------------------------------------

def _parse_dividends(dividends: list) -> list[CorporateAction]:
    """Parse dividend records from IndianAPI."""

    result = []

    if not isinstance(dividends, list):
        return result

    recent = [
        item for item in dividends
        if isinstance(item, dict)
        and _is_within_lookback(item.get("recordDate"), _LOOKBACK_DAYS)
    ]

    for item in recent:
        amount = item.get("value")
        date = item.get("recordDate")

        try:
            amount = float(amount)
        except (TypeError, ValueError):
            amount = None

        if amount is None:
            details = item.get("remarks") or "Dividend declared."
        else:
            details = f"Dividend of ₹{amount:.2f} per share declared."

        dividend_type = item.get("interimOrFinal")
        if dividend_type:
            details += f" Type: {dividend_type}."

        result.append(
            CorporateAction(
                action_type="Dividend",
                date=date,
                details=details,
                impact="Neutral",
            )
        )

    return result


# ---------------------------------------------------------------------
# Stock split parser
# ---------------------------------------------------------------------

def _parse_splits(splits: list) -> list[CorporateAction]:
    """Parse stock split records from IndianAPI."""

    result = []

    if not isinstance(splits, list):
        return result

    for item in splits:
        if not isinstance(item, dict):
            continue

        date = item.get("recordDate") or item.get("sortDate")

        if not _is_within_lookback(date, _SPLIT_LOOKBACK_DAYS):
            continue

        details = item.get("remarks") or "Stock split announced."

        result.append(
            CorporateAction(
                action_type="Stock Split",
                date=date,
                details=details,
                impact="Neutral",
            )
        )

    return result


# ---------------------------------------------------------------------
# Bonus issue parser
# ---------------------------------------------------------------------

def _parse_bonus(bonus_records: list) -> list[CorporateAction]:
    """Parse bonus share issue records from IndianAPI."""

    result = []

    if not isinstance(bonus_records, list):
        return result

    for item in bonus_records:
        if not isinstance(item, dict):
            continue

        date = item.get("recordDate") or item.get("dateOfAnnouncement")

        if not _is_within_lookback(date, _LOOKBACK_DAYS):
            continue

        announcement_date = item.get("dateOfAnnouncement")
        details = item.get("remarks") or "Bonus shares issued."

        if announcement_date:
            details += f" Announcement date: {announcement_date}."

        result.append(
            CorporateAction(
                action_type="Bonus",
                date=date,
                details=details,
                impact="Positive",
            )
        )

    return result


# ---------------------------------------------------------------------
# Rights issue parser
# ---------------------------------------------------------------------

def _parse_rights(rights_records: list) -> list[CorporateAction]:
    """Parse rights issue records from IndianAPI."""

    result = []

    if not isinstance(rights_records, list):
        return result

    for item in rights_records:
        if not isinstance(item, dict):
            continue

        date = (
            item.get("recordDate")
            or item.get("sortDate")
            or item.get("dateOfAnnouncement")
        )

        if not _is_within_lookback(date, _LOOKBACK_DAYS):
            continue

        details = item.get("remarks") or "Rights issue announced."

        result.append(
            CorporateAction(
                action_type="Rights Issue",
                date=date,
                details=details,
                impact="Neutral",
            )
        )

    return result


# ---------------------------------------------------------------------
# Board meeting parser
# ---------------------------------------------------------------------

def _parse_board_meetings(meetings: list) -> list[CorporateAction]:
    """Parse board meeting records without treating them as confirmed earnings dates."""

    result = []

    if not isinstance(meetings, list):
        return result

    for item in meetings:
        if not isinstance(item, dict):
            continue

        date = item.get("boardMeetDate")

        if not _is_within_lookback(date, _LOOKBACK_DAYS):
            continue

        purpose = item.get("purpose") or "Board meeting"
        remarks = item.get("remarks") or ""

        details = f"Board meeting scheduled for: {purpose}."

        if remarks:
            details += f" Remarks: {remarks}"

        result.append(
            CorporateAction(
                action_type="Board Meeting",
                date=date,
                details=details,
                impact="Neutral",
            )
        )

    return result


# ---------------------------------------------------------------------
# Shareholding parser
# ---------------------------------------------------------------------

def _parse_shareholding(shareholding: list) -> list[CorporateAction]:
    """Report latest promoter and institutional holdings."""

    result = []

    if not isinstance(shareholding, list):
        return result

    for category in shareholding:
        if not isinstance(category, dict):
            continue

        display_name = str(category.get("displayName", "")).lower()
        category_name = str(category.get("categoryName", "")).lower()

        is_promoter = "promoter" in display_name or "promoter" in category_name
        is_fii = "fii" in display_name or "foreign institutional" in category_name
        is_mf = (
            "mutual fund" in display_name
            or "insurance" in display_name
            or "mf" == display_name
        )

        if not (is_promoter or is_fii or is_mf):
            continue

        records = category.get("categories", [])

        if not isinstance(records, list) or not records:
            continue

        valid_records = []

        for record in records:
            if not isinstance(record, dict):
                continue

            try:
                percentage = float(record.get("percentage"))
                date = record.get("holdingDate")

                if date:
                    valid_records.append((date, percentage))

            except (TypeError, ValueError):
                continue

        if not valid_records:
            continue

        valid_records.sort(key=lambda x: x[0], reverse=True)

        latest_date, latest_percentage = valid_records[0]
        previous_percentage = (
            valid_records[1][1] if len(valid_records) > 1 else None
        )

        change_text = ""

        if previous_percentage is not None:
            change = latest_percentage - previous_percentage

            change_text = (
                f" Change from previous reported period: "
                f"{change:+.2f} percentage points."
            )

        if is_promoter:
            action_type = "Promoter Holding"
        else:
            action_type = "Institutional Holding"

        impact = "Neutral"

        details = (
            f"{category.get('displayName', 'Shareholder')} holding: "
            f"{latest_percentage:.2f}% as of {latest_date}."
            f"{change_text}"
        )

        result.append(
            CorporateAction(
                action_type=action_type,
                date=latest_date,
                details=details,
                impact=impact,
            )
        )

    return result


# ---------------------------------------------------------------------
# Scoring and summary helpers
# ---------------------------------------------------------------------

def _sort_actions(actions: list[CorporateAction]) -> list[CorporateAction]:
    """Sort actions by date descending; undated actions go last."""

    def sort_key(action: CorporateAction) -> str:
        return action.date or "0000-00-00"

    return sorted(actions, key=sort_key, reverse=True)


def _score_overall_impact(actions: list[CorporateAction]) -> str:
    """Calculate overall impact from positive and negative actions."""

    if not actions:
        return "Neutral"

    positive = sum(1 for action in actions if action.impact == "Positive")
    negative = sum(1 for action in actions if action.impact == "Negative")

    if positive > negative + 1:
        return "Positive"

    if negative > positive + 1:
        return "Negative"

    return "Neutral"


def _build_summary(
    ticker: str,
    actions: list[CorporateAction],
    overall_impact: str,
) -> str:
    """Generate a concise corporate action summary."""

    if not actions:
        return (
            f"No significant corporate actions identified for {ticker.upper()} "
            f"in the review period."
        )

    types_found = list(dict.fromkeys(
        action.action_type for action in actions
    ))

    types_str = ", ".join(types_found[:5])

    dividends = [
        action for action in actions
        if action.action_type == "Dividend"
    ]

    board_meetings = [
        action for action in actions
        if action.action_type == "Board Meeting"
    ]

    parts = [
        f"{len(actions)} corporate record(s) identified: {types_str}."
    ]

    if dividends:
        parts.append(
            f"{len(dividends)} recent dividend record(s) found."
        )

    if board_meetings:
        parts.append(
            f"{len(board_meetings)} board meeting record(s) found."
        )

    parts.append(
        f"Overall corporate action impact: {overall_impact}."
    )

    return " ".join(parts)
