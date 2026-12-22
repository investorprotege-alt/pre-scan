"""common.py: shared helpers added in the Dec 2026 review."""

from datetime import datetime, time
from io import StringIO
from zoneinfo import ZoneInfo

import pandas as pd
import requests

NY = ZoneInfo("America/New_York")
SYD = ZoneInfo("Australia/Sydney")
UA = {"User-Agent": "Mozilla/5.0 (compatible; pre-market-bot/1.1)"}

# 14 months is about 290 sessions: enough for a 200-day average and a 252-day high.
HISTORY = "14mo"


def read_wiki_tables(url: str) -> list:
    """Wikipedia refuses pandas' default request, so send a browser-style header."""
    resp = requests.get(url, headers=UA, timeout=20)
    resp.raise_for_status()
    return pd.read_html(StringIO(resp.text))


def market_is_open(session: str, now: datetime) -> bool:
    """True during the cash session (weekdays only; holidays are not modelled)."""
    if session == "us":
        local, start, end = now.astimezone(NY), time(9, 30), time(16, 0)
    else:
        local, start, end = now.astimezone(SYD), time(10, 0), time(16, 0)
    return local.weekday() < 5 and start <= local.time() < end


def drop_unfinished_bar(df: pd.DataFrame, session: str, now: datetime) -> pd.DataFrame:
    """Remove today's bar if that session has not closed yet."""
    if df.empty:
        return df
    tz, close = (NY, time(16, 10)) if session == "us" else (SYD, time(16, 20))
    local = now.astimezone(tz)
    last = df.index[-1]
    last_date = last.date() if hasattr(last, "date") else last
    if last_date == local.date() and local.time() < close:
        return df.iloc[:-1]
    return df


def session_of(ticker: str) -> str | None:
    """Which cash session a ticker belongs to. FX and futures trade around the clock."""
    if "=" in ticker or ticker == "DX-Y.NYB":
        return None
    if ticker.endswith(".AX") or ticker.startswith("^AX"):
        return "asx"
    return "us"
