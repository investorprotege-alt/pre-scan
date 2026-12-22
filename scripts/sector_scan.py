"""
sector_scan.py — Ranks US + ASX sectors by 1W/1M ROC, checks index health,
commodities, FX, and QQQE 21DMA structure scenario.

Outputs: data/sector_scan.json
"""

import json
import os
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf
import pytz

from common import HISTORY, drop_unfinished_bar, session_of

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "watchlist.json")
os.makedirs(DATA_DIR, exist_ok=True)


def load_config():
    with open(CONFIG_PATH) as f:
        return json.load(f)


def pct_change_over(prices: pd.Series, days: int) -> float:
    """Return % change over the last `days` trading days."""
    if len(prices) < days + 1:
        return None
    return round((prices.iloc[-1] / prices.iloc[-days - 1] - 1) * 100, 2)


def get_ema(prices: pd.Series, period: int) -> float:
    if len(prices) < period:
        return None
    return round(float(prices.ewm(span=period, adjust=False).mean().iloc[-1]), 4)


def get_sma(prices: pd.Series, period: int) -> float:
    if len(prices) < period:
        return None
    return round(float(prices.rolling(period).mean().iloc[-1]), 4)


def get_atr(hist: pd.DataFrame, period: int = 14) -> float:
    """Average True Range over `period` days."""
    if len(hist) < period + 1:
        return None
    high = hist["High"]
    low = hist["Low"]
    close = hist["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return round(float(tr.rolling(period).mean().iloc[-1]), 4)


HIST_CACHE: dict = {}   # ticker -> price history, so each ticker downloads once


def fetch_ticker_data(ticker: str, period: str = HISTORY) -> dict:
    """Download OHLCV and compute key metrics for a single ticker."""
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period=period, auto_adjust=True)
        hist = hist.dropna(subset=["Close"])
        session = session_of(ticker)
        if session:
            hist = drop_unfinished_bar(hist, session, datetime.now(timezone.utc))
        if hist.empty:
            return {"ticker": ticker, "error": "no data"}
        HIST_CACHE[ticker] = hist

        close = hist["Close"]
        price = round(float(close.iloc[-1]), 4)

        result = {
            "ticker": ticker,
            "price": price,
            "last_bar": str(hist.index[-1].date()),
            "1w_roc": pct_change_over(close, 5),
            "1m_roc": pct_change_over(close, 21),
            "3m_roc": pct_change_over(close, 63),
            "6m_roc": pct_change_over(close, 126),
            "ema10":  get_ema(close, 10),
            "ema21":  get_ema(close, 21),
            "sma50":  get_sma(close, 50),
            "sma200": get_sma(close, 200),
            "atr14":  get_atr(hist, 14),
        }

        # Distance from 50MA and 200MA (% above/below)
        if result["sma50"]:
            result["pct_from_50sma"] = round((price / result["sma50"] - 1) * 100, 2)
        if result["sma200"]:
            result["above_200sma"] = price > result["sma200"]
            result["pct_from_200sma"] = round((price / result["sma200"] - 1) * 100, 2)

        # ATR% from 50MA (Jeff Sun regime filter)
        if result["sma50"] and result["atr14"]:
            dist_from_50 = abs(price - result["sma50"])
            result["atr_mult_from_50sma"] = round(dist_from_50 / result["atr14"], 2)

        # 52-week high/low
        hist_1y = hist.iloc[-252:]
        if len(hist_1y) >= 252:
            result["52w_high"] = round(float(hist_1y["High"].max()), 4)
            result["52w_low"]  = round(float(hist_1y["Low"].min()), 4)
            result["pct_from_52w_high"] = round((price / result["52w_high"] - 1) * 100, 2)

        return result
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}


def classify_qqqe(hist: pd.DataFrame) -> dict:
    """
    Classify QQQE using the 21DMA structure (21 EMA of highs, closes and lows).

      0 = Extended        above the high band, no recent reclaim: uptrend, wait for a pullback
      1 = Pullback        between the mid and high bands, above the 200-day
      2 = Reclaim         back above mid after closing below the low band in the last 5 sessions
      3 = Reject, higher low   below mid, above the 200-day, higher than 10 sessions ago
      4 = Reject, lower low    everything else, including below the 200-day
      None = not enough history to decide
    """
    if len(hist) < 200:
        return {"scenario": None, "description": f"UNKNOWN: only {len(hist)} sessions of history, 200 needed"}

    close = hist["Close"]
    ema = lambda s: s.ewm(span=21, adjust=False).mean()
    high_band, mid_band, low_band = ema(hist["High"]), ema(close), ema(hist["Low"])
    price  = float(close.iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])

    above_200  = price > sma200
    above_mid  = price > float(mid_band.iloc[-1])
    above_high = price > float(high_band.iloc[-1])
    # Compare each day with that day's own band, over the 5 sessions before today.
    recent_break = bool((close.iloc[-6:-1] < low_band.iloc[-6:-1]).any())
    higher_low   = price > float(close.iloc[-10])

    if above_200 and above_mid and recent_break:
        scenario, desc = 2, "Reclaim & backtest: engage, build positions"
    elif above_200 and above_high:
        scenario, desc = 0, "Extended above structure: uptrend intact, wait for a pullback before adding"
    elif above_200 and above_mid:
        scenario, desc = 1, "Pullback in uptrend: full Focus List execution"
    elif above_200 and higher_low:
        scenario, desc = 3, "Reject & higher low: pilot positions only (max 1-2% NER)"
    else:
        scenario, desc = 4, "Reject & lower low: NO longs, preserve capital"

    return {
        "scenario": scenario,
        "description": desc,
        "price": round(price, 4),
        "ema21_high_band": round(float(high_band.iloc[-1]), 4),
        "ema21_mid_band":  round(float(mid_band.iloc[-1]), 4),
        "ema21_low_band":  round(float(low_band.iloc[-1]), 4),
        "above_200sma": above_200,
        "sma200": round(sma200, 4),
    }


def classify_regime(scenario, spy_above_200, spy_above_50) -> tuple:
    """Return (regime, exposure_phase). Missing data gives UNKNOWN, never BEAR or BULL."""
    if scenario is None or spy_above_200 is None or spy_above_50 is None:
        return "UNKNOWN: data missing, check charts by hand", "Unknown"
    if scenario == 4:
        return "BEAR / BREAKDOWN: preserve capital", "Breakdown"
    if not spy_above_200:
        return "CAUTION: SPY below its 200-day, pilot positions only", "Out of Correction"
    if scenario == 3:
        return "CAUTION: pilot positions only", "Out of Correction"
    if scenario == 2:
        return "RECOVERING: build positions", "Out of Correction"
    if scenario == 0:
        return "UPTREND, EXTENDED: hold winners, no chasing", "Overbought"
    if spy_above_50:
        return "CONFIRMED UPTREND: full exposure", "Confirmed Uptrend Pullback"
    return "CAUTION: SPY below its 50-day, reduced size", "Out of Correction"


def rank_sectors(sector_list: list, data_map: dict, label: str) -> list:
    """Return sector list sorted by 1W ROC descending, with top N flagged."""
    rows = []
    for item in sector_list:
        ticker = item["ticker"]
        d = data_map.get(ticker, {})
        if "error" in d:
            continue
        rows.append({
            "ticker":   ticker,
            "name":     item.get("name", ticker),
            "price":    d.get("price"),
            "1w_roc":   d.get("1w_roc"),
            "1m_roc":   d.get("1m_roc"),
            "3m_roc":   d.get("3m_roc"),
            "above_200sma": d.get("above_200sma"),
        })
    rows.sort(key=lambda x: x["1w_roc"] if x["1w_roc"] is not None else -999, reverse=True)
    top_n = 3 if label == "US" else 2
    for i, row in enumerate(rows):
        row["rank"] = i + 1
        row["top"] = i < top_n
    return rows


def run():
    print("Loading config...")
    cfg = load_config()

    # --- Collect all tickers to download ---
    all_tickers = set()
    for item in cfg["us_sector_etfs"]:     all_tickers.add(item["ticker"])
    for item in cfg["asx_sector_etfs"]:    all_tickers.add(item["ticker"])
    for item in cfg["indices"]:            all_tickers.add(item["ticker"])
    for item in cfg["commodities"]:        all_tickers.add(item["ticker"])
    for item in cfg["fx"]:                 all_tickers.add(item["ticker"])
    # ASX leaders
    for group in cfg["asx_leaders"].values():
        for item in group:
            all_tickers.add(item["ticker"])

    print(f"Fetching data for {len(all_tickers)} tickers...")
    data_map = {}
    for ticker in sorted(all_tickers):
        print(f"  {ticker}...", end="", flush=True)
        data_map[ticker] = fetch_ticker_data(ticker)
        print(" done")

    # --- QQQE 21DMA scenario ---
    print("Computing QQQE scenario...")
    qqqe_scenario = classify_qqqe(HIST_CACHE.get("QQQE", pd.DataFrame()))

    # --- Sector rankings ---
    us_sectors_ranked  = rank_sectors(cfg["us_sector_etfs"], data_map, "US")
    asx_sectors_ranked = rank_sectors(cfg["asx_sector_etfs"], data_map, "ASX")

    # --- Index health ---
    index_health = []
    for item in cfg["indices"]:
        d = data_map.get(item["ticker"], {})
        index_health.append({
            "ticker":     item["ticker"],
            "name":       item["name"],
            "price":      d.get("price"),
            "sma50":      d.get("sma50"),
            "sma200":     d.get("sma200"),
            "above_50sma":  d.get("price", 0) > d.get("sma50", 9e9) if d.get("sma50") else None,
            "above_200sma": d.get("above_200sma"),
            "1w_roc":     d.get("1w_roc"),
            "1m_roc":     d.get("1m_roc"),
            "atr_mult_from_50sma": d.get("atr_mult_from_50sma"),
        })

    # RSP/SPY and QQQE/QQQ equal-weight divergence
    rsp = data_map.get("RSP", {}).get("price")
    spy_price = data_map.get("SPY", {}).get("price")
    qqq = data_map.get("QQQ", {}).get("price")
    qqqe = data_map.get("QQQE", {}).get("price")
    equal_weight_ratios = {
        "rsp_spy_ratio": round(rsp / spy_price, 4) if rsp and spy_price else None,
        "qqqe_qqq_ratio": round(qqqe / qqq, 4) if qqqe and qqq else None,
    }

    # --- Commodities ---
    commodities = []
    for item in cfg["commodities"]:
        d = data_map.get(item["ticker"], {})
        commodities.append({
            "ticker":       item["ticker"],
            "name":         item["name"],
            "leveraged_etf": item.get("leveraged_etf"),
            "price":        d.get("price"),
            "1w_roc":       d.get("1w_roc"),
            "1m_roc":       d.get("1m_roc"),
            "above_50sma":  d.get("price", 0) > d.get("sma50", 9e9) if d.get("sma50") else None,
            "above_200sma": d.get("above_200sma"),
            "ema21":        d.get("ema21"),
            "sma50":        d.get("sma50"),
        })

    # --- FX ---
    fx_data = []
    for item in cfg["fx"]:
        d = data_map.get(item["ticker"], {})
        fx_data.append({
            "ticker":   item["ticker"],
            "name":     item["name"],
            "price":    d.get("price"),
            "1w_roc":   d.get("1w_roc"),
            "1m_roc":   d.get("1m_roc"),
            "above_200sma": d.get("above_200sma"),
        })

    # --- ASX leader status ---
    asx_leaders_status = {}
    for group_name, group in cfg["asx_leaders"].items():
        asx_leaders_status[group_name] = []
        for item in group:
            d = data_map.get(item["ticker"], {})
            status = {
                "ticker":   item["ticker"],
                "name":     item["name"],
                "sector":   item["sector"],
                "price":    d.get("price"),
                "ema10":    d.get("ema10"),
                "ema21":    d.get("ema21"),
                "sma50":    d.get("sma50"),
                "sma200":   d.get("sma200"),
                "above_200sma": d.get("above_200sma"),
                "1w_roc":   d.get("1w_roc"),
                "pct_from_52w_high": d.get("pct_from_52w_high"),
            }
            # Proximity to key MAs
            for ma_key, ma_label in [("ema10", "10EMA"), ("ema21", "21EMA"), ("sma50", "50SMA")]:
                ma_val = d.get(ma_key)
                if ma_val and d.get("price"):
                    pct = round((d["price"] / ma_val - 1) * 100, 2)
                    status[f"pct_from_{ma_label.lower()}"] = pct
                    # Flag if within 3% of the MA (potential U&R zone)
                    status[f"near_{ma_label.lower()}"] = abs(pct) <= 3.0
            asx_leaders_status[group_name].append(status)

    # --- VIX regime signal ---
    vix_d = data_map.get("^VIX", {})
    vix_price = vix_d.get("price")
    if vix_price:
        if vix_price < 15:
            vix_regime = "LOW — Complacent market"
        elif vix_price < 20:
            vix_regime = "NORMAL"
        elif vix_price < 30:
            vix_regime = "ELEVATED — Caution"
        else:
            vix_regime = "HIGH — Fear / Potential opportunity"
    else:
        vix_regime = "Unknown"

    # --- Market regime score (simple) ---
    spy = data_map.get("SPY", {})
    spy_above_200 = spy.get("above_200sma")
    spy_pct_50    = spy.get("pct_from_50sma")
    spy_above_50  = None if spy_pct_50 is None else spy_pct_50 > 0
    regime, exposure_phase = classify_regime(
        qqqe_scenario.get("scenario"), spy_above_200, spy_above_50)

    # --- Assemble output ---
    output = {
        "generated_at": datetime.now(pytz.timezone("Australia/Sydney")).isoformat(),
        "market_regime": {
            "regime": regime,
            "exposure_phase": exposure_phase,
            "vix": vix_price,
            "vix_regime": vix_regime,
            "spy_above_200sma": spy_above_200,
            "spy_above_50sma": spy_above_50,
            "last_us_bar": spy.get("last_bar"),
        },
        "qqqe_scenario": qqqe_scenario,
        "equal_weight_ratios": equal_weight_ratios,
        "us_sectors": us_sectors_ranked,
        "asx_sectors": asx_sectors_ranked,
        "index_health": index_health,
        "commodities": commodities,
        "fx": fx_data,
        "asx_leaders": asx_leaders_status,
    }

    out_path = os.path.join(DATA_DIR, "sector_scan.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved -> {out_path}")
    return output


if __name__ == "__main__":
    run()
