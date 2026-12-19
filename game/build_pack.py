"""
build_pack.py: find breakout setups in real daily data and write them as a chart pack for the game.

The pack format (v3) is the one game/index.html reads and game/reconcile.py checks:
  {"v":3, "built":"...Z", "bench":"QQQ", "setups":[{t,n,d,k,bi,p,e,b,q,qs,qb,ds,a}, ...]}

What makes a setup (all measured on the day before the buy, so nothing from the future leaks in).
Both kinds need an uptrend (50-day over a rising 200-day, close over the 200-day), an ADR under 12%
and a base no more than 35% deep. The pivot is the prior day's high; the buy day trades over it.
  base ("m":"base"): close over the 50-day, within 15% of the 52-week high and 8% of the base high,
      3-month return beats the benchmark, a tight or inside pivot day (range <= 1 ADR, 3 days <= 2 ADR)
  pullback ("m":"pullback"): pulled back to the 21 EMA or the 50-day in the last 5 days, still within
      25% of the 52-week high, a quiet or inside pivot day, after a 10%+ trend over 3 months
  * Entry = a penny over the pivot, or the open if it gapped over (a buy stop fills at the open).
    An open more than 1% over the pivot is kept as a "no trade" lesson, capped at 5% of a pack
  * At least 200 bars before (for the 200-day line) and 60 complete sessions after (the full round)
  * The same ticker is not used again within 60 sessions, so one chart never shows another's outcome

Prices are rescaled with a random factor k so the real price cannot give the stock away
(shown = real * k, volume shown = real / k so dollar volume is unchanged). The reveal divides by k.

Usage:
  python game/build_pack.py --universe watchlist --out data/breakout_pack.json
  python game/build_pack.py --tickers NVDA,ANET,CELH --years 6 --out my_pack.json
  python game/build_pack.py --universe sp500,ndx --merge data/breakout_pack.json --out data/breakout_pack.json
  python game/build_pack.py --csv-dir prices/ --tickers AAA,BBB --out test_pack.json   (offline: TICKER.csv files)

Every pack is checked with reconcile.audit before it is written; a setup that fails a check is dropped.
"""
import argparse
import json
import math
import os
import random
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(__file__))
import reconcile  # noqa: E402

HIST = 260          # bars shown before the buy day (about a year)
MIN_HIST = 200      # fewer than this and there is no 200-day line at the buy
AFTER = 65          # bars kept after the buy day; the game plays 60
MIN_AFTER = 60
GAP_DAYS = 60       # sessions before the same ticker can give another setup
BUY_RANGE = 0.01
ROOT = os.path.join(os.path.dirname(__file__), "..")


# ---------------------------------------------------------------- indicators
def sma(a, n):
    out, s = [None] * len(a), 0.0
    for i, x in enumerate(a):
        s += x
        if i >= n:
            s -= a[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def r2(x):
    return math.floor(x * 100 + 0.5) / 100


# ---------------------------------------------------------------- data
def yymmdd(d):
    return (d.year % 100) * 10000 + d.month * 100 + d.day


def complete_bars(df, now=None):
    """Drop a bar for a session that has not closed yet (the cause of the partial-bar errors)."""
    now = now or datetime.now(timezone.utc)
    ny = now - timedelta(hours=5)                       # close enough for a cut-off at 17:00 New York
    last_ok = ny.date() if ny.hour >= 17 else ny.date() - timedelta(days=1)
    return df[[d.date() <= last_ok for d in df.index]]


def load_yf(tickers, years):
    import yfinance as yf
    data = yf.download(tickers, period=f"{years}y", auto_adjust=True, group_by="ticker",
                       threads=True, progress=False)
    out = {}
    for t in tickers:
        try:
            df = data[t] if len(tickers) > 1 else data
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(df) > MIN_HIST + MIN_AFTER:
                out[t] = df
        except KeyError:
            pass
    return out


def load_csv(tickers, folder):
    import pandas as pd
    out = {}
    for t in tickers:
        f = os.path.join(folder, f"{t}.csv")
        if os.path.exists(f):
            df = pd.read_csv(f, parse_dates=["Date"], index_col="Date").sort_index()
            out[t] = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return out


def universe(names):
    import pandas as pd
    cfg = json.load(open(os.path.join(ROOT, "config", "watchlist.json")))
    out = []
    for u in names.split(","):
        u = u.strip()
        if u == "watchlist":   # the US names in config/watchlist.json
            for key in ("us_focus_list", "us_sector_etfs"):
                out += [x["ticker"] if isinstance(x, dict) else x for x in cfg.get(key, [])]
            out += [x["leveraged_etf"] for x in cfg.get("commodities", []) if x.get("leveraged_etf")]
        elif u == "rs":
            rs = json.load(open(os.path.join(ROOT, "data", "rs_rankings.json")))
            out += [x["ticker"] for x in rs.get("us_rankings", []) if x.get("rs_score", 0) >= 80]
        elif u == "sp500":
            out += pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        elif u == "ndx":
            for tb in pd.read_html("https://en.wikipedia.org/wiki/Nasdaq-100"):
                if "Ticker" in tb.columns:
                    out += tb["Ticker"].tolist()
                    break
    return sorted({t for t in out if isinstance(t, str) and not t.endswith(".AX") and "^" not in t and "=" not in t})


# ---------------------------------------------------------------- detection
def ema(a, n):
    out, k, e = [None] * len(a), 2 / (n + 1), None
    for i, x in enumerate(a):
        if i == n - 1:
            e = sum(a[:n]) / n
        elif i >= n:
            e = x * k + e * (1 - k)
        if i >= n - 1:
            out[i] = e
    return out


def classify(o, h, l, c, q, i, s50, s200, e21):
    """'base', 'pullback' or None for a buy on day i. Only bars up to i-1 are read, plus whether day i traded over the pivot."""
    y = i - 1
    if y < 220 or s200[y] is None or s200[y - 20] is None or e21[y] is None:
        return None
    if not (s50[y] > s200[y] and s200[y] > s200[y - 20] and c[y] > s200[y]):
        return None
    adr = sum(h[k] / l[k] - 1 for k in range(y - 19, y + 1)) / 20
    if adr > 0.12:                                   # too wild to size sensibly
        return None
    pivot = h[y]
    if h[i] < r2(pivot) + 0.01 and o[i] <= pivot:    # never traded over the pivot
        return None
    hi52 = max(h[max(0, y - 251):y + 1])
    lo = max(0, i - 65)
    P = max(h[lo:i])
    ip = max(k for k in range(lo, i) if h[k] == P)
    if (P - min(l[ip:i])) / P > 0.35:                # base too deep
        return None
    day = h[y] / l[y] - 1
    span3 = max(h[y - 2:y + 1]) / min(l[y - 2:y + 1]) - 1
    inside = h[y] <= h[y - 1] and l[y] >= l[y - 1]
    # base breakout: a tight day near the top of the base, from a leader
    if (c[y] > s50[y] and c[y] >= 0.85 * hi52 and (P - pivot) / P <= 0.08
            and c[y] / c[y - 63] > q[y] / q[y - 63]
            and (day <= adr or inside) and span3 <= 2 * adr):
        return "base"
    # pullback: an uptrend that came back to the 21 EMA or the 50-day and stalled there
    near = min(l[y - 4:y + 1])
    touched = near <= e21[y] * 1.01 or near <= s50[y] * 1.015
    if (touched and c[y] >= s50[y] * 0.97 and c[y] >= 0.75 * hi52 and c[y] < pivot
            and (day <= 1.2 * adr or inside) and span3 <= 3 * adr
            and max(c[y - 63:y + 1]) / min(c[y - 63:y + 1]) > 1.10):   # it has been trending, not chopping
        return "pullback"
    return None


def candidates(o, h, l, c, q):
    """(index, kind) for every day that is a valid buy day."""
    s50, s200, e21 = sma(c, 50), sma(c, 200), ema(c, 21)
    out = []
    for i in range(MIN_HIST + 1, len(c) - MIN_AFTER):
        k = classify(o, h, l, c, q, i, s50, s200, e21)
        if k:
            out.append((i, k))
    return out


def pick(found):
    """The first signal of a run, then nothing for GAP_DAYS sessions."""
    out, last = [], -10 ** 9
    for i, kind in found:
        if i - last >= GAP_DAYS:
            out.append((i, kind))
            last = i
    return out


# ---------------------------------------------------------------- pack
def make_setup(t, name, df, qdf, i, rng, today):
    idx = df.index
    lo, hi = max(0, i - HIST), min(len(df) - 1, i + AFTER)
    d = df.iloc[lo:hi + 1]
    qd = qdf.reindex(d.index)
    if qd["Close"].isna().any():
        return None
    o, h, l, c, v = (d[x].tolist() for x in ("Open", "High", "Low", "Close", "Volume"))
    bi = i - lo
    pivot_real = h[bi - 1]
    # scale so the shown pivot lands somewhere between 15 and 300, and the lowest shown price stays over 3
    target = math.exp(rng.uniform(math.log(15), math.log(300)))
    k = target / pivot_real
    if min(l) * k < 3:
        k = 3.0 / min(l)
    k = round(k, 6)
    bars = []
    for j in range(len(d)):
        O, H, L, C = r2(o[j] * k), r2(h[j] * k), r2(l[j] * k), r2(c[j] * k)
        H, L = max(H, O, C), min(L, O, C)       # rounding can never break a candle
        bars.append([O, H, L, C, int(round(v[j] / k))])
    p = bars[bi - 1][1]
    e = max(r2(p + 0.01), bars[bi][0])
    if bars[bi][1] < e and bars[bi][0] <= p:
        return None
    qs = max(0, bi - 200)
    qb = [[r2(x) for x in qd.iloc[j][["Open", "High", "Low", "Close"]]] + [int(qd.iloc[j]["Volume"])] for j in range(qs, len(d))]
    return {
        "t": t, "n": name or t, "d": idx[i].date().isoformat(), "k": k, "bi": bi, "p": p, "e": e,
        "b": bars, "q": [r2(x) for x in qd["Close"]], "qs": qs, "qb": qb,
        "ds": [yymmdd(x.date()) for x in d.index], "a": yymmdd(today),
    }


def names_for(tickers):
    out = {}
    try:
        import yfinance as yf
        for t in tickers:
            try:
                out[t] = yf.Ticker(t).info.get("shortName") or t
            except Exception:
                out[t] = t
    except ImportError:
        pass
    return out


def build(data, qdf, seed=None, max_per_ticker=6, no_trade_cap=0.05, names=None):
    rng = random.Random(seed)
    today = datetime.now(timezone.utc).date()
    qdf = complete_bars(qdf)
    setups = []
    for t, df in sorted(data.items()):
        df = complete_bars(df)
        common = df.index.intersection(qdf.index)
        df = df.loc[common]
        if len(df) < MIN_HIST + MIN_AFTER + 2:
            continue
        o, h, l, c = (df[x].tolist() for x in ("Open", "High", "Low", "Close"))
        q = qdf.loc[common]["Close"].tolist()
        chosen = pick(candidates(o, h, l, c, q))[-max_per_ticker:]
        for i, kind in chosen:
            s = make_setup(t, (names or {}).get(t), df, qdf, i, rng, today)
            if s:
                s["m"] = kind
                setups.append(s)
    # keep "opened past the range" lessons rare
    nf = [s for s in setups if s["e"] > r2(s["p"] * (1 + BUY_RANGE))]
    keep_nf = set(id(s) for s in rng.sample(nf, min(len(nf), int(no_trade_cap * len(setups)))))
    setups = [s for s in setups if not (s["e"] > r2(s["p"] * (1 + BUY_RANGE))) or id(s) in keep_nf]
    return setups


def merge(old, new):
    """Add new setups to an old pack, skipping a ticker already used within GAP_DAYS sessions (about 85 calendar days)."""
    have = {}
    for s in old:
        have.setdefault(s["t"], []).append(datetime.fromisoformat(s["d"]))
    out = list(old)
    for s in new:
        d = datetime.fromisoformat(s["d"])
        if any(abs((d - x).days) < 85 for x in have.get(s["t"], [])):
            continue
        have.setdefault(s["t"], []).append(d)
        out.append(s)
    return out


def clean(pack):
    """Drop every setup the reconciler flags as an ERROR. Returns the dropped ids."""
    bad = {r["id"] for r in reconcile.audit(pack) if r["level"] == "ERROR" and r["id"] != "-"}
    pack["setups"] = [s for s in pack["setups"] if f"{s['t']}|{s['d']}" not in bad]
    return sorted(bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", help="comma list")
    ap.add_argument("--universe", help="watchlist, rs, sp500, ndx (comma list)")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--bench", default="QQQ")
    ap.add_argument("--csv-dir", help="read TICKER.csv files (Date,Open,High,Low,Close,Volume) instead of yfinance")
    ap.add_argument("--merge", help="existing pack to add to")
    ap.add_argument("--max-per-ticker", type=int, default=6)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--names", action="store_true", help="look up company names (slow)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tickers = []
    if a.tickers:
        tickers += [x.strip().upper() for x in a.tickers.split(",") if x.strip()]
    if a.universe:
        tickers += universe(a.universe)
    tickers = sorted(set(tickers) - {a.bench})
    if not tickers:
        sys.exit("no tickers: pass --tickers or --universe")
    print(f"{len(tickers)} tickers")

    load = (lambda ts: load_csv(ts, a.csv_dir)) if a.csv_dir else (lambda ts: load_yf(ts, a.years))
    bench = load([a.bench]).get(a.bench)
    if bench is None:
        sys.exit(f"no data for the benchmark {a.bench}")
    data = {}
    for j in range(0, len(tickers), 100):
        data.update(load(tickers[j:j + 100]))
    print(f"{len(data)} with enough history")

    setups = build(data, bench, seed=a.seed, max_per_ticker=a.max_per_ticker)
    if a.names and setups:
        nm = names_for(sorted({s["t"] for s in setups}))
        for s in setups:
            s["n"] = nm.get(s["t"], s["t"])
    old = []
    if a.merge and os.path.exists(a.merge):
        old = json.load(open(a.merge))["setups"]
    pack = {"v": 3, "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "bench": a.bench,
            "setups": merge(old, setups)}
    dropped = clean(pack)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(pack, f, separators=(",", ":"))
    print(f"found {len(setups)} new setups, {len(old)} kept from the old pack, {len(dropped)} dropped by the reconciler")
    print(f"wrote {len(pack['setups'])} setups to {a.out}")


if __name__ == "__main__":
    main()
