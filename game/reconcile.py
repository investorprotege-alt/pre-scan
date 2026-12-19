"""
reconcile.py: audit a breakout chart pack (v3 JSON) for data that does not line up.

Usage:  python game/reconcile.py PACK.json [--html PAGE.html] [--json OUT.json]

A pack is {"v":3,"bench":"QQQ","setups":[...]}; a setup holds
  t ticker, d breakout date (ISO), k display scale (shown = real * k),
  bi breakout bar index, p pivot (shown), e entry (shown),
  b [[o,h,l,c,v],...] stock bars (shown), q benchmark closes (same length as b),
  qs/qb benchmark candles from bar qs on, ds dates as yymmdd ints.
If --html is given, the pack is read from <script id="pack"> in that page.

Every check reports ERROR (the game will show or score something wrong) or WARN (suspicious).
"""
import argparse, json, re, sys
from collections import defaultdict
from datetime import date

MAX_DAYS, BUY_RANGE = 60, 0.01


def yymmdd(n):
    return date(2000 + n // 10000, n // 100 % 100, n % 100)


def r2(x):
    return round(x * 100) / 100


def ema(a, n):
    out, k, e = [None] * len(a), 2 / (n + 1), None
    for i in range(len(a)):
        if i == n - 1:
            e = sum(a[:n]) / n
        elif i >= n:
            e = a[i] * k + e * (1 - k)
        if i >= n - 1:
            out[i] = e
    return out


def load(path, html):
    txt = open(html or path, encoding="utf-8").read()
    if html:
        m = re.search(r'<script type="application/json" id="pack">(.*?)</script>', txt, re.S)
        txt = m.group(1)
    return json.loads(txt)


def audit(pack):
    out = []
    pack = pack
    def add(level, s, code, msg):
        out.append({"level": level, "id": f"{s['t']}|{s['d']}" if s else "-", "code": code, "msg": msg})

    S = pack["setups"]
    bench_close = defaultdict(set)    # yymmdd -> set of benchmark closes seen
    bench_bar = defaultdict(set)
    real_close = defaultdict(lambda: defaultdict(set))   # ticker -> yymmdd -> real closes
    seen = defaultdict(list)

    for s in S:
        b, q, ds, n, bi = s["b"], s["q"], s.get("ds") or [], len(s["b"]), s["bi"]
        k = s["k"]
        # ---- shape
        if len(q) != n: add("ERROR", s, "len_q", f"q has {len(q)} closes, b has {n} bars")
        if ds and len(ds) != n: add("ERROR", s, "len_ds", f"ds has {len(ds)} dates, b has {n} bars")
        if "qb" in s and len(s["qb"]) != n - s["qs"]: add("ERROR", s, "len_qb", f"qb has {len(s['qb'])} bars, expected {n - s['qs']}")
        if not (0 < bi < n): add("ERROR", s, "bi", f"bi {bi} outside 0..{n-1}"); continue
        # ---- OHLC sanity
        for i, (o, h, l, c, v) in enumerate(b):
            if min(o, h, l, c) <= 0: add("ERROR", s, "nonpos", f"bar {i} has a price <= 0")
            if h < max(o, c) - 1e-9 or l > min(o, c) + 1e-9 or h < l: add("ERROR", s, "ohlc", f"bar {i} O{o} H{h} L{l} C{c} is not a valid candle")
            if v < 0: add("ERROR", s, "vol", f"bar {i} negative volume")
            if v == 0: add("WARN", s, "vol0", f"bar {i} zero volume")
        for i, x in enumerate(s.get("qb", [])):
            o, h, l, c, v = x
            if h < max(o, c) - 1e-9 or l > min(o, c) + 1e-9: add("ERROR", s, "qohlc", f"benchmark bar {i + s['qs']} is not a valid candle")
            if abs(c - q[i + s["qs"]]) > 0.011: add("ERROR", s, "qb_q", f"benchmark candle close {c} != q {q[i + s['qs']]} at bar {i + s['qs']}")
        # ---- dates
        if ds:
            dts = [yymmdd(x) for x in ds]
            for i in range(1, n):
                if dts[i] <= dts[i - 1]: add("ERROR", s, "ds_order", f"date {ds[i]} not after {ds[i-1]}")
                gap = (dts[i] - dts[i - 1]).days
                if gap > 5: add("WARN", s, "ds_gap", f"{gap}-day hole between {ds[i-1]} and {ds[i]} (missing bars?)")
            for i, d in enumerate(dts):
                if d.weekday() >= 5: add("ERROR", s, "weekend", f"bar {i} dated a weekend {ds[i]}")
            if dts[bi].isoformat() != s["d"]: add("ERROR", s, "d_bi", f"d {s['d']} but ds[bi] is {dts[bi]}")
            if s.get("w"):
                m, dd, y = s["w"].split("/")
                if f"{y}-{m}-{dd}" != s["d"]: add("ERROR", s, "w_d", f"CTT buy date {s['w']} != d {s['d']}")
            for i in range(n if not s.get("syn") else 0):   # a synthetic chart has its own made-up market
                bench_close[ds[i]].add(round(q[i], 2))
                real_close[s["t"]][ds[i]].add(b[i][3] / k)
                if i >= s.get("qs", n):
                    bench_bar[ds[i]].add(tuple(round(x, 2) for x in s["qb"][i - s["qs"]][:4]))
        # ---- the breakout bar and the order
        o, h, l, c, v = b[bi]
        p, e = s["p"], s["e"]
        lim = r2(p * (1 + BUY_RANGE))
        nofill = e > lim
        if h < p - 1e-9: add("ERROR", s, "no_touch", f"breakout high {h} never reached the pivot {p}: a buy stop would not fill")
        if e < o - 0.005 and o > p and not s.get("x"):
            # a buy stop that gaps fills at the open, not at the pivot; past the buy range it does not fill at all
            if o > lim: add("ERROR", s, "gap_past_range", f"opened {o} ({(o/p-1)*100:.2f}% over pivot {p}), past the 1% range, but entry {e} makes it a filled buy")
            else: add("ERROR", s, "fill_lt_open", f"entry {e} under the open {o} on a gap over the pivot {p}: a buy stop fills at the open")
        if abs(e - p) < 0.005 and o <= p: add("WARN", s, "no_penny", f"entry {e} equals the pivot; most setups enter a penny over it")
        if not nofill:
            if e > h + 0.005 or e < l - 0.005: add("ERROR", s, "fill_range", f"entry {e} outside the breakout bar {l}..{h}")
            if e < p - 0.005: add("ERROR", s, "fill_lt_pivot", f"entry {e} under the pivot {p}")
        pdh = b[bi - 1][1]
        if abs(p - pdh) > 0.015 and not s.get("x"):
            add("WARN", s, "pivot_custom", f"pivot {p} is not the prior day high {pdh} (hand-drawn level?)")
        if b[bi - 1][3] > p: add("WARN", s, "closed_over", f"closed {b[bi-1][3]} over the pivot {p} the day before")
        # ---- enough bars
        if bi < 200: add("WARN", s, "short_hist", f"only {bi} bars before the breakout: no 200-day line at the buy")
        if bi < 65: add("ERROR", s, "short_base", f"only {bi} bars: base stats need 65")
        built = str(pack.get("built", ""))[:10]
        if ds and built and yymmdd(ds[-1]).isoformat() >= built:
            add("ERROR", s, "partial_bar", f"last bar {ds[-1]} is the pack's build day {built}: likely an unfinished intraday bar")
        after = n - 1 - bi
        if after < MAX_DAYS: add("WARN", s, "short_tail", f"only {after} sessions after the buy (round is {MAX_DAYS}): the outcome is cut short")
        # ---- splits / bad prints
        for i in range(1, n):
            r = b[i][0] / b[i - 1][3]
            if r > 1.6 or r < 0.55: add("WARN", s, "jump", f"open/prior close {r:.2f} at bar {i} ({ds[i] if ds else i}): split not adjusted?")
        # ---- display precision
        if min(x[2] for x in b) < 2: add("WARN", s, "tiny", f"lowest shown price {min(x[2] for x in b)}: cent rounding distorts the bars")
        ticks = [round(x[1] - x[2], 2) for x in b[bi - 20:bi]]
        if ticks and sum(ticks) / len(ticks) < 0.10: add("WARN", s, "coarse", f"average shown range {sum(ticks)/len(ticks):.3f} near the cent tick")
        seen[s["t"]].append((s["d"], s.get("z")))

    # ---- cross-setup: same benchmark on the same date
    for d, vals in bench_close.items():
        if max(vals) - min(vals) > 0.011:
            add("ERROR", None, "bench_mismatch", f"{d}: benchmark closes disagree across setups: {len(vals)} values from {min(vals)} to {max(vals)}")
    for d, vals in bench_bar.items():
        if len(vals) > 1:
            add("ERROR", None, "bench_bar_mismatch", f"{d}: benchmark candles disagree across setups")
    # ---- cross-setup: same ticker on the same date, after undoing the scale
    for t, byd in real_close.items():
        for d, vals in byd.items():
            # cent rounding of the shown price allows 0.005/k of noise in the real price
            if len(vals) > 1 and max(vals) - min(vals) > max(0.006 * min(vals), 0.02):
                add("WARN", None, "scale_mismatch", f"{t} {d}: real closes disagree across its setups {sorted(round(v, 3) for v in vals)}")
                break
    # ---- duplicates / near duplicates
    for t, lst in seen.items():
        lst.sort()
        for (d1, _), (d2, _) in zip(lst, lst[1:]):
            gap = (date.fromisoformat(d2) - date.fromisoformat(d1)).days
            if gap < 20: add("WARN", None, "near_dup", f"{t}: setups {d1} and {d2} only {gap} days apart (the later one shows in the earlier one's outcome)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", nargs="?")
    ap.add_argument("--html")
    ap.add_argument("--json")
    a = ap.parse_args()
    pack = load(a.pack, a.html)
    res = audit(pack)
    by = defaultdict(list)
    for r in res: by[(r["level"], r["code"])].append(r)
    print(f"{len(pack['setups'])} setups, {sum(r['level']=='ERROR' for r in res)} errors, {sum(r['level']=='WARN' for r in res)} warnings")
    for (lvl, code), rs in sorted(by.items()):
        print(f"\n{lvl} {code}: {len(rs)}")
        for r in rs[:6]: print(f"   {r['id']}: {r['msg']}")
        if len(rs) > 6: print(f"   ... {len(rs)-6} more")
    if a.json: json.dump(res, open(a.json, "w"), indent=1)
    sys.exit(1 if any(r["level"] == "ERROR" for r in res) else 0)


if __name__ == "__main__":
    main()
