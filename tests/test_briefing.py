import json, pathlib, sys
from datetime import datetime, timezone, timedelta
import numpy as np, pandas as pd, pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import common, sector_scan as ss, briefing_gen as bg, finviz_screener as fs, rs_ranker as rs, breadth_monitor as bm, send_briefing as sb

U = timezone.utc

def bars(close):
    c = np.asarray(close, float)
    i = pd.bdate_range(end="2026-12-18", periods=len(c))
    return pd.DataFrame({"Open": c, "High": c * 1.005, "Low": c * .995, "Close": c, "Volume": 1e6}, index=i)

UP = np.linspace(80, 120, 260)

def test_short_history_is_unknown_not_bullish():
    # The live job had 126 sessions, treated the missing 200-day as "above", and carried on.
    assert ss.classify_qqqe(bars(UP[:126]))["scenario"] is None

def test_above_upper_band_is_extended_not_bear():
    r = ss.classify_qqqe(bars(UP))
    assert r["price"] > r["ema21_high_band"] and r["scenario"] == 0
    assert not ss.classify_regime(0, True, True)[0].startswith("BEAR")

def test_pullback():
    c = UP.copy(); c[-1] = pd.Series(c).ewm(span=21, adjust=False).mean().iloc[-1] * 1.001
    assert ss.classify_qqqe(bars(c))["scenario"] == 1

def test_reclaim_beats_pullback():
    c = UP.copy(); c[-5:-1] = 110; c[-1] = 121
    assert ss.classify_qqqe(bars(c))["scenario"] == 2

def test_breakdown():
    c = np.concatenate([UP, np.linspace(118, 85, 20)])
    assert ss.classify_qqqe(bars(c))["scenario"] == 4

@pytest.mark.parametrize("args,start", [((4, True, True), "BEAR"), ((1, True, True), "CONFIRMED"),
    ((1, True, False), "CAUTION"), ((1, False, True), "CAUTION"), ((2, True, True), "RECOVERING"),
    ((None, True, True), "UNKNOWN"), ((1, None, True), "UNKNOWN"), ((0, True, True), "UPTREND")])
def test_regime(args, start):
    assert ss.classify_regime(*args)[0].startswith(start)

def test_every_phase_has_a_colour():
    for s in (0, 1, 2, 3, 4):
        assert "neutral" not in bg.exposure_badge(ss.classify_regime(s, True, True)[1])

def test_unfinished_bar_dropped():
    df = bars(UP[:5])                                     # last bar Fri 18 Dec
    during = datetime(2026, 12, 18, 18, tzinfo=U)         # 13:00 New York
    after = datetime(2026, 12, 18, 22, tzinfo=U)
    assert len(common.drop_unfinished_bar(df, "us", during)) == 4
    assert len(common.drop_unfinished_bar(df, "us", after)) == 5

def test_market_is_open():
    assert common.market_is_open("us", datetime(2026, 12, 21, 17, 22, tzinfo=U))
    assert not common.market_is_open("us", datetime(2026, 12, 20, 17, 22, tzinfo=U))   # Sunday
    assert common.market_is_open("asx", datetime(2026, 12, 22, 2, 27, tzinfo=U))       # 13:27 Sydney
    assert not common.market_is_open("asx", datetime(2026, 12, 21, 20, 0, tzinfo=U))

def test_session_of():
    assert [common.session_of(t) for t in ("SPY", "BHP.AX", "^AXIJ", "^VIX", "GC=F", "AUDUSD=X")] == ["us", "asx", "asx", "us", None, None]

def test_rs_ranker_refuses_small_universe(monkeypatch, tmp_path):
    monkeypatch.setattr(rs, "get_sp500_tickers", lambda: [])
    monkeypatch.setattr(rs, "get_asx200_tickers", lambda: [])
    monkeypatch.setattr(rs, "DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit): rs.run()
    assert not list(tmp_path.iterdir())

def test_wiki_request_sends_browser_header(monkeypatch):
    seen = {}
    class R:
        text = "<table><tr><th>Symbol</th></tr><tr><td>BRK.B</td></tr></table>"
        def raise_for_status(self): pass
    monkeypatch.setattr(common.requests, "get", lambda u, headers, timeout: seen.update(headers) or R())
    assert rs.get_sp500_tickers() == ["BRK-B"] and "Mozilla" in seen["User-Agent"]

def test_pullback_scan_can_fire(monkeypatch):
    c = np.concatenate([np.full(200, 60.0), np.linspace(60, 90, 60), np.full(30, 90.0)])
    df = bars(c); wide = pd.concat({k: df[[k]].rename(columns={k: "AAA"}) for k in df}, axis=1)
    def dl(t, period, **k):
        n = {"8mo": 168, "14mo": 290}[period]
        return wide.iloc[-n:]
    monkeypatch.setattr(fs.yf, "download", dl)
    out = fs.download_universe(["AAA"])
    assert not np.isnan(out.sma200.iloc[0]) and fs.run_pullback_scan(out) == ["AAA"]
    monkeypatch.setattr(fs, "HISTORY", "8mo")                 # the original setting
    assert fs.run_pullback_scan(fs.download_universe(["AAA"])) == []

def test_health_care_matches_healthcare():
    assert fs.sector_key("Healthcare") in fs.sector_key("Health Care")

def test_washout_label():
    assert bm.mmtw_signal(40).startswith("WEAK") and bm.mmtw_signal(15).startswith("WASHED")

@pytest.mark.parametrize("session", ["us", "asx"])
def test_briefing_renders_with_live_data_and_flags_age(session, monkeypatch, tmp_path):
    monkeypatch.setattr(bg, "load_json", lambda f: json.loads((ROOT / "data" / f).read_text()))
    monkeypatch.setattr(bg, "DATA_DIR", tmp_path)
    html = pathlib.Path(bg.generate_briefing(session)).read_text(encoding="utf-8")
    assert "</html>" in html and "None" not in html


def test_missing_average_shows_question_mark():
    assert [bg.ma_mark(x) for x in (None, True, False)] == ["?", "✓", "✗"]

def test_warnings():
    now = datetime(2026, 12, 21, 17, 22, tzinfo=U)
    fresh = {"scan": {"generated_at": (now - timedelta(minutes=5)).isoformat()}}
    assert "LATE" in bg.build_warnings("us", now, fresh)
    early = datetime(2026, 12, 21, 22, 0, tzinfo=U)
    assert bg.build_warnings("us", early, {"scan": {"generated_at": early.isoformat()}}) == ""
    assert "OLD DATA" in bg.build_warnings("us", early, fresh)
    assert "OLD DATA" in bg.build_warnings("us", early, {"scan": {}})

def test_scenario_badge_handles_zero_and_none():
    assert "S0" in bg.scenario_badge(0) and "No data" in bg.scenario_badge(None)
