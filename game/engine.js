/* Tape test engine: pure functions, no DOM. Loads in the browser (window.Tape) and in node (require).
   A "setup" is one chart in the pack format that game/build_pack.py writes and game/reconcile.py checks:
     t ticker, n name, d buy date, k scale (shown = real * k), bi buy-day index, p pivot, e entry,
     b [[o,h,l,c,v]], q benchmark closes, qs + qb benchmark candles from bar qs, ds dates yymmdd, m kind.

   Fill rules (these are what the reconciler checks, and what the audit found broken in hand-made packs):
     * The order is a buy stop a penny over the pivot, good to 1% over it.
     * A gap open inside that range fills at the open, never under it.
     * An open past the range is no trade: the stop is not chased.
     * The round is at most 60 sessions and uses only finished bars. */
(function (root) {
  'use strict';
  var T = {};
  T.DAYS = 60;
  T.RANGE = 0.01;
  T.MAX_POS = 25;          // largest position, % of equity
  T.MAX_STOP = 8;          // no stop choice further than this % from the entry
  T.START = 100000;

  var r2 = T.r2 = function (x) { return Math.round(x * 100) / 100; };
  function mean(a, i, j) { var s = 0; for (var k = i; k <= j; k++) s += a[k]; return s / (j - i + 1); }

  T.sma = function (a, n) {
    var out = new Array(a.length).fill(null), s = 0;
    for (var i = 0; i < a.length; i++) { s += a[i]; if (i >= n) s -= a[i - n]; if (i >= n - 1) out[i] = s / n; }
    return out;
  };
  T.ema = function (a, n) {
    var out = new Array(a.length).fill(null), k = 2 / (n + 1), e = null;
    for (var i = 0; i < a.length; i++) {
      if (i === n - 1) e = mean(a, 0, n - 1); else if (i >= n) e = a[i] * k + e * (1 - k);
      if (i >= n - 1) out[i] = e;
    }
    return out;
  };

  /* Arrays, indicators and the order for one setup. */
  T.prep = function (s) {
    var S = { raw: s, bi: s.bi, pivot: s.p, n: s.b.length, o: [], h: [], l: [], c: [], v: [], q: s.q };
    s.b.forEach(function (x) { S.o.push(x[0]); S.h.push(x[1]); S.l.push(x[2]); S.c.push(x[3]); S.v.push(x[4]); });
    S.e10 = T.ema(S.c, 10); S.e21 = T.ema(S.c, 21); S.s50 = T.sma(S.c, 50); S.s200 = T.sma(S.c, 200);
    S.v50 = T.sma(S.v, 50);
    S.rs = S.c.map(function (c, i) { return c / S.q[i]; });
    S.q21 = T.ema(S.q, 21); S.q50 = T.sma(S.q, 50);
    S.plan = r2(S.pivot + 0.01);                       // the order as placed the night before
    S.limit = r2(S.pivot * (1 + T.RANGE));
    var open = S.o[S.bi];
    S.entry = r2(Math.max(S.plan, open));               // a gap inside the range fills at the open
    if (s.e != null && s.e > S.entry && s.e <= S.limit) S.entry = r2(s.e);   // a pack may post a worse (higher) real fill
    S.noFill = open > S.limit;
    S.last = Math.min(S.n - 1, S.bi + T.DAYS);
    return S;
  };

  /* What is known before the buy. */
  T.context = function (S) {
    var y = S.bi - 1, adr = 0, k;
    for (k = y - 19; k <= y; k++) adr += (S.h[k] / S.l[k] - 1) * 100;
    adr /= 20;
    var rsHi = -Infinity; for (k = Math.max(0, y - 64); k <= y; k++) rsHi = Math.max(rsHi, S.rs[k]);
    var hi = -Infinity, lo = Infinity; for (k = Math.max(0, S.bi - 65); k < S.bi; k++) hi = Math.max(hi, S.h[k]);
    for (k = S.bi - 3; k < S.bi; k++) lo = Math.min(lo, S.l[k]);
    var top3 = Math.max(S.h[y], S.h[y - 1], S.h[y - 2]);
    return {
      adr: adr,
      ext50: (S.plan / S.s50[y] - 1) * 100,
      mktUp: S.q[y] > S.q21[y] && S.q[y] > S.q50[y],
      mktText: (S.q[y] > S.q21[y] ? 'over' : 'under') + ' its 21 EMA, ' + (S.q[y] > S.q50[y] ? 'over' : 'under') + ' its 50-day',
      stage2: S.s200[y] != null && S.c[y] > S.s50[y] && S.s50[y] > S.s200[y] && S.s200[y] > S.s200[y - 20],
      dayAdr: (S.h[y] / S.l[y] - 1) * 100 / adr,
      span3Adr: (top3 / lo - 1) * 100 / adr,
      rsOff: (1 - S.rs[y] / rsHi) * 100,
      dry: mean(S.v, y - 9, y) / S.v50[y],
      offHigh: (1 - S.pivot / hi) * 100,
      gap: (S.o[S.bi] / S.pivot - 1) * 100
    };
  };

  /* Stop choices, set with the order, so measured from the planned entry. */
  T.stops = function (S) {
    var y = S.bi - 1, cx = T.context(S), e = S.plan, out = [];
    [['pdl', 'Under the prior day low', S.l[y] - 0.01], ['low3', 'Under the 3-day low', Math.min(S.l[y], S.l[y - 1], S.l[y - 2]) - 0.01],
     ['e21', 'Under the 21 EMA', S.e21[y] - 0.01], ['adr', '1 ADR under the entry', e * (1 - cx.adr / 100)], ['p5', '5% under the entry', e * 0.95]]
      .forEach(function (x) {
        var p = r2(x[2]), pct = (1 - p / e) * 100;
        if (pct >= 0.8 && pct <= T.MAX_STOP && !out.some(function (o) { return o.price === p; })) out.push({ key: x[0], label: x[1], price: p, pct: pct, adrs: pct / cx.adr });
      });
    if (!out.length) out.push({ key: 'p5', label: '5% under the entry', price: r2(e * 0.95), pct: 5, adrs: 5 / cx.adr });
    return out.sort(function (a, b) { return a.pct - b.pct; });
  };

  /* Six checks, true is the favourable side. Shown after the decision. */
  T.checks = function (S, stopPct) {
    var cx = T.context(S), sa = stopPct / cx.adr;
    return [
      { ok: cx.mktUp, text: 'Market ' + cx.mktText },
      { ok: cx.stage2, text: cx.stage2 ? 'Stage 2: over a rising 50 and 200-day' : 'Not a clean stage 2 trend' },
      { ok: cx.ext50 <= 3 * cx.adr, text: 'Entry ' + cx.ext50.toFixed(1) + '% over the 50-day, ' + (cx.ext50 / cx.adr).toFixed(1) + ' ADR (want 3 or less)' },
      { ok: cx.dayAdr <= 1 && cx.span3Adr <= 2, text: 'Pivot day ' + cx.dayAdr.toFixed(1) + ' ADR, last 3 days ' + cx.span3Adr.toFixed(1) + ' ADR (want 1 and 2 or less)' },
      { ok: cx.rsOff <= 3, text: 'Relative strength ' + (cx.rsOff < 0.05 ? 'at a new high' : cx.rsOff.toFixed(1) + '% off its 3-month high') + ' (want within 3%)' },
      { ok: sa >= 0.7 && sa <= 1.6, text: 'Stop ' + sa.toFixed(2) + ' ADR away (want 0.7 to 1.6: room without excess risk)' }
    ];
  };

  T.size = function (equity, riskPct, entry, stop) {
    var per = entry - stop, sh = Math.floor(equity * riskPct / 100 / per), cap = Math.floor(equity * T.MAX_POS / 100 / entry), capped = sh > cap;
    sh = Math.max(0, Math.min(sh, cap));
    return { shares: sh, risk: sh * per, posPct: sh * entry / equity * 100, capped: capped };
  };

  T.PLANS = [
    { key: 'manual', label: 'I will manage it' },
    { key: 'half', label: 'Half at +2R, rest on a close under the 21 EMA' },
    { key: 'e21', label: 'Hold to a close under the 21 EMA' },
    { key: 's50', label: 'Hold to a close under the 50-day' }
  ];

  T.open = function (S, shares, stop, plan) {
    return { plan: plan || 'manual', entry: S.entry, shares: shares, left: shares, stop: stop, stop0: stop, risk0: (S.entry - stop) * shares,
             cash: 0, done: false, exit: null, why: null, trimmed: false, floor: { i: -1, v: stop }, marks: [{ i: S.bi, t: 'buy', p: S.entry }] };
  };
  function fill(P, i, price, n, why) {
    P.cash += n * (price - P.entry); P.left -= n; P.marks.push({ i: i, t: 'sell', p: price, why: why });
    if (P.left <= 0) { P.done = true; P.exit = i; P.why = why; }
  }
  /* The hard stop for bar i. On the buy day a gap fill happened at the open, so the whole low came after it;
     an intraday fill cannot be ordered against the low, so it counts only if the day also closed under the entry. */
  T.step = function (S, P, i) {
    if (P.done) return null;
    if (i === S.bi) {
      var gapFill = S.o[i] >= P.entry;
      if (S.l[i] <= P.stop && (gapFill || S.c[i] < P.entry)) { fill(P, i, P.stop, P.left, 'stopped'); return 'stop'; }
      return null;
    }
    if (S.o[i] <= P.stop) { fill(P, i, S.o[i], P.left, 'stopped on a gap'); return 'stop'; }
    if (S.l[i] <= P.stop) { fill(P, i, P.stop, P.left, 'stopped'); return 'stop'; }
    return null;
  };
  /* The exit plan for bar i, after T.step. +2R is a resting sell order; average exits act on the close, never on the buy day. */
  T.runPlan = function (S, P, i) {
    if (P.done || P.plan === 'manual') return null;
    var ev = null, rps = P.entry - P.stop0;
    if (P.plan === 'half' && !P.trimmed) {
      var tgt = r2(P.entry + 2 * rps);
      if (S.h[i] >= tgt) { var n = Math.floor(P.left / 2); if (n > 0) fill(P, i, i > S.bi && S.o[i] > tgt ? S.o[i] : tgt, n, 'half at +2R'); P.trimmed = true; ev = 'trim'; }
    }
    if (i > S.bi && !P.done) {
      var ma = P.plan === 's50' ? S.s50[i] : S.e21[i];
      if (ma != null && S.c[i] < ma) { fill(P, i, S.c[i], P.left, P.plan === 's50' ? 'closed under the 50-day' : 'closed under the 21 EMA'); ev = 'exit'; }
    }
    return ev;
  };
  /* Player actions happen at the close of bar i. */
  T.sell = function (S, P, i, frac) {
    if (P.done) return false;
    var n = frac >= 1 ? P.left : Math.max(1, Math.floor(P.left * frac));
    fill(P, i, S.c[i], Math.min(n, P.left), n >= P.left ? 'sold' : 'sold part'); return true;
  };
  /* A stop only moves up from one day to the next; within the day it can go back to where the day began. */
  T.moveStop = function (S, P, i, price) {
    price = r2(price);
    if (P.floor.i !== i) P.floor = { i: i, v: P.stop };
    if (P.done || price < P.floor.v || price >= S.c[i]) return false;
    P.stop = price; return true;
  };
  T.stopTargets = function (S, P, i) {
    var rps = P.entry - P.stop0;
    return [['Break-even', P.entry], ['Day low', S.l[i] - 0.01], ['21 EMA', S.e21[i] - 0.01], ['10 EMA', S.e10[i] - 0.01], ['+1R', P.entry + rps]]
      .map(function (x) { return { label: x[0], price: r2(x[1]) }; });
  };
  T.timeOut = function (S, P) { if (!P.done) fill(P, S.last, S.c[S.last], P.left, 'round ended'); };
  T.openR = function (S, P, i) { return P.risk0 ? (P.cash + P.left * (S.c[i] - P.entry)) / P.risk0 : 0; };
  T.pnl = function (S, P, i) { return P.cash + P.left * (S.c[i] - P.entry); };

  T.review = function (S, P) {
    var rps = P.entry - P.stop0, hi = -Infinity, lo = Infinity, after = -Infinity, i;
    for (i = S.bi; i <= P.exit; i++) { hi = Math.max(hi, S.h[i]); lo = Math.min(lo, S.l[i]); }
    for (i = P.exit + 1; i <= S.last; i++) after = Math.max(after, S.h[i]);
    var r = P.cash / P.risk0, mfe = (hi - P.entry) / rps;
    return { r: r, mfe: mfe, mae: (lo - P.entry) / rps, keep: mfe > 0 && r > 0 ? Math.min(1, r / mfe) : null,
             after: after === -Infinity ? null : (after - P.entry) / rps, days: P.exit - S.bi };
  };

  /* By the book: the first stop choice of at least 0.7 ADR, half at +2R, the rest on a close under the 21 EMA. */
  T.bookStop = function (S) {
    var st = T.stops(S), adr = T.context(S).adr;
    return st.filter(function (x) { return x.adrs >= 0.7; })[0] || st[st.length - 1];
  };
  T.book = function (S) {
    if (S.noFill) return { r: 0, none: true, why: 'no trade: it opened past the 1% range', days: 0 };
    var P = T.open(S, 1000, T.bookStop(S).price, 'half');
    for (var i = S.bi; i <= S.last && !P.done; i++) { T.step(S, P, i); T.runPlan(S, P, i); }
    T.timeOut(S, P);
    return { r: P.cash / P.risk0, why: P.why, days: P.exit - S.bi, stop: P.stop0 };
  };
  T.best = function (S) { var m = -Infinity; for (var i = S.bi; i <= S.last; i++) m = Math.max(m, S.h[i]); return (m / S.entry - 1) * 100; };

  T.stats = function (rs) {
    var w = rs.filter(function (x) { return x > 0; }), l = rs.filter(function (x) { return x <= 0; }), sum = function (a) { return a.reduce(function (p, c) { return p + c; }, 0); };
    return { n: rs.length, win: rs.length ? 100 * w.length / rs.length : 0, avgW: w.length ? sum(w) / w.length : 0, avgL: l.length ? sum(l) / l.length : 0,
             exp: rs.length ? sum(rs) / rs.length : 0, total: sum(rs) };
  };

  /* Seeded random numbers (mulberry32) */
  T.rng = function (seed) {
    var a = seed >>> 0;
    return function () { a = (a + 0x6D2B79F5) >>> 0; var t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  };
  /* A made-up symbol that is not a real ticker in the pack. */
  T.fakeSymbol = function (seed, avoid) {
    var C = 'BCDFGHJKLMNPRSTVWXZ', V = 'AEIOUY', rnd = T.rng(seed * 7919 + 13), s;
    for (var k = 0; k < 40; k++) {
      s = C[Math.floor(rnd() * C.length)] + V[Math.floor(rnd() * V.length)] + C[Math.floor(rnd() * C.length)] + (rnd() < 0.5 ? C[Math.floor(rnd() * C.length)] : '');
      if (!avoid || !avoid[s]) return s;
    }
    return s;
  };

  /* ---------------- synthetic charts ----------------
     An endless supply of practice charts with the same shape as a real setup: a year of trend, a base whose swings
     contract on drying volume, a quiet pivot day, then a buy day over the pivot and 65 sessions of outcome.
     The outcome is random, but the odds lean on what can be seen: a firm market, a clean stage 2 trend,
     a tight pivot and a strong RS line raise the chance of follow-through, as they do in the real thing.
     Every chart passes game/reconcile.py (see game/test_engine.js). */
  T.synth = function (seed) {
    var rnd = T.rng(seed), PRE = 260, POST = 65, N = PRE + POST + 1, bi = PRE;
    function gauss() { var u = 1 - rnd(), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
    function pick(a, b) { return a + (b - a) * rnd(); }
    // benchmark
    var mkt = rnd(), qd = mkt < 0.65 ? pick(0.0004, 0.0012) : pick(-0.0012, 0.0002), qv = pick(0.008, 0.014), q = [pick(300, 600)];
    var qTurn = PRE - Math.floor(pick(20, 60)), qDrift = [];
    for (var i = 1; i < N; i++) { var d = i < qTurn ? pick(0.0002, 0.0009) : qd; q.push(q[i - 1] * Math.exp(d + qv * gauss())); }
    // stock: trend into the base, base with contracting swings, then the pivot
    var vol = pick(0.018, 0.04), trend = pick(0.0012, 0.0035), baseLen = Math.floor(pick(25, 70)), baseStart = bi - baseLen;
    var depth = pick(0.10, 0.32), legs = Math.floor(pick(2, 4.99)), c = [pick(20, 80)], tightK = pick(0.35, 0.9), stage2 = rnd() < 0.8;
    if (!stage2) trend = pick(-0.0005, 0.0012);
    var path = [];   // target shape of the base as a fraction of its high
    for (var j = 0; j < baseLen; j++) {
      var leg = Math.floor(j / baseLen * legs), f = (j / baseLen * legs) % 1, dd = depth * Math.pow(0.55, leg);
      path.push(1 - dd * Math.sin(Math.PI * Math.min(1, f * 1.15)));
    }
    var pullback = rnd() < 0.4;                          // pullback setups end lower in the base, near the 21 EMA
    for (i = 1; i <= bi - 1; i++) {
      var sig = vol;
      if (i < baseStart) c.push(c[i - 1] * Math.exp(trend + sig * gauss()));
      else {
        var k = i - baseStart, top = c[baseStart - 1] * 1.02, want = top * path[k] * (pullback && k > baseLen * 0.8 ? 1 - depth * 0.35 : 1);
        sig = vol * (1 - (1 - tightK) * k / baseLen);
        c.push(Math.max(0.5, c[i - 1] * Math.exp(0.35 * Math.log(want / c[i - 1]) + sig * 0.6 * gauss())));
      }
    }
    // the outcome: drift for the 65 sessions after the buy, odds from what is visible
    var score = (mkt < 0.65 ? 1 : -1) + (stage2 ? 0.7 : -0.7) + (tightK < 0.6 ? 0.6 : -0.3) + (pullback ? -0.1 : 0.2);
    var pWin = Math.min(0.7, Math.max(0.15, 0.38 + 0.09 * score)), win = rnd() < pWin;
    var post = win ? pick(0.0025, 0.009) : pick(-0.010, 0.0005), postVol = vol * (win ? pick(0.8, 1.1) : pick(1, 1.4));
    // candles: open near the prior close, range from the day's volatility
    var b = [], adrDay = vol * 1.3;
    function bar(prevC, close, s, volMul) {
      var o = prevC * Math.exp(s * 0.35 * gauss()), hi = Math.max(o, close) * Math.exp(Math.abs(s * 0.5 * gauss())), lo = Math.min(o, close) * Math.exp(-Math.abs(s * 0.5 * gauss()));
      return [o, hi, lo, close, volMul];
    }
    var baseVol = pick(1e6, 2e7);
    for (i = 0; i < bi; i++) {
      var inBase = i >= baseStart, k2 = i - baseStart, s2 = inBase ? vol * (1 - (1 - tightK) * k2 / baseLen) : vol;
      var vm = inBase ? 1 - 0.45 * k2 / baseLen : 1 + 0.3 * (c[i] > (c[i - 1] || c[i]) ? 1 : -0.3);
      b.push(bar(i ? c[i - 1] : c[0], c[i], s2, baseVol * vm * Math.exp(0.35 * gauss())));
    }
    // the pivot day: quiet, often inside
    var y = bi - 1, py = b[y - 1], inside = rnd() < 0.5;
    if (inside) { var mid = (py[1] + py[2]) / 2, half = (py[1] - py[2]) * pick(0.25, 0.45); b[y] = [mid * (1 + vol * 0.1 * gauss()), mid + half, mid - half, mid * (1 + vol * 0.15 * gauss()), baseVol * 0.55]; }
    else { var cy = b[y][3], hw = cy * adrDay * tightK * 0.5; b[y] = [cy * (1 + vol * 0.15 * gauss()), cy + hw, cy - hw, cy, baseVol * 0.6]; }
    b[y][1] = Math.max(b[y][1], b[y][0], b[y][3]); b[y][2] = Math.min(b[y][2], b[y][0], b[y][3]);
    // buy day: opens near the pivot (sometimes gaps), trades over it
    var pivot = b[y][1], gapR = rnd(), open = gapR < 0.75 ? pivot * (1 - pick(0, 0.012)) : gapR < 0.93 ? pivot * (1 + pick(0.001, 0.009)) : pivot * (1 + pick(0.012, 0.03));
    var bClose = win ? pivot * (1 + pick(0.005, 0.04)) : pivot * (1 + pick(-0.03, 0.015));
    var bHigh = Math.max(open, bClose, pivot * (1 + pick(0.004, 0.03))), bLow = Math.min(open, bClose) * (1 - pick(0, adrDay * 0.6));
    b.push([open, bHigh, bLow, bClose, baseVol * (win ? pick(1.5, 3.5) : pick(0.9, 2.2))]);
    var last = bClose;
    for (i = bi + 1; i < N; i++) {
      var dft = post * (i - bi < 25 ? 1 : (win ? 0.6 : 0.4)) + (win && rnd() < 0.04 ? -0.04 : 0);
      var cl = last * Math.exp(dft + postVol * gauss());
      b.push(bar(last, cl, postVol, baseVol * (1 + 0.6 * Math.abs(gauss())) * (cl > last ? 1.1 : 0.9)));
      last = cl;
    }
    // to cents, valid candles, real-looking volume
    b = b.map(function (x) {
      var o = r2(x[0]), c3 = r2(x[3]), h = Math.max(r2(x[1]), o, c3), l = Math.min(r2(x[2]), o, c3);
      return [o, h, Math.max(0.01, l), c3, Math.max(1000, Math.round(x[4] / 100) * 100)];
    });
    var p = b[y][1];
    if (b[bi][1] < r2(p + 0.01)) b[bi][1] = r2(p + 0.02);   // the buy day must trade over the pivot
    var qq = q.map(r2), qs = bi - 200, qb = [];
    for (i = qs; i < N; i++) { var qo = r2(i ? q[i - 1] * (1 + qv * 0.3 * gauss()) : q[i]); qb.push([qo, Math.max(qo, qq[i]) + r2(q[i] * qv * 0.4 * Math.abs(gauss())), r2(Math.min(qo, qq[i]) - q[i] * qv * 0.4 * Math.abs(gauss())), qq[i], Math.round(pick(3e7, 8e7))]); }
    qb.forEach(function (x) { x[1] = r2(x[1]); x[2] = r2(x[2]); });
    // trading days ending well in the past, so no bar is ever an unfinished session
    var ds = [], dt = new Date(Date.UTC(2015 + Math.floor(rnd() * 8), Math.floor(rnd() * 12), 1));
    while (ds.length < N) { dt.setUTCDate(dt.getUTCDate() + 1); var wd = dt.getUTCDay(); if (wd && wd < 6) ds.push((dt.getUTCFullYear() % 100) * 10000 + (dt.getUTCMonth() + 1) * 100 + dt.getUTCDate()); }
    var dd2 = ds[bi], iso = '20' + String(Math.floor(dd2 / 10000)).padStart(2, '0') + '-' + String(Math.floor(dd2 / 100) % 100).padStart(2, '0') + '-' + String(dd2 % 100).padStart(2, '0');
    return { t: 'SYN' + seed, n: 'Synthetic practice chart', d: iso, k: 1, bi: bi, p: p, e: r2(Math.max(p + 0.01, b[bi][0])), b: b, q: qq, qs: qs, qb: qb, ds: ds,
             m: pullback ? 'pullback' : 'base', syn: seed };
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = T; else root.Tape = T;
})(typeof window !== 'undefined' ? window : globalThis);
