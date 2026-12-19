/* node game/test_engine.js [pack.json]
   1. Builds 600 synthetic charts and writes them to a temp pack for `python game/reconcile.py`.
   2. Scores them by the book and checks that the visible checks carry real (but not certain) odds.
   3. Unit checks of the fill rules on hand-made bars.
   With a pack argument it also prints the by-the-book profile of that pack. */
const T = require('./engine.js'), fs = require('fs'), os = require('os'), path = require('path'), assert = require('assert');

// ---- fill rules
function mk(bars, p) { // bars: [o,h,l,c] list, buy day is the last-but-N; build 230 flat bars in front
  const pre = []; for (let i = 0; i < 230; i++) pre.push([10, 10.2, 9.8, 10, 1e6]);
  const b = pre.concat(bars.map(x => x.concat([1e6])));
  return { t: 'X', d: '2020-01-01', k: 1, bi: 230 + 1, p: p, b: b, q: b.map(() => 100) };
}
let S = T.prep(mk([[10, 10.5, 9.9, 10.4], [10.45, 11, 10.3, 10.9], [10.9, 11, 10.8, 10.9]], 10.5));
assert.strictEqual(S.entry, 10.51, 'no gap: a penny over the pivot');
S = T.prep(mk([[10, 10.5, 9.9, 10.4], [10.55, 11, 10.5, 10.9], [10.9, 11, 10.8, 10.9]], 10.5));
assert.strictEqual(S.entry, 10.55, 'gap inside the range: fill at the open');
assert.strictEqual(S.noFill, false);
S = T.prep(mk([[10, 10.5, 9.9, 10.4], [10.70, 11, 10.5, 10.9], [10.9, 11, 10.8, 10.9]], 10.5));
assert.strictEqual(S.noFill, true, 'open past 1%: no trade');
assert.strictEqual(T.book(S).none, true);
console.log('fill rules ok');

// ---- synthetic charts
const N = 600, setups = [];
for (let s = 1; s <= N; s++) setups.push(T.synth(s));
const out = path.join(os.tmpdir(), 'tape_synth_pack.json');
fs.writeFileSync(out, JSON.stringify({ v: 3, built: '2099-01-01T00:00Z', bench: 'SYN', setups }));
console.log('wrote', out);

function profile(name, list) {
  const rows = list.map(s => { const S = T.prep(s), bk = T.book(S); const st = T.bookStop(S); const ok = T.checks(S, st.pct).filter(c => c.ok).length; return { bk, ok }; });
  const tr = rows.filter(r => !r.bk.none), st = T.stats(tr.map(r => r.bk.r));
  console.log(`${name.padEnd(10)} n ${list.length}  no-trade ${rows.length - tr.length}  win ${st.win.toFixed(1)}%  avg win ${st.avgW.toFixed(2)}R  avg loss ${st.avgL.toFixed(2)}R  expectancy ${st.exp.toFixed(2)}R`);
  const by = {}; tr.forEach(r => { const k = r.ok >= 5 ? '5-6' : r.ok >= 3 ? '3-4' : '0-2'; (by[k] = by[k] || []).push(r.bk.r); });
  Object.keys(by).sort().forEach(k => { const s = T.stats(by[k]); console.log(`   ${k} checks: n ${s.n}  win ${s.win.toFixed(0)}%  expectancy ${s.exp.toFixed(2)}R`); });
  return { st, by };
}
const syn = profile('synthetic', setups);
assert(syn.st.win > 25 && syn.st.win < 65, 'synthetic decks should be a fair mix of winners and losers');
const hi = T.stats(syn.by['5-6'] || []), lo = T.stats(syn.by['0-2'] || syn.by['3-4']);
assert(hi.exp > lo.exp, 'more checks met should pay better on average');
if (process.argv[2]) profile('pack', JSON.parse(fs.readFileSync(process.argv[2])).setups.filter(s => !s.z));
console.log('all ok');
