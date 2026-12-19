# Tape test: buy-or-pass breakout game

`index.html` deals a breakout chart with the symbol hidden and prices rescaled. You buy over the
pivot (choose a stop, risk % and exit plan) or pass, play the next 60 sessions day by day, then
see the real ticker, your result in R, the by-the-book trade and six setup checks.

| File | What it does |
| --- | --- |
| `index.html` + `engine.js` | The game. Opens on endless synthetic charts; plays real packs from `data/breakout_pack.json` or a file you load |
| `build_pack.py` | Finds base breakouts and pullback buys in real daily data and writes them as a chart pack |
| `reconcile.py` | Audits any pack: candles, dates, benchmark agreement across charts, fills vs the open, unfinished bars, outcome length |
| `test_engine.js` | Fill-rule unit tests, plus 600 synthetic charts scored and written out for `reconcile.py` |
| `../.github/workflows/breakout-pack.yml` | Weekly job that grows `data/breakout_pack.json` and reconciles it |

## Making more charts

```bash
pip install -r requirements.txt
# a starter deck from S&P 500 + Nasdaq 100, five years back, company names looked up
python game/build_pack.py --universe sp500,ndx --years 5 --names --out data/breakout_pack.json
# add more later without duplicating anything already in the pack
python game/build_pack.py --tickers NVDA,ANET,CELH --merge data/breakout_pack.json --out data/breakout_pack.json
python game/reconcile.py data/breakout_pack.json
```

Each ticker can give a chart every 60 sessions, so five years of history yields up to about 16 per
name (`--max-per-ticker`, default 6). The S&P 500 and Nasdaq 100 together give a few thousand charts.
Or run the **Weekly Breakout Chart Pack** workflow from the Actions tab (it also runs every Saturday).

Every chart the builder writes:

* uses only finished sessions (today's bar is dropped until 17:00 New York),
* has at least 200 bars before the buy and 60 complete sessions after it,
* enters a penny over the pivot, or at the open on a gap inside the 1% buy range; a gap past the
  range is kept only as a rare "no trade" lesson,
* lines its benchmark up date by date with the stock,
* is spaced 60 sessions from any other chart of the same ticker, so no chart shows another's outcome,
* is rescaled by a random factor (shown = real × k, volume ÷ k) and passes `reconcile.py`, or is dropped.

## Playing

Open `game/index.html` from GitHub Pages (or `python -m http.server` in the repo root) to get the
"Real charts" deck. Keys: `B` buy, `P` pass, `N` next day, `Space` play or next chart, `E` to the end,
`S` sell all.
