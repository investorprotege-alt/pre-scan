#!/usr/bin/env bash
# Usage: run_session.sh asx|us
# Emails come from send_briefing.py. The email settings live in ~/.pre-scan.env, never in this folder.
set -uo pipefail
session="${1:?asx or us}"
cd "$(dirname "$0")/.."
set -a; . "$HOME/.pre-scan.env"; set +a
py=.venv/bin/python
"$py" scripts/sector_scan.py      || echo "sector scan failed; the email will say OLD DATA"
"$py" scripts/breadth_monitor.py  || echo "breadth failed; the email will say OLD DATA"
[ "$session" = us ] && { "$py" scripts/finviz_screener.py || echo "screener failed; the email will say OLD DATA"; }
"$py" scripts/send_briefing.py --session="$session" --no-browser
