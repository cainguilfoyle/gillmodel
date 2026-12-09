# gillmodel

Football model odds: Premier League and Champions League predictions, bet-builder pricing and player markets.

The site rebuilds itself every Friday at about 06:17 UTC, and you can rebuild it any time from **Actions → Weekly update → Run workflow**.

## What happens each week
1. `src/fetch.py` downloads results, corners, cards, shots and odds from football-data.co.uk (Premier League, La Liga, Bundesliga, Serie A, Ligue 1, this season and last) and player stats, injury news and fixtures from the Fantasy Premier League feed. Champions League fixtures and results come from football-data.org if a `FOOTBALL_DATA_KEY` secret is set, otherwise from `data/cl_manual.txt`.
2. `src/run.py` backtests and fits the models (Dixon-Coles goals model blended with xG, a joint cross-league model for the Champions League, corners/cards/shots models, player shares) and writes `_site/index.html` from `template/site.html`.
3. GitHub Pages publishes `_site`.

## Champions League without an API key
Edit `data/cl_manual.txt`, one match per line:
`matchday|YYYY-MM-DD|Home|Away|HH:MM (Irish time)|score`, e.g. `7|2027-01-19|Inter|Liverpool|20:00|` for a fixture or `5|2026-11-24|Arsenal|Borussia Dortmund||1-1` for a result.

For fun and analysis only. Not a guaranteed edge.
