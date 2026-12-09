"""Download everything the model needs into data/raw/. Run from the repo root."""
import os, sys, json, datetime as dt, urllib.request

RAW = 'data/raw'
os.makedirs(RAW, exist_ok=True)
UA = {'User-Agent': 'Mozilla/5.0 (gillmodel weekly update)'}

def season_codes(today=None):
    t = today or dt.date.today()
    y = t.year % 100 if t.month >= 7 else (t.year - 1) % 100
    return f'{y:02d}{(y+1)%100:02d}', f'{(y-1)%100:02d}{y:02d}', (t.year if t.month >= 7 else t.year - 1)

def get(url, headers=None, tries=3):
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            last = e
    raise RuntimeError(f'Failed to download {url}: {last}')

def main():
    cur, prev, start_year = season_codes()
    meta = dict(season=cur, prevSeason=prev, fetched=dt.datetime.utcnow().isoformat(timespec='minutes') + 'Z', cl='none')
    for lg in ['E0', 'SP1', 'D1', 'I1', 'F1']:
        for s in (cur, prev):
            url = f'https://www.football-data.co.uk/mmz4281/{s}/{lg}.csv'
            try:
                open(f'{RAW}/{lg}_{s}.csv', 'wb').write(get(url))
                print('ok', url)
            except Exception as e:
                if s == cur and lg == 'E0':
                    raise
                print('skip', url, e)
    open(f'{RAW}/fpl.json', 'wb').write(get('https://fantasy.premierleague.com/api/bootstrap-static/'))
    open(f'{RAW}/fpl_fixtures.json', 'wb').write(get('https://fantasy.premierleague.com/api/fixtures/?future=1'))
    print('ok FPL')
    key = os.environ.get('FOOTBALL_DATA_KEY', '').strip()
    if key:
        try:
            body = get(f'https://api.football-data.org/v4/competitions/CL/matches?season={start_year}',
                       headers={'X-Auth-Token': key})
            open(f'{RAW}/cl.json', 'wb').write(body)
            meta['cl'] = 'api'
            print('ok Champions League via football-data.org')
        except Exception as e:
            print('Champions League download failed, falling back to data/cl_manual.txt:', e)
    if meta['cl'] == 'none' and os.path.exists('data/cl_manual.txt'):
        meta['cl'] = 'manual'
    json.dump(meta, open(f'{RAW}/meta.json', 'w'))

if __name__ == '__main__':
    main()
