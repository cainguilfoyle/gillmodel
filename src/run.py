"""Fit every model and build _site/index.html. Run from the repo root after fetch.py."""
import os, json, difflib, itertools, warnings, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from model import load_league, fit_all, match_lams, fit_rates, rates, weights, score_matrix, probs_1x2, nb_dispersion
warnings.filterwarnings('ignore')
RAW = 'data/raw'
DUB = ZoneInfo('Europe/Dublin')
meta = json.load(open(f'{RAW}/meta.json'))
CUR, PREV = meta['season'], meta['prevSeason']
TODAY = pd.Timestamp(dt.date.today())

def files(lg):
    return [(f'{RAW}/{lg}_{s}.csv', s) for s in (PREV, CUR) if os.path.exists(f'{RAW}/{lg}_{s}.csv')]

# ======================= Premier League =======================
d = load_league(files('E0'))
cur = d[d.season == CUR]

# ---- walk-forward backtest to pick the time decay (xi) and goals/xG blend (alpha)
def backtest():
    start = cur.Date.min() + pd.Timedelta(days=42) if len(cur) else TODAY
    test = cur[cur.Date >= start]
    if len(test) < 30 or 'AvgCH' not in test:
        return None, 0.002, 0.5
    weeks = sorted(test.Date.dt.to_period('W').unique())
    res = {}
    for xi, al in itertools.product([0.002, 0.004, 0.007], [0.0, 0.5, 1.0]):
        rows = []
        for wk in weeks:
            g = test[test.Date.dt.to_period('W') == wk]; s0 = g.Date.min()
            M = fit_all(d[d.Date < s0], s0, xi, al, CUR)
            for _, r in g.iterrows():
                if r.HomeTeam not in M['g']['att'] or r.AwayTeam not in M['g']['att']: continue
                lh, la = match_lams(M, r.HomeTeam, r.AwayTeam); P = score_matrix(lh, la, M['g']['rho'])
                rows.append((r, np.array(probs_1x2(P)), 1 - P[np.add.outer(range(11), range(11)) <= 2].sum()))
        ll = -np.mean([np.log(p[{'H': 0, 'D': 1, 'A': 2}[r.FTR]]) for r, p, _ in rows])
        res[(xi, al)] = (ll, rows)
    (xi, al), (ll, rows) = min(res.items(), key=lambda kv: kv[1][0])
    def mk(r, pre):
        o = 1/np.array([r[pre+'H'], r[pre+'D'], r[pre+'A']], float); return o/o.sum()
    O = [{'H': 0, 'D': 1, 'A': 2}[r.FTR] for r, _, _ in rows]
    llC = -np.mean([np.log(mk(r, 'AvgC')[o]) for (r, _, _), o in zip(rows, O)])
    llN = -np.mean([np.log([.45, .25, .30][o]) for o in O])
    diffs = np.array([-np.log(p[o]) + np.log(mk(r, 'AvgC')[o]) for (r, p, _), o in zip(rows, O)])
    bets, cum, tot = [], [], 0
    for (r, p, po), o in zip(rows, O):
        s = 0
        cands = [(p[0], r.MaxH, o == 0), (p[1], r.MaxD, o == 1), (p[2], r.MaxA, o == 2)]
        if 'Max>2.5' in r and pd.notna(r['Max>2.5']):
            cands += [(po, r['Max>2.5'], r.FTHG + r.FTAG > 2), (1-po, r['Max<2.5'], r.FTHG + r.FTAG <= 2)]
        for q, od, win in cands:
            if pd.notna(od) and q*od > 1.05:
                pnl = (od-1) if win else -1; bets.append((od, win, pnl)); s += pnl
        tot += s; cum.append(round(tot, 2))
    allp = np.concatenate([[p[i] for _, p, _ in rows] for i in range(3)])
    hit = np.concatenate([[o == i for o in O] for i in range(3)])
    cal = []
    for lo in [0, .2, .4, .6]:
        m = (allp >= lo) & ((allp < lo+.2) if lo < .6 else (allp <= 1))
        if m.sum(): cal.append(dict(b=f'{int(lo*100)}–{int(min(lo+.2, 1)*100)}%', n=int(m.sum()), pred=float(allp[m].mean()), act=float(hit[m].mean())))
    nb_ = len(bets)
    B = dict(xi=xi, alpha=al, n=len(rows), ll=ll, llClose=llC, llNaive=llN, diff=float(diffs.mean()), diffSe=float(diffs.std()/np.sqrt(len(diffs))),
             bets=nb_, betWins=int(sum(b[1] for b in bets)), roi=float(sum(b[2] for b in bets)/nb_) if nb_ else 0,
             avgOdds=float(np.mean([b[0] for b in bets])) if nb_ else 0, start=str(rows[0][0].Date.date()), end=str(rows[-1][0].Date.date()), cal=cal, cum=cum)
    return B, xi, al
BT, XI, ALPHA = backtest()
print('backtest', None if BT is None else {k: BT[k] for k in ['n', 'll', 'llClose', 'xi', 'alpha']})

# ---- fixtures from the FPL feed
fpl = json.load(open(f'{RAW}/fpl.json'))
fx_raw = json.load(open(f'{RAW}/fpl_fixtures.json'))
fd_teams = sorted(set(cur.HomeTeam) | set(cur.AwayTeam))
ALIAS = {'Man Utd': 'Man United', 'Spurs': 'Tottenham', "Nott'm Forest": "Nott'm Forest", 'Wolves': 'Wolves'}
def to_fd(name):
    if name in fd_teams: return name
    if name in ALIAS and ALIAS[name] in fd_teams: return ALIAS[name]
    for suf in [' City', ' Town', ' United', ' Albion', ' Hotspur', ' Wanderers', ' AFC']:
        if name.endswith(suf) and name[:-len(suf)] in fd_teams: return name[:-len(suf)]
    m = difflib.get_close_matches(name, fd_teams, n=1, cutoff=0.6)
    return m[0] if m else name
fpl_team = {t['id']: to_fd(t['name']) for t in fpl['teams']}
upcoming = [f for f in fx_raw if f.get('event') and not f.get('finished') and f.get('kickoff_time')]
next_ev = min(f['event'] for f in upcoming) if upcoming else None
ev_name = next((e['name'] for e in fpl['events'] if e['id'] == next_ev), f'Gameweek {next_ev}')
epl_fx = []
for f in sorted([f for f in upcoming if f['event'] == next_ev], key=lambda f: f['kickoff_time']):
    k = pd.Timestamp(f['kickoff_time']).tz_convert(DUB)
    epl_fx.append((k.strftime('%Y-%m-%d %H:%M'), fpl_team[f['team_h']], fpl_team[f['team_a']]))

asof = TODAY
M = fit_all(d, asof, XI, ALPHA, CUR)
teams = sorted(set(d.HomeTeam) | set(d.AwayTeam))
w = weights(d, asof, XI)
cnt = {}
for name, hc, ac in [('corners', 'HC', 'AC'), ('cards', 'HCards', 'ACards'), ('sot', 'HST', 'AST'), ('shots', 'HS', 'AS')]:
    m = fit_rates(d, hc, ac, w, teams, ridge=3.0)
    mu = np.array([rates(m, r.HomeTeam, r.AwayTeam) for _, r in d.iterrows()])
    cnt[name] = (m, nb_dispersion(d[[hc, ac]].values.ravel().astype(float), mu.ravel()))
def counts(h, a):
    return {k: [round(float(x), 3) for x in rates(m, h, a)] + [round(min(disp, 500), 2)] for k, (m, disp) in cnt.items()}
def form(team, df):
    s = ''
    for _, r in df[(df.HomeTeam == team) | (df.AwayTeam == team)].tail(5).iterrows():
        gf, ga = (r.FTHG, r.FTAG) if r.HomeTeam == team else (r.FTAG, r.FTHG)
        s += 'W' if gf > ga else 'D' if gf == ga else 'L'
    return s
fixtures = []
for t, h, a in epl_fx:
    if h not in M['g']['att'] or a not in M['g']['att']:
        print('no rating for', h, a); continue
    lh, la = match_lams(M, h, a)
    fixtures.append(dict(comp='PL', when=t, h=h, a=a, lh=round(float(lh), 3), la=round(float(la), 3), rho=round(float(M['g']['rho']), 4),
                         c=counts(h, a), fh=form(h, cur), fa=form(a, cur)))
tbl = []
ct = sorted(set(cur.HomeTeam))
for tm in ct:
    gf = np.mean([match_lams(M, tm, o)[0] + match_lams(M, o, tm)[1] for o in ct if o != tm]) / 2
    ga = np.mean([match_lams(M, tm, o)[1] + match_lams(M, o, tm)[0] for o in ct if o != tm]) / 2
    r = cur[(cur.HomeTeam == tm) | (cur.AwayTeam == tm)]
    has = 'HxG' in r and r.HxG.notna().any()
    xgf = float(np.where(r.HomeTeam == tm, r.HxG, r.AxG).mean()) if has else None
    xga = float(np.where(r.HomeTeam == tm, r.AxG, r.HxG).mean()) if has else None
    tbl.append(dict(t=tm, gf=round(float(gf), 2), ga=round(float(ga), 2), xgf=xgf and round(xgf, 2), xga=xga and round(xga, 2), form=form(tm, cur)))
tbl.sort(key=lambda x: -(x['gf'] - x['ga']))

# ======================= Champions League (joint cross-league model) =======================
COLS = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HC', 'AC', 'HCards', 'ACards', 'HST', 'AST', 'HS', 'AS']
dom = [d[COLS].assign(L='PL')]
for L in ['SP1', 'D1', 'I1', 'F1']:
    fl = files(L)
    if fl: dom.append(load_league(fl)[COLS].assign(L=L))
dom = pd.concat(dom, ignore_index=True)
big5 = sorted(set(dom[dom.Date >= TODAY - pd.Timedelta(days=400)].HomeTeam))
CL_ALIAS = {'Manchester City': 'Man City', 'Man City': 'Man City', 'Manchester United': 'Man United', 'Man United': 'Man United',
            'Atlético de Madrid': 'Ath Madrid', 'Atleti': 'Ath Madrid', 'Atlético Madrid': 'Ath Madrid', 'Club Atlético de Madrid': 'Ath Madrid',
            'Real Betis': 'Betis', 'Bayern München': 'Bayern Munich', 'Bayern': 'Bayern Munich', 'FC Bayern München': 'Bayern Munich',
            'Borussia Dortmund': 'Dortmund', 'Leipzig': 'RB Leipzig', 'RB Leipzig': 'RB Leipzig', 'Paris Saint-Germain': 'Paris SG', 'PSG': 'Paris SG',
            'Athletic Club': 'Ath Bilbao', 'Athletic': 'Ath Bilbao', 'Real Sociedad': 'Sociedad', 'Bayer Leverkusen': 'Leverkusen', 'Leverkusen': 'Leverkusen',
            'Eintracht Frankfurt': 'Ein Frankfurt', 'Frankfurt': 'Ein Frankfurt', 'Inter Milan': 'Inter', 'Internazionale': 'Inter', 'FC Internazionale Milano': 'Inter',
            'AC Milan': 'Milan', 'Barça': 'Barcelona', 'FC Barcelona': 'Barcelona', 'Tottenham Hotspur': 'Tottenham', 'Newcastle United': 'Newcastle',
            "Borussia M'gladbach": "M'gladbach", 'VfB Stuttgart': 'Stuttgart', 'Olympique de Marseille': 'Marseille', 'Olympique Lyonnais': 'Lyon',
            'AS Monaco': 'Monaco', 'Stade Brestois 29': 'Brest', 'Real Madrid CF': 'Real Madrid', 'Juventus FC': 'Juventus', 'SSC Napoli': 'Napoli', 'AS Roma': 'Roma'}
def cl_name(n):
    if n in CL_ALIAS: return CL_ALIAS[n]
    if n in big5: return n
    for pre in ['FC ', 'AFC ', 'SSC ', 'AS ', 'SS ', 'US ', 'ACF ', 'RC ', 'OGC ', 'LOSC ', 'SL ', 'SC ', 'VfB ', 'VfL ', 'TSG ', 'CA ', 'RCD ']:
        if n.startswith(pre) and n[len(pre):] in big5: return n[len(pre):]
    for suf in [' FC', ' CF', ' AC', ' Calcio', ' 1909', ' BC']:
        if n.endswith(suf) and n[:-len(suf)] in big5: return n[:-len(suf)]
    m = difflib.get_close_matches(n, big5, n=1, cutoff=0.82)
    return m[0] if m else n
cl_res, cl_fx, dropped = [], [], 0
if meta['cl'] == 'api':
    for mt in json.load(open(f'{RAW}/cl.json')).get('matches', []):
        hn = mt['homeTeam'].get('shortName') or mt['homeTeam'].get('name'); an = mt['awayTeam'].get('shortName') or mt['awayTeam'].get('name')
        if not hn or not an: continue
        h, a = cl_name(hn), cl_name(an)
        k = pd.Timestamp(mt['utcDate']).tz_convert(DUB)
        sc = mt.get('score', {}); ft = sc.get('regularTime') or sc.get('fullTime') or {}
        if mt['status'] == 'FINISHED' and ft.get('home') is not None:
            if max(ft['home'], ft['away']) >= 8: dropped += 1; continue
            cl_res.append(dict(Date=pd.Timestamp(k.date()), HomeTeam=h, AwayTeam=a, FTHG=ft['home'], FTAG=ft['away']))
        elif mt['status'] in ('SCHEDULED', 'TIMED') and mt.get('stage') != 'FINAL':
            cl_fx.append((k.strftime('%Y-%m-%d %H:%M'), h, a))
elif meta['cl'] == 'manual':
    for ln in open('data/cl_manual.txt').read().strip().splitlines():
        p = ln.split('|'); h, a = cl_name(p[2]), cl_name(p[3])
        if len(p) > 5 and p[5]:
            hg, ag = map(int, p[5].split('-'))
            if max(hg, ag) >= 8: dropped += 1; continue
            cl_res.append(dict(Date=pd.Timestamp(p[1]), HomeTeam=h, AwayTeam=a, FTHG=hg, FTAG=ag))
        elif p[1] >= str(TODAY.date()):
            cl_fx.append((p[1] + ' ' + p[4], h, a))
cl_fx.sort()
if cl_fx:
    first = pd.Timestamp(cl_fx[0][0][:10])
    cl_fx = [f for f in cl_fx if pd.Timestamp(f[0][:10]) <= first + pd.Timedelta(days=9)]
cl = pd.DataFrame(cl_res, columns=['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']); cl['L'] = 'CL'
print('CL results', len(cl), 'upcoming', len(cl_fx), 'source', meta['cl'])

if cl_fx:
    team_league = dom.sort_values('Date').groupby('HomeTeam').L.last().to_dict()
    allteams = sorted(set(dom.HomeTeam) | set(dom.AwayTeam) | set(cl.HomeTeam) | set(cl.AwayTeam) | {t for f in cl_fx for t in f[1:]})
    for t in allteams: team_league.setdefault(t, 'OTH')
    LG = ['PL', 'SP1', 'D1', 'I1', 'F1', 'OTH']
    games = pd.concat([dom[['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'L']], cl], ignore_index=True)
    games = games[games.Date < TODAY]
    wt = np.exp(-XI * (TODAY - games.Date).dt.days.values)
    ti = {t: i for i, t in enumerate(allteams)}; li = {l: i for i, l in enumerate(LG)}
    hi = games.HomeTeam.map(ti).values; ai = games.AwayTeam.map(ti).values
    tl = np.array([li[team_league[t]] for t in allteams])
    gl = games.L.map(lambda l: li.get(l, -1)).values
    nT, nL = len(allteams), len(LG)
    yh, ya = games.FTHG.values.astype(float), games.FTAG.values.astype(float)
    NP = nL + 2 + 2*(nL-1) + 2*nT
    oMU, oHD, oHC, oA, oD, oAT, oDF = 0, nL, nL+1, nL+2, nL+2+(nL-1), nL+2+2*(nL-1), nL+2+2*(nL-1)+nT
    R, C, V = [], [], []
    def put(r, c, v): R.append(r); C.append(c); V.append(v)
    def putA(r, l, v):
        if l > 0: put(r, oA+l-1, v)
    def putD(r, l, v):
        if l > 0: put(r, oD+l-1, v)
    n = len(games)
    for i in range(n):
        lh_, la_ = tl[hi[i]], tl[ai[i]]
        for r, att, dfn, home in [(i, hi[i], ai[i], True), (n+i, ai[i], hi[i], False)]:
            if gl[i] == -1:
                for l in (lh_, la_): put(r, oMU+l, .5); putA(r, l, -.5); putD(r, l, -.5)
                if home: put(r, oHC, 1)
            else:
                g = gl[i]; put(r, oMU+g, 1); putA(r, g, -1); putD(r, g, -1)
                if home: put(r, oHD, 1)
            putA(r, tl[att], 1); putD(r, tl[dfn], 1); put(r, oAT+att, 1); put(r, oDF+dfn, 1)
    X = sparse.csr_matrix((V, (R, C)), shape=(2*n, NP)); Y = np.r_[yh, ya]; WW = np.r_[wt, wt]
    rid = np.zeros(NP); rid[oAT:oAT+nT] = np.where(tl == li['OTH'], 5.0, 2.0); rid[oDF:oDF+nT] = rid[oAT:oAT+nT]; rid[oA:oD+nL-1] = 0.5
    def fg(p):
        eta = X @ p; lam = np.exp(eta)
        f = -(WW*(Y*eta - lam)).sum() + (rid*p*p).sum() + 15*(p[oHC]-p[oHD])**2
        g = -X.T @ (WW*(Y - lam)) + 2*rid*p; g[oHC] += 30*(p[oHC]-p[oHD]); g[oHD] -= 30*(p[oHC]-p[oHD])
        return f, g
    p0 = np.zeros(NP); p0[:nL] = np.log(1.35)
    sol = minimize(fg, p0, jac=True, method='L-BFGS-B', options=dict(maxiter=20000)).x
    mu, hd, hc = sol[oMU:oMU+nL], sol[oHD], sol[oHC]
    A, Dd = np.r_[0, sol[oA:oA+nL-1]], np.r_[0, sol[oD:oD+nL-1]]
    at, df_ = sol[oAT:oAT+nT], sol[oDF:oDF+nT]
    def cl_lams(h, a):
        lh_, lw = tl[ti[h]], tl[ti[a]]
        base = (mu[lh_] + mu[lw]) / 2 - (A[lh_] + Dd[lh_] + A[lw] + Dd[lw]) / 2
        return (float(np.exp(base + hc + A[lh_] + at[ti[h]] + Dd[lw] + df_[ti[a]])), float(np.exp(base + A[lw] + at[ti[a]] + Dd[lh_] + df_[ti[h]])))
    dw = np.exp(-XI * (TODAY - dom.Date).dt.days.values)
    dom_cnt = {}
    for L in dom.L.unique():
        sub = dom[dom.L == L].dropna(subset=['HC', 'AC', 'HCards', 'ACards', 'HST', 'AST', 'HS', 'AS'])
        sw = np.exp(-XI * (TODAY - sub.Date).dt.days.values); ts = sorted(set(sub.HomeTeam) | set(sub.AwayTeam)); dom_cnt[L] = {}
        for name, hcol, acol in [('corners', 'HC', 'AC'), ('cards', 'HCards', 'ACards'), ('sot', 'HST', 'AST'), ('shots', 'HS', 'AS')]:
            m = fit_rates(sub, hcol, acol, sw, ts, ridge=3.0)
            mm = np.array([rates(m, rr.HomeTeam, rr.AwayTeam) for _, rr in sub.iterrows()])
            dom_cnt[L][name] = (m, nb_dispersion(sub[[hcol, acol]].values.ravel().astype(float), mm.ravel()))
    def cl_counts(h, a):
        Lh, La = team_league[h], team_league[a]
        if Lh == 'OTH' or La == 'OTH': return None
        out = {}
        for k in ['corners', 'cards', 'sot', 'shots']:
            mh_, dh_ = dom_cnt[Lh][k]; ma_, da_ = dom_cnt[La][k]
            base = (mh_['mu'] + ma_['mu']) / 2; home = (mh_['home'] + ma_['home']) / 2
            out[k] = [round(float(np.exp(base + home + mh_['att'][h] + ma_['dfn'][a])), 3),
                      round(float(np.exp(base + ma_['att'][a] + mh_['dfn'][h])), 3), round(min((dh_ + da_) / 2, 500), 2)]
        return out
    DISP = {'Ath Madrid': 'Atlético Madrid', 'Betis': 'Real Betis', 'Paris SG': 'PSG', 'Ath Bilbao': 'Athletic Club', 'Sociedad': 'Real Sociedad', 'Ein Frankfurt': 'Eintracht Frankfurt'}
    for t, h, a in cl_fx:
        lh, la = cl_lams(h, a)
        fixtures.append(dict(comp='UCL', when=t, h=DISP.get(h, h), a=DISP.get(a, a), key_h=h, key_a=a, lh=round(lh, 3), la=round(la, 3),
                             rho=round(float(M['g']['rho']), 4), c=cl_counts(h, a), thin=bool(team_league[h] == 'OTH' or team_league[a] == 'OTH')))

# ======================= Players (FPL) =======================
TM = {}
for t in fpl['teams']: TM[t['id']] = fpl_team[t['id']]
POS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
gp = pd.concat([cur.HomeTeam, cur.AwayTeam]).value_counts().to_dict()
cards = {t: float((cur[cur.HomeTeam == t].HCards.sum() + cur[cur.AwayTeam == t].ACards.sum()) / gp[t]) for t in gp}
el = [e for e in fpl['elements'] if e['status'] != 'u']
pf = pd.DataFrame([dict(n=e['web_name'], t=TM[e['team']], pos=POS.get(e['element_type'], 'MID'), m=e['minutes'], g=e['goals_scored'],
                        xg=float(e.get('expected_goals') or 0), a=e['assists'], xa=float(e.get('expected_assists') or 0),
                        cd=e['yellow_cards'] + e['red_cards'], status=e['status'], ch=e['chance_of_playing_next_round'],
                        news=e['news'], pen=e.get('penalties_order')) for e in el])
pf['n90'] = pf.m / 90; pf['gb'] = 0.7*pf.xg + 0.3*pf.g; pf['ab'] = 0.7*pf.xa + 0.3*pf.a
pri = {p: dict(g=s.gb.sum()/max(s.n90.sum(), 1), a=s.ab.sum()/max(s.n90.sum(), 1), c=s.cd.sum()/max(s.n90.sum(), 1)) for p, s in pf[pf.m > 0].groupby('pos')}
pf = pf[pf.pos.isin(pri)]
pf['g90'] = (pf.gb + pf.pos.map(lambda p: pri[p]['g'])*3) / (pf.n90 + 3)
pf['a90'] = (pf.ab + pf.pos.map(lambda p: pri[p]['a'])*3) / (pf.n90 + 3)
pf['c90'] = (pf.cd + pf.pos.map(lambda p: pri[p]['c'])*6) / (pf.n90 + 6)
pf['G'] = pf.g90*pf.n90; pf['A'] = pf.a90*pf.n90
pf['av'] = np.where(pf.status == 'a', 1.0, pf.ch.fillna(0)/100)
players = {}
for t, s in pf.groupby('t'):
    tg = gp.get(t)
    if not tg or s.G.sum() <= 0: continue
    s = s.copy(); s['share'] = s.G/s.G.sum()*0.97; s['ashare'] = s.A/s.G.sum()*0.97; s['mpg'] = (s.m/tg).clip(upper=90)
    s = s[(s.m >= 180) | ((s.m >= 1) & (s.av > 0))].sort_values('share', ascending=False).head(18)
    players[t] = [dict(n=r.n, p=r.pos, s=round(r.share, 4), a=round(r.ashare, 4), c=round(r.c90, 4), mpg=round(r.mpg, 1), av=round(float(r.av), 2),
                       news=r.news if r.status != 'a' else '', pen=bool(r.pen == 1), g=int(r.g), xg=round(r.xg, 2), ast=int(r.a), cd=int(r.cd)) for r in s.itertuples()]
# CL fixtures use domestic keys for player lookup
for f in fixtures:
    if f['comp'] == 'UCL':
        f['ph'], f['pa'] = f.pop('key_h'), f.pop('key_a')

out = dict(meta=dict(run=str(TODAY.date()), dataTo=str(cur.Date.max().date()), gw=ev_name, cl=meta['cl'], clGames=len(cl), dropped=dropped,
                     clTo=str(cl.Date.max().date()) if len(cl) else None),
           fixtures=fixtures, table=tbl, backtest=BT, players=players, teamCards={k: round(v, 3) for k, v in cards.items()})
os.makedirs('_site', exist_ok=True)
html = open('template/site.html', encoding='utf-8').read().replace('/*DATA*/null', json.dumps(out, default=float))
open('_site/index.html', 'w', encoding='utf-8').write(html)
print('built _site/index.html with', len(fixtures), 'fixtures')
