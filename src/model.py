import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from scipy.special import gammaln

def load_league(files):
    """files: list of (path, season_code). Returns one sorted frame."""
    fs = []
    for f, s in files:
        d = pd.read_csv(f, encoding='latin1').dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])
        d = d.copy(); d['season'] = s
        fs.append(d)
    d = pd.concat(fs, ignore_index=True)
    d['Date'] = pd.to_datetime(d['Date'], dayfirst=True)
    d['HCards'] = d['HY'] + d['HR']
    d['ACards'] = d['AY'] + d['AR']
    return d.sort_values('Date').reset_index(drop=True).copy()

def _idx(df, teams):
    m = {t: i for i, t in enumerate(teams)}
    return df.HomeTeam.map(m).values, df.AwayTeam.map(m).values

def fit_rates(df, hcol, acol, w, teams, ridge=1.0, dc=False):
    """log mu_h = mu + home + att[h] + dfn[a]; log mu_a = mu + att[a] + dfn[h].
    Quasi-Poisson (works for continuous xG). Optional Dixon-Coles rho."""
    n = len(teams); hi, ai = _idx(df, teams)
    yh, ya = df[hcol].values.astype(float), df[acol].values.astype(float)
    def unpack(p):
        return p[0], p[1], p[2:2+n], p[2+n:2+2*n], (p[-1] if dc else 0.0)
    def nll(p):
        mu, home, att, dfn, rho = unpack(p)
        lh = np.exp(mu + home + att[hi] + dfn[ai]); la = np.exp(mu + att[ai] + dfn[hi])
        ll = yh*np.log(lh) - lh + ya*np.log(la) - la
        if dc:
            tau = np.ones_like(lh)
            m00 = (yh == 0) & (ya == 0); m01 = (yh == 0) & (ya == 1)
            m10 = (yh == 1) & (ya == 0); m11 = (yh == 1) & (ya == 1)
            tau[m00] = 1 - lh[m00]*la[m00]*rho; tau[m01] = 1 + lh[m01]*rho
            tau[m10] = 1 + la[m10]*rho; tau[m11] = 1 - rho
            ll = ll + np.log(np.clip(tau, 1e-6, None))
        return -(w*ll).sum() + ridge*((att**2).sum() + (dfn**2).sum())
    p0 = np.zeros(2+2*n+(1 if dc else 0)); p0[0] = np.log(max(yh.mean(), .1))
    bounds = [(None, None)]*(2+2*n) + ([(-0.2, 0.2)] if dc else [])
    r = minimize(nll, p0, method='L-BFGS-B', bounds=bounds)
    mu, home, att, dfn, rho = unpack(r.x)
    return dict(mu=mu, home=home, att=dict(zip(teams, att)), dfn=dict(zip(teams, dfn)), rho=rho)

def rates(m, h, a):
    return (np.exp(m['mu']+m['home']+m['att'][h]+m['dfn'][a]),
            np.exp(m['mu']+m['att'][a]+m['dfn'][h]))

def weights(df, asof, xi):
    days = (asof - df.Date).dt.days.values
    return np.exp(-xi*days)

def fit_all(hist, asof, xi=0.004, alpha=0.5, cur_season=None):
    teams = sorted(set(hist.HomeTeam) | set(hist.AwayTeam))
    w = weights(hist, asof, xi)
    g = fit_rates(hist, 'FTHG', 'FTAG', w, teams, ridge=2.0, dc=True)
    cur = hist[hist.season == cur_season] if cur_season else hist[hist.season == hist.season.max()]
    if 'HxG' not in cur or cur.HxG.isna().all(): cur = cur.iloc[0:0]
    tc = sorted(set(cur.HomeTeam) | set(cur.AwayTeam))
    x = fit_rates(cur, 'HxG', 'AxG', weights(cur, asof, xi), tc, ridge=2.0) if len(cur) > 30 else None
    return dict(g=g, x=x, alpha=alpha)

def match_lams(M, h, a):
    gh, ga = rates(M['g'], h, a)
    if M['x'] is None or h not in M['x']['att'] or a not in M['x']['att']:
        return gh, ga
    xh, xa = rates(M['x'], h, a)
    al = M['alpha']
    return gh**al * xh**(1-al), ga**al * xa**(1-al)

def score_matrix(lh, la, rho, N=11):
    P = np.outer(poisson.pmf(np.arange(N), lh), poisson.pmf(np.arange(N), la))
    P[0, 0] *= 1 - lh*la*rho; P[0, 1] *= 1 + lh*rho; P[1, 0] *= 1 + la*rho; P[1, 1] *= 1 - rho
    return P / P.sum()

def probs_1x2(P):
    return np.tril(P, -1).sum(), np.trace(P), np.triu(P, 1).sum()

def nb_dispersion(y, mu):
    """method-of-moments NB size k from var = mu + mu^2/k"""
    excess = ((y-mu)**2 - mu).mean() / (mu**2).mean()
    return 1/excess if excess > 1e-3 else 1e3
