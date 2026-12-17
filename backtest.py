"""Huit pistes sur bougies journalières (10 ans) : nuit contre journée, gaps, RSI 2, pic du VIX, écart entre deux actifs,
force relative, effets de calendrier, compression puis cassure.

Règles fixées à l'avance. Aucun réglage sur les résultats. Aucune information future (un signal sert à la séance suivante).
Coûts : 2 points de base (0,02 %) par aller-retour sur les indices, spread réel des autres actifs. Les frais de nuit des CFD
(swap) ne sont pas comptés : ils pèsent sur toute idée qui garde les positions de nuit. Aucune écriture dans le dépôt.
"""
import os

import numpy as np
import pandas as pd

import engine as e

COST_IDX = 2.0  # points de base par aller-retour sur un indice
INDICES = {"S&P 500": "^GSPC", "Nasdaq": "^IXIC", "DAX": "^GDAXI", "CAC 40": "^FCHI", "FTSE 100": "^FTSE", "Nikkei": "^N225"}
ASSETS = {  # actif : (ticker, spread en prix)
    "Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Platine": ("PL=F", 1.5), "Nasdaq": ("NQ=F", 2.0),
    "S&P 500": ("ES=F", 0.5), "Pétrole": ("CL=F", 0.03), "EURUSD": ("EURUSD=X", 0.00008),
    "GBPUSD": ("GBPUSD=X", 0.00012), "USDJPY": ("USDJPY=X", 0.012), "Bitcoin": ("BTC-USD", 30.0),
}


def load(ticker):
    df = e.dl(ticker, "10y", "1d")[["Open", "High", "Low", "Close"]].dropna().astype(float)
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_localize(None) if idx.tz is not None else idx
    return df[~df.index.duplicated()]


def stats(trades, cut, nd=1):
    """trades : liste (date, valeur). Renvoie n, gagnants, moyenne ± marge, 1re moitié, 2e moitié."""
    if len(trades) < 2:
        return "0 | - | - | - | -" if not trades else "1 | - | - | - | -"
    s = pd.Series([v for _, v in trades])
    a = [v for t, v in trades if t < cut]
    b = [v for t, v in trades if t >= cut]
    f = lambda x: "-" if not x else f"{np.mean(x):+.{nd}f}"
    return (f"{len(s)} | {100 * (s > 0).mean():.0f} % | {s.mean():+.{nd}f} (±{2 * s.std() / len(s) ** 0.5:.{nd}f}) | "
            f"{f(a)} | {f(b)}")


def half(idx):
    return idx[len(idx) // 2]


def sharpe(s):
    s = s.dropna()
    return float("nan") if len(s) < 100 or s.std() == 0 else s.mean() / s.std() * 252 ** 0.5


# ------------------------------------------------------------------ 1. nuit contre journée
def section1(ix):
    out = ["## 1. Nuit contre journée (indices, % par an, sans frais puis avec)", "",
           "| Indice | Nuit | Journée | Nuit, 1re moitié | Nuit, 2e moitié | Journée, 1re | Journée, 2e | Nuit après 2 pb par jour |",
           "|---|---|---|---|---|---|---|---|"]
    for name, df in ix.items():
        night = df["Open"] / df["Close"].shift(1) - 1
        day = df["Close"] / df["Open"] - 1
        night, day = night.dropna(), day.loc[night.index]
        cut = half(night.index)
        y = lambda s: f"{100 * s.mean() * 252:+.1f}"
        out.append(f"| {name} | {y(night)} | {y(day)} | {y(night[night.index < cut])} | {y(night[night.index >= cut])} | "
                   f"{y(day[day.index < cut])} | {y(day[day.index >= cut])} | {y(night - COST_IDX / 1e4)} |")
    out.append("")
    return out


# ------------------------------------------------------------------ 2. gaps
def section2(ix):
    head = ["| Stratégie | Trades | Gagnants | Par trade (pb) | 1re moitié | 2e moitié |", "|---|---|---|---|---|---|"]
    fade_all, follow_all = [], []
    for name, df in ix.items():
        gap = df["Open"] / df["Close"].shift(1) - 1
        z = gap / gap.rolling(60).std().shift(1)
        sel = z.abs() > 1.5
        r = (df["Close"] / df["Open"] - 1) * 1e4
        d = pd.DataFrame({"z": z, "r": r}).loc[sel].dropna()
        side = -np.sign(d["z"])  # retour vers la clôture de la veille
        fade_all += [(t, v - COST_IDX) for t, v in (side * d["r"]).items()]
        follow_all += [(t, -v - COST_IDX) for t, v in (side * d["r"]).items()]
    cut = half(pd.DatetimeIndex([t for t, _ in fade_all]).sort_values())
    out = ["## 2. Gaps d'ouverture (écart de plus de 1,5 écart-type avec la clôture de la veille)", ""] + head
    out += [f"| Jouer le retour | {stats(fade_all, cut)} |", f"| Suivre le gap | {stats(follow_all, cut)} |", ""]
    return out


# ------------------------------------------------------------------ 3. RSI 2
def rsi2(c):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def rsi_trades(df, trend_filter, enter=10, leave=65, max_days=10):
    c, o = df["Close"].to_numpy(), df["Open"].to_numpy()
    r = rsi2(df["Close"]).to_numpy()
    sma = df["Close"].rolling(200).mean().to_numpy()
    out, i = [], 205
    while i < len(df) - 3:
        if r[i] < enter and (not trend_filter or c[i] > sma[i]):
            entry_i, j = i + 1, i + 1
            while j < len(df) - 2 and r[j] <= leave and j - entry_i < max_days:
                j += 1
            exit_i = j + 1
            out.append((df.index[entry_i], (o[exit_i] / o[entry_i] - 1) * 1e4 - COST_IDX))
            i = exit_i
        else:
            i += 1
    return out


def section3(ix):
    out = ["## 3. Retour après chute (RSI 2 sous 10, sortie quand il dépasse 65 ou après 10 jours)", "",
           "Entrée à l'ouverture suivante, sortie à l'ouverture suivant le signal de sortie.", "",
           "| Variante | Trades | Gagnants | Par trade (pb) | 1re moitié | 2e moitié |", "|---|---|---|---|---|---|"]
    allr = {True: [], False: []}
    per = []
    for name, df in ix.items():
        for tf in (True, False):
            t = rsi_trades(df, tf)
            allr[tf] += t
            if tf:
                per.append((name, t))
    cut = half(pd.DatetimeIndex([t for t, _ in allr[False]]).sort_values())
    out += [f"| Avec tendance haussière (au-dessus de la moyenne 200 j) | {stats(allr[True], cut)} |",
            f"| Sans filtre | {stats(allr[False], cut)} |", "",
            "| Indice (avec filtre) | Trades | Par trade (pb) |", "|---|---|---|"]
    for name, t in per:
        out.append(f"| {name} | {len(t)} | {np.mean([v for _, v in t]):+.1f} |" if t else f"| {name} | 0 | - |")
    out.append("")
    return out


# ------------------------------------------------------------------ 4. VIX
def section4(ix, vix):
    out = ["## 4. Pic de peur (VIX 30 % au-dessus de sa moyenne sur 10 jours) : acheter l'indice 5 jours", "",
           "| Indice | Trades | Gagnants | Par trade (pb) | 1re moitié | 2e moitié | Moyenne de tous les jours (5 j) |",
           "|---|---|---|---|---|---|---|"]
    for name in ("S&P 500", "Nasdaq"):
        if name not in ix:
            continue
        df = ix[name]
        v = vix["Close"].reindex(df.index).ffill()
        spike = v / v.rolling(10).mean() > 1.3
        o, c = df["Open"].to_numpy(), df["Close"].to_numpy()
        ret5 = pd.Series((c[5:] / o[1:-4] - 1) * 1e4, index=df.index[:-5])  # ouverture j+1 -> clôture j+5
        trades, i, idx = [], 0, df.index
        sp = spike.to_numpy()
        while i < len(df) - 6:
            if sp[i]:
                trades.append((idx[i + 1], ret5.iloc[i] - COST_IDX))
                i += 6
            else:
                i += 1
        cut = half(idx)
        out.append(f"| {name} | {stats(trades, cut)} | {ret5.mean() - COST_IDX:+.1f} |")
    out.append("")
    return out


# ------------------------------------------------------------------ 5. écart entre deux actifs
def pair_series(a, b, ca, cb):
    j = pd.concat([a["Close"].rename("a"), b["Close"].rename("b")], axis=1).dropna()
    lr = np.log(j["a"]) - np.log(j["b"])
    z = (lr - lr.rolling(60).mean()) / lr.rolling(60).std()
    z = z.to_numpy()
    pos, p, held = [], 0, 0
    for k in range(len(j)):
        if p == 0:
            p = -1 if z[k] > 2 else 1 if z[k] < -2 else 0
            held = 0
        else:
            held += 1
            if abs(z[k]) < 0.5 or held >= 20:
                p = 0
        pos.append(p)
    pos = pd.Series(pos, index=j.index).shift(1).fillna(0)  # décidé à la clôture, appliqué le lendemain
    spread_ret = pos * (j["a"].pct_change() - j["b"].pct_change())
    cost = pos.diff().abs().fillna(0) * (ca + cb) / 2
    return (spread_ret - cost).dropna(), int((pos.diff().abs() > 0).sum() / 2)


def section5(daily, ix):
    out = ["## 5. Écart entre deux actifs (écart de plus de 2 écarts-types : on joue le retour, sortie sous 0,5 ou après 20 jours)", "",
           "| Paire | Trades | Rendement par an | Sharpe | Sharpe 1re moitié | Sharpe 2e moitié |", "|---|---|---|---|---|---|"]
    px = lambda d: float(d["Close"].iloc[-1])
    sp = lambda n: ASSETS[n][1] / px(daily[n])
    pairs = []
    if {"Or", "Argent"} <= set(daily):
        pairs.append(("Or / Argent", daily["Or"], daily["Argent"], sp("Or"), sp("Argent")))
    if {"Nasdaq", "S&P 500"} <= set(ix):
        pairs.append(("Nasdaq / S&P 500", ix["Nasdaq"], ix["S&P 500"], COST_IDX / 1e4, COST_IDX / 1e4))
    if {"EURUSD", "GBPUSD"} <= set(daily):
        pairs.append(("EURUSD / GBPUSD", daily["EURUSD"], daily["GBPUSD"], sp("EURUSD"), sp("GBPUSD")))
    for label, a, b, ca, cb in pairs:
        s, n = pair_series(a, b, ca, cb)
        cut = half(s.index)
        out.append(f"| {label} | {n} | {100 * s.mean() * 252:+.1f} % | {sharpe(s):+.2f} | {sharpe(s[s.index < cut]):+.2f} | {sharpe(s[s.index >= cut]):+.2f} |")
    out.append("")
    return out


# ------------------------------------------------------------------ 6. force relative
def section6(daily):
    closes = pd.concat({n: d["Close"] for n, d in daily.items()}, axis=1)
    closes = closes[closes.index.weekday < 5].ffill(limit=3).dropna()
    ret = closes.pct_change()
    vol = ret.rolling(20).std().shift(1)
    out = ["## 6. Force relative (chaque semaine : acheter les 3 actifs les plus forts, vendre les 3 plus faibles)", "",
           "Taille de risque égale par actif, rééquilibrage chaque vendredi, coûts sur chaque changement.", "",
           "| Fenêtre de classement | Sharpe | 1re moitié | 2e moitié | Années positives |", "|---|---|---|---|---|"]
    for lb in (60, 120):
        mom = closes / closes.shift(lb) - 1
        w = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
        fridays = [d for d in closes.index if d.weekday() == 4]
        for d in fridays:
            m = mom.loc[d].dropna()
            if len(m) < 8:
                continue
            order = m.sort_values()
            w.loc[d] = 0.0
            w.loc[d, order.index[-3:]] = 1.0
            w.loc[d, order.index[:3]] = -1.0
        sig = w.ffill().shift(1).fillna(0)
        gross = (sig * ret / vol * 0.01).sum(axis=1) / 6
        cost = pd.Series(0.0, index=closes.index)
        for n in closes.columns:
            cost += sig[n].diff().abs().fillna(0) / 2 * ASSETS[n][1] / closes[n].shift(1) / vol[n] * 0.01 / 6
        p = (gross - cost).dropna()
        p = p[p.index >= closes.index[lb + 25]]
        cut = half(p.index)
        ys = sorted(set(p.index.year))
        pos = sum(1 for y in ys if p[p.index.year == y].sum() > 0)
        out.append(f"| {lb} jours | {sharpe(p):+.2f} | {sharpe(p[p.index < cut]):+.2f} | {sharpe(p[p.index >= cut]):+.2f} | {pos} sur {len(ys)} |")
    out.append("")
    return out


# ------------------------------------------------------------------ 7. calendrier
def section7(ix, daily):
    cols = {n: ix[n]["Close"] for n in ("S&P 500", "Nasdaq", "DAX") if n in ix}
    if "Or" in daily:
        cols["Or"] = daily["Or"]["Close"]
    r = pd.concat(cols, axis=1).pct_change().dropna(thresh=3).mean(axis=1) * 1e4
    cut = half(r.index)
    names = ["lundi", "mardi", "mercredi", "jeudi", "vendredi"]
    out = ["## 7. Effets de calendrier (S&P 500, Nasdaq, DAX et or, moyenne en points de base par jour)", "",
           "| Jour | 1re moitié | 2e moitié | Toute la période |", "|---|---|---|---|"]
    for k, nm in enumerate(names):
        x = r[r.index.weekday == k]
        out.append(f"| {nm} | {x[x.index < cut].mean():+.1f} | {x[x.index >= cut].mean():+.1f} | {x.mean():+.1f} (±{2 * x.std() / len(x) ** 0.5:.1f}) |")
    ym = pd.Series(r.index.to_period("M"), index=r.index)
    rank = r.groupby(ym).cumcount()
    rev = r.groupby(ym).cumcount(ascending=False)
    tom = (rank < 3) | (rev < 1)
    out += ["", "| Période du mois | 1re moitié | 2e moitié | Toute la période |", "|---|---|---|---|"]
    for lab, m in (("Fin et début de mois (dernier jour + 3 premiers)", tom), ("Autres jours", ~tom)):
        x = r[m]
        out.append(f"| {lab} | {x[x.index < cut].mean():+.1f} | {x[x.index >= cut].mean():+.1f} | {x.mean():+.1f} (±{2 * x.std() / len(x) ** 0.5:.1f}) |")
    out.append("")
    return out


# ------------------------------------------------------------------ 8. compression puis cassure
def squeeze_trades(df, spread, hold=10):
    c, h, l, o = (df[k].to_numpy() for k in ("Close", "High", "Low", "Open"))
    sma, sd = df["Close"].rolling(20).mean(), df["Close"].rolling(20).std()
    width = (4 * sd / sma)
    q10 = width.rolling(120).quantile(0.10)
    recent = (width <= q10).astype(float).rolling(5).max().to_numpy() > 0
    hi10 = df["High"].rolling(10).max().shift(1).to_numpy()
    lo10 = df["Low"].rolling(10).min().shift(1).to_numpy()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - df["Close"].shift()).abs(), (df["Low"] - df["Close"].shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().to_numpy()
    out, i = [], 140
    while i < len(df) - hold - 2:
        g = 1 if (recent[i] and c[i] > hi10[i]) else -1 if (recent[i] and c[i] < lo10[i]) else 0
        if not g or np.isnan(atr[i]):
            i += 1
            continue
        entry, risk = o[i + 1], 2 * atr[i]
        if risk < 3 * spread:
            i += 1
            continue
        stop = entry - g * risk
        exit_price, last = c[i + hold], i + hold
        for j in range(i + 1, i + hold + 1):
            if ((l[j] if g > 0 else h[j]) - stop) * g <= 0:
                exit_price, last = stop, j
                break
        out.append((df.index[i + 1], (exit_price - entry) * g / risk - spread / risk))
        i = last + 1
    return out


def section8(daily):
    out = ["## 8. Compression puis cassure (volatilité parmi les 10 % les plus basses sur 120 jours, puis cassure de 10 jours)", "",
           "Entrée à l'ouverture suivante, stop à 2 ATR, sortie au bout de 10 jours. Résultat en R, après spread.", "",
           "| Actif | Trades | Gagnants | Par trade (R) | 1re moitié | 2e moitié |", "|---|---|---|---|---|---|"]
    allr = []
    res = {n: squeeze_trades(d, ASSETS[n][1]) for n, d in daily.items()}
    for t in res.values():
        allr += t
    cut = half(pd.DatetimeIndex([t for t, _ in allr]).sort_values())
    for n, t in res.items():
        out.append(f"| {n} | {stats(t, cut, 2)} |")
    out.append(f"| **Tous** | {stats(allr, cut, 2)} |")
    out += ["", "(Les moyennes de cette section sont en R, pas en points de base.)", ""]
    return out


# ------------------------------------------------------------------ programme
def main():
    daily, ix, notes = {}, {}, []
    for name, (ticker, _) in ASSETS.items():
        try:
            df = load(ticker)
            if len(df) < 1000:
                raise ValueError(f"{len(df)} bougies")
            daily[name] = df
        except Exception as exc:
            notes.append(f"{name} : indisponible ({exc})")
    for name, ticker in INDICES.items():
        try:
            df = load(ticker)
            if len(df) < 1000:
                raise ValueError(f"{len(df)} bougies")
            ix[name] = df
        except Exception as exc:
            notes.append(f"{name} (indice) : indisponible ({exc})")
    try:
        vix = load("^VIX")
    except Exception as exc:
        vix = None
        notes.append(f"VIX : indisponible ({exc})")
    if not daily and not ix:
        raise SystemExit("Aucune donnée disponible")
    out = ["# Huit pistes sur bougies journalières", "",
           "Une piste n'est intéressante que si elle est positive dans **les deux moitiés** de la période "
           "et sur la majorité des actifs. Avec huit pistes, une ou deux peuvent sortir positives par hasard : seule la répétition compte.", ""]
    jobs = [("1", section1, (ix,)), ("2", section2, (ix,)), ("3", section3, (ix,)),
            ("5", section5, (daily, ix)), ("6", section6, (daily,)), ("7", section7, (ix, daily)), ("8", section8, (daily,))]
    if vix is not None:
        jobs.insert(3, ("4", section4, (ix, vix)))
    for tag, fn, args in jobs:
        try:
            out += fn(*args)
        except Exception as exc:
            out += [f"## {tag}. erreur ({exc})", ""]
    out += ["## Données utilisées", ""]
    out += [f"- {n} (indice) : depuis le {d.index[0]:%d/%m/%Y}" for n, d in ix.items()]
    out += [f"- {n} : depuis le {d.index[0]:%d/%m/%Y}" for n, d in daily.items()] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
