"""Deux nouvelles idées, sans indicateur de structure : cassure d'ouverture de New York et retour à la moyenne.

Règles fixées à l'avance (aucun réglage sur les résultats). Coûts : spread aller-retour à chaque trade.
Aucune information future : un signal ne sert qu'après la clôture de sa bougie. Aucune écriture dans le dépôt.
"""
import os

import numpy as np
import pandas as pd

import engine as e

NY = "America/New_York"
# nom : (ticker Yahoo, spread aller-retour en prix)
ASSETS = {
    "Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Platine": ("PL=F", 1.5),
    "Nasdaq": ("NQ=F", 2.0), "S&P 500": ("ES=F", 0.5), "Pétrole": ("CL=F", 0.03),
    "EURUSD": ("EURUSD=X", 0.00008), "GBPUSD": ("GBPUSD=X", 0.00012), "USDJPY": ("USDJPY=X", 0.012),
    "Bitcoin": ("BTC-USD", 30.0),
}
ORB_ASSETS = ["Or", "Argent", "Nasdaq", "S&P 500", "Pétrole", "EURUSD"]
# nom : (objectif en R, stop au milieu de la zone au lieu du côté opposé)
ORB_VARIANTS = {
    "A. Stop côté opposé, TP 1 R": (1.0, False),
    "B. Stop côté opposé, TP 2 R": (2.0, False),
    "C. Stop au milieu, TP 2 R": (2.0, True),
}
# nom : (écart-type des bandes, ADX maximum, stop en ATR, heures UTC autorisées)
MR_VARIANTS = {
    "A. Bandes 2σ": (2.0, None, 1.0, None),
    "B. Bandes 2σ, ADX < 20": (2.0, 20, 1.0, None),
    "C. Bandes 2,5σ, ADX < 20": (2.5, 20, 1.0, None),
    "D. Bandes 2σ, ADX < 20, stop 1,5 ATR": (2.0, 20, 1.5, None),
    "E. Bandes 2σ, ADX < 20, 0 h-7 h UTC": (2.0, 20, 1.0, range(0, 7)),
}


def prepare(df):
    df = df[["Open", "High", "Low", "Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df.iloc[:-1]  # la dernière bougie peut être incomplète


# ---------------------------------------------------------------- cassure d'ouverture
def orb_day(day, open_time, n_range, rule, spread):
    """Un jour : zone d'ouverture, première cassure en clôture, sortie sur stop, objectif ou à 16 h."""
    mult, middle = rule
    end = (pd.Timestamp(f"2000-01-01 {open_time}") + n_range * day.attrs["step"]).strftime("%H:%M")
    zone = day.between_time(open_time, end, inclusive="left")
    after = day.between_time(end, "16:00", inclusive="left")
    if len(zone) < n_range or len(after) < 2:
        return None
    high, low = zone["High"].max(), zone["Low"].min()
    arr = after[["High", "Low", "Close"]].to_numpy()
    times = after.index
    for k in range(len(after) - 1):
        if times[k].strftime("%H:%M") >= "15:00":
            break
        close = arr[k, 2]
        g = 1 if close > high else -1 if close < low else 0
        if not g:
            continue
        stop = (high + low) / 2 if middle else (low if g > 0 else high)
        risk = (close - stop) * g
        if risk < 3 * spread:
            return None  # zone trop étroite : le spread mangerait le trade
        target = close + g * mult * risk
        exit_price = arr[-1, 2]
        for h, l, c in arr[k + 1:]:
            if ((l if g > 0 else h) - stop) * g <= 0:
                exit_price = stop
                break
            if ((h if g > 0 else l) - target) * g >= 0:
                exit_price = target
                break
        return times[k], (exit_price - close) * g / risk - spread / risk
    return None


def run_orb(df, spread, rule, open_time, n_range, step):
    local = df.copy()
    local.index = local.index.tz_convert(NY)
    out = []
    for _, day in local.groupby(local.index.date):
        if day.index[0].weekday() > 4:
            continue
        day.attrs["step"] = step
        res = orb_day(day, open_time, n_range, rule, spread)
        if res:
            out.append(res)
    return out


# ---------------------------------------------------------------- retour à la moyenne
def adx_series(df, n=14):
    up, down = df["High"].diff(), -df["Low"].diff()
    plus = np.where((up > down) & (up > 0), up, 0.0)
    minus = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - df["Close"].shift()).abs(),
                    (df["Low"] - df["Close"].shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(plus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * pd.Series(minus, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / n, adjust=False).mean()
    return atr, adx


def run_mr(df, spread, rule, hold=12):
    sigma, adx_max, stop_atr, hours = rule
    close = df["Close"]
    ma, sd = close.rolling(20).mean(), close.rolling(20).std()
    atr, adx = adx_series(df)
    o, h, l, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    ma_a, sd_a, atr_a, adx_a = ma.to_numpy(), sd.to_numpy(), atr.to_numpy(), adx.to_numpy()
    hour = df.index.hour
    out, busy = [], -1
    for i in range(60, len(df) - 2):
        if i <= busy or np.isnan(sd_a[i]) or np.isnan(adx_a[i]):
            continue
        g = -1 if c[i] > ma_a[i] + sigma * sd_a[i] else 1 if c[i] < ma_a[i] - sigma * sd_a[i] else 0
        if not g or (adx_max is not None and adx_a[i] >= adx_max):
            continue
        if hours is not None and hour[i + 1] not in hours:
            continue
        entry, risk = o[i + 1], stop_atr * atr_a[i]
        target, stop = ma_a[i], o[i + 1] - g * risk
        if risk < 3 * spread or (target - entry) * g <= 0:
            continue
        last = min(i + hold, len(df) - 1)
        exit_price, busy = c[last], last
        for j in range(i + 1, last + 1):
            if ((l[j] if g > 0 else h[j]) - stop) * g <= 0:
                exit_price, busy = stop, j
                break
            if ((h[j] if g > 0 else l[j]) - target) * g >= 0:
                exit_price, busy = target, j
                break
        out.append((df.index[i + 1], (exit_price - entry) * g / risk - spread / risk))
    return out


# ---------------------------------------------------------------- présentation
def fmt(rs):
    if not rs:
        return "-"
    s = pd.Series(rs)
    return f"{s.mean():+.2f}"


def line(label, trades, cut=None):
    rs = [r for _, r in trades]
    if not rs:
        return f"| {label} | 0 | - | - | - | - |"
    s = pd.Series(rs)
    margin = f" (±{2 * s.std() / len(s) ** 0.5:.2f})" if len(s) > 1 else ""
    halves = ("- | -" if cut is None else
              f"{fmt([r for t, r in trades if t < cut])} | {fmt([r for t, r in trades if t >= cut])}")
    return f"| {label} | {len(s)} | {100 * (s > 0).mean():.0f} % | {s.mean():+.2f} R{margin} | {halves} |"


HEAD = ["| Variante | Trades | Gagnants | Par trade | 1re moitié | 2e moitié |", "|---|---|---|---|---|---|"]


def main():
    data, notes = {}, []
    for name, (ticker, spread) in ASSETS.items():
        try:
            h1, m15 = prepare(e.dl(ticker, "730d", "1h")), prepare(e.dl(ticker, "60d", "15m"))
        except Exception as exc:
            notes.append(f"{name} : données indisponibles ({exc})")
            continue
        if len(h1) < 2000:
            notes.append(f"{name} : trop peu de bougies H1 ({len(h1)})")
            continue
        data[name] = (h1, m15, spread)
        notes.append(f"{name} : H1 depuis le {h1.index[0]:%d/%m/%Y}, M15 depuis le {m15.index[0]:%d/%m/%Y}")
    if not data:
        raise SystemExit("Aucune donnée disponible")
    orb_m15, orb_h1, mr = {}, {}, {}
    for name, (h1, m15, spread) in data.items():
        print(f"Test {name}...", flush=True)
        for var, rule in ORB_VARIANTS.items():
            if name in ORB_ASSETS:
                orb_m15.setdefault(var, {})[name] = run_orb(m15, spread, rule, "09:30", 4, pd.Timedelta(minutes=15))
                orb_h1.setdefault(var, {})[name] = run_orb(h1, spread, rule, "09:00", 1, pd.Timedelta(hours=1))
        for var, rule in MR_VARIANTS.items():
            mr.setdefault(var, {})[name] = run_mr(h1, spread, rule)
    start = min(h1.index[0] for h1, _, _ in data.values())
    end = max(h1.index[-1] for h1, _, _ in data.values())
    cut = start + (end - start) / 2
    flat = lambda d: [t for v in d.values() for t in v]
    out = ["# Cassure d'ouverture et retour à la moyenne", "",
           "Une piste n'est intéressante que si elle est positive dans **les deux moitiés** de la période "
           "et sur la **majorité des actifs**. Résultats après spread.", ""]
    out += ["## 1. Cassure d'ouverture NY, M15, 60 jours (9 h 30 exact)", ""] + HEAD
    out += [line(v, flat(orb_m15[v])) for v in ORB_VARIANTS] + [""]
    out += ["## 2. Cassure d'ouverture NY, H1, 2 ans (1re heure autour de 9 h)", ""] + HEAD
    out += [line(v, flat(orb_h1[v]), cut) for v in ORB_VARIANTS] + [""]
    out += ["## 3. Retour à la moyenne, H1, 2 ans, 10 actifs", ""] + HEAD
    out += [line(v, flat(mr[v]), cut) for v in MR_VARIANTS] + [""]
    best_orb, best_mr = "B. Stop côté opposé, TP 2 R", "B. Bandes 2σ, ADX < 20"
    out += ["## 4. Par actif (cassure B en H1, retour à la moyenne B)", "",
            "| Actif | Cassure : trades | Cassure : par trade | Moyenne : trades | Moyenne : par trade |",
            "|---|---|---|---|---|"]
    for name in data:
        a, b = orb_h1[best_orb].get(name, []), mr[best_mr].get(name, [])
        out.append(f"| {name} | {len(a)} | {fmt([r for _, r in a])} | {len(b)} | {fmt([r for _, r in b])} |")
    out += ["", "## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
