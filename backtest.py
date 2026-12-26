"""Fin de mois et tendance journalière, avec et sans filtre de régime. Aucune écriture dans le dépôt.

Règles fixées avant de voir le résultat, sans aucun réglage.

Fin de mois (6 indices) : achat à la clôture de l'avant-dernier jour de bourse du mois,
vente à la clôture du 3e jour de bourse du mois suivant.

Tendance (indices, or, argent, devises) : clôture au-dessus du plus haut des 50 clôtures précédentes = achat
à l'ouverture suivante (en dessous du plus bas = vente). Stop à 2 ATR(20). Sortie sur cassure inverse de 20 jours.

Filtre de régime : pas d'entrée si la volatilité sur 20 jours dépasse son 80e centile des 252 jours précédents.

Coûts : spread à l'aller-retour, plus des frais de nuit supposés à 6 % par an (à comparer avec ton courtier).
Critère de réussite : positif sur les deux périodes, et moyenne récente supérieure à 2 fois sa marge d'erreur.
"""
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import engine as e

INDICES = {"S&P 500": "^GSPC", "Nasdaq": "^IXIC", "DAX": "^GDAXI", "CAC 40": "^FCHI",
           "FTSE 100": "^FTSE", "Nikkei": "^N225"}
OTHERS = {"Or": "GC=F", "Argent": "SI=F", "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X"}
COST = {"Or": 1.0, "Argent": 5.0, "EURUSD": 1.0, "GBPUSD": 1.2, "USDJPY": 1.0}  # pb ; indices : 2
NIGHT = 600 / 365  # pb par nuit civile
START, SPLIT = "2000-01-01", "2018-01-01"


def load(ticker):
    df = e.dl(ticker, "max", "1d")
    if not len(df):
        return df
    df = df[["Open", "High", "Low", "Close"]].astype(float)
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_localize(None) if idx.tz is not None else idx
    df = df[~df.index.duplicated()].sort_index()
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    return df[(df.index < today) & (df.index >= START) & (df > 0).all(axis=1)]


def calm(df):
    """Vrai si la volatilité connue à la clôture du jour n'est pas extrême."""
    vol = df["Close"].pct_change().rolling(20).std()
    limit = vol.shift(1).rolling(252).quantile(0.8)
    return ((vol <= limit) | limit.isna()).to_numpy()


def month_trades(df, cost):
    """(date d'entrée, rendement net en pb, rendement brut moins une fenêtre ordinaire, calme)."""
    c, idx, ok = df["Close"].to_numpy(), df.index, calm(df)
    month = idx.year * 12 + idx.month
    usual = np.nanmean(c[4:] / c[:-4] - 1) * 1e4  # fenêtre ordinaire de 4 séances
    out = []
    for i in range(1, len(df) - 3):
        if month[i] == month[i - 1] or i < 2:
            continue
        a, b = i - 2, i + 2  # avant-dernier jour du mois, 3e jour du suivant
        if month[b] != month[i] or month[a] != month[i - 1]:
            continue
        gross = (c[b] / c[a] - 1) * 1e4
        net = gross - cost - NIGHT * (idx[b] - idx[a]).days
        out.append((idx[a], net, gross - usual, bool(ok[a])))
    return out


def trend_trades(df, cost, filtered):
    """(date d'entrée, résultat net en R)."""
    o, h, l, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(20).mean().to_numpy()
    hi50, lo50 = (getattr(prev.rolling(50), f)().to_numpy() for f in ("max", "min"))
    hi20, lo20 = (getattr(prev.rolling(20), f)().to_numpy() for f in ("max", "min"))
    ok, idx, out, i = calm(df), df.index, [], 50
    while i < len(df) - 1:
        g = 1 if c[i] > hi50[i] else -1 if c[i] < lo50[i] else 0
        if not g or not atr[i] > 0 or (filtered and not ok[i]):
            i += 1
            continue
        j = i + 1
        entry, risk = o[j], 2 * atr[i]
        stop, price = entry - g * risk, None
        while j < len(df):
            if (l[j] <= stop) if g > 0 else (h[j] >= stop):
                price = min(o[j], stop) if g > 0 else max(o[j], stop)
                break
            if (c[j] < lo20[j]) if g > 0 else (c[j] > hi20[j]):
                if j + 1 < len(df):
                    j += 1
                    price = o[j]
                break
            j += 1
        if price is None:
            break  # trade encore ouvert : non compté
        fees = entry * (cost + NIGHT * (idx[j] - idx[i + 1]).days) / 1e4
        out.append((idx[i + 1], ((price - entry) * g - fees) / risk))
        i = j
    return out


def measure(rows):
    """Moyenne et marge d'erreur ; les trades d'un même mois sont regroupés car ils se ressemblent."""
    if not rows:
        return 0, float("nan"), float("nan")
    s = pd.DataFrame(rows, columns=["d", "v"])
    mean = s["v"].mean()
    sums = (s["v"] - mean).groupby(s["d"].dt.to_period("M")).sum()
    k = len(sums)
    err = float(np.sqrt((sums ** 2).sum() * k / max(k - 1, 1)) / len(s))
    return len(s), float(mean), err


def line(name, rows, unit):
    old = measure([r for r in rows if r[0] < pd.Timestamp(SPLIT)])
    new = measure([r for r in rows if r[0] >= pd.Timestamp(SPLIT)])
    ok = old[1] > 0 and new[1] > 0 and new[1] > 2 * new[2]
    cell = lambda m: f"{m[1]:+.2f} {unit} (±{m[2]:.2f}, {m[0]} trades)"
    return f"| {name} | {cell(old)} | {cell(new)} | {'OUI' if ok else 'non'} |"


def main():
    head = ["| Test | 2000-2017 | 2018-aujourd'hui | Réussi ? |", "|---|---|---|---|"]
    data = {n: load(t) for n, t in {**INDICES, **OTHERS}.items()}
    missing = [n for n, d in data.items() if len(d) < 300]
    data = {n: d for n, d in data.items() if n not in missing}
    text = ["# Fin de mois et tendance journalière"]
    if missing:
        text.append(f"**Données manquantes : {', '.join(missing)}**")

    tom = [t for n, d in data.items() if n in INDICES for t in month_trades(d, 2.0)]
    text += ["## Fin de mois (points de base par trade, 1 pb = 0,01 %)"] + head
    for label, keep in (("Sans filtre", tom), ("Avec filtre", [t for t in tom if t[3]])):
        text.append(line(f"{label}, net de frais", [(d, n) for d, n, _, _ in keep], "pb"))
        text.append(line(f"{label}, avantage sur 4 jours ordinaires", [(d, x) for d, _, x, _ in keep], "pb"))
    text.append("Pour conclure, les deux lignes (net et avantage) doivent réussir.")

    text += ["## Tendance journalière (R par trade)"] + head
    for label, filtered in (("Sans filtre", False), ("Avec filtre", True)):
        groups = {"tous": list(data), "indices": list(INDICES), "or et argent": ["Or", "Argent"],
                  "devises": ["EURUSD", "GBPUSD", "USDJPY"]}
        trades = {n: trend_trades(d, COST.get(n, 2.0), filtered) for n, d in data.items()}
        for g, names in groups.items():
            text.append(line(f"{label}, {g}", [t for n in names if n in trades for t in trades[n]], "R"))
    text.append("Huit lignes testées : une réussite isolée peut venir du hasard.")

    report = "\n".join(text)
    print(report)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
