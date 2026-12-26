"""Trois pistes en H4 sur environ 2 ans. Aucune écriture dans le dépôt.

Règles fixées avant de voir le résultat, sans aucun réglage. Une seule position à la fois par actif.

1. Inside bar (or) : bougie entièrement dans la précédente. Dans les 3 bougies suivantes, entrée à la cassure
   de la bougie mère, stop de l'autre côté, objectif 2 R.
2. RSI 14 (or) : passage sous 30 = achat, au-dessus de 70 = vente, à l'ouverture suivante. Stop 2 ATR,
   sortie quand le RSI repasse 50.
3. Cassure de volatilité (Bitcoin) : clôture hors des bandes de Bollinger (20, 2), entrée dans ce sens à
   l'ouverture suivante. Stop 2 ATR, sortie quand la clôture repasse la moyenne 20.

Sortie forcée après 30 bougies (5 jours environ) pour les pistes 1 et 2.
Si stop et objectif sont touchés dans la même bougie, le stop est compté.
Contrôle : mêmes règles sur l'argent (pistes 1 et 2) et l'Ether (piste 3).

Coûts supposés (à comparer avec ton courtier) : spread or 0,30 $, argent 0,03 $, crypto 0,05 % ;
frais de nuit 6 % par an sur les métaux, 20 % sur la crypto.
Critère : positif sur les deux moitiés, moyenne totale supérieure à 2 fois sa marge d'erreur, contrôle positif.
"""
import os

import numpy as np
import pandas as pd

import engine as e

ASSETS = {  # nom : (symbole, spread fixe, spread en proportion, frais de nuit par an)
    "Or": ("GC=F", 0.30, 0.0, 0.06), "Argent": ("SI=F", 0.03, 0.0, 0.06),
    "Bitcoin": ("BTC-USD", 0.0, 0.0005, 0.20), "Ether": ("ETH-USD", 0.0, 0.0005, 0.20),
}
MAX_BARS = 30


def load(ticker):
    df = e.dl(ticker, "730d", "1h")
    if not len(df):
        return df
    df = df[["Open", "High", "Low", "Close"]].astype(float)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated()].sort_index()
    h4 = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    return h4[h4.index + pd.Timedelta(hours=4) <= pd.Timestamp.now(tz="UTC")]


def result(df, costs, g, i, j, entry, price, risk):
    spread, ratio, yearly = costs
    nights = (df.index[j].normalize() - df.index[i].normalize()).days
    fees = spread + entry * (ratio + yearly * nights / 365)
    return (df.index[i], ((price - entry) * g - fees) / risk)


def run(df, costs, start, g, entry, stop, target=None, leave=None, limit=None):
    """Suit un trade depuis la bougie d'entrée. Renvoie (bougie de sortie, résultat) ou None s'il est ouvert."""
    o, h, l, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    risk = (entry - stop) * g
    for j in range(start, len(df)):
        price = None
        if (l[j] <= stop) if g > 0 else (h[j] >= stop):
            gap = j > start and (o[j] - stop) * g < 0
            price = o[j] if gap else stop
        elif target is not None and j > start and ((h[j] >= target) if g > 0 else (l[j] <= target)):
            price = target
        elif (leave is not None and leave(j, g)) or (limit and j - start + 1 >= limit):
            if j + 1 >= len(df):
                return None
            j, price = j + 1, o[j + 1]
        if price is not None:
            return j, result(df, costs, g, start, j, entry, price, risk)
    return None


def inside_bar(df, costs):
    o, h, l = (df[k].to_numpy() for k in ("Open", "High", "Low"))
    out, i = [], 1
    while i < len(df) - 1:
        if not (h[i] < h[i - 1] and l[i] > l[i - 1]):
            i += 1
            continue
        high, low, done = h[i - 1], l[i - 1], None
        for k in range(i + 1, min(i + 4, len(df))):
            up, down = h[k] > high, l[k] < low
            if not up and not down:
                continue
            g = 1 if up else -1
            entry = max(o[k], high) if g > 0 else min(o[k], low)
            stop = low if g > 0 else high
            done = run(df, costs, k, g, entry, stop, target=entry + 2 * g * abs(entry - stop), limit=MAX_BARS)
            break
        if done:
            out.append(done[1])
            i = done[0] + 1
        else:
            i += 1
    return out


def atr14(df):
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(14).mean().to_numpy()


def signal_trades(df, costs, signal, leave, limit):
    o, atr = df["Open"].to_numpy(), atr14(df)
    out, i = [], 20
    while i < len(df) - 1:
        g = signal[i]
        if not g or not atr[i] > 0:
            i += 1
            continue
        entry = o[i + 1]
        done = run(df, costs, i + 1, g, entry, entry - 2 * g * atr[i], leave=leave, limit=limit)
        if not done:
            break
        out.append(done[1])
        i = done[0]
    return out


def rsi_trades(df, costs):
    d = df["Close"].diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    r = (100 * up / (up + down)).to_numpy()
    signal = [0] + [1 if r[i] < 30 <= r[i - 1] else -1 if r[i] > 70 >= r[i - 1] else 0 for i in range(1, len(r))]
    return signal_trades(df, costs, signal, lambda j, g: (r[j] - 50) * g >= 0, MAX_BARS)


def band_trades(df, costs):
    c = df["Close"]
    mean, dev = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    above, below = (c > mean + 2 * dev).to_numpy(), (c < mean - 2 * dev).to_numpy()
    signal = [1 if a else -1 if b else 0 for a, b in zip(above, below)]
    x, m = c.to_numpy(), mean.to_numpy()
    return signal_trades(df, costs, signal, lambda j, g: (x[j] - m[j]) * g < 0, None)


def measure(rows):
    """Nombre, moyenne et marge d'erreur (les trades d'une même semaine sont regroupés)."""
    if not rows:
        return 0, float("nan"), float("nan")
    s = pd.DataFrame(rows, columns=["d", "v"])
    mean = s["v"].mean()
    sums = (s["v"] - mean).groupby(s["d"].dt.strftime("%G-%V")).sum()
    k = len(sums)
    return len(s), float(mean), float(np.sqrt((sums ** 2).sum() * k / max(k - 1, 1)) / len(s))


def cell(m):
    return f"{m[1]:+.2f} R (±{m[2]:.2f}, {m[0]})"


def main():
    data = {n: load(a[0]) for n, a in ASSETS.items()}
    text = ["# Trois pistes H4 (R par trade, ± marge d'erreur, nombre de trades)",
            "| Test | 1re moitié | 2e moitié | Total | Contrôle | Réussi ? |", "|---|---|---|---|---|---|"]
    for name, fn, main_asset, control in (("Inside bar, or", inside_bar, "Or", "Argent"),
                                          ("RSI, or", rsi_trades, "Or", "Argent"),
                                          ("Volatilité, Bitcoin", band_trades, "Bitcoin", "Ether")):
        if len(data[main_asset]) < 300 or len(data[control]) < 300:
            text.append(f"| {name} | données manquantes | | | | |")
            continue
        df = data[main_asset]
        rows = fn(df, ASSETS[main_asset][1:])
        half = df.index[len(df) // 2]
        a = measure([r for r in rows if r[0] < half])
        b = measure([r for r in rows if r[0] >= half])
        t = measure(rows)
        k = measure(fn(data[control], ASSETS[control][1:]))
        ok = a[1] > 0 and b[1] > 0 and t[1] > 2 * t[2] and k[1] > 0
        text.append(f"| {name} | {cell(a)} | {cell(b)} | {cell(t)} | {control} : {cell(k)} | {'OUI' if ok else 'non'} |")
    report = "\n".join(text)
    print(report)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
