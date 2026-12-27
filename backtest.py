"""EMA 50/200, VWAP, niveaux de la veille, RSI et ATR sur XAUUSD, NAS100 et BTCUSD. Aucune écriture dans le dépôt.

Règles fixées avant de voir le résultat, sans aucun réglage.
- Tendance : EMA 50 au-dessus de l'EMA 200 pour acheter (inverse pour vendre).
- VWAP du jour : clôture au-dessus pour acheter, en dessous pour vendre.
- Niveau : première clôture qui franchit le plus haut (achat) ou le plus bas (vente) de la veille.
  Sans ce filtre, l'entrée se fait quand les autres conditions deviennent toutes vraies.
- RSI 14 : entre 50 et 70 à l'achat, entre 30 et 50 à la vente.
- ATR 14 : stop à 1,5 ATR, objectif à 3 ATR (2 R), sortie forcée après 48 bougies.
- Entrée à l'ouverture suivante, un seul trade à la fois par actif, stop prioritaire, spread déduit
  (glissement et frais de nuit non comptés).
- Hasard : même entrée, mêmes distances, mêmes frais, sens à pile ou face.
- H1 sur environ 2 ans, M15 sur 60 jours (trop court pour conclure).

Une variante « passe » si, les 3 actifs réunis : au moins 100 trades, résultat après frais et écart au hasard
positifs sur les deux moitiés, et écart supérieur à 2,5 erreurs types (plusieurs variantes sont testées).
"""
import os

import numpy as np
import pandas as pd

import engine as e

SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0}
MAX_BARS = 48
VARIANTS = [  # (nom, filtres actifs en plus de l'EMA et de l'ATR)
    ("A. Les 5", ("vwap", "level", "rsi")),
    ("B. Sans RSI", ("vwap", "level")),
    ("C. Sans VWAP", ("level", "rsi")),
    ("D. EMA + niveau + ATR", ("level",)),
    ("E. Sans niveau", ("vwap", "rsi")),
]


def indicators(df):
    df = df.copy()
    c, h, l = df["Close"], df["High"], df["Low"]
    df["fast"] = c.ewm(span=50, adjust=False).mean()
    df["slow"] = c.ewm(span=200, adjust=False).mean()
    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    move = c.diff()
    up = move.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-move).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 * up / (up + down)

    # journée décalée de 2 h : la reprise du dimanche soir compte avec le lundi
    day = pd.Series((df.index + pd.Timedelta(hours=2)).date, index=df.index)
    vol = df["Volume"].fillna(0).astype(float)
    flat = (vol <= 0).mean() > 0.2  # volume inexploitable : moyenne simple du jour
    if flat:
        vol = pd.Series(1.0, index=df.index)
    typical = (h + l + c) / 3
    total = vol.groupby(day).cumsum()
    df["vwap"] = (typical * vol).groupby(day).cumsum() / total.where(total > 0)
    levels = pd.DataFrame({"high": h.groupby(day).max(), "low": l.groupby(day).min()}).shift()
    df["ph"] = day.map(levels["high"])
    df["pl"] = day.map(levels["low"])
    return df, flat


def signals(df, filters):
    """+1 achat, -1 vente, 0 rien, à la clôture de chaque bougie."""
    c, prev = df["Close"], df["Close"].shift()
    out = pd.Series(0, index=df.index)
    for g in (1, -1):
        ok = (df["fast"] - df["slow"]) * g > 0
        if "vwap" in filters:
            ok &= (c - df["vwap"]) * g > 0
        if "rsi" in filters:
            ok &= ((df["rsi"] - 50) * g > 0) & ((df["rsi"] - 50) * g <= 20)
        if "level" in filters:
            level = df["ph"] if g > 0 else df["pl"]
            ok &= ((c - level) * g > 0) & ((prev - level) * g <= 0)
        else:
            ok &= ~ok.shift(fill_value=False)
        out[ok] = g
    return out.to_numpy()


def outcome(o, h, l, c, start, g, risk, spread):
    """(résultat net en R, bougie de sortie) ou None si le trade est encore ouvert."""
    entry = o[start]
    sl, tp = entry - g * risk, entry + g * 2 * risk
    for j in range(start, min(start + MAX_BARS, len(c))):
        if (l[j] <= sl) if g > 0 else (h[j] >= sl):
            price = min(o[j], sl) if g > 0 else max(o[j], sl)
        elif (h[j] >= tp) if g > 0 else (l[j] <= tp):
            price = tp
        elif j == start + MAX_BARS - 1:
            price = c[j]
        else:
            continue
        return ((price - entry) * g - spread) / risk, j
    return None


def trades(df, filters, spread):
    """[(date, net, écart au hasard)]"""
    sig = signals(df, filters)
    o, h, l, c, atr = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close", "atr"))
    rows, free = [], 0
    for i in range(600, len(c) - 1):  # 600 bougies pour stabiliser l'EMA 200
        if i < free or sig[i] == 0 or not atr[i] > 0:
            continue
        g, risk = int(sig[i]), 1.5 * atr[i]
        if risk < 3 * spread:
            continue
        same = outcome(o, h, l, c, i + 1, g, risk, spread)
        other = outcome(o, h, l, c, i + 1, -g, risk, spread)
        if not same or not other:
            continue
        rows.append((df.index[i + 1], same[0], (same[0] - other[0]) / 2))
        free = same[1]
    return rows


def measure(rows, cut):
    df = pd.DataFrame(rows, columns=["d", "net", "gap"])
    a, b = df[df["d"] < cut], df[df["d"] >= cut]
    sums = (df["gap"] - df["gap"].mean()).groupby(df["d"].dt.date).sum()  # trades d'un même jour regroupés
    k = len(sums)
    err = float((sums ** 2).sum() * k / max(k - 1, 1)) ** 0.5 / len(df)
    z = df["gap"].mean() / err if err > 0 else 0.0
    ok = (len(df) >= 100 and z > 2.5 and min(len(a), len(b)) > 0
          and min(a["net"].mean(), b["net"].mean(), a["gap"].mean(), b["gap"].mean()) > 0)
    return {"n": len(df), "win": (df["net"] > 0).mean(), "total": df["net"].sum(), "net": df["net"].mean(),
            "z": z, "a": a["net"].mean(), "b": b["net"].mean(), "ok": ok}


def line(name, r, verdict):
    return (f"| {name} | {r['n']} | {r['win']:.0%} | {r['net']:+.3f} | {r['total']:+.1f} | {r['z']:+.1f} | "
            f"{r['a']:+.2f} / {r['b']:+.2f} | {verdict} |")


def clean(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df[~df.index.duplicated()].sort_index().astype(float)


def main():
    out = ["# EMA, VWAP, niveaux, RSI, ATR", ""]
    head = ["| Test | Trades | Réussite | Par trade (R) | Total (R) | Écart au hasard (force) | 1re / 2e moitié | Verdict |",
            "|---|---|---|---|---|---|---|---|"]
    for tf, interval, period, minutes in (("H1", "1h", "730d", 60), ("M15", "15m", "60d", 15)):
        frames = {}
        for sym in SPREAD:
            raw = e.dl(e.ASSETS[sym]["ticker"], period, interval)
            if len(raw) < 1000 or "Volume" not in raw:
                out.append(f"- {tf} {sym} : données insuffisantes")
                continue
            raw = clean(raw)
            raw = raw[raw.index + pd.Timedelta(minutes=minutes) <= pd.Timestamp.now(tz="UTC")]
            frames[sym], flat = indicators(raw)
            out.append(f"- {tf} {sym} : {raw.index[0]:%d/%m/%Y} au {raw.index[-1]:%d/%m/%Y}"
                       + (" (pas de volume fiable : VWAP remplacé par la moyenne du jour)" if flat else ""))
        if not frames:
            continue
        pooled_lines, asset_lines = [], []
        for name, filters in VARIANTS:
            per = {sym: trades(df, filters, SPREAD[sym]) for sym, df in frames.items()}
            every = sorted(r for rows in per.values() for r in rows)
            if not every:
                pooled_lines.append(f"| {name} | 0 | | | | | | aucun trade |")
                continue
            cut = every[len(every) // 2][0]
            r = measure(every, cut)
            pooled_lines.append(line(name, r, "PASSE" if r["ok"] else "échoue"))
            asset_lines += [line(f"{name} · {sym}", measure(rows, cut), "indicatif")
                            for sym, rows in per.items() if rows]
        note = " (60 jours : non concluant)" if tf == "M15" else ""
        out += ["", f"## {tf}, les 3 actifs réunis{note}"] + head + pooled_lines
        out += ["", f"## {tf}, par actif"] + head + asset_lines + [""]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
