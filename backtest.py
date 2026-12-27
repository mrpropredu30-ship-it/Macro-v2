"""Figures de bougies et figures chartistes, comparées au hasard. Aucune écriture dans le dépôt.

Règles fixées avant de voir le résultat, sans aucun réglage.
- La figure est reconnue à la clôture d'une bougie ; entrée à l'ouverture suivante.
- Stop juste au-delà de l'extrême de la figure (0,1 ATR), objectif 2 R, sortie forcée après 30 bougies.
- Stop prioritaire si stop et objectif sont dans la même bougie. Spread déduit, glissement et frais de nuit non comptés.
- Hasard : même entrée, mêmes distances, mêmes frais, sens à pile ou face (moyenne exacte des deux sens).
- Chaque figure baissière est le miroir exact de la figure haussière.
- H1 et H4 sur environ 2 ans, journalier sur 10 ans, 6 actifs réunis.

Beaucoup de tests sont faits, donc certains paraîtront bons par hasard. Pour « passer », une figure doit avoir au
moins 100 trades, un résultat après frais et un écart au hasard positifs sur les deux moitiés, et un écart
supérieur à 3,5 erreurs types (au lieu de 2).
"""
import os

import numpy as np
import pandas as pd

import engine as e

SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
MAX_BARS, K = 30, 3


class Bars:
    """Prix vus « à l'endroit » (achat) ou en miroir (vente)."""

    def __init__(self, o, h, l, c, atr):
        self.o, self.h, self.l, self.c, self.atr = o, h, l, c, atr
        self.sma = pd.Series(c).rolling(20).mean().to_numpy()
        n = len(c)
        self.highs = [p for p in range(K, n - K) if h[p] == h[p - K:p + K + 1].max()]
        self.lows = [p for p in range(K, n - K) if l[p] == l[p - K:p + K + 1].min()]

    def mirror(self):
        return Bars(-self.o, -self.l, -self.h, -self.c, self.atr)

    def down(self, i):  # tendance baissière avant la bougie i
        return self.c[i - 1] < self.sma[i - 1] and self.c[i - 1] < self.c[i - 6]

    def up(self, i):
        return self.c[i - 1] > self.sma[i - 1] and self.c[i - 1] > self.c[i - 6]

    def shape(self, i):
        o, h, l, c = self.o[i], self.h[i], self.l[i], self.c[i]
        return abs(c - o), h - max(o, c), min(o, c) - l, h - l  # corps, mèche haute, mèche basse, taille


# ---------------------------------------------------------------- bougies (version achat) : renvoient le stop ou None
def engulfing(b, i):
    o, c = b.o, b.c
    if b.down(i) and c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1] \
            and c[i] - o[i] > o[i - 1] - c[i - 1]:
        return min(b.l[i], b.l[i - 1])


def hammer(b, i):
    body, up, low, size = b.shape(i)
    if b.down(i) and size > 0 and low >= 2 * body and up <= 0.15 * size and body >= 0.1 * size:
        return b.l[i]


def inverted_hammer(b, i):
    body, up, low, size = b.shape(i)
    if b.down(i) and size > 0 and up >= 2 * body and low <= 0.15 * size and body >= 0.1 * size:
        return b.l[i]


def dragonfly(b, i):
    body, up, low, size = b.shape(i)
    if b.down(i) and size > 0.5 * b.atr[i] and body < 0.1 * size and low >= 0.6 * size:
        return b.l[i]


def doji(b, i):  # doji confirmé par la bougie suivante
    body, _, _, size = b.shape(i - 1)
    if b.down(i - 1) and size > 0 and body < 0.1 * size and b.c[i] > b.h[i - 1]:
        return min(b.l[i], b.l[i - 1])


def pin_bar(b, i):
    body, up, low, size = b.shape(i)
    if size > b.atr[i] and low >= 0.66 * size and b.l[i] < b.l[i - 10:i].min():
        return b.l[i]


def piercing(b, i):
    o, c = b.o, b.c
    middle = (o[i - 1] + c[i - 1]) / 2
    if b.down(i) and o[i - 1] - c[i - 1] > 0.5 * b.atr[i] and c[i] > o[i] and o[i] <= c[i - 1] + 0.1 * b.atr[i] \
            and middle < c[i] < o[i - 1]:
        return min(b.l[i], b.l[i - 1])


def harami(b, i):
    o, c = b.o, b.c
    if b.down(i) and o[i - 1] - c[i - 1] > 0.7 * b.atr[i] and c[i] > o[i] and o[i] > c[i - 1] and c[i] < o[i - 1]:
        return min(b.l[i], b.l[i - 1])


def tweezer(b, i):
    if b.down(i) and b.c[i - 1] < b.o[i - 1] and b.c[i] > b.o[i] and abs(b.l[i] - b.l[i - 1]) <= 0.1 * b.atr[i]:
        return min(b.l[i], b.l[i - 1])


def morning_star(b, i):
    o, c = b.o, b.c
    first = o[i - 2] - c[i - 2]
    if b.down(i - 2) and first > 0.7 * b.atr[i] and abs(c[i - 1] - o[i - 1]) < 0.3 * first and c[i] > o[i] \
            and c[i] > (o[i - 2] + c[i - 2]) / 2:
        return b.l[i - 2:i + 1].min()


def three_soldiers(b, i):
    o, c, a = b.o, b.c, b.atr[i]
    if all(c[j] - o[j] > 0.5 * a and b.h[j] - c[j] < 0.25 * (c[j] - o[j]) for j in (i - 2, i - 1, i)) \
            and c[i] > c[i - 1] > c[i - 2] and b.down(i - 2):
        return b.l[i - 2]


def marubozu(b, i):
    body, up, low, size = b.shape(i)
    if b.c[i] > b.o[i] and size > 1.5 * b.atr[i] and body > 0.9 * size:
        return (b.o[i] + b.c[i]) / 2


def support(b, i):
    floor = b.l[i - 50:i - 5].min()
    body, up, low, size = b.shape(i)
    if size > 0 and abs(b.l[i] - floor) <= 0.25 * b.atr[i] and b.c[i] > b.o[i] and b.c[i] > floor and low >= 0.4 * size:
        return min(b.l[i], floor)


# ---------------------------------------------------------------- figures chartistes (version achat)
def recent(pivots, i, count, span=80):
    """Les `count` derniers pivots déjà confirmés à la clôture i."""
    end = np.searchsorted(pivots, i - K, side="right")
    found = pivots[max(0, end - count):end]
    return found if len(found) == count and i - found[0] <= span else None


def crosses(b, i, level):
    return b.c[i] > level >= b.c[i - 1]


def double_bottom(b, i):
    p = recent(b.lows, i, 2)
    if p and 10 <= p[1] - p[0] <= 60 and i - p[1] <= 30 and abs(b.l[p[0]] - b.l[p[1]]) <= 0.5 * b.atr[i]:
        neck, floor = b.h[p[0]:p[1] + 1].max(), min(b.l[p[0]], b.l[p[1]])
        if neck - floor > 2 * b.atr[i] and crosses(b, i, neck) and b.l[p[1]:i + 1].min() >= floor:
            return floor


def triple_bottom(b, i):
    p = recent(b.lows, i, 3, 100)
    if p and i - p[2] <= 30 and np.ptp([b.l[x] for x in p]) <= 0.6 * b.atr[i] and p[2] - p[0] >= 15:
        neck, floor = b.h[p[0]:p[2] + 1].max(), min(b.l[x] for x in p)
        if neck - floor > 2 * b.atr[i] and crosses(b, i, neck) and b.l[p[2]:i + 1].min() >= floor:
            return floor


def head_shoulders(b, i):  # version achat : épaule-tête-épaule inversée
    p = recent(b.lows, i, 3, 100)
    if p and i - p[2] <= 30:
        left, head, right = (b.l[x] for x in p)
        a = b.atr[i]
        if head < min(left, right) - 0.5 * a and abs(left - right) <= a:
            neck = b.h[p[0]:p[2] + 1].max()
            if crosses(b, i, neck) and b.l[p[2]:i + 1].min() >= head:
                return right


def lines(b, i):
    """Deux derniers sommets et creux : (dernier sommet, dernier creux, pente sommets, pente creux) en ATR."""
    hp, lp = recent(b.highs, i, 2), recent(b.lows, i, 2)
    if not hp or not lp or i - max(hp[1], lp[1]) > 20:
        return None
    a = b.atr[i]
    return b.h[hp[1]], b.l[lp[1]], (b.h[hp[1]] - b.h[hp[0]]) / a, (b.l[lp[1]] - b.l[lp[0]]) / a


def ascending_triangle(b, i):
    f = lines(b, i)
    if f and abs(f[2]) <= 0.5 and f[3] > 0.5 and crosses(b, i, f[0]):
        return f[1]


def symmetric_triangle(b, i):
    f = lines(b, i)
    if f and f[2] < -0.5 and f[3] > 0.5 and crosses(b, i, f[0]):
        return f[1]


def falling_wedge(b, i):
    f = lines(b, i)
    if f and f[2] < -0.5 and f[3] < -0.5 and f[2] < f[3] - 0.5 and crosses(b, i, f[0]):
        return f[1]


def rectangle(b, i):
    f = lines(b, i)
    if f and abs(f[2]) <= 0.5 and abs(f[3]) <= 0.5 and f[0] - f[1] > 2 * b.atr[i] and crosses(b, i, f[0]):
        return f[1]


def flag(b, i):
    for length in range(5, 16):
        p = i - length
        pole = b.c[p] - b.c[p - 10]
        if pole <= 4 * b.atr[p]:
            continue
        top, floor = b.h[p:i].max(), b.l[p + 1:i].min()
        if floor > b.c[p] - 0.5 * pole and b.c[i - 1] < b.c[p] and crosses(b, i, top):
            return floor


PATTERNS = [  # (fonction, nom à l'achat, nom à la vente)
    (engulfing, "Englobante haussière", "Englobante baissière"),
    (hammer, "Marteau", "Étoile filante"),
    (inverted_hammer, "Marteau inversé", "Pendu"),
    (dragonfly, "Doji libellule", "Doji pierre tombale"),
    (doji, "Doji confirmé (achat)", "Doji confirmé (vente)"),
    (pin_bar, "Rejet par le bas (pin bar)", "Rejet par le haut (pin bar)"),
    (piercing, "Pénétrante", "Couverture en nuage noir"),
    (harami, "Harami haussier", "Harami baissier"),
    (tweezer, "Pince de creux", "Pince de sommet"),
    (morning_star, "Étoile du matin", "Étoile du soir"),
    (three_soldiers, "Trois soldats blancs", "Trois corbeaux noirs"),
    (marubozu, "Marubozu haussier", "Marubozu baissier"),
    (support, "Rebond sur support", "Rejet sur résistance"),
    (double_bottom, "Double creux", "Double sommet"),
    (triple_bottom, "Triple creux", "Triple sommet"),
    (head_shoulders, "ETE inversée", "Épaule-tête-épaule"),
    (ascending_triangle, "Triangle ascendant", "Triangle descendant"),
    (symmetric_triangle, "Triangle symétrique (haut)", "Triangle symétrique (bas)"),
    (falling_wedge, "Biseau descendant", "Biseau ascendant"),
    (rectangle, "Rectangle cassé en haut", "Rectangle cassé en bas"),
    (flag, "Drapeau haussier", "Drapeau baissier"),
]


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


def scan(df, spread):
    """{nom: [(date, net, écart au hasard)]}"""
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    prev = np.r_[c[0], c[:-1]]
    atr = pd.Series(np.maximum(h - l, np.maximum(abs(h - prev), abs(l - prev)))).rolling(14).mean().to_numpy()
    long_bars = Bars(o, h, l, c, atr)
    found = {}
    for g, bars in ((1, long_bars), (-1, long_bars.mirror())):
        for fn, buy, sell in PATTERNS:
            rows, free = [], 0
            for i in range(120, len(c) - 1):
                if i < free or not atr[i] > 0:
                    continue
                stop = fn(bars, i)
                if stop is None:
                    continue
                stop = g * stop - g * 0.1 * atr[i]  # retour aux vrais prix
                risk = (o[i + 1] - stop) * g
                if risk < max(3 * spread, 0.2 * atr[i]):
                    continue
                same = outcome(o, h, l, c, i + 1, g, risk, spread)
                other = outcome(o, h, l, c, i + 1, -g, risk, spread)
                if not same or not other:
                    continue
                rows.append((df.index[i + 1], same[0], (same[0] - other[0]) / 2))
                free = same[1]
            found[buy if g > 0 else sell] = rows
    return found


def clean(df):
    df = df[["Open", "High", "Low", "Close"]].dropna().astype(float)
    idx = pd.to_datetime(df.index, utc=True)
    df.index = idx
    return df[~df.index.duplicated()].sort_index()


def measure(rows, cut):
    df = pd.DataFrame(rows, columns=["d", "net", "gap"])
    a, b = df[df["d"] < cut], df[df["d"] >= cut]
    # erreur type de l'écart ; les trades d'un même jour (tous actifs) sont regroupés
    sums = (df["gap"] - df["gap"].mean()).groupby(df["d"].dt.date).sum()
    k = len(sums)
    err = float((sums ** 2).sum() * k / max(k - 1, 1)) ** 0.5 / len(df)
    z = df["gap"].mean() / err if err > 0 else 0.0
    ok = (len(df) >= 100 and z > 3.5 and min(len(a), len(b)) > 0
          and min(a["net"].mean(), b["net"].mean(), a["gap"].mean(), b["gap"].mean()) > 0)
    return {"n": len(df), "net": df["net"].mean(), "gap": df["gap"].mean(), "z": z,
            "a": a["net"].mean(), "b": b["net"].mean(), "ok": ok}


def row(r):
    return (f"| {r['tf']} · {r['name']} | {r['n']} | {r['net']:+.3f} | {r['gap']:+.3f} | {r['z']:+.1f} | "
            f"{r['a']:+.2f} / {r['b']:+.2f} |")


def main():
    frames, notes = {"H1": {}, "H4": {}, "D1": {}}, []
    for sym, cfg in e.ASSETS.items():
        h1, d1 = e.dl(cfg["ticker"], "730d", "1h"), e.dl(cfg["ticker"], "10y", "1d")
        if len(h1) < 1000 or len(d1) < 500:
            notes.append(f"{sym} : données insuffisantes")
            continue
        h1, d1 = clean(h1), clean(d1)
        now = pd.Timestamp.now(tz="UTC")
        h4 = h1.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        frames["H1"][sym] = h1[h1.index + pd.Timedelta(hours=1) <= now]
        frames["H4"][sym] = h4[h4.index + pd.Timedelta(hours=4) <= now]
        frames["D1"][sym] = d1[d1.index < now.normalize()]
    if not frames["H1"]:
        raise SystemExit("Données indisponibles")

    results, totals = [], []
    for tf, assets in frames.items():
        pooled = {}
        for sym, df in assets.items():
            print(f"{tf} {sym}...", flush=True)
            for name, rows in scan(df, SPREAD[sym]).items():
                pooled.setdefault(name, []).extend(rows)
        every = sorted(r for rows in pooled.values() for r in rows)
        if not every:
            continue
        cut = every[len(every) // 2][0]
        totals.append(dict(measure(every, cut), tf=tf, name="toutes les figures"))
        results += [dict(measure(rows, cut), tf=tf, name=name) for name, rows in pooled.items() if rows]

    head = ["| Figure | Trades | Après frais (R) | Écart au hasard | Force (≥ 3,5) | Net 1re / 2e moitié |",
            "|---|---|---|---|---|---|"]
    passed = [r for r in results if r["ok"]]
    enough = sorted((r for r in results if r["n"] >= 100), key=lambda r: r["z"], reverse=True)
    out = ["# Figures contre le hasard", "",
           f"**{len(passed)} figure(s) réussie(s) sur {len(results)} testées** "
           f"({len(results) - len(enough)} avec moins de 100 trades).", ""]
    if passed:
        out += ["## Réussies"] + head + [row(r) for r in passed] + [""]
    out += ["## Ensemble"] + head + [row(r) for r in totals] + [""]
    out += ["## Les 10 meilleures (pas forcément réussies)"] + head + [row(r) for r in enough[:10]] + [""]
    out += ["## Toutes"] + head + [row(r) for r in results] + [""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
