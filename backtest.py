"""Test de la structure de marché seule : BOS (continuation) et CHoCH (retournement).

Règles fixées à l'avance, aucun réglage sur les résultats. Pas d'OTE, de FVG ni d'order block.
Signal = clôture d'une bougie qui casse le dernier sommet (ou creux) confirmé, avec la même détection que le terminal.
Entrée à cette clôture, stop à l'origine du mouvement (creux ou sommet qui a produit la cassure), objectif en R.
Un seul trade à la fois par actif. Sortie forcée après un nombre maximum de bougies. Spread déduit à chaque trade.
Si stop et objectif sont touchés dans la même bougie, le stop compte. Aucune écriture dans le dépôt.
"""
import os

import numpy as np
import pandas as pd

import engine as e

ASSETS = {
    "Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Platine": ("PL=F", 1.5),
    "Nasdaq": ("NQ=F", 2.0), "S&P 500": ("ES=F", 0.5), "Pétrole": ("CL=F", 0.03),
    "EURUSD": ("EURUSD=X", 0.00008), "GBPUSD": ("GBPUSD=X", 0.00012), "USDJPY": ("USDJPY=X", 0.012),
    "Bitcoin": ("BTC-USD", 30.0),
}
# nom : (types acceptés, objectif en R)
VARIANTS = {
    "A. CHoCH seul, TP 2 R": ({"CHoCH"}, 2.0),
    "B. BOS seul, TP 2 R": ({"BOS"}, 2.0),
    "C. BOS et CHoCH, TP 2 R": ({"BOS", "CHoCH"}, 2.0),
    "D. CHoCH seul, TP 1 R": ({"CHoCH"}, 1.0),
    "E. BOS seul, TP 1 R": ({"BOS"}, 1.0),
}
MAX_BARS = {"H1": 48, "M15": 96}


def prepare(df):
    df = df[["Open", "High", "Low", "Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df.iloc[:-1]  # la dernière bougie peut être incomplète


def run(df, spread, rule, max_bars, k=2):
    kinds, mult = rule
    _, events, _, _ = e.detect_structure(df, k)
    H = df["High"].to_numpy(float)
    L = df["Low"].to_numpy(float)
    C = df["Close"].to_numpy(float)
    times = df.index
    trades, busy_until = [], -1
    for ev in sorted(events, key=lambda x: x["i"]):
        i = ev["i"]
        if ev["kind"] not in kinds or i <= busy_until or i + 1 >= len(df):
            continue
        g = 1 if ev["dir"] == "BULLISH" else -1
        entry = C[i]
        stop = L[ev["origin_i"]] if g > 0 else H[ev["origin_i"]]
        risk = (entry - stop) * g
        if risk < 3 * spread:
            continue
        target = entry + g * mult * risk
        exit_price, last = None, min(i + max_bars, len(df) - 1)
        for j in range(i + 1, last + 1):
            if ((L[j] if g > 0 else H[j]) - stop) * g <= 0:
                exit_price, last = stop, j
                break
            if ((H[j] if g > 0 else L[j]) - target) * g >= 0:
                exit_price, last = target, j
                break
        if exit_price is None:
            exit_price = C[last]
        busy_until = last
        trades.append((times[i], (exit_price - entry) * g / risk - spread / risk))
    return trades


def fmt(rs):
    return "-" if not rs else f"{pd.Series(rs).mean():+.2f}"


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
    res = {"H1": {}, "M15": {}}
    for name, (h1, m15, spread) in data.items():
        print(f"Test {name}...", flush=True)
        for var, rule in VARIANTS.items():
            res["H1"].setdefault(var, {})[name] = run(h1, spread, rule, MAX_BARS["H1"])
            res["M15"].setdefault(var, {})[name] = run(m15, spread, rule, MAX_BARS["M15"])
    start = min(h1.index[0] for h1, _, _ in data.values())
    end = max(h1.index[-1] for h1, _, _ in data.values())
    cut = start + (end - start) / 2
    flat = lambda d: [t for v in d.values() for t in v]
    out = ["# Structure seule : BOS et CHoCH", "",
           "Une piste n'est intéressante que si elle est positive dans **les deux moitiés** de la période "
           "et sur la **majorité des actifs**. Résultats après spread.", ""]
    out += ["## 1. H1, 2 ans, 10 actifs", ""] + HEAD + [line(v, flat(res["H1"][v]), cut) for v in VARIANTS] + [""]
    out += ["## 2. M15, 60 jours, 10 actifs", ""] + HEAD + [line(v, flat(res["M15"][v])) for v in VARIANTS] + [""]
    out += ["## 3. Par actif (H1, variantes A, B et C)", "",
            "| Actif | A : trades | A : par trade | B : trades | B : par trade | C : trades | C : par trade |",
            "|---|---|---|---|---|---|---|"]
    keys = list(VARIANTS)[:3]
    for name in data:
        cells = []
        for v in keys:
            t = res["H1"][v].get(name, [])
            cells += [str(len(t)), fmt([r for _, r in t])]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out += ["", "## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
