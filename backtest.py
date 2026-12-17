"""Contrôle de solidité de la tendance journalière (momentum 12 mois, moyennes, cassure).

Mêmes règles que le test précédent. Ici on ne cherche pas de meilleur réglage : on regarde si le résultat tient
année par année, combien il perd au pire, s'il résiste à des réglages voisins et à des coûts plus élevés.
Les rendements sont mis à l'échelle d'un risque de 10 % par an sur toute la période (comparaison simple).
Aucune information future. Aucune écriture dans le dépôt.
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


def positions(c, kind, lookback=252):
    if kind == "A":
        return np.sign(c.rolling(50).mean() - c.rolling(200).mean())
    if kind == "C":
        return np.sign(c - c.shift(lookback))
    hi, lo = c.rolling(55).max().shift(1), c.rolling(55).min().shift(1)
    ex_hi, ex_lo = c.rolling(20).max().shift(1), c.rolling(20).min().shift(1)
    pos, p = [], 0.0
    for i in range(len(c)):
        v = c.iloc[i]
        if p <= 0 and v > hi.iloc[i]:
            p = 1.0
        elif p >= 0 and v < lo.iloc[i]:
            p = -1.0
        elif p > 0 and v < ex_lo.iloc[i]:
            p = 0.0
        elif p < 0 and v > ex_hi.iloc[i]:
            p = 0.0
        pos.append(p)
    return pd.Series(pos, index=c.index)


def asset_returns(df, spread, kind, lookback=252, cost_mult=1.0, side=0):
    """Rendement journalier d'un actif (1 % de risque par jour). side : 0 tout, 1 achats seuls, -1 ventes seules."""
    c = df["Close"].astype(float)
    ret = c.pct_change()
    vol = ret.rolling(20).std().shift(1)
    pos = positions(c, kind, lookback).shift(1).fillna(0)
    if side:
        pos = pos.where(pos == side, 0.0)
    gross = pos * ret / vol * 0.01
    cost = pos.diff().abs().fillna(0) / 2 * spread * cost_mult / c.shift(1) / vol * 0.01
    return (gross - cost).dropna()


def portfolio(daily, kind, **kw):
    cols = {n: asset_returns(df, ASSETS[n][1], kind, **kw) for n, df in daily.items()}
    return pd.concat(cols, axis=1).mean(axis=1, skipna=True).dropna(), cols


def scale(p):
    return p * (0.10 / 252 ** 0.5) / p.std()  # risque de 10 % par an sur toute la période


def sharpe(s):
    return float("nan") if len(s) < 50 or s.std() == 0 else s.mean() / s.std() * 252 ** 0.5


def drawdown(p):
    cum = p.cumsum()
    dd = cum - cum.cummax()
    under = (dd < -1e-12).astype(int)
    run = under.groupby((under == 0).cumsum()).cumsum()
    return dd.min(), int(run.max())


def main():
    daily, notes = {}, []
    for name, (ticker, _) in ASSETS.items():
        try:
            dd = e.dl(ticker, "10y", "1d")[["Open", "High", "Low", "Close"]].dropna()
            dd.index = pd.to_datetime(dd.index, utc=True)
        except Exception as exc:
            notes.append(f"{name} : données indisponibles ({exc})")
            continue
        if len(dd) < 800:
            notes.append(f"{name} : trop peu de bougies ({len(dd)})")
            continue
        daily[name] = dd
        notes.append(f"{name} : depuis le {dd.index[0]:%d/%m/%Y}")
    if not daily:
        raise SystemExit("Aucune donnée disponible")
    base = {k: portfolio(daily, k)[0] for k in "ABC"}
    base["M"] = pd.concat(base, axis=1).mean(axis=1).dropna()
    names = {"A": "A. Moyennes 50 / 200", "B": "B. Cassure 55 jours", "C": "C. Momentum 12 mois", "M": "Mélange A + B + C"}
    scaled = {k: scale(v) for k, v in base.items()}
    out = ["# Solidité de la tendance journalière", "",
           "Rendements ramenés à un risque de 10 % par an. Un bon résultat : positif presque chaque année, "
           "pertes au pire supportables, et stable quand on change un peu les réglages.", ""]

    years = sorted(set(scaled["C"].index.year))
    out += ["## 1. Année par année (rendement en % sur l'année)", "",
            "| Année | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
    for y in years:
        out.append(f"| {y} | " + " | ".join(f"{100 * scaled[k][scaled[k].index.year == y].sum():+.1f}" for k in names) + " |")
    pos_years = {k: sum(1 for y in years if scaled[k][scaled[k].index.year == y].sum() > 0) for k in names}
    out.append("| **Années positives** | " + " | ".join(f"{pos_years[k]} sur {len(years)}" for k in names) + " |")
    out.append("")

    out += ["## 2. Pire perte et pire période sans nouveau sommet", "",
            "| Variante | Sharpe | Pire perte | Plus longue période sous l'eau |", "|---|---|---|---|"]
    for k, label in names.items():
        worst, days = drawdown(scaled[k])
        out.append(f"| {label} | {sharpe(scaled[k]):+.2f} | {100 * worst:.0f} % | {days / 21:.0f} mois |")
    out.append("")

    out += ["## 3. Réglages voisins (momentum, Sharpe)", "", "| Fenêtre | Sharpe | 1re moitié | 2e moitié |", "|---|---|---|---|"]
    for lb in (126, 189, 252, 378):
        p = portfolio(daily, "C", lookback=lb)[0]
        cut = p.index[len(p) // 2]
        out.append(f"| {lb} jours | {sharpe(p):+.2f} | {sharpe(p[p.index < cut]):+.2f} | {sharpe(p[p.index >= cut]):+.2f} |")
    out.append("")

    out += ["## 4. Coûts plus élevés (momentum)", "", "| Spread | Sharpe |", "|---|---|"]
    for m in (1, 3, 5):
        out.append(f"| ×{m} | {sharpe(portfolio(daily, 'C', cost_mult=m)[0]):+.2f} |")
    out.append("")

    out += ["## 5. Achats seuls et ventes seules (momentum)", "", "| Sens | Sharpe |", "|---|---|"]
    for lab, s in (("Achats seuls", 1), ("Ventes seules", -1)):
        out.append(f"| {lab} | {sharpe(portfolio(daily, 'C', side=s)[0]):+.2f} |")
    out.append("")

    _, per = portfolio(daily, "C")
    out += ["## 6. Par actif (momentum)", "", "| Actif | Sharpe | Années positives |", "|---|---|---|"]
    for n, s in per.items():
        ys = sorted(set(s.index.year))
        pos = sum(1 for y in ys if s[s.index.year == y].sum() > 0)
        out.append(f"| {n} | {sharpe(s):+.2f} | {pos} sur {len(ys)} |")
    out += ["", "## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
