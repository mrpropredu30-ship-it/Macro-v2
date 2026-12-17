"""Solidité de la piste « suivre le gap d'ouverture » sur les indices (10 ans, bougies journalières).

Règle de base (fixée avant ce test) : si l'ouverture s'écarte de la clôture de la veille de plus de 1,5 écart-type
(écart-type des gaps sur 60 jours), on entre à l'ouverture dans le sens du gap et on sort à la clôture. Coût : 2 points de base.
Ici on ne cherche pas un meilleur réglage : on regarde si l'effet tient indice par indice, année par année, avec des seuils
voisins et avec des coûts plus durs. Résultats en points de base (1 pb = 0,01 %) par trade. Aucune écriture dans le dépôt.
"""
import os

import numpy as np
import pandas as pd

import engine as e

INDICES = {"S&P 500": "^GSPC", "Nasdaq": "^IXIC", "DAX": "^GDAXI", "CAC 40": "^FCHI", "FTSE 100": "^FTSE", "Nikkei": "^N225"}


def load(ticker):
    df = e.dl(ticker, "10y", "1d")[["Open", "High", "Low", "Close"]].dropna().astype(float)
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_localize(None) if idx.tz is not None else idx
    return df[~df.index.duplicated()]


def gap_trades(df, thr=1.5, cost=2.0, side_filter=0):
    """Série indexée par date : rendement net en pb d'un trade dans le sens du gap."""
    gap = df["Open"] / df["Close"].shift(1) - 1
    z = gap / gap.rolling(60).std().shift(1)
    r = (df["Close"] / df["Open"] - 1) * 1e4
    sel = z.abs() > thr
    if side_filter:
        sel &= np.sign(z) == side_filter
    d = pd.DataFrame({"z": z, "r": r}).loc[sel].dropna()
    return np.sign(d["z"]) * d["r"] - cost


def cell(s):
    if len(s) < 2:
        return f"{len(s)} | - | -"
    return f"{len(s)} | {s.mean():+.1f} (±{2 * s.std() / len(s) ** 0.5:.1f}) | {100 * (s > 0).mean():.0f} %"


def main():
    ix, notes = {}, []
    for name, ticker in INDICES.items():
        try:
            df = load(ticker)
            if len(df) < 1000:
                raise ValueError(f"{len(df)} bougies")
            ix[name] = df
        except Exception as exc:
            notes.append(f"{name} : indisponible ({exc})")
    if not ix:
        raise SystemExit("Aucune donnée disponible")
    pooled = lambda **kw: pd.concat([gap_trades(d, **kw) for d in ix.values()]).sort_index()
    base = pooled()
    out = ["# Solidité : suivre le gap d'ouverture", "",
           "Une piste solide reste positive presque partout : chaque indice, la plupart des années, avec des seuils voisins "
           "et des coûts plus durs.", ""]

    out += ["## 1. Indice par indice (règle de base)", "", "| Indice | Trades | Par trade (pb) | Gagnants |", "|---|---|---|---|"]
    for name, d in ix.items():
        out.append(f"| {name} | {cell(gap_trades(d))} |")
    out.append("")

    years = sorted(set(base.index.year))
    out += ["## 2. Année par année (tous indices)", "", "| Année | Trades | Par trade (pb) | Gagnants |", "|---|---|---|---|"]
    pos = 0
    for y in years:
        s = base[base.index.year == y]
        pos += s.mean() > 0 if len(s) else 0
        out.append(f"| {y} | {cell(s)} |")
    out += [f"| **Années positives** | {pos} sur {len(years)} | | |", ""]

    out += ["## 3. Seuils voisins (tous indices)", "", "| Seuil du gap | Trades | Par trade (pb) | Gagnants |", "|---|---|---|---|"]
    for thr in (1.0, 1.5, 2.0, 2.5):
        out.append(f"| plus de {thr} écart-type | {cell(pooled(thr=thr))} |")
    out.append("")

    out += ["## 4. Coûts plus durs (tous indices, seuil 1,5)", "", "| Coût aller-retour | Trades | Par trade (pb) | Gagnants |", "|---|---|---|---|"]
    for c in (2, 5, 10, 15):
        out.append(f"| {c} pb | {cell(pooled(cost=float(c)))} |")
    out.append("")

    out += ["## 5. Gaps haussiers et baissiers (tous indices)", "", "| Sens du gap | Trades | Par trade (pb) | Gagnants |", "|---|---|---|---|"]
    out += [f"| Haussier (on achète) | {cell(pooled(side_filter=1))} |", f"| Baissier (on vend) | {cell(pooled(side_filter=-1))} |", ""]

    cut = base.index[len(base) // 2]
    out += ["## 6. Deux moitiés de la période", "", "| Période | Trades | Par trade (pb) | Gagnants |", "|---|---|---|---|",
            f"| 1re moitié | {cell(base[base.index < cut])} |", f"| 2e moitié | {cell(base[base.index >= cut])} |", ""]

    out += ["## Données utilisées", ""] + [f"- {n} : depuis le {d.index[0]:%d/%m/%Y}" for n, d in ix.items()] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
