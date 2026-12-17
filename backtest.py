"""Balayage de liquidité du plus haut / plus bas de la veille (bougie journalière), retour dans la zone.

Règles fixées à l'avance, aucun réglage sur les résultats.
- Jour = 17 h à 17 h heure de New York (comme la bougie D1 de MT5). Niveaux : plus haut, plus bas et 50 % du jour précédent.
- Balayage : une bougie dépasse le plus haut de la veille (vente) ou le plus bas (achat). Retour : une bougie clôture de nouveau
  dans la zone, au plus 2 h après le début du dépassement. Entrée à cette clôture, uniquement si elle est encore du bon côté du 50 %.
- Stop : au-delà du point extrême du balayage. TP1 = 50 % de la veille, TP2 = côté opposé de la veille.
- Un trade à la fois par actif, sortie forcée à 17 h. Si stop et objectif sont touchés dans la même bougie, le stop compte.
- Spread déduit. Aucune écriture dans le dépôt.
Variantes de sortie : A tout au TP1, B tout au TP2, C moitié TP1 et moitié TP2 (stop inchangé), D comme C avec stop à l'entrée après TP1.
"""
import os

import numpy as np
import pandas as pd

import engine as e

NY = "America/New_York"
ASSETS = {
    "Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Platine": ("PL=F", 1.5),
    "Nasdaq": ("NQ=F", 2.0), "S&P 500": ("ES=F", 0.5), "Pétrole": ("CL=F", 0.03),
    "EURUSD": ("EURUSD=X", 0.00008), "GBPUSD": ("GBPUSD=X", 0.00012), "USDJPY": ("USDJPY=X", 0.012),
    "Bitcoin": ("BTC-USD", 30.0),
}
VARIANTS = {
    "A. Tout au TP1 (50 %)": "A",
    "B. Tout au TP2 (côté opposé)": "B",
    "C. Moitié TP1, moitié TP2": "C",
    "D. Comme C, stop à l'entrée après TP1": "D",
}


def prepare(df):
    df = df[["Open", "High", "Low", "Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df.iloc[:-1]  # la dernière bougie peut être incomplète


def trade_r(g, entry, stop, tp1, tp2, H, L, C, start, end, mode, cost):
    """R d'un trade ouvert à la bougie start-1, bougies start..end (incluses). Renvoie (R, indice de sortie)."""
    risk = (entry - stop) * g
    rr1, rr2 = (tp1 - entry) * g / risk, (tp2 - entry) * g / risk
    hit1, stop_now, got, left = False, stop, 0.0, 1.0
    for j in range(start, end + 1):
        lo, hi = (L[j], H[j]) if g > 0 else (H[j], L[j])  # lo = côté défavorable
        if (lo - stop_now) * g <= 0:
            if hit1:  # stop déplacé à l'entrée (D) ou stop initial (C)
                got += left * ((stop_now - entry) * g / risk)
            else:
                got += left * (-1.0)
            return got - cost / risk, j
        if mode == "A":
            if (hi - tp1) * g >= 0:
                return rr1 - cost / risk, j
        elif mode == "B":
            if (hi - tp2) * g >= 0:
                return rr2 - cost / risk, j
        else:
            if not hit1 and (hi - tp1) * g >= 0:
                hit1, got, left = True, 0.5 * rr1, 0.5
                if mode == "D":
                    stop_now = entry
            if hit1 and (hi - tp2) * g >= 0:
                return got + left * rr2 - cost / risk, j
    j = end
    got += left * ((C[j] - entry) * g / risk)
    return got - cost / risk, j


def run(df, spread, mode, wait_min, bar_min, min_bars):
    idx = df.index
    day = (idx.tz_convert(NY) + pd.Timedelta(hours=7)).date  # 17 h NY = début du jour suivant
    H, L, C = (df[c].to_numpy(float) for c in ("High", "Low", "Close"))
    wait = max(1, wait_min // bar_min)
    labels = pd.Series(range(len(df)), index=day)
    groups = [(d, g.to_numpy()) for d, g in labels.groupby(level=0)]
    trades = []
    for n in range(1, len(groups)):
        pd_idx, cur = groups[n - 1][1], groups[n][1]
        if len(pd_idx) < min_bars or len(cur) < 4:
            continue
        # le jour précédent doit se terminer juste avant le jour courant
        if (idx[cur[0]] - idx[pd_idx[-1]]) > pd.Timedelta(days=4):
            continue
        pdh, pdl = H[pd_idx].max(), L[pd_idx].min()
        mid = (pdh + pdl) / 2
        if pdh - pdl < 6 * spread:
            continue
        k, hi_ep, lo_ep = 0, None, None
        while k < len(cur):
            i = cur[k]
            if H[i] > pdh and hi_ep is None:
                hi_ep = {"start": k, "ext": H[i], "dead": False}
            if L[i] < pdl and lo_ep is None:
                lo_ep = {"start": k, "ext": L[i], "dead": False}
            for ep, g in ((hi_ep, -1), (lo_ep, 1)):
                if ep is None:
                    continue
                ep["ext"] = max(ep["ext"], H[i]) if g < 0 else min(ep["ext"], L[i])
            entry_side = None
            if hi_ep is not None:
                if C[i] < pdh:
                    if not hi_ep["dead"] and k - hi_ep["start"] <= wait and C[i] > mid:
                        entry_side = (-1, hi_ep["ext"], mid, pdl)
                    hi_ep = None
                elif k - hi_ep["start"] >= wait:
                    hi_ep["dead"] = True
            if entry_side is None and lo_ep is not None:
                if C[i] > pdl:
                    if not lo_ep["dead"] and k - lo_ep["start"] <= wait and C[i] < mid:
                        entry_side = (1, lo_ep["ext"], mid, pdh)
                    lo_ep = None
                elif k - lo_ep["start"] >= wait:
                    lo_ep["dead"] = True
            if entry_side and k + 1 < len(cur):
                g, stop, tp1, tp2 = entry_side
                entry = C[i]
                if (entry - stop) * g >= 3 * spread and (tp1 - entry) * g > 0:
                    r, jx = trade_r(g, entry, stop, tp1, tp2, H, L, C, cur[k + 1], cur[-1], mode, spread)
                    trades.append((idx[i], r, g))
                    k = int(np.searchsorted(cur, jx)) + 1
                    hi_ep = lo_ep = None
                    continue
            k += 1
    return trades


def fmt(rs):
    return "-" if not rs else f"{pd.Series(rs).mean():+.2f}"


def line(label, trades, cut=None):
    rs = [t[1] for t in trades]
    if not rs:
        return f"| {label} | 0 | - | - | - | - |"
    s = pd.Series(rs)
    margin = f" (±{2 * s.std() / len(s) ** 0.5:.2f})" if len(s) > 1 else ""
    halves = ("- | -" if cut is None else
              f"{fmt([t[1] for t in trades if t[0] < cut])} | {fmt([t[1] for t in trades if t[0] >= cut])}")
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
        for var, mode in VARIANTS.items():
            res["H1"].setdefault(var, {})[name] = run(h1, spread, mode, 120, 60, 12)
            res["M15"].setdefault(var, {})[name] = run(m15, spread, mode, 120, 15, 48)
    start = min(h1.index[0] for h1, _, _ in data.values())
    end = max(h1.index[-1] for h1, _, _ in data.values())
    cut = start + (end - start) / 2
    flat = lambda d: [t for v in d.values() for t in v]
    out = ["# Balayage du plus haut / plus bas de la veille", "",
           "Une piste n'est intéressante que si elle est positive dans **les deux moitiés** de la période "
           "et sur la **majorité des actifs**. Résultats après spread.", ""]
    out += ["## 1. M15, 60 jours, 10 actifs (ton idée telle quelle)", ""] + HEAD
    out += [line(v, flat(res["M15"][v])) for v in VARIANTS] + [""]
    out += ["## 2. H1, 2 ans, 10 actifs (même règle, plus de trades)", ""] + HEAD
    out += [line(v, flat(res["H1"][v]), cut) for v in VARIANTS] + [""]
    c = list(VARIANTS)[2]
    out += ["## 3. Ventes et achats (variante C)", "", "| Sens | Période | Trades | Par trade |", "|---|---|---|---|"]
    for lab, g in (("Ventes", -1), ("Achats", 1)):
        for per in ("M15", "H1"):
            rs = [t[1] for t in flat(res[per][c]) if t[2] == g]
            out.append(f"| {lab} | {per} | {len(rs)} | {fmt(rs)} |")
    out += ["", "## 4. Par actif (H1, variantes A, B et C)", "",
            "| Actif | A : trades | A : par trade | B : par trade | C : par trade |", "|---|---|---|---|---|"]
    ka, kb, kc = list(VARIANTS)[:3]
    for name in data:
        a = res["H1"][ka].get(name, [])
        out.append(f"| {name} | {len(a)} | {fmt([t[1] for t in a])} | "
                   f"{fmt([t[1] for t in res['H1'][kb].get(name, [])])} | "
                   f"{fmt([t[1] for t in res['H1'][kc].get(name, [])])} |")
    out += ["", "## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
