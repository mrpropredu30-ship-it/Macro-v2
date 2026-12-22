"""Plus haut et plus bas de la session asiatique : cassure ou balayage. Aucune écriture dans le dépôt.

Règles fixées avant de voir le résultat, sans aucun réglage (heure de Londres, bougies H1) :
- Zone asiatique : plus haut et plus bas de 0 h à 7 h.
- Entrées seulement entre 7 h et 12 h, à la clôture d'une bougie. Un trade par jour, par actif et par règle.
- A, cassure : la bougie clôture hors de la zone, on suit. SL au milieu de la zone.
- B, balayage : la bougie dépasse un bord puis clôture dans la zone, on part à l'opposé. SL à l'extrême de la bougie.
- TP à 2 R. Sinon sortie à la clôture à 20 h. SL prioritaire si SL et TP sont dans la même bougie.
Spread déduit, glissement non compté.
"""
import os

import pandas as pd

import engine as e

SPREAD = {"XAUUSD": 0.30, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
RULES = ("A, cassure", "B, balayage")


def signal(rule, bar, high, low):
    """(sens, SL) si la bougie donne une entrée, sinon None."""
    h, l, c = bar["High"], bar["Low"], bar["Close"]
    if rule == RULES[0]:
        if c > high:
            return 1, (high + low) / 2
        if c < low:
            return -1, (high + low) / 2
        return None
    above, below = h > high, l < low
    if above == below or not low <= c <= high:  # les deux bords touchés : sens ambigu
        return None
    return (-1, h) if above else (1, l)


def day_trade(rule, day, spread):
    """Résultat net en R du jour, ou None."""
    asia = day[day.index.hour < 7]
    if len(asia) < 5:
        return None
    high, low = asia["High"].max(), asia["Low"].min()
    session = day[(day.index.hour >= 7) & (day.index.hour < 20)]
    for i in range(len(session)):
        bar = session.iloc[i]
        if session.index[i].hour >= 12:
            return None
        found = signal(rule, bar, high, low)
        if not found:
            continue
        g, sl = found
        entry = bar["Close"]
        risk = (entry - sl) * g
        rest = session.iloc[i + 1:]
        if risk < 3 * spread or rest.empty:
            return None
        tp = entry + g * 2 * risk
        for h, l in zip(rest["High"], rest["Low"]):
            if ((l if g > 0 else h) - sl) * g <= 0:
                return -1.0 - spread / risk
            if ((h if g > 0 else l) - tp) * g >= 0:
                return 2.0 - spread / risk
        return (rest["Close"].iloc[-1] - entry) * g / risk - spread / risk
    return None


def main():
    results, notes = {r: [] for r in RULES}, []
    for sym, cfg in e.ASSETS.items():
        print(f"Test {sym}...", flush=True)
        h1 = e.dl(cfg["ticker"], "730d", "1h")
        if len(h1) < 1000:
            notes.append(f"{sym} : données insuffisantes ({len(h1)} H1)")
            continue
        h1.index = pd.to_datetime(h1.index, utc=True).tz_convert("Europe/London")
        notes.append(f"{sym} : H1 depuis le {h1.index[0]:%d/%m/%Y}")
        today = pd.Timestamp.now(tz="Europe/London").date()
        for date, day in h1.groupby(h1.index.date):
            if date >= today:
                continue
            for rule in RULES:
                r = day_trade(rule, day, SPREAD[sym])
                if r is not None:
                    results[rule].append((date, sym, float(r)))
    if not any(results.values()):
        raise SystemExit("Aucun trade : données indisponibles ?\n" + "\n".join(notes))

    out = ["# Session asiatique : cassure ou balayage", "",
           "Une règle « passe » si elle est positive au total, sur les deux moitiés et sur au moins 4 actifs.", "",
           "| Règle | Trades | Gagnants | Par trade (marge) | 1re moitié | 2e moitié | Actifs positifs | Verdict |",
           "|---|---|---|---|---|---|---|---|"]
    detail = ["## Par actif", "", "| Règle et actif | Trades | Par trade |", "|---|---|---|"]
    for rule, rows in results.items():
        rows.sort()
        rs = pd.Series([r for _, _, r in rows], dtype=float)
        if len(rs) < 4:
            out.append(f"| {rule} | {len(rs)} | - | - | - | - | - | trop peu de trades |")
            continue
        half = len(rs) // 2
        m1, m2 = rs[:half].mean(), rs[half:].mean()
        syms = sorted({s for _, s, _ in rows})
        by_sym = {s: [r for _, x, r in rows if x == s] for s in syms}
        positive = sum(sum(v) > 0 for v in by_sym.values())
        ok = rs.mean() > 0 and m1 > 0 and m2 > 0 and positive >= 4
        out.append(f"| {rule} | {len(rs)} | {100 * (rs > 0).mean():.0f} % | {rs.mean():+.2f} R "
                   f"(±{2 * rs.std() / len(rs) ** 0.5:.2f}) | {m1:+.2f} | {m2:+.2f} | {positive}/{len(syms)} | "
                   f"{'passe' if ok else 'échoue'} |")
        detail += [f"| {rule} · {s} | {len(v)} | {sum(v) / len(v):+.2f} R |" for s, v in by_sym.items()]
    text = "\n".join(out + [""] + detail + ["", "## Données utilisées", ""] + [f"- {n}" for n in notes])
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
