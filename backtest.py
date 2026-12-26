"""Cassure de la session asiatique contre le hasard. Aucune écriture dans le dépôt.

Règles d'origine, inchangées (heure de Londres, bougies H1) :
- Zone asiatique : plus haut et plus bas de 0 h à 7 h.
- Première clôture hors de la zone entre 7 h et 12 h : on suit. SL au milieu de la zone, TP à 2 R, sortie à 20 h.

Contrôle au hasard : même jour, même heure d'entrée, même distance de stop et d'objectif, mêmes frais, mais sens
tiré à pile ou face. Son résultat moyen est la moyenne exacte de l'achat et de la vente, donc sans tirage réel.
Critère fixé avant le résultat : cassure positive après frais ET écart avec le hasard positif sur les deux moitiés
et supérieur à 2 fois sa marge d'erreur.
Seul changement : spread de l'or porté à 0,46 $ (relevé sur MT5), contre 0,30 $ au premier test.
"""
import os

import pandas as pd

import engine as e

SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
RULES = ("A, cassure",)


def signal(high, low, close):
    """Sens de la cassure : 1, -1 ou 0."""
    return 1 if close > high else -1 if close < low else 0


def outcome(rest, entry, g, risk, spread):
    sl, tp = entry - g * risk, entry + g * 2 * risk
    for h, l in zip(rest["High"], rest["Low"]):
        if ((l if g > 0 else h) - sl) * g <= 0:
            return -1.0 - spread / risk
        if ((h if g > 0 else l) - tp) * g >= 0:
            return 2.0 - spread / risk
    return (rest["Close"].iloc[-1] - entry) * g / risk - spread / risk


def day_trade(day, spread):
    """(résultat de la cassure, résultat moyen au hasard) en R, ou None."""
    asia = day[day.index.hour < 7]
    if len(asia) < 5:
        return None
    high, low = asia["High"].max(), asia["Low"].min()
    session = day[(day.index.hour >= 7) & (day.index.hour < 20)]
    for i in range(len(session)):
        if session.index[i].hour >= 12:
            return None
        entry = session["Close"].iloc[i]
        g = signal(high, low, entry)
        if not g:
            continue
        risk = (entry - (high + low) / 2) * g
        rest = session.iloc[i + 1:]
        if risk < 3 * spread or rest.empty:
            return None
        same = outcome(rest, entry, g, risk, spread)
        opposite = outcome(rest, entry, -g, risk, spread)
        return float(same), float((same + opposite) / 2)
    return None


def margin(df, column):
    """2 erreurs types ; les actifs d'un même jour sont regroupés car ils bougent ensemble."""
    sums = (df[column] - df[column].mean()).groupby(df["date"]).sum()
    k = len(sums)
    return 2 * float((sums ** 2).sum() * k / max(k - 1, 1)) ** 0.5 / len(df)


def row(name, df):
    half = sorted(df["date"])[len(df) // 2]
    a, b = df[df["date"] < half], df[df["date"] >= half]
    return (f"| {name} | {len(df)} | {df['net'].mean():+.3f} | {df['random'].mean():+.3f} | "
            f"{df['gap'].mean():+.3f} (±{margin(df, 'gap'):.3f}) | {a['gap'].mean():+.3f} | {b['gap'].mean():+.3f} |")


def main():
    rows, notes = [], []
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
            if date < today:
                r = day_trade(day, SPREAD[sym])
                if r is not None:
                    rows.append((date, sym, r[0], r[1], r[0] - r[1]))
    if len(rows) < 50:
        raise SystemExit("Trop peu de trades : données indisponibles ?\n" + "\n".join(notes))

    df = pd.DataFrame(rows, columns=["date", "sym", "net", "random", "gap"])
    half = sorted(df["date"])[len(df) // 2]
    a, b = df[df["date"] < half], df[df["date"] >= half]
    ok = (df["net"].mean() > 0 and a["gap"].mean() > 0 and b["gap"].mean() > 0
          and df["gap"].mean() > margin(df, "gap"))
    out = ["# Cassure asiatique contre le hasard", "",
           f"**Verdict : {'PASSE' if ok else 'échoue'}**", "",
           "R par trade, après frais. Écart = cassure moins hasard.", "",
           "| Actif | Trades | Cassure | Hasard | Écart (marge) | 1re moitié | 2e moitié |",
           "|---|---|---|---|---|---|---|", row("**Tous**", df)]
    out += [row(s, x) for s, x in df.groupby("sym")]
    out += ["", "Le verdict porte sur la ligne « Tous » : ne pas choisir après coup le meilleur actif.", ""]
    text = "\n".join(out + [f"- {n}" for n in notes])
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
