"""Combinaison des filtres à 50 % et plus (or, ventes, M15, EMA 50/200), puis quelques modifications.

L'or en M15 a servi à choisir ces filtres : seuls les autres tableaux peuvent les confirmer.
Utilise les règles d'entrée de or_demo.py. Aucune écriture dans le dépôt.
"""
import os

import pandas as pd

import engine as e
import or_demo as d

ASSETS = {"Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Platine": ("PL=F", 1.5)}
# nom : (TP en R, filtre EMA, ventes seules, heures 9h-22h de Paris)
VARIANTS = {
    "A. Ventes, TP 2 R": (2, False, True, False),
    "B. Ventes, EMA, TP 2 R": (2, True, True, False),
    "C. Ventes, TP 3 R": (3, False, True, False),
    "D. Ventes, EMA, TP 3 R": (3, True, True, False),
    "E. Ventes, TP 4 R": (4, False, True, False),
    "F. Ventes, EMA, TP 4 R": (4, True, True, False),
    "G. Ventes, TP 2 R, 9h-22h": (2, False, True, True),
    "H. Témoin : achats et ventes, TP 2 R": (2, False, False, False),
}


def context(high_tf, hours):
    """Tendance de chaque bougie, disponible seulement après sa clôture."""
    times, rows = d.trend_context(high_tf)
    times = times + pd.Timedelta(hours=hours - 1)
    ema50 = high_tf["Close"].ewm(span=50, adjust=False).mean()
    ema200 = high_tf["Close"].ewm(span=200, adjust=False).mean()
    down = (ema50 < ema200).iloc[210:].tolist()
    return times, rows, down


def run(entry_tf, ctx, spread, rules):
    target, ema, sells, hours = rules
    times, rows, down = ctx
    kept = []
    for row, is_down in zip(rows, down):
        if row and sells and row[0] > 0:
            row = None
        if row and ema and (row[0] < 0) != is_down:
            row = None
        kept.append(row)
    d.TARGET, d.SPREAD = target, spread
    found, _ = d.replay(entry_tf, (times, kept))
    out = []
    for t in found:
        if hours and not 9 <= pd.Timestamp(t["time"]).tz_convert(d.PARIS).hour < 22:
            continue
        d.settle(t, entry_tf)
        if "r" in t:
            out.append(t["r"])
    return out


def line(label, rs):
    if not rs:
        return f"| {label} | 0 | - | - |"
    s = pd.Series(rs)
    margin = f" (±{2 * s.std() / len(s) ** 0.5:.2f})" if len(s) > 1 else ""
    return f"| {label} | {len(s)} | {100 * (s > 0).mean():.0f} % | {s.mean():+.2f} R{margin} |"


def prepare(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def main():
    sets = {"1. Or M15, 60 jours (a servi à choisir)": {},
            "2. Or H1, 2 ans (déjà vu en partie)": {},
            "3. Argent + platine M15 (jamais testé)": {},
            "4. Argent + platine H1, 2 ans (jamais testé)": {}}
    names = list(sets)
    notes = []
    for asset, (ticker, spread) in ASSETS.items():
        print(f"Test {asset}...", flush=True)
        h1 = prepare(e.dl(ticker, "730d", "1h"))
        m15 = prepare(e.dl(ticker, "60d", "15m"))
        if len(h1) < 1500 or len(m15) < 500:
            notes.append(f"{asset} : données insuffisantes ({len(h1)} H1, {len(m15)} M15)")
            continue
        notes.append(f"{asset} : M15 depuis le {m15.index[0]:%d/%m/%Y}, H1 depuis le {h1.index[0]:%d/%m/%Y}")
        fast, slow = context(h1, 1), context(e.resample_ohlc(h1, "4h"), 4)
        short, long = (names[0], names[1]) if asset == "Or" else (names[2], names[3])
        for name, rules in VARIANTS.items():
            sets[short].setdefault(name, []).extend(run(m15, fast, spread, rules))
            sets[long].setdefault(name, []).extend(run(h1, slow, spread, rules))
    if not any(any(v.values()) for v in sets.values()):
        raise SystemExit("Aucun trade : données indisponibles ?\n" + "\n".join(notes))
    out = ["# Combinaison des meilleurs filtres", "",
           "Une modification n'est à garder que si elle reste positive dans les tableaux 3 et 4.", ""]
    for title, results in sets.items():
        out += [f"## {title}", "", "| Variante | Trades | Gagnants | Par trade |", "|---|---|---|---|"]
        out += [line(k, results.get(k, [])) for k in VARIANTS] + [""]
    out += ["## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
