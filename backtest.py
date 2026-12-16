"""Stop plus large : stop x1, x1,5 et x2 sur les mêmes règles d'entrée (or_demo.py).

Le stop est éloigné de l'entrée ; le TP est soit à 2 R du nouveau stop, soit au même prix qu'avant.
Aucune écriture dans le dépôt, or_demo.py n'est pas modifié (la fonction est copiée en mémoire).
"""
import inspect
import os

import pandas as pd

import engine as e
import or_demo as d

ASSETS = {"Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Platine": ("PL=F", 1.5)}

_LINE = "                if (c[i] - entry) * g > 0 and abs(entry - sl) > 0:\n"
_SRC = inspect.getsource(d.replay)
assert _SRC.count(_LINE) == 1, "or_demo.py a changé : le test doit être adapté"
d.SL_MULT = 1.0
exec(_SRC.replace(_LINE, "                sl = entry - g * abs(entry - sl) * SL_MULT\n" + _LINE), d.__dict__)
# nom : (TP en R, filtre EMA, ventes seules, heures 9h-22h, stop x, TP au même prix qu'avec le stop normal)
VARIANTS = {
    "A. Ventes, stop normal, TP 2 R (témoin)": (2, False, True, False, 1.0, False),
    "B. Ventes, stop x1,5, TP 2 R": (2, False, True, False, 1.5, False),
    "C. Ventes, stop x2, TP 2 R": (2, False, True, False, 2.0, False),
    "D. Ventes, stop x1,5, même prix de TP": (2, False, True, False, 1.5, True),
    "E. Ventes, stop x2, même prix de TP": (2, False, True, False, 2.0, True),
    "F. Tout, stop normal, TP 2 R (témoin)": (2, False, False, False, 1.0, False),
    "G. Tout, stop x1,5, TP 2 R": (2, False, False, False, 1.5, False),
    "H. Tout, stop x2, TP 2 R": (2, False, False, False, 2.0, False),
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
    target, ema, sells, hours, mult, same_price = rules
    times, rows, down = ctx
    kept = []
    for row, is_down in zip(rows, down):
        if row and sells and row[0] > 0:
            row = None
        if row and ema and (row[0] < 0) != is_down:
            row = None
        kept.append(row)
    d.TARGET, d.SPREAD, d.SL_MULT = (target / mult if same_price else target), spread, mult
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
    sets = {"1. Or M15, 60 jours (a servi à choisir les ventes)": {},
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
    out = ["# Stop plus large", "",
           "Un stop plus large n'est à garder que s'il bat le témoin dans les tableaux 3 et 4 (jamais utilisés pour choisir).", ""]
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
