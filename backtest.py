"""Deux pistes tirées de la recherche publiée. Aucune écriture dans le dépôt.

Règles fixées avant de voir le résultat, sans aucun réglage.

Piste 1, momentum dans la journée (d'après Zarattini, Aziz et Barbon), version simplifiée :
- Zone normale : ouverture et clôture de la veille, élargies du mouvement moyen des 14 derniers jours à la même heure.
- À la fin de chaque bougie : au-dessus de la zone on achète, en dessous on vend.
- Sortie si la clôture repasse le bord de zone ou le VWAP, et à 16 h (New York) au plus tard.
- Pas de levier ni de taille variable (l'étude en utilise). Coût : 1 point de base à l'entrée et à la sortie.

Piste 3, heure de la journée sur les devises (d'après Breedon et Ranaldo) :
- Une monnaie baisse pendant les heures de bureau de son pays. Heures sans chevauchement, sans stop.
- EURUSD, GBPUSD : vente de 7 h à 12 h (Londres), achat de 16 h à 21 h (Londres).
- USDJPY : achat de 9 h à 15 h (Tokyo), vente de 16 h à 21 h (Londres).
"""
import os

import pandas as pd

import engine as e

COST = 0.0001  # piste 1 : par entrée et par sortie
LOOKBACK = 14
SPREAD = {"EURUSD": 0.00008, "GBPUSD": 0.00012, "USDJPY": 0.012}
# (nom, fuseau, heure de début, heure de fin, sens)
WINDOWS = {
    "EURUSD": [("vente Europe", "Europe/London", 7, 12, -1), ("achat États-Unis", "Europe/London", 16, 21, 1)],
    "GBPUSD": [("vente Europe", "Europe/London", 7, 12, -1), ("achat États-Unis", "Europe/London", 16, 21, 1)],
    "USDJPY": [("achat Japon", "Asia/Tokyo", 9, 15, 1), ("vente États-Unis", "Europe/London", 16, 21, -1)],
}


def load(ticker, period, interval, zone):
    df = e.dl(ticker, period, interval)
    if len(df):
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(zone)
        df = df[~df.index.duplicated()].sort_index()
    return df


def momentum_days(df):
    """Liste (date, rendement net du jour, nombre de trades)."""
    df = df.between_time("09:30", "16:00", inclusive="left")
    days = [(d, x) for d, x in df.groupby(df.index.date) if d < pd.Timestamp.now(tz="America/New_York").date()]
    moves, out, previous = [], [], None
    for date, day in days:
        opening = day["Open"].iloc[0]
        labels = [t.strftime("%H:%M") for t in day.index]
        today = dict(zip(labels, (day["Close"] / opening - 1).abs()))
        if len(moves) >= LOOKBACK and previous is not None:
            typical = (day["High"] + day["Low"] + day["Close"]) / 3
            volume = day["Volume"].cumsum()
            vwap = (typical * day["Volume"]).cumsum() / volume.where(volume > 0)
            position, entry, result, count = 0, 0.0, 0.0, 0
            for i, (label, price) in enumerate(zip(labels, day["Close"])):
                past = [m[label] for m in moves[-LOOKBACK:] if label in m]
                if len(past) < LOOKBACK // 2:
                    continue
                sigma = sum(past) / len(past)
                upper = max(opening, previous) * (1 + sigma)
                lower = min(opening, previous) * (1 - sigma)
                last = i == len(day) - 1
                v = vwap.iloc[i]
                if position:
                    stop = max(upper, v) if position > 0 else min(lower, v)
                    if pd.isna(stop):
                        stop = upper if position > 0 else lower
                    if last or (price - stop) * position < 0:
                        result += position * (price / entry - 1) - 2 * COST
                        position = 0
                if not position and not last:
                    g = 1 if price > upper else -1 if price < lower else 0
                    if g:
                        position, entry, count = g, price, count + 1
            if position:  # dernière bougie sans repère : sortie à sa clôture
                result += position * (day["Close"].iloc[-1] / entry - 1) - 2 * COST
            out.append((date, float(result), count))
        moves.append(today)
        previous = day["Close"].iloc[-1]
    return out


def window_trades(df, zone, start, end, g, spread):
    """Liste (date, résultat brut, résultat net) en points de base."""
    local = df.tz_convert(zone)
    local = local[(local.index.hour >= start) & (local.index.hour < end) & (local.index.dayofweek < 5)]
    out = []
    for date, day in local.groupby(local.index.date):
        if len(day) < end - start - 1 or day.index[0].hour != start or day.index[-1].hour != end - 1:
            continue
        entry, exit_ = day["Open"].iloc[0], day["Close"].iloc[-1]
        gross = g * (exit_ / entry - 1) * 1e4
        out.append((date, float(gross), float(gross - spread / entry * 1e4)))
    return out


def stats(values):
    s = pd.Series(values, dtype=float)
    half = len(s) // 2
    return s, s[:half].mean(), s[half:].mean(), 2 * s.std() / len(s) ** 0.5


def momentum_report():
    out = ["## Piste 1 : momentum dans la journée", ""]
    for title, period, interval in (("Bougies 1 h, environ 2 ans (approximation)", "730d", "1h"),
                                    ("Bougies 30 min, 60 jours (proche de l'étude, très court)", "60d", "30m")):
        out += [f"### {title}", "",
                "| Fonds | Jours | Trades | Total | Par jour avec trade (pb, marge) | 1re moitié | 2e moitié | Pire recul |",
                "|---|---|---|---|---|---|---|---|"]
        passed = []
        for ticker in ("SPY", "QQQ"):
            days = momentum_days(load(ticker, period, interval, "America/New_York"))
            active = [r * 1e4 for _, r, n in days if n]
            if len(active) < 4:
                out.append(f"| {ticker} | {len(days)} | - | données insuffisantes | | | | |")
                passed.append(False)
                continue
            returns = pd.Series([r for _, r, _ in days])
            equity = (1 + returns).cumprod()
            drawdown = (equity / equity.cummax().clip(lower=1) - 1).min()
            s, m1, m2, margin = stats(active)
            passed.append(equity.iloc[-1] > 1 and m1 > 0 and m2 > 0)
            out.append(f"| {ticker} | {len(days)} | {sum(n for _, _, n in days)} | {100 * (equity.iloc[-1] - 1):+.1f} % | "
                       f"{s.mean():+.1f} (±{margin:.1f}) | {m1:+.1f} | {m2:+.1f} | {100 * drawdown:.1f} % |")
        out += ["", f"**Verdict : {'passe' if all(passed) else 'échoue'}** (il faut les deux fonds positifs, "
                    "au total et sur les deux moitiés).", ""]
    return out


def fx_report():
    out = ["## Piste 3 : heure de la journée sur les devises", "",
           "| Paire et créneau | Jours | Avant frais (pb) | Après frais (pb, marge) | 1re moitié | 2e moitié |",
           "|---|---|---|---|---|---|"]
    everything, positive = [], 0
    for sym, windows in WINDOWS.items():
        df = load(e.ASSETS[sym]["ticker"], "730d", "1h", "UTC")
        pair_total = 0.0
        for name, zone, start, end, g in windows:
            rows = window_trades(df, zone, start, end, g, SPREAD[sym]) if len(df) else []
            if len(rows) < 4:
                out.append(f"| {sym}, {name} | {len(rows)} | données insuffisantes | | | |")
                continue
            net, m1, m2, margin = stats([n for _, _, n in rows])
            gross = sum(x for _, x, _ in rows) / len(rows)
            pair_total += net.sum()
            everything += [(d, sym, n) for d, _, n in rows]
            out.append(f"| {sym}, {name} | {len(rows)} | {gross:+.2f} | {net.mean():+.2f} (±{margin:.2f}) | "
                       f"{m1:+.2f} | {m2:+.2f} |")
        positive += pair_total > 0
    if len(everything) >= 4:
        everything.sort()
        net, m1, m2, margin = stats([n for _, _, n in everything])
        ok = net.sum() > 0 and m1 > 0 and m2 > 0 and positive >= 2
        out += ["", f"Ensemble, après frais : {net.mean():+.2f} pb (±{margin:.2f}) par trade, "
                    f"moitiés {m1:+.2f} et {m2:+.2f}, {positive} paires positives sur 3.", "",
                f"**Verdict : {'passe' if ok else 'échoue'}** (il faut être positif au total, sur les deux moitiés "
                "et sur au moins 2 paires)."]
    return out + [""]


def main():
    text = "\n".join(["# Deux pistes de la recherche", "",
                      "1 pb (point de base) = 0,01 %. Une marge plus grande que le résultat veut dire : peut-être du hasard.",
                      ""] + momentum_report() + fx_report())
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
