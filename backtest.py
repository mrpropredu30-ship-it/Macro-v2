"""Cassure de la zone d'ouverture sur plusieurs bourses : Londres, Francfort, Tokyo, avec New York comme repère.

Règles fixées à l'avance (identiques à la démo 3), aucun réglage sur les résultats :
- Zone d'ouverture = la première heure de la séance (4 bougies M15, ou la bougie H1 d'ouverture).
- Entrée à la première clôture hors de la zone, avant l'heure limite. Un seul trade par jour et par actif.
- Sortie sur stop, objectif ou à l'heure de fin de séance. Spread déduit. Si la zone est trop étroite (risque < 3 x spread), pas de trade.
- Variantes : A stop côté opposé, TP 1 R ; B stop côté opposé, TP 2 R ; C stop au milieu de la zone, TP 2 R.
Aucune écriture dans le dépôt.
"""
import os

import pandas as pd

import engine as e

# nom : (ticker Yahoo, spread aller-retour en prix)
ASSETS = {
    "Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Nasdaq": ("NQ=F", 2.0), "S&P 500": ("ES=F", 0.5),
    "Pétrole": ("CL=F", 0.03), "EURUSD": ("EURUSD=X", 0.00008), "GBPUSD": ("GBPUSD=X", 0.00012),
    "USDJPY": ("USDJPY=X", 0.012), "DAX": ("^GDAXI", 1.0), "CAC 40": ("^FCHI", 1.0),
    "FTSE 100": ("^FTSE", 1.0), "Nikkei": ("^N225", 10.0),
}
# séance : (fuseau, ouverture M15, ouverture H1, dernière entrée, sortie, actifs)
SESSIONS = {
    "Londres": ("Europe/London", "08:00", "08:00", "14:00", "16:00", ["Or", "EURUSD", "GBPUSD", "DAX", "FTSE 100"]),
    "Francfort": ("Europe/Berlin", "09:00", "09:00", "15:00", "17:00", ["DAX", "CAC 40", "EURUSD", "Or"]),
    "Tokyo": ("Asia/Tokyo", "09:00", "09:00", "13:00", "15:00", ["Nikkei", "USDJPY", "Or"]),
    "New York (repère)": ("America/New_York", "09:30", "09:00", "15:00", "16:00", ["Or", "Nasdaq", "S&P 500", "EURUSD"]),
}
VARIANTS = {
    "A. Stop opposé, TP 1 R": (1.0, False),
    "B. Stop opposé, TP 2 R": (2.0, False),
    "C. Stop au milieu, TP 2 R": (2.0, True),
}


def prepare(df):
    df = df[["Open", "High", "Low", "Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df.iloc[:-1]  # la dernière bougie peut être incomplète


def orb_day(day, open_time, n_range, step, last_entry, end_time, rule, spread):
    mult, middle = rule
    zone_end = (pd.Timestamp(f"2000-01-01 {open_time}") + n_range * step).strftime("%H:%M")
    zone = day.between_time(open_time, zone_end, inclusive="left")
    after = day.between_time(zone_end, end_time, inclusive="left")
    if len(zone) < n_range or len(after) < 2:
        return None
    high, low = zone["High"].max(), zone["Low"].min()
    arr = after[["High", "Low", "Close"]].to_numpy()
    times = after.index
    for k in range(len(after) - 1):
        if times[k].strftime("%H:%M") >= last_entry:
            break
        close = arr[k, 2]
        g = 1 if close > high else -1 if close < low else 0
        if not g:
            continue
        stop = (high + low) / 2 if middle else (low if g > 0 else high)
        risk = (close - stop) * g
        if risk < 3 * spread:
            return None
        target = close + g * mult * risk
        exit_price = arr[-1, 2]
        for h, l, c in arr[k + 1:]:
            if ((l if g > 0 else h) - stop) * g <= 0:
                exit_price = stop
                break
            if ((h if g > 0 else l) - target) * g >= 0:
                exit_price = target
                break
        return times[k], (exit_price - close) * g / risk - spread / risk
    return None


def run(df, spread, rule, session, n_range, step, use_h1):
    tz, open_m15, open_h1, last_entry, end_time, _ = SESSIONS[session]
    open_time = open_h1 if use_h1 else open_m15
    local = df.copy()
    local.index = local.index.tz_convert(tz)
    out = []
    for _, day in local.groupby(local.index.date):
        if day.index[0].weekday() > 4:
            continue
        res = orb_day(day, open_time, n_range, step, last_entry, end_time, rule, spread)
        if res:
            out.append((res[0].tz_convert("UTC"), res[1]))
    return out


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


HEAD = ["| Séance, variante | Trades | Gagnants | Par trade | 1re moitié | 2e moitié |", "|---|---|---|---|---|---|"]


def main():
    data, notes = {}, []
    for name, (ticker, spread) in ASSETS.items():
        try:
            h1, m15 = prepare(e.dl(ticker, "730d", "1h")), prepare(e.dl(ticker, "60d", "15m"))
        except Exception as exc:
            notes.append(f"{name} : données indisponibles ({exc})")
            continue
        if len(h1) < 1500:
            notes.append(f"{name} : trop peu de bougies H1 ({len(h1)})")
            continue
        data[name] = (h1, m15, spread)
        notes.append(f"{name} : H1 depuis le {h1.index[0]:%d/%m/%Y} ({len(h1)}), M15 depuis le {m15.index[0]:%d/%m/%Y} ({len(m15)})")
    if not data:
        raise SystemExit("Aucune donnée disponible")
    m15_res, h1_res = {}, {}
    for session, spec in SESSIONS.items():
        for name in spec[5]:
            if name not in data:
                continue
            h1, m15, spread = data[name]
            print(f"{session} / {name}...", flush=True)
            for var, rule in VARIANTS.items():
                key = (session, var)
                m15_res.setdefault(key, {})[name] = run(m15, spread, rule, session, 4, pd.Timedelta(minutes=15), False)
                h1_res.setdefault(key, {})[name] = run(h1, spread, rule, session, 1, pd.Timedelta(hours=1), True)
    start = min(h1.index[0] for h1, _, _ in data.values())
    end = max(h1.index[-1] for h1, _, _ in data.values())
    cut = start + (end - start) / 2
    flat = lambda d: [t for v in d.values() for t in v]
    out = ["# Cassure d'ouverture : Londres, Francfort, Tokyo", "",
           "Une piste n'est intéressante que si elle est positive dans **les deux moitiés** de la période "
           "et sur la **majorité des actifs**. New York sert de repère. Résultats après spread.", ""]
    out += ["## 1. M15, 60 jours (ouverture exacte)", ""] + HEAD
    for key in m15_res:
        out.append(line(f"{key[0]} · {key[1]}", flat(m15_res[key])))
    out += ["", "## 2. H1, 2 ans (1re heure de la séance)", ""] + HEAD
    for key in h1_res:
        out.append(line(f"{key[0]} · {key[1]}", flat(h1_res[key]), cut))
    out += ["", "## 3. Par actif (variante B, H1, 2 ans)", "", "| Séance · actif | Trades | Par trade |", "|---|---|---|"]
    for session, spec in SESSIONS.items():
        for name in spec[5]:
            r = [x for _, x in h1_res.get((session, list(VARIANTS)[1]), {}).get(name, [])]
            if r:
                out.append(f"| {session} · {name} | {len(r)} | {fmt(r)} |")
    out += ["", "## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
