"""Démo 5 : cassure de la session asiatique, suivie en direct, comparée au hasard. Aucun ordre réel.

Règles du test du 26/12/2026, figées (heure de Londres, bougies H1 terminées) :
zone 0 h-7 h, première clôture hors zone entre 7 h et 12 h, SL au milieu de la zone, TP 2 R, sortie à 20 h,
SL prioritaire. « Hasard » = moyenne de l'achat et de la vente avec la même entrée, le même stop et les mêmes frais.
Écrit or5_journal.json et or5.html.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import engine as e

HERE = Path(__file__).resolve().parent
LONDON = "Europe/London"
SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
HOUR = pd.Timedelta(hours=1)


def outcome(rest, entry, g, risk, spread, over):
    """Résultat net en R, ou None tant que le trade est ouvert."""
    sl, tp = entry - g * risk, entry + g * 2 * risk
    for h, l in zip(rest["High"], rest["Low"]):
        if ((l if g > 0 else h) - sl) * g <= 0:
            return -1.0 - spread / risk
        if ((h if g > 0 else l) - tp) * g >= 0:
            return 2.0 - spread / risk
    if over and len(rest):
        return float((rest["Close"].iloc[-1] - entry) * g / risk - spread / risk)
    return None


def day_trade(day, spread, over):
    """Trade du jour (ouvert ou clos) ou None. `over` : la séance de ce jour est terminée."""
    asia = day[day.index.hour < 7]
    if len(asia) < 5:
        return None
    high, low = asia["High"].max(), asia["Low"].min()
    session = day[(day.index.hour >= 7) & (day.index.hour < 20)]
    for i in range(len(session)):
        if session.index[i].hour >= 12:
            return None
        entry = float(session["Close"].iloc[i])
        g = 1 if entry > high else -1 if entry < low else 0
        if not g:
            continue
        risk = float((entry - (high + low) / 2) * g)
        if risk < 3 * spread:
            return None
        rest = session.iloc[i + 1:]
        trade = {"g": g, "entry": entry, "sl": entry - g * risk, "tp": entry + g * 2 * risk,
                 "time": (session.index[i] + HOUR).isoformat(), "status": "open"}
        same = outcome(rest, entry, g, risk, spread, over)
        other = outcome(rest, entry, -g, risk, spread, over)
        if same is not None:
            trade.update(status="closed", r=same)
        # le hasard n'est connu que lorsque les deux sens sont terminés
        if same is not None and other is not None:
            trade["random"] = (same + other) / 2
        return trade
    return None


def update(journal, frames, now):
    trades = journal.setdefault("trades", {})
    local_now = pd.Timestamp(now).tz_convert(LONDON)
    for sym, df in frames.items():
        local = df[df.index + HOUR <= now].copy()
        local.index = local.index.tz_convert(LONDON)
        for date, day in local.groupby(local.index.date):
            ds = date.isoformat()
            if ds < journal["start_day"]:
                continue
            over = date < local_now.date() or local_now.hour >= 21
            t = day_trade(day, SPREAD[sym], over)
            if t:
                trades[f"{sym}|{ds}"] = dict(t, asset=sym, day=ds)
    journal["checked"] = now.isoformat()
    return journal


def stat(label, values):
    s = pd.Series(values, dtype=float)
    if not len(s):
        return f"<tr><td>{label}</td><td>0</td><td>-</td></tr>"
    margin = f" ±{2 * s.std() / len(s) ** 0.5:.2f}" if len(s) > 1 else ""
    return f"<tr><td>{label}</td><td>{len(s)}</td><td>{s.mean():+.3f}{margin} R</td></tr>"


def when(iso):
    return pd.Timestamp(iso).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")


def price(sym, x):
    return f"{x:.5f}" if sym in ("EURUSD", "GBPUSD") else f"{x:.3f}" if sym == "USDJPY" else f"{x:.2f}"


def label(t):
    return f"{when(t['time'])} · {t['asset']} · {'ACHAT' if t['g'] > 0 else 'VENTE'} {price(t['asset'], t['entry'])}"


def page(journal):
    trades = sorted(journal["trades"].values(), key=lambda t: pd.Timestamp(t["time"]), reverse=True)
    closed = [t for t in trades if t["status"] == "closed"]
    both = [t for t in closed if "random" in t]
    rows = (stat("Cassure", [t["r"] for t in closed]) + stat("Hasard", [t["random"] for t in both])
            + stat("Écart", [t["r"] - t["random"] for t in both]))
    live = "".join(f"<li>{label(t)} · SL {price(t['asset'], t['sl'])} · TP {price(t['asset'], t['tp'])}</li>"
                   for t in trades if t["status"] == "open") or "<li>Aucune position ouverte.</li>"
    hist = "".join(f"<li>{label(t)} · <b>{t['r']:+.2f} R</b></li>" for t in closed[:60]) or "<li>Pas encore de trade clos.</li>"
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Démo cassure asiatique</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:15px}}
table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #2a3242;padding:6px;text-align:left}}
li{{margin-bottom:8px}}.n{{color:#8b95a9;font-size:13px}}</style></head><body>
<h2>Démo 5 · cassure de la session asiatique</h2>
<p class="n">6 actifs, heures affichées à Paris. Prix Yahoo, différents de ton MT5. Spread déduit, glissement non compté.
Aucun ordre réel. Mesure depuis le {journal['start_day']}. Vérifié le {when(journal['checked'])}.
Référence du test : cassure +0,026 R, écart +0,062 R. Un écart aussi petit demande des milliers de trades pour être confirmé.</p>
<table><tr><th></th><th>Trades clos</th><th>Par trade</th></tr>{rows}</table>
<h3>En cours</h3><ul>{live}</ul>
<h3>Historique (60 derniers)</h3><ul>{hist}</ul></body></html>"""


def main():
    now = datetime.now(timezone.utc)
    try:
        journal = json.loads((HERE / "or5_journal.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        local = pd.Timestamp(now).tz_convert(LONDON)
        first = local.date() if local.hour < 7 else (local + timedelta(days=1)).date()
        journal = {"start_day": first.isoformat(), "trades": {}}
    frames = {}
    for sym in SPREAD:
        try:
            df = e.dl(e.ASSETS[sym]["ticker"], "10d", "1h")[["Open", "High", "Low", "Close"]].dropna()
            df.index = pd.to_datetime(df.index, utc=True)
            frames[sym] = df[~df.index.duplicated()].sort_index()
        except Exception as exc:
            print(f"{sym} : données indisponibles ({exc})")
    if not frames:
        raise SystemExit("Aucune donnée disponible")
    journal = update(journal, frames, now)
    (HERE / "or5_journal.json").write_text(json.dumps(journal, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "or5.html").write_text(page(journal), encoding="utf-8")


if __name__ == "__main__":
    main()
