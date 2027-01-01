"""Démo 7 : premier repli sur l'EMA 50 après un croisement EMA 50/200, GBPUSD en H1. Aucun ordre réel.

Règles figées : bougies H1 terminées, entrée à l'ouverture suivante, SL sur l'EMA 200, TP 2,5 R,
pas de sortie au temps, un trade à la fois, SL prioritaire, spread déduit.
Choisie après plusieurs essais sur le passé : cette démo sert à vérifier si elle tient sur des trades nouveaux.
Écrit or7_journal.json et or7.html.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import engine as e
from or_demo6 import stat, when

HERE = Path(__file__).resolve().parent
SYM, SPREAD, RR, WARMUP = "GBPUSD", 0.00012, 2.5, 600
HOUR = pd.Timedelta(hours=1)


def signals(df):
    """[(position de la bougie, sens, EMA 200)] : premier contact rejeté après chaque croisement."""
    c, h, l = (df[k].to_numpy(float) for k in ("Close", "High", "Low"))
    a, b = (df["Close"].ewm(span=n, adjust=False).mean().to_numpy() for n in (50, 200))
    out, prev, used = [], 0, True
    for i in range(1, len(df)):
        g = 1 if a[i] > b[i] else -1
        if g != prev:
            prev, used = g, False
        if i < WARMUP or used:
            continue
        if g < 0:
            touch = h[i] >= a[i] and c[i] < a[i] and c[i - 1] < a[i - 1]
        else:
            touch = l[i] <= a[i] and c[i] > a[i] and c[i - 1] > a[i - 1]
        if touch:
            used = True
            out.append((i, g, float(b[i])))
    return out


def outcome(bars, t):
    """(résultat net en R, heure de la bougie de sortie) ou None tant que le trade est ouvert."""
    g, entry, sl, tp = t["g"], t["entry"], t["sl"], t["tp"]
    for when_, o, h, l in zip(bars.index, bars["Open"], bars["High"], bars["Low"]):
        if ((l if g > 0 else h) - sl) * g <= 0:
            price = min(o, sl) if g > 0 else max(o, sl)
        elif ((h if g > 0 else l) - tp) * g >= 0:
            price = tp
        else:
            continue
        return float(((price - entry) * g - SPREAD) / abs(entry - sl)), when_
    return None


def settle(t, closed):
    done = outcome(closed[closed.index >= pd.Timestamp(t["time"])], t)
    if done:
        t.update(status="closed", r=done[0], exit=done[1].isoformat())


def update(journal, raw, now):
    trades = journal.setdefault("trades", [])
    start = pd.Timestamp(journal["start"])
    closed = raw[raw.index + HOUR <= now]
    if len(closed) <= WARMUP:
        raise SystemExit("Historique trop court")
    for t in trades:
        if t["status"] == "open":
            settle(t, closed)
    for i, g, sl in signals(closed):
        when_ = closed.index[i]
        if when_ + HOUR < start:
            continue
        last = trades[-1] if trades else None
        if last and (last["status"] == "open" or when_ < pd.Timestamp(last["exit"])
                     or when_ + HOUR <= pd.Timestamp(last["time"])):
            continue
        later = raw[raw.index > when_]  # la bougie d'entrée peut être en cours : seul son prix d'ouverture sert
        if later.empty:
            continue
        entry = float(later["Open"].iloc[0])
        risk = (entry - sl) * g
        if risk <= 2 * SPREAD:
            continue
        t = {"asset": SYM, "g": g, "entry": entry, "sl": sl, "tp": entry + g * RR * risk,
             "time": later.index[0].isoformat(), "status": "open"}
        settle(t, closed)
        trades.append(t)
    journal["checked"] = now.isoformat()
    return journal


def label(t):
    return f"{when(t['time'])} · {'ACHAT' if t['g'] > 0 else 'VENTE'} {t['entry']:.5f}"


def page(journal):
    trades = list(reversed(journal["trades"]))
    closed = [t for t in trades if t["status"] == "closed"]
    live = "".join(f"<li>{label(t)} · SL {t['sl']:.5f} · TP {t['tp']:.5f}</li>"
                   for t in trades if t["status"] == "open") or "<li>Aucune position ouverte.</li>"
    hist = "".join(f"<li>{label(t)} · <b>{t['r']:+.2f} R</b></li>" for t in closed[:60]) or "<li>Pas encore de trade clos.</li>"
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Démo GBPUSD</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:15px}}
table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #2a3242;padding:6px;text-align:left}}
li{{margin-bottom:8px}}.n{{color:#8b95a9;font-size:13px}}</style></head><body>
<h2>Démo 7 · EMA 50/200 · GBPUSD H1</h2>
<p class="n">Premier repli après croisement, SL EMA 200, TP 2,5 R. Heures à Paris. Prix Yahoo, différents de ton MT5.
Spread déduit, glissement et frais de nuit non comptés. Aucun ordre réel.
Mesure depuis le {when(journal['start'])}. Vérifié le {when(journal['checked'])}.</p>
<table><tr><th></th><th>Trades clos</th><th>Par trade</th></tr>{stat(SYM, [t['r'] for t in closed])}</table>
<h3>En cours</h3><ul>{live}</ul>
<h3>Historique (60 derniers)</h3><ul>{hist}</ul></body></html>"""


def main():
    now = datetime.now(timezone.utc)
    try:
        journal = json.loads((HERE / "or7_journal.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        journal = {"start": now.isoformat(), "trades": []}
    df = e.dl(e.ASSETS[SYM]["ticker"], "365d", "1h")
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated()].sort_index().astype(float)
    journal = update(journal, df, now)
    (HERE / "or7_journal.json").write_text(json.dumps(journal, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "or7.html").write_text(page(journal), encoding="utf-8")


if __name__ == "__main__":
    main()
