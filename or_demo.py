"""Journal de démo sur l'or : ta méthode (H1 puis M15, TP 2 R), règles figées.

Aucun ordre n'est envoyé au courtier. Écrit or_journal.json et la page or.html.
"""
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

import engine as e

TICKER, SPREAD, TARGET = "GC=F", 0.30, 2
SWEEP_LOOKBACK, SWEEP_VALID, ORDER_VALID = 20, 12, 24
M15 = pd.Timedelta(minutes=15)
PARIS = ZoneInfo("Europe/Paris")


def trend_context(h1):
    times, rows = [], []
    for i in range(210, len(h1)):
        sub = h1.iloc[max(0, i - 299):i + 1]
        _, events, _, _ = e.detect_structure(sub)
        row = None
        if events:
            origin, up = events[-1]["origin_i"], events[-1]["dir"] == "BULLISH"
            leg = sub.iloc[origin:]
            if up:
                lo, hi = float(sub["Low"].iloc[origin]), float(leg["High"].max())
                row = (1, hi - 0.786 * (hi - lo), hi - 0.618 * (hi - lo))
            else:
                hi, lo = float(sub["High"].iloc[origin]), float(leg["Low"].min())
                row = (-1, lo + 0.618 * (hi - lo), lo + 0.786 * (hi - lo))
        rows.append(row)
        times.append(h1.index[i] + pd.Timedelta(hours=1))
    return pd.DatetimeIndex(times), rows


def replay(m15, context):
    """Mêmes règles que le test. Renvoie (trades, ordre en attente)."""
    times, rows = context
    o, h, l, c = (m15[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    atr = e.atr_series(m15).to_numpy(dtype=float)
    idx = m15.index
    where = times.searchsorted(idx + M15, side="right") - 1
    trades, sweep, order, pos = [], None, None, None
    for i in range(SWEEP_LOOKBACK + 1, len(m15)):
        if pos:
            g = pos["g"]
            if ((l[i] if g > 0 else h[i]) - pos["sl"]) * g <= 0 or ((h[i] if g > 0 else l[i]) - pos["tp"]) * g >= 0:
                pos = None
            continue
        ctx = rows[where[i]] if where[i] >= 0 else None
        if not ctx:
            sweep = order = None
            continue
        g, zlo, zhi = ctx
        adverse, favour = (l[i], h[i]) if g > 0 else (h[i], l[i])
        if order:
            if order["g"] != g or i - order["i"] > ORDER_VALID:
                order = None
            elif (adverse - order["entry"]) * g <= 0:
                pos = {"g": g, "entry": order["entry"], "sl": order["sl"], "tp": order["tp"],
                       "time": idx[i].isoformat()}
                trades.append(dict(pos))
                order = None
                if (adverse - pos["sl"]) * g <= 0:
                    pos = None
                continue
            elif (favour - order["tp"]) * g >= 0:
                order = None
        before = l[i - SWEEP_LOOKBACK:i].min() if g > 0 else h[i - SWEEP_LOOKBACK:i].max()
        if l[i] <= zhi and h[i] >= zlo and (adverse - before) * g < 0:
            sweep = {"g": g, "i": i}
        if not sweep or sweep["g"] != g or i - sweep["i"] > SWEEP_VALID or i == sweep["i"]:
            continue
        previous = h[i - 1] if g > 0 else l[i - 1]
        if (c[i] - o[i]) * g <= 0 or (c[i] - previous) * g <= 0:
            continue
        for j in range(i - 1, max(sweep["i"] - 4, 0), -1):
            if (c[j] - o[j]) * g < 0:
                entry = h[j] if g > 0 else l[j]
                sl = l[j] if g > 0 else h[j]
                floor = 0.5 * atr[i]
                if pd.notna(floor) and abs(entry - sl) < floor:
                    sl = entry - g * floor
                if (c[i] - entry) * g > 0 and abs(entry - sl) > 0:
                    order = {"g": g, "i": i, "entry": entry, "sl": sl, "tp": entry + TARGET * (entry - sl),
                             "expires": (idx[i] + M15 * (ORDER_VALID + 1)).isoformat()}
                    sweep = None
                break
    return trades, order


def settle(t, m15):
    """Clôt un trade du journal : SL prioritaire ; sur la bougie d'entrée, seul le SL compte."""
    start = pd.Timestamp(t["time"])
    g = t["g"]
    for when, bar in m15[m15.index >= start].iterrows():
        if ((bar["Low"] if g > 0 else bar["High"]) - t["sl"]) * g <= 0:
            result = -1.0
        elif when > start and ((bar["High"] if g > 0 else bar["Low"]) - t["tp"]) * g >= 0:
            result = float(TARGET)
        else:
            continue
        t["r"] = round(result - SPREAD / abs(t["entry"] - t["sl"]), 2)
        t["closed"] = (when + M15).isoformat()
        return


def update(journal, m15, h1, now):
    journal.setdefault("start", now.isoformat())
    trades = journal.setdefault("trades", {})
    found, order = replay(m15, trend_context(h1))
    for t in found:
        busy = any("r" not in x for x in trades.values())
        if t["time"] >= journal["start"] and t["time"] not in trades and not busy:
            trades[t["time"]] = t
            settle(t, m15)
    for t in trades.values():
        if "r" not in t:
            settle(t, m15)
    journal["order"] = None if any("r" not in x for x in trades.values()) else order
    journal["checked"] = now.strftime("%Y-%m-%dT%H:00:00+00:00")
    return journal


def when(iso):
    return pd.Timestamp(iso).tz_convert(PARIS).strftime("%d/%m %H:%M")


def stats(label, trades):
    rs = pd.Series([t["r"] for t in trades], dtype=float)
    if rs.empty:
        return f"<tr><td>{label}</td><td>0</td><td>-</td><td>-</td></tr>"
    margin = f" ±{2 * rs.std() / len(rs) ** 0.5:.2f}" if len(rs) > 1 else ""
    return (f"<tr><td>{label}</td><td>{len(rs)}</td><td>{100 * (rs > 0).mean():.0f} %</td>"
            f"<td>{rs.mean():+.2f}{margin} R</td></tr>")


def describe(t):
    side = "ACHAT" if t["g"] > 0 else "VENTE"
    return f"{side} {t['entry']:.2f} · SL {t['sl']:.2f} · TP {t['tp']:.2f}"


def page(journal):
    trades = sorted(journal["trades"].values(), key=lambda t: t["time"], reverse=True)
    closed = [t for t in trades if "r" in t]
    order = journal.get("order")
    live = [f"<p><b>Position ouverte</b> : {describe(t)} (depuis {when(t['time'])})</p>"
            for t in trades if "r" not in t]
    if order:
        live.append(f"<p><b>Ordre en attente</b> : {describe(order)} (expire {when(order['expires'])})</p>")
    history = "".join(
        f"<li>{when(t['time'])} · {describe(t)} · <b>{f'{t[chr(114)]:+.2f} R' if 'r' in t else 'en cours'}</b></li>"
        for t in trades)
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Démo or</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:15px}}
table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #2a3242;padding:6px;text-align:left}}
li{{margin-bottom:8px}}.n{{color:#8b95a9;font-size:13px}}</style></head><body>
<h2>Démo or · H1/M15 · TP 2 R</h2>
<p class="n">Mesure depuis le {when(journal['start'])} · vérifié vers {when(journal['checked'])}. Prix du contrat à terme (GC=F) :
différents de MT5. Aucun ordre réel. Objectif : 50 trades avant de conclure.</p>
{''.join(live) or '<p>Aucun ordre en cours.</p>'}
<table><tr><th></th><th>Trades</th><th>Gagnants</th><th>Par trade</th></tr>
{stats('Tous', closed)}{stats('Ventes', [t for t in closed if t['g'] < 0])}{stats('Achats', [t for t in closed if t['g'] > 0])}
</table><h3>Historique</h3><ul>{history or '<li>Pas encore de trade.</li>'}</ul></body></html>"""


def completed(df, step, now):
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df[df.index + step <= now]


def main():
    now = datetime.now(timezone.utc)
    h1 = completed(e.dl(TICKER, "90d", "1h"), pd.Timedelta(hours=1), now)
    m15 = completed(e.dl(TICKER, "30d", "15m"), M15, now)
    if len(h1) < 300 or len(m15) < 200:
        raise SystemExit(f"Données insuffisantes ({len(h1)} H1, {len(m15)} M15)")
    try:
        with open("or_journal.json", encoding="utf-8") as f:
            journal = json.load(f)
    except FileNotFoundError:
        journal = {}
    journal = update(journal, m15, h1, now)
    with open("or_journal.json", "w", encoding="utf-8") as f:
        json.dump(journal, f, ensure_ascii=False, indent=1)
    with open("or.html", "w", encoding="utf-8") as f:
        f.write(page(journal))


if __name__ == "__main__":
    main()
