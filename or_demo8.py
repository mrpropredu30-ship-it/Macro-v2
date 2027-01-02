"""Démo 8 : tendance EMA 50/200 en H1 et H4 + cassure avec volume, TP 1,5 R. Aucun ordre réel.

Règles figées : bougie H1 terminée qui clôture au-delà des 20 précédentes, volume > 1,5 fois leur moyenne,
EMA 50/200 H1 et dernière H4 clôturée dans le même sens, entrée à l'ouverture suivante, SL sur le dernier
creux ou sommet confirmé (3 bougies de chaque côté), un trade à la fois par actif, SL prioritaire, spread déduit.
Devises : volume du contrat à terme. Choisie après beaucoup d'essais sur le passé : à vérifier sur du neuf.
Écrit or8_journal.json et or8.html.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import engine as e
from or_demo6 import stat, when

HERE = Path(__file__).resolve().parent
SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "EURUSD": 0.00008, "GBPUSD": 0.00012, "USDJPY": 0.012}
FUTURES = {"EURUSD": "6E=F", "GBPUSD": "6B=F", "USDJPY": "6J=F"}
RR, WARMUP, K = 1.5, 300, 3
HOUR = pd.Timedelta(hours=1)


def signals(d):
    """{position de la bougie: [(sens, stop)]} à la clôture de chaque bougie."""
    h, l, c = (d[x].to_numpy(float) for x in ("High", "Low", "Close"))
    v = d["Volume"].to_numpy(float)
    avg = d["Volume"].rolling(20).mean().shift().to_numpy()
    e50, e200 = (d["Close"].ewm(span=n, adjust=False).mean().to_numpy() for n in (50, 200))
    big = d["Close"].resample("4h").last().dropna()
    trend = np.sign(big.ewm(span=50, adjust=False).mean() - big.ewm(span=200, adjust=False).mean())
    trend.index = big.index + pd.Timedelta(hours=4)  # connue seulement après la clôture
    h4 = trend.reindex(d.index + HOUR, method="ffill").to_numpy()
    out, low, high = {}, None, None
    for i in range(2 * K, len(d)):
        p = i - K
        if l[p] == l[p - K:i + 1].min():
            low = l[p]
        if h[p] == h[p - K:i + 1].max():
            high = h[p]
        if i < WARMUP or not v[i] > 1.5 * avg[i] > 0:
            continue
        for g, stop in ((1, low), (-1, high)):
            if low is None or high is None:
                continue
            level = h[i - 20:i].max() if g > 0 else l[i - 20:i].min()
            if h4[i] == g and (e50[i] - e200[i]) * g > 0 and (c[i] - level) * g > 0:
                out.setdefault(i, []).append((g, float(stop)))
    return out


def outcome(bars, t, spread):
    """(résultat net en R, heure de la bougie de sortie) ou None tant que le trade est ouvert."""
    g, entry, sl, tp = t["g"], t["entry"], t["sl"], t["tp"]
    for when_, o, h, l in zip(bars.index, bars["Open"], bars["High"], bars["Low"]):
        if ((l if g > 0 else h) - sl) * g <= 0:
            price = min(o, sl) if g > 0 else max(o, sl)
        elif ((h if g > 0 else l) - tp) * g >= 0:
            price = tp
        else:
            continue
        return float(((price - entry) * g - spread) / abs(entry - sl)), when_
    return None


def settle(t, closed, spread):
    done = outcome(closed[closed.index >= pd.Timestamp(t["time"])], t, spread)
    if done:
        t.update(status="closed", r=done[0], exit=done[1].isoformat())


def update(journal, frames, now):
    trades = journal.setdefault("trades", [])
    start = pd.Timestamp(journal["start"])
    for sym, raw in frames.items():
        closed = raw[raw.index + HOUR <= now]
        if len(closed) <= WARMUP:
            print(f"{sym} : historique trop court")
            continue
        spread = SPREAD[sym]
        mine = [t for t in trades if t["asset"] == sym]
        for t in mine:
            if t["status"] == "open":
                settle(t, closed, spread)
        for i, found in signals(closed).items():
            when_ = closed.index[i]
            last = mine[-1] if mine else None
            if when_ + HOUR < start:
                continue
            if last and (last["status"] == "open" or when_ <= pd.Timestamp(last["exit"])
                         or when_ + HOUR <= pd.Timestamp(last["time"])):
                continue
            later = raw[raw.index > when_]  # la bougie d'entrée peut être en cours : seul son prix d'ouverture sert
            if later.empty:
                continue
            for g, sl in found:
                entry = float(later["Open"].iloc[0])
                risk = (entry - sl) * g
                if risk <= 2 * spread:
                    continue
                t = {"asset": sym, "g": g, "entry": entry, "sl": sl, "tp": entry + g * RR * risk,
                     "time": later.index[0].isoformat(), "status": "open"}
                settle(t, closed, spread)
                trades.append(t)
                mine.append(t)
                break
    journal["checked"] = now.isoformat()
    return journal


def label(t):
    return f"{when(t['time'])} · {t['asset']} · {'ACHAT' if t['g'] > 0 else 'VENTE'} {t['entry']:.{e.ASSETS[t['asset']]['decimals']}f}"


def page(journal):
    trades = sorted(journal["trades"], key=lambda t: pd.Timestamp(t["time"]), reverse=True)
    closed = [t for t in trades if t["status"] == "closed"]
    rows = stat("Tous", [t["r"] for t in closed]) + "".join(
        stat(s, [t["r"] for t in closed if t["asset"] == s]) for s in SPREAD)
    def levels(t):
        n = e.ASSETS[t["asset"]]["decimals"]
        return f"SL {t['sl']:.{n}f} · TP {t['tp']:.{n}f}"
    live = "".join(f"<li>{label(t)} · {levels(t)}</li>"
                   for t in trades if t["status"] == "open") or "<li>Aucune position ouverte.</li>"
    hist = "".join(f"<li>{label(t)} · <b>{t['r']:+.2f} R</b></li>" for t in closed[:60]) or "<li>Pas encore de trade clos.</li>"
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Démo tendance + volume</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:15px}}
table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #2a3242;padding:6px;text-align:left}}
li{{margin-bottom:8px}}.n{{color:#8b95a9;font-size:13px}}</style></head><body>
<h2>Démo 8 · Tendance H1/H4 + volume · 1,5 R</h2>
<p class="n">Heures à Paris. Prix Yahoo (contrats à terme pour l'or et le Nasdaq), différents de ton MT5.
Spread déduit, glissement et frais de nuit non comptés. Aucun ordre réel.
Mesure depuis le {when(journal['start'])}. Vérifié le {when(journal['checked'])}.</p>
<table><tr><th></th><th>Trades clos</th><th>Par trade</th></tr>{rows}</table>
<h3>En cours</h3><ul>{live}</ul>
<h3>Historique (60 derniers)</h3><ul>{hist}</ul></body></html>"""


def load(sym):
    def get(ticker):
        df = e.dl(ticker, "365d", "1h")
        df.index = pd.to_datetime(df.index, utc=True)
        return df[~df.index.duplicated()].sort_index().astype(float)
    df = get(e.ASSETS[sym]["ticker"])
    if sym in FUTURES:  # les devises au comptant n'ont pas de volume
        fut = get(FUTURES[sym])["Volume"]
        df["Volume"] = fut.groupby(fut.index.floor("h")).sum().reindex(df.index.floor("h")).fillna(0).to_numpy()
    return df


def main():
    now = datetime.now(timezone.utc)
    try:
        journal = json.loads((HERE / "or8_journal.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        journal = {"start": now.isoformat(), "trades": []}
    frames = {}
    for sym in SPREAD:
        try:
            frames[sym] = load(sym)
        except Exception as exc:
            print(f"{sym} : données indisponibles ({exc})")
    if not frames:
        raise SystemExit("Aucune donnée disponible")
    journal = update(journal, frames, now)
    (HERE / "or8_journal.json").write_text(json.dumps(journal, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "or8.html").write_text(page(journal), encoding="utf-8")


if __name__ == "__main__":
    main()
