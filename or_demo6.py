"""Démo 6 : EMA 50/200, VWAP, niveaux de la veille, RSI et ATR (les 5 ensemble) en H1. Aucun ordre réel.

Règles de la variante A du test du 27/12/2026, figées (elle n'a PAS passé le test) : bougies H1 terminées,
entrée à l'ouverture suivante, SL 1,5 ATR, TP 2 R, sortie après 48 bougies, un trade à la fois par actif,
SL prioritaire, spread déduit. « Hasard » = moyenne de l'achat et de la vente, même entrée et mêmes distances.
Écrit or6_journal.json et or6.html.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import engine as e

HERE = Path(__file__).resolve().parent
SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0}
MAX_BARS = 48
HOUR = pd.Timedelta(hours=1)


def indicators(df):
    df = df.copy()
    c, h, l = df["Close"], df["High"], df["Low"]
    df["fast"] = c.ewm(span=50, adjust=False).mean()
    df["slow"] = c.ewm(span=200, adjust=False).mean()
    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    move = c.diff()
    up = move.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-move).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 * up / (up + down)

    # journée décalée de 2 h : la reprise du dimanche soir compte avec le lundi
    day = pd.Series((df.index + pd.Timedelta(hours=2)).date, index=df.index)
    vol = df["Volume"].fillna(0).astype(float)
    flat = (vol <= 0).mean() > 0.2  # volume inexploitable : moyenne simple du jour
    if flat:
        vol = pd.Series(1.0, index=df.index)
    typical = (h + l + c) / 3
    total = vol.groupby(day).cumsum()
    df["vwap"] = (typical * vol).groupby(day).cumsum() / total.where(total > 0)
    levels = pd.DataFrame({"high": h.groupby(day).max(), "low": l.groupby(day).min()}).shift()
    df["ph"] = day.map(levels["high"])
    df["pl"] = day.map(levels["low"])
    return df, flat


def signals(df):
    """+1 achat, -1 vente, 0 rien, à la clôture de chaque bougie (les 5 ensemble)."""
    c, prev = df["Close"], df["Close"].shift()
    out = pd.Series(0, index=df.index)
    for g, level in ((1, df["ph"]), (-1, df["pl"])):
        ok = ((df["fast"] - df["slow"]) * g > 0) & ((c - df["vwap"]) * g > 0)
        ok &= ((df["rsi"] - 50) * g > 0) & ((df["rsi"] - 50) * g <= 20)
        ok &= ((c - level) * g > 0) & ((prev - level) * g <= 0)
        out[ok] = g
    return out.to_numpy()


def outcome(bars, entry, g, risk, spread):
    """(résultat net en R, heure de la bougie de sortie) ou None tant que le trade est ouvert."""
    sl, tp = entry - g * risk, entry + g * 2 * risk
    for n, (t, o, h, l, c) in enumerate(zip(bars.index, bars["Open"], bars["High"], bars["Low"], bars["Close"])):
        if ((l if g > 0 else h) - sl) * g <= 0:
            price = min(o, sl) if g > 0 else max(o, sl)
        elif ((h if g > 0 else l) - tp) * g >= 0:
            price = tp
        elif n == MAX_BARS - 1:
            price = c
        else:
            continue
        return float(((price - entry) * g - spread) / risk), t
    return None


def settle(t, closed, spread):
    """Met à jour le résultat d'un trade et celui du hasard."""
    bars = closed[closed.index >= pd.Timestamp(t["time"])]
    risk = abs(t["entry"] - t["sl"])
    same = outcome(bars, t["entry"], t["g"], risk, spread)
    other = outcome(bars, t["entry"], -t["g"], risk, spread)
    if t["status"] == "open" and same:
        t.update(status="closed", r=same[0], exit=same[1].isoformat())
    if t["status"] == "closed" and same and other:
        t["random"] = (same[0] + other[0]) / 2


def update(journal, frames, now):
    trades = journal.setdefault("trades", [])
    start = pd.Timestamp(journal["start"])
    for sym, raw in frames.items():
        closed_raw = raw[raw.index + HOUR <= now]
        if len(closed_raw) < 600:
            print(f"{sym} : historique trop court")
            continue
        closed, _ = indicators(closed_raw)
        spread = SPREAD[sym]
        mine = [t for t in trades if t["asset"] == sym]
        for t in mine:
            if "random" not in t:
                settle(t, closed, spread)
        sig = signals(closed)
        for i, when_ in enumerate(closed.index):
            entry_time = when_ + HOUR
            if sig[i] == 0 or entry_time < start:
                continue
            last = mine[-1] if mine else None
            if last and (last["status"] == "open" or when_ < pd.Timestamp(last["exit"])
                         or entry_time <= pd.Timestamp(last["time"])):
                continue
            later = raw[raw.index > when_]  # la bougie d'entrée peut être en cours : seul son prix d'ouverture sert
            if later.empty:
                continue
            g, risk, entry = int(sig[i]), 1.5 * float(closed["atr"].iloc[i]), float(later["Open"].iloc[0])
            if not risk >= 3 * spread:
                continue
            t = {"asset": sym, "g": g, "entry": entry, "sl": entry - g * risk, "tp": entry + g * 2 * risk,
                 "time": later.index[0].isoformat(), "status": "open"}
            settle(t, closed, spread)
            trades.append(t)
            mine.append(t)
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


def label(t):
    return f"{when(t['time'])} · {t['asset']} · {'ACHAT' if t['g'] > 0 else 'VENTE'} {t['entry']:.2f}"


def page(journal):
    trades = sorted(journal["trades"], key=lambda t: pd.Timestamp(t["time"]), reverse=True)
    closed = [t for t in trades if t["status"] == "closed"]
    both = [t for t in closed if "random" in t]
    rows = (stat("Les 5", [t["r"] for t in closed]) + stat("Hasard", [t["random"] for t in both])
            + stat("Écart", [t["r"] - t["random"] for t in both])
            + "".join(stat(s, [t["r"] for t in closed if t["asset"] == s]) for s in SPREAD))
    live = "".join(f"<li>{label(t)} · SL {t['sl']:.2f} · TP {t['tp']:.2f}</li>"
                   for t in trades if t["status"] == "open") or "<li>Aucune position ouverte.</li>"
    hist = "".join(f"<li>{label(t)} · <b>{t['r']:+.2f} R</b></li>" for t in closed[:60]) or "<li>Pas encore de trade clos.</li>"
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Démo 5 indicateurs</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:15px}}
table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #2a3242;padding:6px;text-align:left}}
li{{margin-bottom:8px}}.n{{color:#8b95a9;font-size:13px}}</style></head><body>
<h2>Démo 6 · EMA, VWAP, niveaux, RSI, ATR (H1)</h2>
<p class="n">Or, Nasdaq, Bitcoin, heures à Paris. Prix Yahoo, différents de ton MT5. Spread déduit, glissement et frais de nuit non comptés.
Aucun ordre réel. Mesure depuis le {when(journal['start'])}. Vérifié le {when(journal['checked'])}.
Référence du test : +0,05 R par trade, non validé.</p>
<table><tr><th></th><th>Trades clos</th><th>Par trade</th></tr>{rows}</table>
<h3>En cours</h3><ul>{live}</ul>
<h3>Historique (60 derniers)</h3><ul>{hist}</ul></body></html>"""


def main():
    now = datetime.now(timezone.utc)
    try:
        journal = json.loads((HERE / "or6_journal.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        journal = {"start": now.isoformat(), "trades": []}
    frames = {}
    for sym in SPREAD:
        try:
            df = e.dl(e.ASSETS[sym]["ticker"], "90d", "1h")
            df.index = pd.to_datetime(df.index, utc=True)
            frames[sym] = df[~df.index.duplicated()].sort_index().astype(float)
        except Exception as exc:
            print(f"{sym} : données indisponibles ({exc})")
    if not frames:
        raise SystemExit("Aucune donnée disponible")
    journal = update(journal, frames, now)
    (HERE / "or6_journal.json").write_text(json.dumps(journal, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "or6.html").write_text(page(journal), encoding="utf-8")


if __name__ == "__main__":
    main()
