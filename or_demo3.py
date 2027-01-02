"""Démo 3 : cassure d'ouverture de New York, M15, 5 actifs, trois sorties testées côte à côte.

Zone = 4 bougies M15 à partir de 9 h 30 (New York). Entrée au close de la première bougie qui sort de la zone
(avant 15 h), sortie sur stop, objectif ou à la dernière bougie avant 16 h. Une seule cassure par jour et par actif.
Règles identiques au backtest. Prix des contrats à terme, spread déduit. Aucun ordre réel.
Écrit or3_journal.json et or3.html.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import engine as e

HERE = Path(__file__).resolve().parent
NY = "America/New_York"
ASSETS = {
    "Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Nasdaq": ("NQ=F", 2.0),
    "S&P 500": ("ES=F", 0.5), "EURUSD": ("EURUSD=X", 0.00008),
}
VARIANTS = {  # lettre : (objectif en R, stop au milieu de la zone, libellé)
    "A": (1.0, False, "Stop côté opposé, TP 1 R"),
    "B": (2.0, False, "Stop côté opposé, TP 2 R"),
    "C": (2.0, True, "Stop au milieu, TP 2 R"),
}
BAR = pd.Timedelta(minutes=15)


def day_trade(day, rule, spread):
    """Résultat d'un jour avec les bougies terminées : None, ou un trade (ouvert ou clos)."""
    mult, middle, _ = rule
    zone = day.between_time("09:30", "10:30", inclusive="left")
    after = day.between_time("10:30", "16:00", inclusive="left")
    if len(zone) < 4 or len(after) < 2:
        return None
    high, low = zone["High"].max(), zone["Low"].min()
    arr = after[["High", "Low", "Close"]].to_numpy()
    times = after.index
    complete = times[-1].strftime("%H:%M") == "15:45"
    for k in range(len(after) - 1):
        if times[k].strftime("%H:%M") >= "15:00":
            return None
        close = arr[k, 2]
        g = 1 if close > high else -1 if close < low else 0
        if not g:
            continue
        stop = (high + low) / 2 if middle else (low if g > 0 else high)
        risk = (close - stop) * g
        if risk < 3 * spread:
            return None
        target = close + g * mult * risk
        trade = {"g": g, "entry": float(close), "sl": float(stop), "tp": float(target),
                 "time": (times[k] + BAR).tz_convert("UTC").isoformat(), "status": "open"}
        exit_price = None
        for h, l, c in arr[k + 1:]:
            if ((l if g > 0 else h) - stop) * g <= 0:
                exit_price = stop
                break
            if ((h if g > 0 else l) - target) * g >= 0:
                exit_price = target
                break
        if exit_price is None and complete:
            exit_price = arr[-1, 2]
        if exit_price is not None:
            trade.update(status="closed", exit=float(exit_price),
                         r=float((exit_price - close) * g / risk - spread / risk))
        return trade
    return None


def update(journal, frames, now):
    """Recalcule les jours depuis le début à partir des bougies terminées ; les jours plus anciens sont conservés."""
    trades = journal.setdefault("trades", {})
    start = journal["start_day"]
    # Un actif retiré de la démo disparaît aussi des résultats.
    for key in [k for k, t in trades.items() if t["asset"] not in ASSETS]:
        del trades[key]
    for name, df in frames.items():
        spread = ASSETS[name][1]
        local = df[df.index + BAR <= now].copy()
        local.index = local.index.tz_convert(NY)
        for day_date, day in local.groupby(local.index.date):
            ds = day_date.isoformat()
            if ds < start or day.index[0].weekday() > 4:
                continue
            for letter, rule in VARIANTS.items():
                key = f"{name}|{letter}|{ds}"
                t = day_trade(day, rule, spread)
                if t:
                    trades[key] = dict(t, asset=name, var=letter, day=ds)
    journal["checked"] = now.isoformat()
    return journal


def stat(label, rs):
    if not rs:
        return f"<tr><td>{label}</td><td>0</td><td>-</td><td>-</td></tr>"
    s = pd.Series(rs)
    margin = f" ±{2 * s.std() / len(s) ** 0.5:.2f}" if len(s) > 1 else ""
    return (f"<tr><td>{label}</td><td>{len(s)}</td><td>{100 * (s > 0).mean():.0f} %</td>"
            f"<td>{s.mean():+.2f}{margin} R</td></tr>")


def when(iso):
    return pd.Timestamp(iso).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")


def price(asset, x):
    return f"{x:.5f}" if asset == "EURUSD" else f"{x:.2f}"


def page(journal):
    trades = sorted(journal["trades"].values(), key=lambda t: t["time"], reverse=True)
    closed = [t for t in trades if t["status"] == "closed"]
    rows = "".join(stat(f"{k}. {v[2]}", [t["r"] for t in closed if t["var"] == k]) for k, v in VARIANTS.items())
    if len(closed) >= 150:
        by = "".join(stat(a, [t["r"] for t in closed if t["asset"] == a and t["var"] == "B"]) for a in ASSETS)
        asset_table = (f"<h3>Par actif (variante B)</h3><table><tr><th></th><th>Trades</th><th>Gagnants</th>"
                       f"<th>Par trade</th></tr>{by}</table>")
    else:
        asset_table = f"<p class=n>Le détail par actif s'affichera à 150 trades clos ({len(closed)} pour l'instant).</p>"
    live = "".join(
        f"<li>{when(t['time'])} · {t['asset']} {t['var']} · {'ACHAT' if t['g'] > 0 else 'VENTE'} {price(t['asset'], t['entry'])}"
        f" · SL {price(t['asset'], t['sl'])} · TP {price(t['asset'], t['tp'])} · en cours</li>"
        for t in trades if t["status"] == "open") or "<li>Aucune position ouverte.</li>"
    hist = "".join(
        f"<li>{when(t['time'])} · {t['asset']} {t['var']} · {'ACHAT' if t['g'] > 0 else 'VENTE'} {price(t['asset'], t['entry'])}"
        f" · <b>{t['r']:+.2f} R</b></li>" for t in closed[:60]) or "<li>Pas encore de trade clos.</li>"
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Démo cassure NY</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:15px}}
table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #2a3242;padding:6px;text-align:left}}
li{{margin-bottom:8px}}.n{{color:#8b95a9;font-size:13px}}</style></head><body>
<h2>Démo 3 · cassure d'ouverture NY</h2>
<p class="n">Zone 9 h 30-10 h 30 (heure de New York), entrée à la première clôture M15 hors zone avant 15 h, sortie à 16 h au plus tard.
Pétrole retiré le 02/01/2027 (non tradé). Prix des contrats à terme, différents de ton MT5. Spread déduit. Aucun ordre réel. Mesure depuis le {journal['start_day']}.
Vérifié vers {when(journal['checked'])}. Objectif : 50 trades clos par variante avant de conclure.</p>
<table><tr><th></th><th>Trades</th><th>Gagnants</th><th>Par trade</th></tr>{rows}</table>
{asset_table}
<h3>En cours</h3><ul>{live}</ul>
<h3>Historique (60 derniers)</h3><ul>{hist}</ul></body></html>"""


def main():
    now = datetime.now(timezone.utc)
    try:
        journal = json.loads((HERE / "or3_journal.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        local = pd.Timestamp(now).tz_convert(NY)
        first = local.date() if local.strftime("%H:%M") < "09:30" else (local + timedelta(days=1)).date()
        journal = {"start_day": first.isoformat(), "trades": {}}
    frames = {}
    for name, (ticker, _) in ASSETS.items():
        try:
            df = e.dl(ticker, "20d", "15m")[["Open", "High", "Low", "Close"]].dropna()
            df.index = pd.to_datetime(df.index, utc=True)
            frames[name] = df
        except Exception as exc:
            print(f"{name} : données indisponibles ({exc})")
    if not frames:
        raise SystemExit("Aucune donnée disponible")
    journal = update(journal, frames, now)
    (HERE / "or3_journal.json").write_text(json.dumps(journal, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "or3.html").write_text(page(journal), encoding="utf-8")


if __name__ == "__main__":
    main()
