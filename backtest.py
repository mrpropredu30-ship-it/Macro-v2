"""Backtest du moteur (engine.py) sur des bougies H1. Aucune écriture dans le dépôt.

À chaque heure, le moteur ne voit que les bougies déjà clôturées, puis le suivi
normal (entrée, SL, TP) est appliqué aux bougies suivantes.
"""
import os

import pandas as pd

import engine as e

DAYS = int(os.environ.get("BACKTEST_DAYS", "365"))
# Coût aller-retour supposé (spread), en prix. À ajuster selon ton courtier.
SPREAD = {"XAUUSD": 0.30, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
REAL_DL = e.dl


def run_symbol(sym, cfg, h1):
    """Rejoue l'historique d'un actif et renvoie les trades terminés."""
    h1 = h1.copy()
    h1.index = pd.to_datetime(h1.index, utc=True)
    hour = pd.Timedelta(hours=1)
    start = max(h1.index[-1] - pd.Timedelta(days=DAYS), h1.index[0] + pd.Timedelta(days=45))
    first = int(h1.index.searchsorted(start))
    log, done, seen = {}, {}, set()
    view = {}
    e.dl = lambda ticker, period, interval: view.get(interval, view["1h"])
    errors = 0
    try:
        for i in range(first, len(h1)):
            now = (h1.index[i] + hour).to_pydatetime()
            past = h1.iloc[max(0, i - 4400):i + 1]  # environ 180 jours
            view["1h"] = past.tail(500)
            view["15m"] = past.tail(240)  # H1 à la place du M15 (historique trop court)
            view["5m"] = past.tail(1)
            view["4h"] = e.resample_ohlc(past.tail(1100), "4h").tail(360)
            view["1d"] = e.resample_ohlc(past, "1D")
            setups = {}
            try:
                res = e.analyze_technicals(sym, cfg, {})
                s = res.get("setup") or {}
                if not s.get("error") and f"{sym}_{s.get('setup_id')}" not in seen:
                    setups[sym] = s
            except Exception as exc:
                errors += 1
                if errors <= 3:
                    print(f"[WARN] {sym} {now} : {exc}")
            log = e.update_trade_log(log, setups, {sym: past.tail(1)}, {}, "", [], [], now)
            for key in [k for k, t in log.items() if t.get("status") == "closed"]:
                t = log.pop(key)
                seen.add(key)
                done[f"{key}_{t.get('created_at')}"] = t
    finally:
        e.dl = REAL_DL
    if errors:
        print(f"[WARN] {sym} : {errors} heures ignorées sur erreur")
    return list(done.values())


def cost_r(t):
    return SPREAD.get(t["sym"], 0.0) / abs(float(t["entry"]) - float(t["sl"]))


def line(label, trades):
    closed = [t for t in trades if t.get("result") in (e.WIN_RESULTS | e.LOSS_RESULTS)]
    if not closed:
        return f"| {label} | 0 | - | - | - |"
    wins = sum(t["result"] in e.WIN_RESULTS for t in closed)
    net = sum(e.trade_r(t) - cost_r(t) for t in closed)
    return (f"| {label} | {len(closed)} | {100 * wins / len(closed):.0f} % | "
            f"{net:+.1f} R | {net / len(closed):+.2f} R |")


def table(title, groups):
    head = [f"### {title}", "", "| Groupe | Trades | Réussite | Total net | Par trade |",
            "|---|---|---|---|---|"]
    return head + [line(k, v) for k, v in groups] + [""]


def report(trades, periods):
    trades = sorted(trades, key=lambda t: t.get("created_at") or "")
    half = len(trades) // 2
    confs = sorted({c for t in trades for c in t.get("entry_confluences") or []})
    out = [f"## Backtest sur {DAYS} jours (H1)", "", "Résultats après spread supposé. 1 R = le risque d'un trade.", ""]
    out += table("Global", [("Tous", trades)])
    out += table("Par actif", [(s, [t for t in trades if t["sym"] == s]) for s in e.ASSETS])
    out += table("Stabilité", [("1re moitié", trades[:half]), ("2e moitié", trades[half:])])
    out += table("Par score (sans DXY)", [
        ("70 et plus", [t for t in trades if (t.get("confidence_score") or 0) >= 70]),
        ("Moins de 70", [t for t in trades if (t.get("confidence_score") or 0) < 70])])
    out += table("Par sens", [(b, [t for t in trades if t.get("bias") == b]) for b in ("BULLISH", "BEARISH")])
    out += table("Par confluence", [(c, [t for t in trades if c in (t.get("entry_confluences") or [])]) for c in confs])
    out += ["### Données utilisées", ""] + [f"- {p}" for p in periods]
    return "\n".join(out)


def main():
    trades, periods = [], []
    for sym, cfg in e.ASSETS.items():
        h1 = REAL_DL(cfg["ticker"], "730d", "1h")
        if len(h1) < 2000:
            periods.append(f"{sym} : données insuffisantes ({len(h1)} bougies)")
            continue
        periods.append(f"{sym} : {len(h1)} bougies jusqu'au {h1.index[-1]:%d/%m/%Y}")
        print(f"Backtest {sym}...", flush=True)
        trades += run_symbol(sym, cfg, h1)
    if not trades:
        raise SystemExit("Aucun trade : données indisponibles ?\n" + "\n".join(periods))
    text = report(trades, periods)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
