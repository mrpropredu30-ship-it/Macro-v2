"""Comparaison de variantes sur des bougies H1. Aucune écriture dans le dépôt.

À chaque heure, le moteur ne voit que les bougies déjà clôturées, puis le suivi
normal (entrée, SL, TP) est appliqué aux bougies suivantes.
"""
import os

import pandas as pd

import engine as e

DAYS = int(os.environ.get("BACKTEST_DAYS", "670"))
# Coût aller-retour supposé (spread), en prix. À ajuster selon ton courtier.
SPREAD = {"XAUUSD": 0.30, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
REAL_DL = e.dl


VARIANTS = {
    "A. Actuelle": {},
    "B. Tendance journalière": {"trend": True},
    "C. Un seul TP à 2 R": {"tp2r": True},
    "D. Confirmation puis TP 2 R": {"confirm": True},
    "E. Tendance + TP 2 R": {"trend": True, "tp2r": True},
    "F. Tendance + confirmation": {"trend": True, "confirm": True},
    "G. Filtre dollar + taux": {"macro": True},
    "H. Dollar + taux + confirmation": {"macro": True, "confirm": True},
    "I. Dollar + taux + tendance + confirmation + TP 2 R": {"macro": True, "trend": True, "confirm": True},
}
HOUR = pd.Timedelta(hours=1)
CLOSED = e.WIN_RESULTS | e.LOSS_RESULTS


def macro_history():
    """Direction quotidienne du dollar et des taux, jour par jour."""
    out = {}
    for key, ticker in (("dollar", "DX-Y.NYB"), ("rates", "^TNX")):
        close = REAL_DL(ticker, "5y", "1d")["Close"].dropna()
        close.index = pd.to_datetime(close.index, utc=True)
        if len(close) < 200:
            raise SystemExit(f"Historique macro indisponible : {ticker}")
        out[key] = (close > close.rolling(20).mean()).map({True: 1, False: -1})
    return out


def filtered(sym, bias, rules, trend, now, macro):
    """Vrai si les règles de la variante interdisent ce setup."""
    if rules.get("trend") and bias != trend:
        return True
    if not rules.get("macro"):
        return False
    # Uniquement les clôtures des jours précédents : aucune information future.
    past = {k: v[v.index < now.normalize()] for k, v in macro.items()}
    values = {k: int(v.iloc[-1]) if len(v) else 0 for k, v in past.items()}
    return e.macro_vote(sym, bias, values["dollar"], values["rates"]) < 0


def collect_signals(sym, cfg, h1):
    """Calcule une seule fois, heure par heure, le setup que le moteur aurait affiché."""
    start = max(h1.index[-1] - pd.Timedelta(days=DAYS), h1.index[0] + pd.Timedelta(days=45))
    first = int(h1.index.searchsorted(start))
    # Tendance : dernière clôture journalière terminée contre sa moyenne sur 50 jours.
    daily = h1["Close"].resample("1D").last().dropna()
    side = (daily > daily.rolling(50, min_periods=20).mean()).map({True: "BULLISH", False: "BEARISH"})
    view, out, errors = {}, [], 0
    e.dl = lambda ticker, period, interval: view.get(interval, view["1h"])
    try:
        for i in range(first, len(h1)):
            past = h1.iloc[max(0, i - 4400):i + 1]
            view["1h"] = past.tail(500)
            view["15m"] = past.tail(240)
            view["5m"] = past.tail(1)
            view["4h"] = e.resample_ohlc(past.tail(1100), "4h").tail(360)
            view["1d"] = e.resample_ohlc(past, "1D")
            setup = None
            try:
                s = e.analyze_technicals(sym, cfg, {}).get("setup") or {}
                if not s.get("error"):
                    setup = s
            except Exception as exc:
                errors += 1
                if errors <= 3:
                    print(f"[WARN] {sym} {h1.index[i]} : {exc}")
            before = side[side.index < h1.index[i].normalize()]
            out.append((i, setup, before.iloc[-1] if len(before) else None))
    finally:
        e.dl = REAL_DL
    if errors:
        print(f"[WARN] {sym} : {errors} heures ignorées sur erreur")
    return out


def two_r(setup):
    ob = dict(setup["ob"])
    target = ob["entry_ref"] + 2 * (ob["entry_ref"] - ob["sl_ref"])
    if (setup["price"] - target) * (ob["entry_ref"] - ob["sl_ref"]) >= 0:
        return None  # objectif déjà dépassé : aucun ordre à poser
    ob["tp1_ref"] = ob["tp2_ref"] = target
    return dict(setup, ob=ob)


def run_limit(sym, h1, signals, rules, macro):
    """Ordre limite à l'entrée : même suivi que le moteur en direct."""
    log, done, seen = {}, [], set()
    for i, setup, trend in signals:
        setups = {}
        if setup and f"{sym}_{setup.get('setup_id')}" not in seen:
            if not filtered(sym, setup["bias"], rules, trend, h1.index[i], macro):
                chosen = two_r(setup) if rules.get("tp2r") else setup
                if chosen:
                    setups[sym] = chosen
        now = (h1.index[i] + HOUR).to_pydatetime()
        log = e.update_trade_log(log, setups, {sym: h1.iloc[i:i + 1]}, {}, "", [], [], now)
        for key in [k for k, t in log.items() if t.get("status") == "closed"]:
            seen.add(key)
            done.append(log.pop(key))
    return done


def run_confirm(sym, h1, signals, rules, macro):
    """Attend le retour à l'entrée puis une bougie H1 dans le bon sens ; entrée à sa clôture."""
    done, used, watch, pos = [], set(), None, None
    for i, setup, trend in signals:
        bar, t = h1.iloc[i], h1.index[i]
        o, h, l, c = (float(bar[k]) for k in ("Open", "High", "Low", "Close"))
        if pos:
            g = pos["g"]
            if ((l if g > 0 else h) - pos["sl"]) * g <= 0:
                pos["result"] = "SL"
            elif ((h if g > 0 else l) - pos["tp1"]) * g >= 0:
                pos["result"] = "TP2"
            if pos.get("result"):
                done.append(pos)
                pos = None
        elif watch:
            g = watch["g"]
            if ((l if g > 0 else h) - watch["sl"]) * g <= 0 or t - watch["since"] > pd.Timedelta(hours=72):
                used.add(watch["id"])
                watch = None
            else:
                watch["touched"] = watch["touched"] or ((l if g > 0 else h) - watch["entry"]) * g <= 0
                if watch["touched"] and (c - o) * g > 0 and (c - watch["sl"]) * g > 0:
                    used.add(watch["id"])
                    if e.market_is_open(sym, (t + HOUR).to_pydatetime()):
                        pos = {"sym": sym, "g": g, "entry": c, "sl": watch["sl"],
                               "tp1": c + 2 * (c - watch["sl"]), "tp2": c + 2 * (c - watch["sl"]),
                               "created_at": (t + HOUR).isoformat()}
                    watch = None
        # Le setup de cette heure ne sert qu'à partir de la bougie suivante.
        if not pos and setup and setup.get("setup_id") not in used:
            if not filtered(sym, setup["bias"], rules, trend, t, macro):
                if not watch or watch["id"] != setup["setup_id"]:
                    watch = {"id": setup["setup_id"], "g": 1 if setup["bias"] == "BULLISH" else -1,
                             "entry": setup["ob"]["entry_ref"], "sl": setup["ob"]["sl_ref"],
                             "since": t, "touched": False}
    return done


def cost_r(t):
    return SPREAD.get(t["sym"], 0.0) / abs(float(t["entry"]) - float(t["sl"]))


def summary(trades):
    rs = [e.trade_r(t) - cost_r(t) for t in trades if t.get("result") in CLOSED]
    if not rs:
        return {"n": 0, "win": 0.0, "total": 0.0, "avg": 0.0, "margin": 0.0}
    wins = sum(t.get("result") in e.WIN_RESULTS for t in trades)
    margin = 2 * pd.Series(rs).std() / len(rs) ** 0.5 if len(rs) > 1 else 0.0
    return {"n": len(rs), "win": 100 * wins / len(rs), "total": sum(rs), "avg": sum(rs) / len(rs),
            "margin": margin}


def report(results, cut, periods):
    older = {k: summary([t for t in v if pd.Timestamp(t["created_at"]) < cut]) for k, v in results.items()}
    newer = {k: summary([t for t in v if pd.Timestamp(t["created_at"]) >= cut]) for k, v in results.items()}
    out = ["## Comparaison des variantes (H1)", "",
           f"Résultats après spread. La variante est choisie avant le {cut:%d/%m/%Y}, puis vérifiée après.", ""]
    for title, data in (("Période de choix", older), ("Période de vérification", newer)):
        out += [f"### {title}", "", "| Variante | Trades | Réussite | Total | Par trade |", "|---|---|---|---|---|"]
        out += [f"| {k} | {s['n']} | {s['win']:.0f} % | {s['total']:+.1f} R | {s['avg']:+.2f} R |" for k, s in data.items()]
        out += [""]
    eligible = [k for k in older if older[k]["n"] >= 50] or list(older)
    best = max(eligible, key=lambda k: older[k]["avg"])
    a, b = older[best], newer[best]
    if a["avg"] > 0 and b["avg"] - b["margin"] > 0:
        verdict = "Encourageant : à tester maintenant en démo."
    elif a["avg"] > 0 and b["avg"] > 0:
        verdict = "Positif mais trop faible pour exclure le hasard."
    else:
        verdict = "Pas d'avantage démontré : ne pas trader avec de l'argent réel."
    out += ["### Verdict", "", f"Variante choisie : **{best}**", "",
            f"Vérification : {b['avg']:+.2f} R par trade (marge ±{b['margin']:.2f}) sur {b['n']} trades.", "",
            f"**{verdict}**", "", "### Données utilisées", ""] + [f"- {p}" for p in periods]
    return "\n".join(out)


def main():
    results = {k: [] for k in VARIANTS}
    periods, starts, ends = [], [], []
    macro = macro_history()
    for sym, cfg in e.ASSETS.items():
        h1 = REAL_DL(cfg["ticker"], "730d", "1h")
        if len(h1) < 2000:
            periods.append(f"{sym} : données insuffisantes ({len(h1)} bougies)")
            continue
        h1 = h1.copy()
        h1.index = pd.to_datetime(h1.index, utc=True)
        print(f"Calcul des setups {sym}...", flush=True)
        signals = collect_signals(sym, cfg, h1)
        starts.append(h1.index[signals[0][0]])
        ends.append(h1.index[-1])
        periods.append(f"{sym} : {starts[-1]:%d/%m/%Y} au {ends[-1]:%d/%m/%Y}")
        for name, rules in VARIANTS.items():
            run = run_confirm if rules.get("confirm") else run_limit
            results[name] += run(sym, h1, signals, rules, macro)
    if not any(results.values()):
        raise SystemExit("Aucun trade : données indisponibles ?\n" + "\n".join(periods))
    first, last = min(starts), max(ends)
    text = report(results, first + (last - first) / 2, periods)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
