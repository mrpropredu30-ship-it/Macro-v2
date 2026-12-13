"""Test de ta méthode : Fibo 61,8-78,6, prise de liquidité, confirmation, retour sur order block.

Aucune écriture dans le dépôt. Aucune information future n'est utilisée.
"""
import os

import pandas as pd

import engine as e

SPREAD = {"XAUUSD": 0.30, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
SWEEP_LOOKBACK = 20   # la prise de liquidité casse le plus bas/haut des 20 bougies précédentes
SWEEP_VALID = 12      # la confirmation doit suivre dans les 12 bougies
ORDER_VALID = 24      # l'ordre sur l'order block expire après 24 bougies
TARGETS = (2, 3, 4)
MA_FILTERS = {"Sans moyenne mobile": None, "EMA 50 / EMA 200": "cross", "Prix / EMA 200": "price"}


def trend_context(high_tf, step):
    """Pour chaque bougie de tendance clôturée : sens de structure, zone Fibo et moyennes."""
    ema50 = high_tf["Close"].ewm(span=50, adjust=False).mean()
    ema200 = high_tf["Close"].ewm(span=200, adjust=False).mean()
    rows, times = [], []
    for i in range(210, len(high_tf)):
        sub = high_tf.iloc[max(0, i - 299):i + 1]
        trend, events, _, _ = e.detect_structure(sub)
        row = None
        if events:
            origin = events[-1]["origin_i"]
            leg = sub.iloc[origin:]
            if events[-1]["dir"] == "BULLISH":
                lo, hi = float(sub["Low"].iloc[origin]), float(leg["High"].max())
                g, zone = 1, (hi - 0.786 * (hi - lo), hi - 0.618 * (hi - lo))
            else:
                hi, lo = float(sub["High"].iloc[origin]), float(leg["Low"].min())
                g, zone = -1, (lo + 0.618 * (hi - lo), lo + 0.786 * (hi - lo))
            price = float(high_tf["Close"].iloc[i])
            row = {"g": g, "zone": zone,
                   "cross": 1 if ema50.iloc[i] > ema200.iloc[i] else -1,
                   "price": 1 if price > ema200.iloc[i] else -1}
        rows.append(row)
        times.append(high_tf.index[i] + step)  # disponible seulement après la clôture
    return times, rows


def run(sym, low_tf, context, ma, target=2):
    """Rejoue les bougies d'entrée une par une."""
    times, rows = context
    o, h, l, c = (low_tf[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    atr = e.atr_series(low_tf).to_numpy(dtype=float)
    idx = low_tf.index
    step = idx.to_series().diff().median()
    where = pd.DatetimeIndex(times).searchsorted(idx + step, side="right") - 1
    done, sweep, order, pos = [], None, None, None
    for i in range(SWEEP_LOOKBACK + 1, len(low_tf)):
        if pos:
            g = pos["g"]
            if ((l[i] if g > 0 else h[i]) - pos["sl"]) * g <= 0:
                done.append(dict(pos, result="SL", closed_at=idx[i].isoformat()))
                pos = None
            elif ((h[i] if g > 0 else l[i]) - pos["tp1"]) * g >= 0:
                done.append(dict(pos, result="TP2", closed_at=idx[i].isoformat()))
                pos = None
            continue
        ctx = rows[where[i]] if where[i] >= 0 else None
        if not ctx or (ma and ctx[ma] != ctx["g"]):
            sweep = order = None
            continue
        g = ctx["g"]
        adverse, favour = (l[i], h[i]) if g > 0 else (h[i], l[i])
        if order:
            if order["g"] != g or i - order["i"] > ORDER_VALID:
                order = None
            elif (adverse - order["entry"]) * g <= 0:
                pos = dict(order, created_at=idx[i].isoformat())
                order = None
                if (adverse - pos["sl"]) * g <= 0:  # stop touché sur la bougie d'entrée
                    done.append(dict(pos, result="SL", closed_at=idx[i].isoformat()))
                    pos = None
                continue
            elif (favour - order["tp1"]) * g >= 0:
                order = None  # parti sans nous
        zlo, zhi = ctx["zone"]
        before = l[i - SWEEP_LOOKBACK:i].min() if g > 0 else h[i - SWEEP_LOOKBACK:i].max()
        if l[i] <= zhi and h[i] >= zlo and (adverse - before) * g < 0:
            sweep = {"g": g, "i": i}
        if not sweep or sweep["g"] != g or i - sweep["i"] > SWEEP_VALID or i == sweep["i"]:
            continue
        # Confirmation : bougie dans le bon sens qui clôture au-delà de la précédente.
        previous = h[i - 1] if g > 0 else l[i - 1]
        if (c[i] - o[i]) * g <= 0 or (c[i] - previous) * g <= 0:
            continue
        # Order block : dernière bougie contraire avant la confirmation.
        for j in range(i - 1, max(sweep["i"] - 4, 0), -1):
            if (c[j] - o[j]) * g < 0:
                entry = h[j] if g > 0 else l[j]
                sl = l[j] if g > 0 else h[j]
                floor = 0.5 * atr[i]  # évite un stop plus petit que le bruit
                if pd.notna(floor) and abs(entry - sl) < floor:
                    sl = entry - g * floor
                if (c[i] - entry) * g > 0 and abs(entry - sl) > 0:
                    order = {"sym": sym, "g": g, "i": i, "entry": entry, "sl": sl,
                             "tp1": entry + target * (entry - sl), "tp2": entry + target * (entry - sl)}
                    sweep = None
                break
    return done


def net(t):
    return e.trade_r(t) - SPREAD.get(t["sym"], 0.0) / abs(t["entry"] - t["sl"])


def line(label, trades):
    if not trades:
        return f"| {label} | 0 | - | - | - | - |"
    rs = pd.Series([net(t) for t in trades])
    wins = sum(t["result"] == "TP2" for t in trades)
    margin = 2 * rs.std() / len(rs) ** 0.5 if len(rs) > 1 else 0.0
    hours = pd.Series([(pd.Timestamp(t["closed_at"]) - pd.Timestamp(t["created_at"])).total_seconds() / 3600
                       for t in trades]).median()
    return (f"| {label} | {len(rs)} | {100 * wins / len(rs):.0f} % | {rs.sum():+.1f} R | "
            f"{rs.mean():+.2f} R (±{margin:.2f}) | {hours:.1f} h |")


HEAD = ["| Groupe | Trades | Réussite | Total | Par trade (marge) | Durée |", "|---|---|---|---|---|---|"]


def overview(title, results):
    out = [f"## {title}", ""] + HEAD
    out += [line(f"TP {k} R · {ma}", trades) for (k, ma), trades in results.items()]
    return out + [""]


def gold(title, results):
    """Détail de l'or : achats, ventes et années, sans moyenne mobile."""
    out = [f"## Or en détail : {title}", ""] + HEAD
    for (k, ma), trades in results.items():
        if ma != "Sans moyenne mobile":
            continue
        xau = [t for t in trades if t["sym"] == "XAUUSD"]
        out += [line(f"TP {k} R · tout", xau),
                line(f"TP {k} R · achats", [t for t in xau if t["g"] > 0]),
                line(f"TP {k} R · ventes", [t for t in xau if t["g"] < 0])]
        for year in sorted({t["created_at"][:4] for t in xau}):
            out.append(line(f"TP {k} R · {year}", [t for t in xau if t["created_at"][:4] == year]))
    return out + [""]


def by_asset(title, results):
    out = [f"## Par actif : {title}, sans moyenne mobile", ""] + HEAD
    for (k, ma), trades in results.items():
        if ma == "Sans moyenne mobile":
            out += [line(f"TP {k} R · {s}", [t for t in trades if t["sym"] == s]) for s in e.ASSETS]
    return out + [""]


def prepare(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def main():
    exact = {(k, ma): [] for k in TARGETS for ma in MA_FILTERS}
    long = {(k, ma): [] for k in TARGETS for ma in MA_FILTERS}
    notes = []
    for sym, cfg in e.ASSETS.items():
        print(f"Test {sym}...", flush=True)
        h1 = prepare(e.dl(cfg["ticker"], "730d", "1h"))
        m15 = prepare(e.dl(cfg["ticker"], "60d", "15m"))
        if len(h1) < 1000 or len(m15) < 500:
            notes.append(f"{sym} : données insuffisantes ({len(h1)} H1, {len(m15)} M15)")
            continue
        notes.append(f"{sym} : M15 depuis le {m15.index[0]:%d/%m/%Y}, H1 depuis le {h1.index[0]:%d/%m/%Y}")
        ctx_h1 = trend_context(h1, pd.Timedelta(hours=1))
        ctx_h4 = trend_context(e.resample_ohlc(h1, "4h"), pd.Timedelta(hours=4))
        for k in TARGETS:
            for name, ma in MA_FILTERS.items():
                exact[(k, name)] += run(sym, m15, ctx_h1, ma, k)
                long[(k, name)] += run(sym, h1, ctx_h4, ma, k)
    if not any(exact.values()) and not any(long.values()):
        raise SystemExit("Aucun trade : données indisponibles ?\n" + "\n".join(notes))
    out = ["# Test de ta méthode", "",
           "Zone Fibo, prise de liquidité, bougie de confirmation, retour sur order block, "
           "SL sous l'OB, TP à 2, 3 puis 4 R. Résultats après spread. Durée = durée médiane d'un trade.", ""]
    for title, results in (("H1 puis M15 (60 jours)", exact), ("H4 puis H1 (2 ans)", long)):
        out += overview(title, results) + gold(title, results) + by_asset(title, results)
    out += ["## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
