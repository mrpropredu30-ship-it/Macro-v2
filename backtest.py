"""Test inverse de ta méthode : mêmes signaux, mêmes entrées, sens contraire. Aucune écriture dans le dépôt.

Règles fixées avant de voir le résultat, sans aucun réglage :
- Origine : ta méthode, SL sous l'order block, TP 2 R (référence).
- Inverse miroir : sens contraire, le TP d'origine devient le SL et le SL d'origine devient le TP.
- Inverse 2 R : sens contraire, même distance de stop, TP 2 R.
Bougie d'entrée : l'ordre des prix est inconnu. Cas « prudent » : tout extrême qui touche le SL compte.
Cas « favorable » : le SL ne compte que si la bougie clôture au-delà. La réalité est entre les deux.
Spread déduit dans tous les cas, glissement non compté.
"""
import os

import pandas as pd

import engine as e

SPREAD = {"XAUUSD": 0.30, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
SWEEP_LOOKBACK = 20   # la prise de liquidité casse le plus bas/haut des 20 bougies précédentes
SWEEP_VALID = 12      # la confirmation doit suivre dans les 12 bougies
ORDER_VALID = 24      # l'ordre sur l'order block expire après 24 bougies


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


VARIANTS = ("Origine", "Inverse miroir", "Inverse 2 R")
CASES = ("prudent", "favorable")


def levels(signal, variant):
    """Sens, SL et TP d'une variante, pour le même prix d'entrée."""
    g, entry = signal["g"], signal["entry"]
    risk = abs(entry - signal["sl"])
    if variant == "Origine":
        return g, signal["sl"], entry + g * 2 * risk
    if variant == "Inverse miroir":
        return -g, entry + g * 2 * risk, signal["sl"]
    return -g, entry + g * risk, entry - g * 2 * risk


def outcome(signal, variant, case, bars):
    """Résultat net en R, ou None si le trade n'est pas terminé. SL prioritaire."""
    g, sl, tp = levels(signal, variant)
    entry = signal["entry"]
    risk = abs(entry - sl)
    start = bars.index.get_loc(pd.Timestamp(signal["created_at"]))
    high, low, close = (bars[k].to_numpy(dtype=float) for k in ("High", "Low", "Close"))
    for i in range(start, len(bars)):
        adverse = low[i] if g > 0 else high[i]
        if i == start and case == "favorable":
            adverse = close[i]
        if (adverse - sl) * g <= 0:
            result = -1.0
        elif i > start and ((high[i] if g > 0 else low[i]) - tp) * g >= 0:
            result = abs(tp - entry) / risk
        else:
            continue
        return result - SPREAD[signal["sym"]] / risk
    return None


def cell(rs):
    if len(rs) < 2:
        return f"{len(rs)} | - | -"
    s = pd.Series(rs)
    return f"{len(s)} | {100 * (s > 0).mean():.0f} % | {s.mean():+.2f} R (±{2 * s.std() / len(s) ** 0.5:.2f})"


def report(title, data):
    """data : liste de (signal, bougies). Verdict fixé à l'avance."""
    out = [f"## {title}", "", "| Variante | Trades | Gagnants | Par trade (marge) | 1re moitié | 2e moitié | Actifs positifs | Verdict |",
           "|---|---|---|---|---|---|---|---|"]
    data = sorted(data, key=lambda x: pd.Timestamp(x[0]["created_at"]))
    for variant in VARIANTS:
        for case in CASES:
            rows = [(s, outcome(s, variant, case, bars)) for s, bars in data]
            rows = [(s, r) for s, r in rows if r is not None]
            rs = [r for _, r in rows]
            if len(rs) < 2:
                out.append(f"| {variant} ({case}) | {cell(rs)} | - | - | - | trop peu de trades |")
                continue
            half = len(rs) // 2
            means = [sum(x) / len(x) for x in (rs[:half], rs[half:])]
            syms = {s["sym"] for s, _ in rows}
            positive = sum(sum(r for s, r in rows if s["sym"] == y) > 0 for y in syms)
            ok = sum(rs) > 0 and min(means) > 0 and positive >= 4
            out.append(f"| {variant} ({case}) | {cell(rs)} | {means[0]:+.2f} | {means[1]:+.2f} | "
                       f"{positive}/{len(syms)} | {'passe' if ok else 'échoue'} |")
    return out + [""]


def prepare(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def main():
    short, long, notes = [], [], []
    for sym, cfg in e.ASSETS.items():
        print(f"Test {sym}...", flush=True)
        h1 = prepare(e.dl(cfg["ticker"], "730d", "1h"))
        m15 = prepare(e.dl(cfg["ticker"], "60d", "15m"))
        if len(h1) < 1000 or len(m15) < 500:
            notes.append(f"{sym} : données insuffisantes ({len(h1)} H1, {len(m15)} M15)")
            continue
        notes.append(f"{sym} : M15 depuis le {m15.index[0]:%d/%m/%Y}, H1 depuis le {h1.index[0]:%d/%m/%Y}")
        h4 = prepare(e.resample_ohlc(h1, "4h"))
        short += [(t, m15) for t in run(sym, m15, trend_context(h1, pd.Timedelta(hours=1)), None, 2)]
        long += [(t, h1) for t in run(sym, h1, trend_context(h4, pd.Timedelta(hours=4)), None, 2)]
    if not short and not long:
        raise SystemExit("Aucun trade : données indisponibles ?\n" + "\n".join(notes))
    out = ["# Test inverse de ta méthode", "",
           "Une variante « passe » si elle est positive au total, sur les deux moitiés et sur au moins 4 actifs. "
           "Une piste sérieuse doit passer même en cas prudent. Passer seulement en cas favorable ne prouve rien.", ""]
    out += report("H1 puis M15 (60 jours)", short) + report("H4 puis H1 (2 ans)", long)
    out += ["## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
