"""Alpha Agent : quatre cerveaux (testeur, analyste, veilleur, exécuteur) et une mémoire commune.

Lit le terminal (data.json, ia_journal.json), écrit agent_memory.json et agent.html.
Aucun ordre réel : l'exécuteur ne tient qu'un compte papier. Aucun code ne se connecte à un courtier.

Contrôles contre les faux gagnants :
  1. recherche sur les 60 % les plus anciens ;
  2. validation sur les 20 % suivants ;
  3. examen final sur les 20 % restants, seuil relevé à chaque nouvel examen ;
  4. démo sur des bougies nouvelles avant d'être dite « confirmée ».
"""
import html
import json
import os
import random
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import engine as e

HERE = Path(__file__).resolve().parent
MEMORY = HERE / "agent_memory.json"
SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
# +1 : l'actif monte avec le dollar ; -1 : il monte quand le dollar baisse
DOLLAR = {"XAUUSD": -1, "NAS100": -1, "BTCUSD": -1, "EURUSD": -1, "GBPUSD": -1, "USDJPY": 1}
STEP = {"H1": pd.Timedelta(hours=1), "H4": pd.Timedelta(hours=4), "D1": pd.Timedelta(days=1)}
HOLD = 48
EXITS = [(1.0, 1.0), (1.0, 2.0), (1.5, 1.5), (1.5, 2.0), (1.5, 3.0), (2.0, 2.0)]  # (stop en ATR, TP en R)
BUDGET = float(os.environ.get("AGENT_BUDGET", "420"))  # secondes de recherche par passage
DEMO_TRADES, MAX_DEMO = 100, 30
# compte papier
CAPITAL, RISK, MAX_OPEN, DAY_LOSS = 100_000.0, 0.0025, 3, 0.02


# ====================================================================== données
def load_prices(now):
    frames = {"H1": {}, "H4": {}, "D1": {}}
    for sym, cfg in e.ASSETS.items():
        try:
            h1 = clean(e.dl(cfg["ticker"], "730d", "1h"))
            d1 = clean(e.dl(cfg["ticker"], "10y", "1d"))
            if len(h1) < 1500 or len(d1) < 700:
                raise ValueError(f"historique trop court ({len(h1)} H1, {len(d1)} D1)")
            h4 = h1.resample("4h").agg({"Open": "first", "High": "max", "Low": "min",
                                        "Close": "last", "Volume": "sum"}).dropna()
            for tf, df in (("H1", h1), ("H4", h4), ("D1", d1)):
                frames[tf][sym] = df[df.index + STEP[tf] <= now]  # bougies clôturées seulement
        except Exception as exc:
            print(f"{sym} : données indisponibles ({exc})")
    return frames


def clean(df):
    if df.empty:
        return df
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    if "Volume" not in df:
        df["Volume"] = 0.0
    return df[~df.index.duplicated()].sort_index()


def load_macro():
    """Clôtures journalières dollar, taux, VIX. Décalées d'un jour : jamais de regard vers le futur."""
    out = {}
    for key, ticker in e.MACRO_TICKERS.items():
        try:
            df = clean(e.dl(ticker, "10y", "1d"))
            close = df["Close"]
            trend = np.sign(close - close.rolling(20).mean())
            trend.index = trend.index.normalize() + pd.Timedelta(days=1, hours=23)
            level = close.copy()
            level.index = trend.index
            out[key] = (trend, level)
        except Exception as exc:
            print(f"{key} : indisponible ({exc})")
    return out


def asof(series, when):
    """Dernière valeur connue à chaque instant de `when`."""
    pos = series.index.searchsorted(when, side="right") - 1
    values = series.to_numpy(dtype=float)
    return np.where(pos >= 0, values[np.clip(pos, 0, None)], np.nan)


# ====================================================================== briques
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def wilder(s, n=14):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def figures(h, l, c, atr, k=3):
    """Figures chartistes. Un pivot n'est connu que k bougies après sa formation."""
    n = len(c)
    out = {name: (np.zeros(n, bool), np.zeros(n, bool))
           for name in ("Double sommet/creux", "Épaule-tête-épaule", "Triangle cassé", "Drapeau cassé")}
    highs, lows = [], []
    for i in range(2 * k, n):
        p = i - k
        if h[p] == h[p - k:i + 1].max():
            highs.append((p, h[p]))
        if l[p] == l[p - k:i + 1].min():
            lows.append((p, l[p]))
        a = atr[i]
        if not a > 0:
            continue
        crosses_up = lambda x: c[i - 1] <= x < c[i]
        crosses_down = lambda x: c[i - 1] >= x > c[i]
        if len(lows) >= 2 and abs(lows[-1][1] - lows[-2][1]) < 0.4 * a and lows[-1][0] - lows[-2][0] >= 5:
            if crosses_up(h[lows[-2][0]:lows[-1][0] + 1].max()):
                out["Double sommet/creux"][0][i] = True
        if len(highs) >= 2 and abs(highs[-1][1] - highs[-2][1]) < 0.4 * a and highs[-1][0] - highs[-2][0] >= 5:
            if crosses_down(l[highs[-2][0]:highs[-1][0] + 1].min()):
                out["Double sommet/creux"][1][i] = True
        if len(highs) >= 3:
            x, y, z = (v for _, v in highs[-3:])
            if y > max(x, z) + 0.5 * a and abs(x - z) < a and crosses_down(l[highs[-3][0]:highs[-1][0] + 1].min()):
                out["Épaule-tête-épaule"][1][i] = True
        if len(lows) >= 3:
            x, y, z = (v for _, v in lows[-3:])
            if y < min(x, z) - 0.5 * a and abs(x - z) < a and crosses_up(h[lows[-3][0]:lows[-1][0] + 1].max()):
                out["Épaule-tête-épaule"][0][i] = True
        if len(highs) >= 2 and len(lows) >= 2 and highs[-1][1] < highs[-2][1] and lows[-1][1] > lows[-2][1]:
            out["Triangle cassé"][0][i] = crosses_up(highs[-1][1])
            out["Triangle cassé"][1][i] = crosses_down(lows[-1][1])
        if i >= 20:
            push = c[i - 8] - c[i - 20]
            top, bottom = h[i - 8:i].max(), l[i - 8:i].min()
            if top - bottom < 0.5 * abs(push) and abs(push) > 3 * a:
                out["Drapeau cassé"][0][i] = push > 0 and crosses_up(top)
                out["Drapeau cassé"][1][i] = push < 0 and crosses_down(bottom)
    return out


def bricks(df, tf, sym, macro):
    """Renvoie (déclencheurs, filtres, atr). Chaque brique = (signal achat, signal vente)."""
    o, h, l, c, v = (df[x] for x in ("Open", "High", "Low", "Close", "Volume"))
    prev = c.shift()
    atr = wilder(pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1))
    move = c.diff()
    rsi = 100 * wilder(move.clip(lower=0)) / (wilder(move.clip(lower=0)) + wilder((-move).clip(lower=0)))
    e9, e20, e50, e200 = (ema(c, n) for n in (9, 20, 50, 200))
    macd = ema(c, 12) - ema(c, 26)
    signal = ema(macd, 9)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    top, bot = mid + 2 * sd, mid - 2 * sd
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    stoch = (100 * (c - lo14) / (hi14 - lo14)).rolling(3).mean()
    up, down = h.diff().clip(lower=0), (-l.diff()).clip(lower=0)
    plus, minus = wilder(up.where(up > down, 0)), wilder(down.where(down > up, 0))
    adx = wilder(100 * (plus - minus).abs() / (plus + minus))
    hi20, lo20 = h.rolling(20).max().shift(), l.rolling(20).min().shift()
    body, size = c - o, (h - l).replace(0, np.nan)
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l

    def cross(a, b):
        return (a > b) & (a.shift() <= b.shift()), (a < b) & (a.shift() >= b.shift())

    def level(s, x):
        return pd.Series(x, index=s.index)

    trig = {
        "Croisement EMA 9/20": cross(e9, e20),
        "Croisement EMA 50/200": cross(e50, e200),
        "Retour sur EMA 20": ((l <= e20) & (c > e20) & (body > 0), (h >= e20) & (c < e20) & (body < 0)),
        "Croisement MACD": cross(macd, signal),
        "RSI sort de 30/70": (cross(rsi, level(rsi, 30))[0], cross(rsi, level(rsi, 70))[1]),
        "RSI traverse 50": cross(rsi, level(rsi, 50)),
        "Stochastique 20/80": (cross(stoch, level(stoch, 20))[0], cross(stoch, level(stoch, 80))[1]),
        "Retour dans Bollinger": (cross(c, bot)[0], cross(c, top)[1]),
        "Cassure Bollinger": (cross(c, top)[0], cross(c, bot)[1]),
        "Cassure 20 bougies": ((c > hi20) & (prev <= hi20.shift()), (c < lo20) & (prev >= lo20.shift())),
        "Prise de liquidité": ((l < lo20) & (c > lo20), (h > hi20) & (c < hi20)),
        "Avalement": ((body.shift() < 0) & (body > 0) & (c > o.shift()) & (o <= prev),
                      (body.shift() > 0) & (body < 0) & (c < o.shift()) & (o >= prev)),
        "Marteau / étoile filante": ((lower > 0.6 * size) & (upper < 0.15 * size),
                                     (upper > 0.6 * size) & (lower < 0.15 * size)),
        "Doji retourné": ((body.shift().abs() < 0.1 * size.shift()) & (c > h.shift()),
                          (body.shift().abs() < 0.1 * size.shift()) & (c < l.shift())),
        "Étoile du matin/soir": (
            (body.shift(2) < -0.5 * atr) & (body.shift().abs() < 0.3 * atr) & (c > o.shift(2) + body.shift(2) / -2),
            (body.shift(2) > 0.5 * atr) & (body.shift().abs() < 0.3 * atr) & (c < o.shift(2) + body.shift(2) / -2)),
        "Inside bar cassée": (((h.shift() <= h.shift(2)) & (l.shift() >= l.shift(2)) & (c > h.shift(2))),
                              ((h.shift() <= h.shift(2)) & (l.shift() >= l.shift(2)) & (c < l.shift(2)))),
        "Trois bougies": ((body > 0) & (body.shift() > 0) & (body.shift(2) > 0),
                          (body < 0) & (body.shift() < 0) & (body.shift(2) < 0)),
        "FVG": ((l > h.shift(2)) & (body.shift() > atr), (h < l.shift(2)) & (body.shift() < -atr)),
    }
    trig = {k: (a.to_numpy(bool), b.to_numpy(bool)) for k, (a, b) in trig.items()}
    trig.update(figures(h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), atr.to_numpy(float)))

    both = lambda s: (s.to_numpy(bool), s.to_numpy(bool))
    calm = atr / atr.rolling(200).mean()
    filt = {
        "avec la tendance EMA 200": (c > e200, c < e200),
        "contre la tendance EMA 200": (c < e200, c > e200),
        "EMA 50 au-dessus/dessous 200": (e50 > e200, e50 < e200),
        "RSI du bon côté": (rsi > 50, rsi < 50),
        "RSI pas étiré": (rsi < 65, rsi > 35),
        "MACD du bon côté": (macd > signal, macd < signal),
    }
    filt = {k: (a.to_numpy(bool), b.to_numpy(bool)) for k, (a, b) in filt.items()}
    filt.update({"marché en tendance (ADX)": both(adx > 25), "marché en range (ADX)": both(adx < 20),
                 "volatilité calme": both(calm < 1), "volatilité forte": both(calm > 1.2)})
    if (v > 0).mean() > 0.8:
        filt["volume fort"] = both(v > 1.3 * v.rolling(20).mean())
        day = df.index.date
        vwap = ((h + l + c) / 3 * v).groupby(day).cumsum() / v.groupby(day).cumsum().replace(0, np.nan)
        if tf != "D1":
            filt["du bon côté du VWAP"] = ((c > vwap).to_numpy(), (c < vwap).to_numpy())
    closes = df.index + STEP[tf]
    # tendance de l'unité supérieure, connue seulement après sa clôture
    rule, delay = ("D", pd.Timedelta(days=1)) if tf != "D1" else ("W-SUN", pd.Timedelta(days=1))
    big = c.resample(rule).last().dropna()
    way = np.sign(big - ema(big, 20))
    way.index = way.index + delay
    higher = asof(way, closes)
    filt["avec l'unité supérieure"] = (higher > 0, higher < 0)
    if tf != "D1":
        hour = df.index.tz_convert("Europe/London").hour
        for name, lo, hi in (("session de Londres", 7, 12), ("session de New York", 13, 18), ("session asiatique", 0, 7)):
            inside = np.asarray((hour >= lo) & (hour < hi))
            filt[name] = (inside, inside)
    if "DXY" in macro:
        usd = asof(macro["DXY"][0], closes) * DOLLAR[sym]
        filt["dollar favorable"] = (usd > 0, usd < 0)
    if "US10Y" in macro:
        rates = asof(macro["US10Y"][0], closes) * DOLLAR[sym]
        filt["taux favorables"] = (rates > 0, rates < 0)
    if "VIX" in macro:
        vix = asof(macro["VIX"][1], closes)
        filt["VIX bas"] = (vix < 18, vix < 18)
        filt["VIX haut"] = (vix > 22, vix > 22)
    return trig, filt, atr.to_numpy(float)


def outcomes(df, sym, atr, k, tp):
    """Résultat net en R pour une entrée après CHAQUE bougie, à l'achat et à la vente."""
    o, h, l, c = (df[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    n = len(c)
    pad = lambda a: sliding_window_view(np.concatenate([a, np.full(HOLD, np.nan)]), HOLD)[1:n + 1]
    wo, wh, wl, wc = (pad(a) for a in (o, h, l, c))
    entry, risk = wo[:, 0], k * atr
    out = []
    for g in (1, -1):
        sl, target = entry - g * risk, entry + g * tp * risk
        with np.errstate(invalid="ignore"):
            stop = (wl <= sl[:, None]) if g > 0 else (wh >= sl[:, None])
            win = (wh >= target[:, None]) if g > 0 else (wl <= target[:, None])
        i = np.where(stop.any(1), stop.argmax(1), HOLD)
        j = np.where(win.any(1), win.argmax(1), HOLD)
        rows = np.arange(n)
        gap = wo[rows, np.minimum(i, HOLD - 1)]
        stopped = np.minimum(gap, sl) if g > 0 else np.maximum(gap, sl)
        lost, won = (i < HOLD) & (i <= j), (j < HOLD) & (j < i)
        timed = ~lost & ~won & ~np.isnan(wc[:, -1])
        price = np.where(lost, stopped, np.where(won, target, np.where(timed, wc[:, -1], np.nan)))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = ((price - entry) * g - SPREAD[sym]) / risk
            r[~(risk > 3 * SPREAD[sym])] = np.nan
        end = rows + 1 + np.where(lost, i, np.where(won, j, HOLD - 1))
        out.append((r, end, entry, sl, target))
    return out


class Market:
    def __init__(self, tf, sym, df, macro):
        self.tf, self.sym, self.df = tf, sym, df
        self.trig, self.filt, self.atr = bricks(df, tf, sym, macro)
        self.times = df.index + STEP[tf]
        self._exits = {}

    def exits(self, k, tp):
        if (k, tp) not in self._exits:
            self._exits[(k, tp)] = outcomes(self.df, self.sym, self.atr, k, tp)
        return self._exits[(k, tp)]


# ====================================================================== cerveau 1 : testeur
def key_of(s):
    return "|".join([s["tf"], s["trigger"], "+".join(sorted(s["filters"])), f"{s['k']}", f"{s['tp']}"])


def signals_of(m, s):
    """Indices des bougies de signal et leur sens, ou None si une brique n'existe pas pour ce marché."""
    if s["trigger"] not in m.trig or any(f not in m.filt for f in s["filters"]):
        return None
    sides = []
    for side in (0, 1):
        mask = m.trig[s["trigger"]][side].copy()
        for f in s["filters"]:
            mask &= m.filt[f][side]
        sides.append(mask)
    return [(i, 0 if sides[0][i] else 1) for i in np.flatnonzero(sides[0] ^ sides[1])]


def evaluate(markets, s, lo, hi):
    """Trades non chevauchants entre lo et hi, comparés à des entrées au hasard de même sens."""
    results, excess = [], []
    for m in markets:
        found = signals_of(m, s)
        if found is None:
            continue
        ex = m.exits(s["k"], s["tp"])
        a, b = m.times.searchsorted(lo), m.times.searchsorted(hi)
        base = []
        for side in (0, 1):
            r, end = ex[side][0][a:b], ex[side][1][a:b]
            r = r[(end < b) & ~np.isnan(r)]
            base.append(r.mean() if len(r) else 0.0)
        free = 0
        for i, side in found:
            if i < a or i >= b or i < free:
                continue
            r, end = ex[side][0][i], ex[side][1][i]
            if np.isnan(r) or end >= b:  # un trade ne déborde jamais sur la période suivante
                continue
            results.append(r)
            excess.append(r - base[side])
            free = end
    n = len(results)
    if n < 2:
        return {"n": n, "mean": 0.0, "z": 0.0}
    sd = np.std(results, ddof=1) or 1.0
    return {"n": n, "mean": round(float(np.mean(results)), 4),
            "z": round(float(np.mean(excess) / sd * n ** 0.5), 2)}


def invent(rng, markets_by_tf, pool):
    """Nouvelle méthode : au hasard, ou mutation d'une des meilleures."""
    tf = rng.choice([t for t in markets_by_tf if markets_by_tf[t]])
    trig = sorted({k for m in markets_by_tf[tf] for k in m.trig})
    filt = sorted({k for m in markets_by_tf[tf] for k in m.filt})
    if pool and rng.random() < 0.5:
        s = dict(rng.choice(pool))
        tf = s["tf"]
        filt = sorted({k for m in markets_by_tf.get(tf, []) for k in m.filt})
        part = rng.choice(["filters", "filters", "exit", "trigger"])
        if part == "filters" and filt:
            s["filters"] = sorted(set(rng.sample(s["filters"], max(len(s["filters"]) - 1, 0)) + [rng.choice(filt)]))[:3]
        elif part == "exit":
            s["k"], s["tp"] = rng.choice(EXITS)
        else:
            s["trigger"] = rng.choice(trig)
        return s
    k, tp = rng.choice(EXITS)
    return {"tf": tf, "trigger": rng.choice(trig), "filters": sorted(rng.sample(filt, rng.choice([0, 1, 2, 2, 3]))),
            "k": k, "tp": tp}


def tester(mem, markets_by_tf, budget, rng):
    lab = mem["lab"]
    seen = dict.fromkeys(lab["seen"])  # empreintes courtes, dans l'ordre d'arrivée
    examined = set(lab.setdefault("examined", []))
    stop, done, before = time.time() + budget, 0, lab["exams"]
    while time.time() < stop and any(markets_by_tf.values()):
        s = invent(rng, markets_by_tf, lab["pool"])
        key = key_of(s)
        mark = zlib.crc32(key.encode())
        if mark in seen or s["tf"] not in lab["cuts"] or not markets_by_tf.get(s["tf"]):
            done += 0 if mark in seen else 1
            if done > 200000:
                break
            continue
        seen[mark] = None
        done += 1
        lab["tried"] += 1
        markets, (start, cut1, cut2, end) = markets_by_tf[s["tf"]], [pd.Timestamp(x) for x in lab["cuts"][s["tf"]]]
        need = 80 if s["tf"] == "D1" else 150
        train = evaluate(markets, s, start, cut1)
        if train["n"] < need or train["mean"] <= 0 or train["z"] < 2:
            continue
        lab["pool"] = sorted([p for p in lab["pool"] if key_of(p) != key] + [dict(s, score=train["z"])],
                             key=lambda p: -p["score"])[:60]
        valid = evaluate(markets, s, cut1, cut2)
        if valid["n"] < need // 3 or valid["mean"] <= 0 or valid["z"] < 1.5:
            continue
        twin = any(x["tf"] == s["tf"] and x["trigger"] == s["trigger"] for x in lab["found"].values()
                   if x["state"] in ("démo", "confirmée"))
        if key in examined or twin or sum(x["state"] == "démo" for x in lab["found"].values()) >= MAX_DEMO:
            continue
        lab["exams"] += 1
        examined.add(key)
        lab["examined"].append(key)
        exam = evaluate(markets, s, cut2, end)
        bar = NormalDist().inv_cdf(1 - 0.05 / max(lab["exams"], 20))
        if exam["n"] >= need // 3 and exam["mean"] > 0 and exam["z"] >= bar:
            lab["found"][key] = dict(s, state="démo", born=datetime.now(timezone.utc).isoformat(),
                                     train=train, valid=valid, exam=exam, forward={})
    lab["seen"] = list(seen)[-30000:]
    return {"nouvelles": done, "examens": lab["exams"] - before}


# ====================================================================== cerveau 3 : veilleur
def read_json(name):
    try:
        return json.loads((HERE / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def watcher(frames, now):
    """Photo complète du terminal à cet instant : macro, géopolitique, news, setups, tendances."""
    data, ia = read_json("data.json"), read_json("ia_journal.json")
    events = []
    for ev in data.get("events") or []:
        try:
            when = pd.Timestamp(ev["date"]).tz_convert("UTC")
        except (KeyError, ValueError, TypeError):
            continue
        if -pd.Timedelta(hours=2) < when - now < pd.Timedelta(hours=72):
            events.append({"titre": ev.get("title", ""), "devise": ev.get("country", ""), "date": when.isoformat()})
    assets = {}
    for sym in e.ASSETS:
        tech = (data.get("technicals") or {}).get(sym) or {}
        setup = (data.get("setups") or {}).get(sym) or {}
        trends = {}
        for tf in frames:
            df = frames[tf].get(sym)
            if df is not None and len(df) > 200:
                c = df["Close"]
                trends[tf] = "haussière" if ema(c, 50).iloc[-1] > ema(c, 200).iloc[-1] else "baissière"
        assets[sym] = {"tendances": trends, "structure": (tech.get("structure") or {}).get("trend"),
                       "setup": setup.get("bias"), "score": setup.get("confidence_score")}
        h1 = frames["H1"].get(sym)
        if h1 is not None and len(h1):
            assets[sym]["prix"] = float(h1["Close"].iloc[-1])
            assets[sym]["courbe"] = [float(x) for x in h1["Close"].iloc[-48:]]
    synth = data.get("ai_synthesis") or {}
    lab = ia.get("lab") or {}
    return {"time": now.isoformat(), "regime": data.get("regime"), "macro": data.get("macro") or {},
            "events": events[:12], "news": [h.get("title", "") for h in (data.get("headlines") or [])[:8]],
            "synthese": str(synth.get("summary", ""))[:600], "actifs": assets,
            "terminal_maj": data.get("updated_at"),
            "ia": {"appris": ia.get("learned", 0), "variantes": len(lab.get("trials", {}))},
            "stats_setups": {k: (data.get("stats") or {}).get(k) for k in ("closed_count", "total_r")}}


def near_event(snapshot, sym, now):
    ccys = {"USD"} | {"EURUSD": {"EUR"}, "GBPUSD": {"GBP"}, "USDJPY": {"JPY"}}.get(sym, set())
    return next((ev["titre"] for ev in snapshot["events"]
                 if ev["devise"] in ccys and abs(pd.Timestamp(ev["date"]) - now) < pd.Timedelta(hours=2)), None)


# ====================================================================== cerveau 4 : exécuteur (papier)
def executor(mem, markets_by_tf, snapshot, now):
    """Décide chaque signal nouveau d'une méthode en démo, puis suit son résultat."""
    book, lab = mem["paper"], mem["lab"]
    start = pd.Timestamp(mem["start"])
    index = {(m.tf, m.sym): m for ms in markets_by_tf.values() for m in ms}
    # 1. clôturer
    for t in book["trades"]:
        if t["r"] is not None:
            continue
        m = index.get((t["tf"], t["sym"]))
        if m is None:
            continue
        i = m.times.searchsorted(pd.Timestamp(t["time"]))
        if i >= len(m.times) or m.times[i] != pd.Timestamp(t["time"]):
            continue
        r, end = m.exits(t["k"], t["tp_r"])[t["side"]][:2]
        if np.isnan(r[i]) or end[i] >= len(m.times):
            continue
        t.update(r=round(float(r[i]), 4), closed=m.times[end[i]].isoformat())
        if t["taken"]:
            book["balance"] += t["money"] * t["r"]
        if t["key"] in lab["found"]:
            lab["found"][t["key"]]["forward"][t["id"]] = t["r"]
    # 2. nouveaux signaux
    known = {t["id"] for t in book["trades"]}
    for key, s in lab["found"].items():
        if s["state"] not in ("démo", "confirmée"):
            continue
        born = max(start, pd.Timestamp(s["born"]))
        for m in markets_by_tf.get(s["tf"], []):
            for i, side in signals_of(m, s) or []:
                when = m.times[i]
                # seulement un signal frais : on n'invente pas de trades après coup
                if when < born or now - when > pd.Timedelta(hours=3 if s["tf"] != "D1" else 30):
                    continue
                uid = f"{key}|{m.sym}|{when.isoformat()}"
                if uid in known or not m.atr[i] > 0:
                    continue
                price = float(m.df["Close"].iloc[i])
                g = 1 if side == 0 else -1
                open_ = [t for t in book["trades"] if t["taken"] and t["r"] is None]
                today = sum(t["money"] * t["r"] for t in book["trades"]
                            if t["taken"] and t["r"] is not None and t["closed"][:10] == now.date().isoformat())
                event = near_event(snapshot, m.sym, now)
                refus = ("annonce proche : " + event if event else
                         "3 positions déjà ouvertes" if len(open_) >= MAX_OPEN else
                         "position déjà ouverte sur cet actif" if any(t["sym"] == m.sym for t in open_) else
                         "perte du jour maximale" if today <= -DAY_LOSS * CAPITAL else None)
                book["trades"].append({
                    "id": uid, "key": key, "tf": s["tf"], "sym": m.sym, "side": side, "k": s["k"], "tp_r": s["tp"],
                    "time": when.isoformat(), "price": price, "sl": price - g * s["k"] * float(m.atr[i]),
                    "tp": price + g * s["tp"] * s["k"] * float(m.atr[i]), "taken": refus is None, "reason": refus,
                    "money": round(book["balance"] * RISK, 2), "r": None, "closed": None,
                    "context": snapshot["time"]})
                mem["contexts"][snapshot["time"]] = snapshot  # le contexte de chaque décision est gardé
    # 3. juger les démos
    for s in lab["found"].values():
        values = list(s["forward"].values())
        if s["state"] == "démo" and len(values) >= DEMO_TRADES:
            margin = 2 * np.std(values, ddof=1) / len(values) ** 0.5
            s["state"] = "confirmée" if np.mean(values) > margin else "rejetée en démo"
    used = {t["context"] for t in book["trades"]}
    mem["contexts"] = {k: v for k, v in mem["contexts"].items() if k in used}


# ====================================================================== cerveau 2 : analyste
def analyst(mem, snapshot):
    """Relit les décisions avec leur contexte."""
    closed = [t for t in mem["paper"]["trades"] if t["r"] is not None]
    groups = {}
    for t in closed:
        ctx = mem["contexts"].get(t["context"], {})
        asset = ctx.get("actifs", {}).get(t["sym"], {})
        g = "BULLISH" if t["side"] == 0 else "BEARISH"
        tags = [f"actif {t['sym']}", f"unité {t['tf']}", f"régime {ctx.get('regime')}"]
        if asset.get("setup"):
            tags.append("d'accord avec le setup du terminal" if asset["setup"] == g else "contre le setup du terminal")
        if asset.get("structure"):
            tags.append("avec la structure" if asset["structure"] == g else "contre la structure")
        tags.append("annonces dans les 72 h" if ctx.get("events") else "sans annonce proche")
        for tag in tags:
            groups.setdefault(tag, []).append(t["r"])
    rows = [(tag, len(v), float(np.mean(v)), float(2 * np.std(v, ddof=1) / len(v) ** 0.5))
            for tag, v in groups.items() if len(v) >= 20]
    return sorted(rows, key=lambda x: -x[2])


def suggestions(mem, snapshot, report, frames, stats, now):
    """Chaque cerveau propose. Rien n'est modifié tout seul : c'est toi qui décides."""
    out = []
    add = lambda who, text: out.append((who, text))
    lab = mem["lab"]
    demo = [s for s in lab["found"].values() if s["state"] == "démo"]
    if lab["tried"] > 3000 and not lab["found"]:
        add("Testeur", "Aucune méthode n'a passé l'examen final. Ajouter de nouvelles données (volume réel, "
                       "positions des traders, surprises économiques) serait plus utile que plus de combinaisons.")
    if demo:
        add("Testeur", f"{len(demo)} méthode(s) en démo : attendre {DEMO_TRADES} trades chacune avant de conclure.")
    if lab["exams"] > 200:
        add("Testeur", "Beaucoup d'examens finaux déjà passés : la période d'examen s'use, seule la démo fait foi.")
    for tag, n, mean, margin in report:
        if mean + margin < 0:
            add("Analyste", f"« {tag} » perd nettement ({mean:+.2f} R sur {n}) : à tester comme filtre d'exclusion.")
    missing = [s for s in e.ASSETS if s not in frames["H1"]]
    if missing:
        add("Veilleur", "Prix indisponibles : " + ", ".join(missing))
    if snapshot["terminal_maj"] and now - pd.Timestamp(snapshot["terminal_maj"]) > pd.Timedelta(hours=3):
        add("Veilleur", "Le terminal principal n'a pas été mis à jour depuis plus de 3 h : vérifier son workflow.")
    if not snapshot["events"]:
        add("Veilleur", "Calendrier économique vide : vérifier sa source.")
    refused = [t for t in mem["paper"]["trades"] if not t["taken"] and t["r"] is not None]
    if len(refused) >= 30:
        mean = np.mean([t["r"] for t in refused])
        add("Exécuteur", f"Les {len(refused)} signaux refusés auraient fait {mean:+.2f} R en moyenne : "
                         + ("les règles de refus coûtent, à revoir." if mean > 0 else "les refus protègent."))
    return out


# ====================================================================== page
def esc(x):
    return html.escape(str(x))


def when(iso):
    return pd.Timestamp(iso).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")


CSS = """:root{--bg:#0b0e14;--card:#131822;--card-2:#181f2c;--border:#252e40;--text:#e6edf7;--muted:#8b9bb4;
--accent:#38bdf8;--green:#22c55e;--red:#ef4444;--amber:#f59e0b}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);
padding:12px 12px 36px;line-height:1.45}
.card,.topbar{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:13px;margin-bottom:12px}
.row{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
.top{align-items:flex-start;flex-wrap:nowrap}
.brand{font-weight:800}.n{color:var(--muted);font-size:.8rem}
.badge,.refresh{font-size:.74rem;font-weight:700;padding:4px 9px;border-radius:999px;border:1px solid var(--border);
background:var(--card-2);color:var(--text);text-decoration:none}
.refresh{color:var(--accent);border-color:rgba(56,189,248,.45)}
.warn{color:#fde68a;border-color:rgba(245,158,11,.6);background:rgba(245,158,11,.18)}
.strip{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:12px}
.box{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:8px 10px}
.val{font-size:.92rem;font-weight:700}.pos{color:var(--green)}.neg{color:var(--red)}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}
.tab-btn{flex:1 1 calc(33.33% - 6px);min-width:92px;background:var(--card);color:var(--muted);
border:1px solid var(--border);border-radius:10px;padding:9px 6px;font-size:.75rem;font-weight:700}
.tab-btn.active{background:var(--card-2);color:var(--accent);border-color:var(--accent)}
.panel{display:none}.panel.active{display:block}
.sym{font-weight:800;font-size:1.05rem}.price{font-size:1.35rem;font-weight:800;margin-top:4px;font-variant-numeric:tabular-nums}
.pill{font-size:.75rem;font-weight:800;padding:4px 10px;border-radius:7px;display:inline-block;border:1px solid var(--border)}
.bull{color:#86efac;background:rgba(34,197,94,.18);border-color:rgba(34,197,94,.45)}
.bear{color:#fca5a5;background:rgba(239,68,68,.18);border-color:rgba(239,68,68,.45)}
.pills{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.right{display:flex;flex-direction:column;align-items:flex-end;gap:6px;flex-shrink:0}
.stat{font-size:1.35rem;font-weight:800}h3{font-size:.9rem;margin-bottom:8px}details{margin-top:8px}"""

JS = """function show(t){document.querySelectorAll('.tab-btn').forEach(b=>b.classList.toggle('active',b.dataset.tab===t));
document.querySelectorAll('.panel').forEach(p=>p.classList.toggle('active',p.id===t));
try{localStorage.setItem('agentTab',t)}catch(e){}}
document.querySelectorAll('.tab-btn').forEach(b=>b.onclick=()=>show(b.dataset.tab));
let t='watch';try{t=localStorage.getItem('agentTab')||t}catch(e){}
if(!document.getElementById(t))t='watch';show(t);"""


def card(inner):
    return f'<div class="card">{inner}</div>'


def pill(text, side=""):
    return f'<span class="pill {side}">{esc(text)}</span>'


def spark(values):
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    pts = " ".join(f"{i * 112 / (len(values) - 1):.1f},{32 - (v - lo) / ((hi - lo) or 1) * 30:.1f}"
                   for i, v in enumerate(values))
    color = "#22c55e" if values[-1] >= values[0] else "#ef4444"
    return (f'<svg width="112" height="34"><polyline fill="none" stroke="{color}" stroke-width="1.6" '
            f'points="{pts}"/></svg>')


def page(mem, snap, report, ideas, stats, now):
    lab, book = mem["lab"], mem["paper"]
    boxes = ""
    for k, v in snap["macro"].items():
        chg = v.get("change_24h") or 0
        boxes += (f'<div class="box"><div class="n">{esc(k)}</div><div class="val">{esc(v.get("price"))}</div>'
                  f'<div class="n {"pos" if chg >= 0 else "neg"}">{chg:+}%</div></div>')

    watch = ""
    for sym, a in snap["actifs"].items():
        bias = a.get("setup")
        side = "bull" if bias == "BULLISH" else "bear" if bias == "BEARISH" else ""
        label = {"BULLISH": "HAUSSIER", "BEARISH": "BAISSIER"}.get(bias, "PAS DE SETUP")
        trends = "".join(pill(f"{tf} {v}", "bull" if v == "haussière" else "bear") for tf, v in a["tendances"].items())
        score = f'<span class="n">Score terminal : {esc(a["score"])}</span>' if a.get("score") is not None else ""
        price_ = f'{a["prix"]:.5g}' if a.get("prix") is not None else "-"
        watch += card(f'<div class="row top"><div><div class="sym">{sym}</div><div class="price">{price_}</div>{score}</div>'
                      f'<div class="right">{pill(label, side)}{spark(a.get("courbe", []))}</div></div>'
                      f'<div class="pills">{trends}</div>')

    methods = ""
    for s in sorted(lab["found"].values(), key=lambda s: s["state"]):
        values = list(s["forward"].values())
        live = f"{np.mean(values):+.2f} R sur {len(values)}" if values else "rien encore"
        methods += card(f'<div class="row"><span class="sym">{s["tf"]} · {esc(s["trigger"])}</span>{pill(s["state"])}</div>'
                        f'<p class="n">{esc(", ".join(s["filters"]) or "sans filtre")} · stop {s["k"]} ATR · TP {s["tp"]} R</p>'
                        f'<p>Examen : {s["exam"]["mean"]:+.2f} R sur {s["exam"]["n"]}<br>Démo : {live}</p>')
    test = card(f'<div class="row"><div><div class="stat">{lab["tried"]:,}</div><div class="n">méthodes essayées</div></div>'
                f'<div><div class="stat">{lab["exams"]}</div><div class="n">examens finaux</div></div>'
                f'<div><div class="stat">{len(lab["found"])}</div><div class="n">réussites</div></div></div>')
    test += methods or card('<p class="n">Aucune méthode n\'a encore passé les trois contrôles.</p>')

    paper = card(f'<div class="n">Solde fictif</div><div class="stat">{book["balance"]:,.0f} $</div>'
                 f'<p class="n">Départ {CAPITAL:,.0f} $ · risque {RISK:.2%} par trade · exécution réelle désactivée</p>')
    trades = sorted(book["trades"], key=lambda t: t["time"], reverse=True)[:40]
    for t in trades:
        ctx = mem["contexts"].get(t["context"], {})
        result = "en cours" if t["r"] is None else f"{t['r']:+.2f} R"
        buy = t["side"] == 0
        paper += card(f'<div class="row"><span class="sym">{t["sym"]} · {t["tf"]}</span>'
                      f'{pill("ACHAT" if buy else "VENTE", "bull" if buy else "bear")}</div>'
                      f'<p class="n">{when(t["time"])} · SL {t["sl"]:.5g} · TP {t["tp"]:.5g}</p>'
                      f'<p>{"Pris (papier)" if t["taken"] else "Refusé : " + esc(t["reason"])} · <b>{result}</b></p>'
                      f'<details><summary class="n">Contexte de la décision</summary><p class="n">{esc(ctx.get("regime"))}<br>'
                      f'{esc(" | ".join(ctx.get("news", [])[:3]))}</p></details>')
    if not trades:
        paper += card('<p class="n">Aucun signal pour le moment.</p>')

    analysis = "".join(card(f'<div class="row"><span>{esc(a)}</span>'
                            f'<b class="{"pos" if m > 0 else "neg"}">{m:+.2f} ±{d:.2f} R</b></div>'
                            f'<p class="n">{n} trades</p>') for a, n, m, d in report)
    analysis = analysis or card('<p class="n">Il faut au moins 20 trades terminés dans un même contexte.</p>')

    events = "".join(card(f'<div class="row"><b>{esc(x["titre"])}</b>{pill(x["devise"])}</div>'
                          f'<p class="n">{when(x["date"])}</p>') for x in snap["events"])
    news = events + "".join(card(f"<p>{esc(x)}</p>") for x in snap["news"])
    news = news or card('<p class="n">Aucune actualité.</p>')

    advice = "".join(card(f'<h3>{esc(w)}</h3><p>{esc(t)}</p>') for w, t in ideas)
    advice = advice or card('<p class="n">Rien à signaler.</p>')

    tabs = [("watch", "Veilleur", watch), ("test", "Testeur", test), ("exec", "Exécuteur", paper),
            ("ana", "Analyste", analysis), ("news", "News & Eco", news), ("imp", "Améliorations", advice)]
    buttons = "".join(f'<button class="tab-btn" data-tab="{i}">{esc(n)}</button>' for i, n, _ in tabs)
    panels = "".join(f'<div class="panel" id="{i}">{body}</div>' for i, _, body in tabs)
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<title>Alpha Agent</title><style>{CSS}</style></head><body>
<div class="topbar"><div class="row"><span class="brand">ALPHA AGENT</span>
<a class="refresh" href="agent.html" onclick="location.replace('agent.html?t='+Date.now());return false">↻ Actualiser</a></div>
<div class="row"><span class="badge">Maj {when(now.isoformat())}</span><span class="badge">{esc(snap['regime'])}</span>
<span class="badge warn">Observation</span></div>
<div class="row"><a class="badge" href="index.html">← Alpha Terminal</a><a class="badge" href="ia.html">Terminal IA</a></div></div>
<div class="strip">{boxes}</div>
<div class="tabs">{buttons}</div>{panels}
<p class="n">Prix Yahoo, différents de ton MT5. Spread déduit, glissement et swap non comptés.</p>
<script>{JS}</script></body></html>"""


# ====================================================================== orchestration
def main():
    now = pd.Timestamp(datetime.now(timezone.utc))
    mem = json.loads(MEMORY.read_text(encoding="utf-8")) if MEMORY.exists() else {
        "start": now.isoformat(), "contexts": {},
        "lab": {"tried": 0, "exams": 0, "seen": [], "pool": [], "found": {}, "cuts": {}},
        "paper": {"balance": CAPITAL, "trades": []}}
    frames, macro = load_prices(now), load_macro()
    if len(frames["H1"]) < 4:
        raise SystemExit("Données incomplètes, on réessaiera au prochain passage")
    markets = {tf: [Market(tf, sym, df, macro) for sym, df in by.items()] for tf, by in frames.items()}
    # les périodes sont fixées une seule fois : l'examen reste toujours hors de la recherche
    complete = all(len(by) == len(e.ASSETS) for by in frames.values()) and len(macro) == len(e.MACRO_TICKERS)
    if not mem["lab"]["cuts"] and complete:
        for tf, ms in markets.items():
            first = max(min(m.times[200] for m in ms), now - pd.Timedelta(days=3650))
            span = now - first
            mem["lab"]["cuts"][tf] = [x.isoformat() for x in (first, first + 0.6 * span, first + 0.8 * span, now)]
    snapshot = watcher(frames, now)
    stats = tester(mem, markets, BUDGET, random.Random())
    executor(mem, markets, snapshot, now)
    report = analyst(mem, snapshot)
    ideas = suggestions(mem, snapshot, report, frames, stats, now)
    tmp = MEMORY.with_suffix(".tmp")
    tmp.write_text(json.dumps(mem, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(MEMORY)
    (HERE / "agent.html").write_text(page(mem, snapshot, report, ideas, stats, now), encoding="utf-8")
    print(f"Essayées : {mem['lab']['tried']}, examens : {mem['lab']['exams']}, "
          f"trouvées : {len(mem['lab']['found'])}, signaux : {len(mem['paper']['trades'])}")


if __name__ == "__main__":
    main()
