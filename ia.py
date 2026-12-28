"""Terminal IA en observation : l'IA décide de prendre ou d'ignorer chaque signal, puis apprend du résultat.

Forme simple d'apprentissage par renforcement (« bandit contextuel »). Aucun ordre réel.
Au premier passage elle apprend sur l'historique (environ 2 ans), sans que cela compte dans le bilan.
Ensuite seuls les signaux nouveaux sont notés : la décision est enregistrée une fois et n'est jamais modifiée.
Les règles des méthodes et de l'apprentissage sont figées. Un laboratoire essaie chaque semaine des variantes
(filtre, stop, objectif) et ne les retient que si elles gagnent sur des trades nouveaux.
Écrit ia_journal.json et ia.html.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import engine as e

SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
SWEEP_LOOKBACK, SWEEP_VALID, ORDER_VALID = 20, 12, 24
WARMUP, RIDGE, DRAWS = 0.4, 50.0, 2000
HOUR = pd.Timedelta(hours=1)
METHODS = ["Cassure asiatique", "Balayage asiatique", "Ta méthode (H4/H1)", "EMA, VWAP, niveaux, RSI",
           "Inside bar", "Avalement", "Retour RSI 30/70"]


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
    if pos:
        done.append(dict(pos, result=None, closed_at=None))
    return done


def indicators(df):
    df = df.copy()
    c, h, l = df["Close"], df["High"], df["Low"]
    df["fast"] = c.ewm(span=50, adjust=False).mean()
    df["slow"] = c.ewm(span=200, adjust=False).mean()
    prev = c.shift()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["calm"] = df["atr"] / df["atr"].rolling(200).mean()
    move = c.diff()
    up = move.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-move).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 * up / (up + down)
    day = pd.Series((df.index + pd.Timedelta(hours=2)).date, index=df.index)
    vol = df["Volume"].fillna(0).astype(float) if "Volume" in df else pd.Series(0.0, index=df.index)
    if (vol <= 0).mean() > 0.2:
        vol = pd.Series(1.0, index=df.index)
    total = vol.groupby(day).cumsum()
    df["vwap"] = ((h + l + c) / 3 * vol).groupby(day).cumsum() / total.where(total > 0)
    levels = pd.DataFrame({"high": h.groupby(day).max(), "low": l.groupby(day).min()}).shift()
    df["ph"], df["pl"] = day.map(levels["high"]), day.map(levels["low"])
    return df


def follow(df, start, g, entry, sl, last):
    """Résultat en R et heure de fin, à partir de la bougie `start`. None si non terminé."""
    risk = abs(entry - sl)
    tp = entry + g * 2 * risk
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    for i in range(start, len(df)):
        if ((l[i] if g > 0 else h[i]) - sl) * g <= 0:
            price = min(o[i], sl) if g > 0 else max(o[i], sl)
        elif ((h[i] if g > 0 else l[i]) - tp) * g >= 0:
            price = tp
        elif last is not None and i >= last:
            price = c[i]
        else:
            continue
        return (price - entry) * g / risk, df.index[i] + HOUR
    return None


def make(df, method, sym, known, g, entry, sl, result, start=None):
    """Un signal et ce que l'IA sait à la clôture de la bougie `known`."""
    risk = abs(entry - sl)
    if risk < 3 * SPREAD[sym]:
        return None
    row = df.iloc[known]
    atr = row["atr"]
    if not atr > 0 or pd.isna(row["calm"]):
        return None
    when = df.index[known] + HOUR
    clip = lambda x: float(np.clip(x, -2, 2))
    facts = [1.0 if (row["fast"] - row["slow"]) * g > 0 else -1.0,
             clip((row["Close"] - row["slow"]) * g / atr / 5),
             clip((row["rsi"] - 50) * g / 25),
             clip(row["calm"] - 1),
             clip(risk / atr - 1),
             clip(SPREAD[sym] / risk * 10),
             float(np.sin(2 * np.pi * when.hour / 24)), float(np.cos(2 * np.pi * when.hour / 24)),
             float(when.dayofweek == 0), float(when.dayofweek == 4)]
    return {"id": f"{method}|{sym}|{when.isoformat()}|{g}", "method": method, "sym": sym, "time": when,
            "start": df.index[start] if start is not None else when,
            "g": int(g), "entry": float(entry), "sl": float(sl), "tp": float(entry + g * 2 * risk),
            "end": result[1] if result else None,
            "r": float(result[0] - SPREAD[sym] / risk) if result else None, "facts": facts}


def asia(df, sym):
    out = []
    local = df.index.tz_convert("Europe/London")
    positions = pd.Series(range(len(df)), index=df.index)
    now = pd.Timestamp.now(tz="Europe/London")
    for date, day in positions.groupby(local.date):
        over = date < now.date() or now.hour >= 21
        idx = day.to_numpy()
        hours = local[idx].hour
        night, session = idx[hours < 7], idx[(hours >= 7) & (hours < 20)]
        if len(night) < 5 or not len(session):
            continue
        high, low = df["High"].iloc[night].max(), df["Low"].iloc[night].min()
        done = set()
        for i in session:
            if local[i].hour >= 12:
                break
            h, l, c = df["High"].iloc[i], df["Low"].iloc[i], df["Close"].iloc[i]
            found = []
            g = 1 if c > high else -1 if c < low else 0
            if g:
                found.append((METHODS[0], g, (high + low) / 2))
            if (h > high) != (l < low) and low <= c <= high:
                found.append((METHODS[1], -1 if h > high else 1, h if h > high else l))
            for method, g, sl in found:
                if method in done or (c - sl) * g <= 0 or (over and i + 1 > session[-1]):
                    continue
                done.add(method)
                out.append(make(df, method, sym, i, g, c, sl, follow(df, i + 1, g, c, sl, session[-1] if over else None)))
    return out


def yours(df, sym):
    h4 = df[["Open", "High", "Low", "Close"]].resample("4h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    out = []
    for t in run(sym, df, trend_context(h4, pd.Timedelta(hours=4)), None, 2):
        known = t["i"]  # bougie de confirmation : tout est connu à sa clôture
        start = df.index.get_loc(pd.Timestamp(t["created_at"]))
        result = None
        if t["result"]:
            result = (-1.0 if t["result"] == "SL" else 2.0, pd.Timestamp(t["closed_at"]) + HOUR)
        out.append(make(df, METHODS[2], sym, known, t["g"], t["entry"], t["sl"], result,
                        start=df.index.get_loc(pd.Timestamp(t["created_at"]))))
    return out


def others(df, sym):
    """Entrée à l'ouverture suivante, sortie forcée après 48 bougies, un trade à la fois par méthode."""
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    fast, slow, rsi, atr, vwap, ph, pl = (df[k].to_numpy(dtype=float)
                                          for k in ("fast", "slow", "rsi", "atr", "vwap", "ph", "pl"))
    out, busy = [], {}
    for i in range(210, len(df) - 1):
        found = []
        for g, level in ((1, ph[i]), (-1, pl[i])):
            if ((fast[i] - slow[i]) * g > 0 and (c[i] - vwap[i]) * g > 0 and 0 < (rsi[i] - 50) * g <= 20
                    and (c[i] - level) * g > 0 and (c[i - 1] - level) * g <= 0):
                found.append((METHODS[3], g, 1.5 * atr[i]))
        if h[i - 1] <= h[i - 2] and l[i - 1] >= l[i - 2]:  # bougie précédente contenue
            g = 1 if c[i] > h[i - 2] else -1 if c[i] < l[i - 2] else 0
            if g:
                found.append((METHODS[4], g, 1.5 * atr[i]))
        for g in (1, -1):
            if ((c[i - 1] - o[i - 1]) * g < 0 and (c[i] - o[i]) * g > 0
                    and (c[i] - o[i - 1]) * g > 0 and (o[i] - c[i - 1]) * g <= 0):
                found.append((METHODS[5], g, 1.5 * atr[i]))
        if rsi[i - 1] < 30 <= rsi[i]:
            found.append((METHODS[6], 1, 1.5 * atr[i]))
        if rsi[i - 1] > 70 >= rsi[i]:
            found.append((METHODS[6], -1, 1.5 * atr[i]))
        for method, g, dist in found:
            if not dist > 0 or i < busy.get(method, 0):
                continue
            entry = o[i + 1]
            result = follow(df, i + 1, g, entry, entry - g * dist, i + 48 if i + 48 < len(df) else None)
            busy[method] = df.index.get_loc(result[1] - HOUR) + 1 if result else len(df)
            out.append(make(df, method, sym, i, g, entry, entry - g * dist, result))
    return out


def features(s):
    method = [1.0 if s["method"] == m else 0.0 for m in METHODS]
    asset = [1.0 if s["sym"] == a else 0.0 for a in SPREAD]
    trend = [s["facts"][0] * x for x in method]  # chaque méthode peut réagir différemment à la tendance
    return np.array([1.0] + method + asset + s["facts"] + trend)


MILESTONE, RECENT = 300, pd.Timedelta(days=7)
HERE = Path(__file__).resolve().parent


def learn(brain, x, r):
    x = np.array(x)
    brain["a"] = (np.array(brain["a"]) + np.outer(x, x)).tolist()
    brain["b"] = (np.array(brain["b"]) + x * r).tolist()
    brain["learned"] += 1


def expected(brain, x):
    return float(np.array(x) @ np.linalg.solve(np.array(brain["a"]), np.array(brain["b"])))


def public(s, x, **extra):
    keep = {k: s[k] for k in ("id", "method", "sym", "g", "entry", "sl", "tp")}
    return dict(keep, time=s["time"].isoformat(), x=x, **extra)


def update(brain, signals, now):
    """Un passage : apprendre les trades terminés et décider les nouveaux, dans l'ordre du temps."""
    found = {s["id"]: s for s in signals}
    if "start" not in brain:
        size = len(features(signals[0]))
        brain.update(start=now.isoformat(), a=(RIDGE * np.eye(size)).tolist(), b=[0.0] * size,
                     learned=0, open={}, closed=[])
        for s in sorted((s for s in signals if s["end"] is not None), key=lambda s: s["end"]):
            learn(brain, features(s).tolist(), s["r"])
        for s in signals:
            if s["end"] is None:
                brain["open"][s["id"]] = public(s, features(s).tolist(), live=False, take=False)
        return brain

    start = pd.Timestamp(brain["start"])
    known = set(brain["open"]) | {t["id"] for t in brain["closed"] if pd.Timestamp(t["time"]) > now - 2 * RECENT}
    new = sorted((s for s in signals if s["id"] not in known and s["time"] >= start and s["time"] > now - RECENT),
                 key=lambda s: (s["time"], s["id"]))
    waiting = [found[k] for k in brain["open"] if k in found and found[k]["end"] is not None]

    def finish(until):
        for s in sorted(waiting, key=lambda s: s["end"]):
            if s["end"] > until:
                break
            t = brain["open"].pop(s["id"])
            learn(brain, t["x"], s["r"])
            if t["live"]:
                del t["x"], t["live"]
                brain["closed"].append(dict(t, r=round(s["r"], 4)))
            waiting.remove(s)

    for s in new:
        finish(s["time"])
        x = features(s).tolist()
        value = expected(brain, x)
        brain["open"][s["id"]] = public(s, x, live=True, take=value > 0, value=round(value, 3))
        if s["end"] is not None:
            waiting.append(s)
    finish(now)
    # un signal disparu des données (révision des prix) est abandonné après 30 jours
    for k in [k for k, t in brain["open"].items()
              if k not in found and now - pd.Timestamp(t["time"]) > pd.Timedelta(days=30)]:
        del brain["open"][k]
    return brain


# ---------------------------------------------------------------- laboratoire
EXITS = [(k, tp) for k in (1.0, 1.5) for tp in (1.0, 2.0, 3.0)]  # (stop x, objectif en R)
FILTERS = {"sans filtre": None,
           "avec la tendance": lambda s: s["facts"][0] > 0,
           "contre la tendance": lambda s: s["facts"][0] < 0,
           "heures de Londres": lambda s: 7 <= s["time"].tz_convert("Europe/London").hour < 12,
           "heures de New York": lambda s: 13 <= s["time"].tz_convert("Europe/London").hour < 18,
           "marché calme": lambda s: s["facts"][3] < 0,
           "marché agité": lambda s: s["facts"][3] > 0}
HOLD, LIVE_TRADES, NEW_PER_WEEK, MAX_TRIALS = 48, 150, 5, 30


def variant_r(bars, s, k, tp):
    """Résultat net d'un signal avec un autre stop et un autre objectif. None si non terminé."""
    times, o, h, l, c = bars[s["sym"]]
    start = times.searchsorted(s["start"])
    g, entry = s["g"], s["entry"]
    risk = abs(entry - s["sl"]) * k
    sl, target = entry - g * risk, entry + g * tp * risk
    o, h, l, c = (x[start:start + HOLD] for x in (o, h, l, c))
    if not len(c):
        return None
    stop = (l <= sl) if g > 0 else (h >= sl)
    win = (h >= target) if g > 0 else (l <= target)
    i = int(np.argmax(stop)) if stop.any() else HOLD
    j = int(np.argmax(win)) if win.any() else HOLD
    if i < HOLD and i <= j:  # stop prioritaire
        price_ = min(o[i], sl) if g > 0 else max(o[i], sl)
    elif j < HOLD:
        price_ = target
    elif len(c) == HOLD:
        price_ = c[-1]
    else:
        return None
    return float(((price_ - entry) * g - SPREAD[s["sym"]]) / risk)


def margin(values):
    return 2 * np.std(values, ddof=1) / len(values) ** 0.5


def discover(signals, bars, tried):
    """Cherche sur les 70 % les plus anciens, vérifie sur les 30 % suivants. Renvoie les meilleures variantes."""
    signals = sorted(signals, key=lambda s: s["time"])
    cut = signals[0]["time"] + (signals[-1]["time"] - signals[0]["time"]) * 0.7
    found, count = [], 0
    for m in METHODS:
        mine = [s for s in signals if s["method"] == m]
        for k, tp in EXITS:
            results = [variant_r(bars, s, k, tp) for s in mine]
            for name, keep in FILTERS.items():
                count += 1
                key = f"{m}|{k}|{tp}|{name}"
                rows = [(s["time"], r) for s, r in zip(mine, results) if r is not None and (keep is None or keep(s))]
                old = [r for t, r in rows if t < cut]
                recent = [r for t, r in rows if t >= cut]
                if key in tried or len(old) < 150 or len(recent) < 60:
                    continue
                if np.mean(old) > 0 and np.mean(recent) > 0:
                    score = np.mean(old) / margin(old) + np.mean(recent) / margin(recent)
                    found.append((score, key, float(np.mean(old)), float(np.mean(recent))))
    return sorted(found, reverse=True), count


def laboratory(brain, signals, bars, now):
    lab = brain.setdefault("lab", {"trials": {}, "searched": None, "tested": 0})
    trials = lab["trials"]
    if not lab["searched"] or now - pd.Timestamp(lab["searched"]) >= pd.Timedelta(days=7):
        found, count = discover(signals, bars, set(trials))
        running = sum(t["state"] != "éliminée" for t in trials.values())
        for _, key, old, recent in found[:max(0, min(NEW_PER_WEEK, MAX_TRIALS - running))]:
            trials[key] = {"born": now.isoformat(), "old": round(old, 3), "recent": round(recent, 3),
                           "live": {}, "state": "à l'essai"}
        lab.update(searched=now.isoformat(), tested=count)
    for key, trial in trials.items():
        if trial["state"] == "éliminée":
            continue
        m, k, tp, name = key.split("|")
        born, keep = pd.Timestamp(trial["born"]), FILTERS[name]
        for s in signals:
            if s["method"] == m and s["time"] >= born and s["id"] not in trial["live"] and (keep is None or keep(s)):
                r = variant_r(bars, s, float(k), float(tp))
                if r is not None:
                    trial["live"][s["id"]] = round(r, 4)
        values = list(trial["live"].values())
        if trial["state"] == "à l'essai" and len(values) >= LIVE_TRADES:
            trial["state"] = "retenue" if np.mean(values) > margin(values) else "éliminée"
    return brain


def lab_table(brain):
    lab = brain.get("lab", {"trials": {}, "tested": 0})
    rank = {"retenue": 0, "à l'essai": 1, "éliminée": 2}
    rows = ""
    for key, t in sorted(lab["trials"].items(), key=lambda kv: rank[kv[1]["state"]]):
        m, k, tp, name = key.split("|")
        values = list(t["live"].values())
        live = f"{np.mean(values):+.3f} R sur {len(values)}" if values else "rien encore"
        rows += (f"<tr><td>{m}, {name}<br><span class=n>stop x{float(k):g}, TP {float(tp):g} R</span></td>"
                 f"<td>{t['recent']:+.3f} R</td><td>{live}</td><td>{t['state']}</td></tr>")
    return (f"<h3>Laboratoire</h3><p class=n>{lab['tested']} variantes comparées chaque semaine. Les meilleures sur le passé "
            f"sont mises à l'essai, puis jugées après {LIVE_TRADES} trades nouveaux : « retenue » seulement si le gain "
            "dépasse la marge. Le chiffre du passé est toujours trop flatteur.</p>"
            "<table><tr><th>Variante</th><th>Passé récent</th><th>En direct</th><th>État</th></tr>"
            f"{rows or '<tr><td colspan=4>Aucune variante ne tient sur le passé pour le moment.</td></tr>'}</table>")


def beats_random(test, taken, rng):
    """Part des sélections au hasard (même nombre par méthode) que l'IA dépasse."""
    totals = np.zeros(DRAWS)
    for m in METHODS:
        pool = np.array([s["r"] for s in test if s["method"] == m])
        n = sum(s["method"] == m for s in taken)
        if n:
            totals += [rng.choice(pool, n, replace=False).sum() for _ in range(DRAWS)]
    return float((sum(s["r"] for s in taken) > totals).mean()), float(totals.mean() / max(len(taken), 1))


def cell(rows):
    if not rows:
        return "0 | -"
    r = pd.Series([t["r"] for t in rows])
    margin = f" ±{2 * r.std() / len(r) ** 0.5:.2f}" if len(r) > 1 else ""
    return f"{len(r)}</td><td>{r.mean():+.3f}{margin} R"


def verdict(closed):
    """Jugé seulement tous les 300 trades pris : regarder sans arrêt finirait par donner un faux « passe »."""
    closed = sorted(closed, key=lambda t: pd.Timestamp(t["time"]))
    taken = [t for t in closed if t["take"]]
    block = len(taken) // MILESTONE * MILESTONE
    if not block:
        return False, f"PAS FIABLE : {len(taken)} trades pris sur les {MILESTONE} nécessaires au premier bilan."
    taken = taken[:block]
    pool = [t for t in closed if pd.Timestamp(t["time"]) <= pd.Timestamp(taken[-1]["time"])]
    share, _ = beats_random(pool, taken, np.random.default_rng(1))
    m1, m2 = (np.mean([t["r"] for t in part]) for part in (taken[:block // 2], taken[block // 2:]))
    ok = m1 > 0 and m2 > 0 and share >= 0.95
    text = (f"Bilan à {block} trades : moitiés {m1:+.3f} et {m2:+.3f} R, mieux que {100 * share:.0f} % du hasard.")
    return ok, ("CRITÈRES ATTEINTS (à confirmer au bilan suivant). " if ok else "PAS FIABLE. ") + text


def when(iso):
    return pd.Timestamp(iso).tz_convert("Europe/Paris").strftime("%d/%m %H:%M")


def price(sym, x):
    return f"{x:.5f}" if sym in ("EURUSD", "GBPUSD") else f"{x:.3f}" if sym == "USDJPY" else f"{x:.2f}"


def line(t):
    return (f"{when(t['time'])} · {t['sym']} · {'ACHAT' if t['g'] > 0 else 'VENTE'} · {t['method']}"
            f"<br><span class=n>entrée {price(t['sym'], t['entry'])} · SL {price(t['sym'], t['sl'])} · "
            f"TP {price(t['sym'], t['tp'])} · IA : <b>{'prendre' if t['take'] else 'ignorer'}</b></span>")


def page(brain, now):
    closed = brain["closed"]
    ok, status = verdict(closed)
    taken = [t for t in closed if t["take"]]
    rows = ""
    for m in METHODS + ["Ensemble"]:
        all_ = [t for t in closed if m in (t["method"], "Ensemble")]
        rows += (f"<tr><td>{m}</td><td>{cell(all_).replace(' | ', '</td><td>')}</td>"
                 f"<td>{cell([t for t in all_ if t['take']]).replace(' | ', '</td><td>')}</td></tr>")
    order = lambda t: pd.Timestamp(t["time"])
    current = sorted((t for t in brain["open"].values() if t["live"]), key=order, reverse=True)
    live = "".join(f"<li>{line(t)}</li>" for t in current[:40]) or "<li>Aucun signal en cours.</li>"
    past = "".join(f"<li>{line(t)} · <b>{t['r']:+.2f} R</b></li>"
                   for t in sorted(taken, key=order, reverse=True)[:40]) or "<li>Pas encore de trade clos.</li>"
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Terminal IA (observation)</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:15px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #2a3242;padding:4px;text-align:left}}
li{{margin-bottom:8px}}.n{{color:#8b95a9;font-size:13px}}
.s{{border:2px solid {'#3ecf8e' if ok else '#e0a030'};border-radius:8px;padding:10px}}</style></head><body>
<h2>Terminal IA · observation</h2>
<p class="s"><b>{status}</b><br>Ne pas trader ces signaux.</p>
<p class="n">Mesure depuis le {when(brain['start'])} · vérifié le {when(now.isoformat())} · {brain['learned']} trades appris.
Prix Yahoo, différents de ton MT5. Spread déduit, glissement non compté. Heures de Paris.</p>
<table><tr><th></th><th>Tous</th><th>Par trade</th><th>IA</th><th>Par trade</th></tr>{rows}</table>
{lab_table(brain)}
<h3>Signaux en cours</h3><ul>{live}</ul>
<h3>Derniers trades pris par l'IA</h3><ul>{past}</ul></body></html>"""


def main():
    now = pd.Timestamp(datetime.now(timezone.utc))
    path = HERE / "ia_journal.json"
    brain = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    signals, loaded, bars = [], 0, {}
    for sym, cfg in e.ASSETS.items():
        try:
            df = e.dl(cfg["ticker"], "730d", "1h")
            if len(df) < 1500:
                raise ValueError(f"{len(df)} bougies")
            df.index = pd.to_datetime(df.index, utc=True)
            df = df[~df.index.duplicated()].sort_index()
            df = indicators(df[df.index + HOUR <= now])
            for source in (asia, yours, others):
                signals += [s for s in source(df, sym) if s]
            bars[sym] = (df.index, *(df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close")))
            loaded += 1
        except Exception as exc:
            print(f"{sym} : données indisponibles ({exc})")
    # le premier apprentissage exige tous les actifs
    if not loaded or ("start" not in brain and loaded < len(e.ASSETS)):
        raise SystemExit("Données incomplètes, on réessaiera au prochain passage")
    brain = update(brain, signals, now)
    brain = laboratory(brain, signals, bars, now)
    path.write_text(json.dumps(brain, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (HERE / "ia.html").write_text(page(brain, now), encoding="utf-8")
    print(f"Appris : {brain['learned']}, en cours : {len(brain['open'])}, terminés suivis : {len(brain['closed'])}")


if __name__ == "__main__":
    main()
