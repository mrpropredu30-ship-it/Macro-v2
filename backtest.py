"""Une IA qui apprend à prendre ou ignorer les signaux de plusieurs méthodes. Aucune écriture dans le dépôt.

Forme la plus simple d'apprentissage par renforcement (« bandit contextuel ») : à chaque signal, elle choisit
prendre ou ignorer, puis apprend du résultat en R. Règles fixées avant de voir le résultat.
- H1, 6 actifs, environ 2 ans, TP 2 R, spread déduit, SL prioritaire (glissement non compté).
- Elle décide avec les seuls trades déjà terminés à cet instant. Elle prend si le résultat prévu est positif.
- Les premiers 40 % de la période servent à apprendre et ne sont pas notés.
- Comparaison : tous les signaux, et le même nombre de signaux choisis au hasard dans chaque méthode.
"""
import os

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


def make(df, method, sym, known, g, entry, sl, result):
    """Un signal et ce que l'IA sait à la clôture de la bougie `known`."""
    risk = abs(entry - sl)
    if result is None or risk < 3 * SPREAD[sym]:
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
    return {"method": method, "sym": sym, "time": when, "end": result[1],
            "r": float(result[0] - SPREAD[sym] / risk), "facts": facts}


def asia(df, sym):
    out = []
    local = df.index.tz_convert("Europe/London")
    positions = pd.Series(range(len(df)), index=df.index)
    for _, day in positions.groupby(local.date):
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
                if method in done or (c - sl) * g <= 0 or i + 1 > session[-1]:
                    continue
                done.add(method)
                out.append(make(df, method, sym, i, g, c, sl, follow(df, i + 1, g, c, sl, session[-1])))
    return out


def yours(df, sym):
    h4 = df[["Open", "High", "Low", "Close"]].resample("4h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    out = []
    for t in run(sym, df, trend_context(h4, pd.Timedelta(hours=4)), None, 2):
        known = t["i"]  # bougie de confirmation : tout est connu à sa clôture
        start = df.index.get_loc(pd.Timestamp(t["created_at"]))
        end = df.index.get_loc(pd.Timestamp(t["closed_at"]))
        r = -1.0 if t["result"] == "SL" else 2.0
        out.append(make(df, METHODS[2], sym, known, t["g"], t["entry"], t["sl"], (r, df.index[end] + HOUR)))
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


def learn_and_decide(signals):
    """Parcourt le temps : apprend les trades terminés, puis décide. Ajoute s['take']."""
    signals.sort(key=lambda s: (s["time"], s["sym"], s["method"]))
    by_end = sorted(signals, key=lambda s: s["end"])
    size = len(features(signals[0]))
    a, b, k = RIDGE * np.eye(size), np.zeros(size), 0
    for s in signals:
        while k < len(by_end) and by_end[k]["end"] <= s["time"]:
            x = features(by_end[k])
            a += np.outer(x, x)
            b += x * by_end[k]["r"]
            k += 1
        s["take"] = bool(features(s) @ np.linalg.solve(a, b) > 0)


def describe(rows):
    if len(rows) < 2:
        return f"{len(rows)} | -"
    r = pd.Series([s["r"] for s in rows])
    return f"{len(r)} | {r.mean():+.3f} R (±{2 * r.std() / len(r) ** 0.5:.3f})"


def beats_random(test, taken, rng):
    """Part des sélections au hasard (même nombre par méthode) que l'IA dépasse."""
    totals = np.zeros(DRAWS)
    for m in METHODS:
        pool = np.array([s["r"] for s in test if s["method"] == m])
        n = sum(s["method"] == m for s in taken)
        if n:
            totals += [rng.choice(pool, n, replace=False).sum() for _ in range(DRAWS)]
    return float((sum(s["r"] for s in taken) > totals).mean()), float(totals.mean() / max(len(taken), 1))


def report(signals):
    learn_and_decide(signals)
    first, last = signals[0]["time"], signals[-1]["time"]
    cut = first + (last - first) * WARMUP
    test = [s for s in signals if s["time"] >= cut]
    taken = [s for s in test if s["take"]]
    out = ["# L'IA choisit-elle mieux que le hasard ?", "",
           f"Noté du {cut:%d/%m/%Y} au {last:%d/%m/%Y}, sur des trades que l'IA n'avait pas encore vus.", "",
           "| Méthode | Tous : trades | Tous : par trade (marge) | IA : trades | IA : par trade (marge) |",
           "|---|---|---|---|---|"]
    for m in METHODS:
        out.append(f"| {m} | {describe([s for s in test if s['method'] == m])} | "
                   f"{describe([s for s in taken if s['method'] == m])} |")
    out += [f"| **Ensemble** | {describe(test)} | {describe(taken)} |", ""]
    if len(taken) < 100:
        return out + [f"**Verdict : échoue** (l'IA n'a pris que {len(taken)} trades, il en faut 100)."]
    share, chance = beats_random(test, taken, np.random.default_rng(1))
    half = len(taken) // 2
    m1, m2 = (np.mean([s["r"] for s in part]) for part in (taken[:half], taken[half:]))
    ok = m1 > 0 and m2 > 0 and share >= 0.95 and sum(s["r"] for s in taken) > 0
    return out + [f"- Hasard, même nombre de trades : {chance:+.3f} R par trade.",
                  f"- L'IA fait mieux que {100 * share:.0f} % des sélections au hasard (il en faut 95 %).",
                  f"- Ses deux moitiés : {m1:+.3f} R puis {m2:+.3f} R (il faut les deux positives).", "",
                  f"**Verdict : {'passe' if ok else 'échoue'}**"]


def main():
    signals, notes = [], []
    for sym, cfg in e.ASSETS.items():
        print(f"Test {sym}...", flush=True)
        df = e.dl(cfg["ticker"], "730d", "1h")
        if len(df) < 1500:
            notes.append(f"{sym} : données insuffisantes ({len(df)} H1)")
            continue
        df.index = pd.to_datetime(df.index, utc=True)
        df = indicators(df[df.index + HOUR <= pd.Timestamp.now(tz="UTC")])
        for source in (asia, yours, others):
            signals += [s for s in source(df, sym) if s]
        notes.append(f"{sym} : H1 depuis le {df.index[0]:%d/%m/%Y}")
    if len(signals) < 500:
        raise SystemExit("Trop peu de signaux : données indisponibles ?\n" + "\n".join(notes))
    text = "\n".join(report(signals) + ["", "## Données utilisées", ""] + [f"- {n}" for n in notes])
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
