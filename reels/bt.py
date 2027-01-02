"""Backtest de méthodes vues en reels. Aucun ordre réel. Règles fixées avant de voir les résultats."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008, "GBPUSD": 0.00012, "USDJPY": 0.012}


def trade(d, i, g, sl, tp, spread, end=None, rr=None):
    """Entrée à l'ouverture après i, SL prioritaire. Renvoie (R net, position de sortie) ou None."""
    o, h, l, c = d["_a"]
    end = len(o) - 1 if end is None else end
    if i + 1 > end:
        return None
    en = o[i + 1]
    risk = (en - sl) * g
    if not risk > 2 * spread:
        return None
    if rr is not None:
        tp = en + g * rr * risk
    if (tp - en) * g <= 0:
        return None
    for j in range(i + 1, end + 1):
        if ((l[j] if g > 0 else h[j]) - sl) * g <= 0:
            px = min(o[j], sl) if g > 0 else max(o[j], sl)
        elif ((h[j] if g > 0 else l[j]) - tp) * g >= 0:
            px = tp
        elif j == end and end < len(o) - 1:
            px = c[j]
        else:
            continue
        return ((px - en) * g - spread) / risk, j
    return None


def arrays(d):
    d.attrs.clear()
    return {"_a": tuple(d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))}


def report(name, rows):
    if not rows:
        print(f"{name} | aucun trade")
        return
    t = pd.DataFrame(rows, columns=["t", "s", "r"]).sort_values("t")
    r = t.r.to_numpy()
    eq = np.r_[0, r.cumsum()]
    err = 2 * r.std(ddof=1) / len(r) ** 0.5 if len(r) > 1 else float("nan")
    half = len(t) // 2
    print(f"{name} | n={len(r)} gagnants={100 * (r > 0).mean():.0f}% total={r.sum():+.1f}R par_trade={r.mean():+.3f}±{err:.3f} "
          f"baisse={(np.maximum.accumulate(eq) - eq).max():.0f}R moities={r[:half].sum():+.1f}/{r[half:].sum():+.1f} "
          + str({s: round(float(g.r.sum()), 1) for s, g in t.groupby('s')}))


# ---------- H1 : ADX et Fibonacci ----------
def load_h1(s):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / f"history/{s}-*.csv")))])
    d["Datetime"] = pd.to_datetime(d.Datetime, utc=True)
    return d.drop_duplicates("Datetime").set_index("Datetime").sort_index().dropna(subset=["Open", "High", "Low", "Close"])


def wilder(x):
    return x.ewm(alpha=1 / 14, adjust=False).mean()


def adx_rows(s, d, rr):
    h, l, c = d.High, d.Low, d.Close
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    atr = wilder(tr)
    p = 100 * wilder(up.where((up > dn) & (up > 0), 0.0)) / atr
    m = 100 * wilder(dn.where((dn > up) & (dn > 0), 0.0)) / atr
    adx = wilder((100 * (p - m).abs() / (p + m)).fillna(0))
    ema = c.ewm(span=50, adjust=False).mean()
    strong = (adx > 20) & (adx > adx.shift())
    buy = (p > m) & (p.shift() <= m.shift()) & strong & (c > ema)
    sell = (m > p) & (m.shift() <= p.shift()) & strong & (c < ema)
    sig = np.where(buy, 1, np.where(sell, -1, 0))
    a, out, free = arrays(d), [], 0
    for i in np.nonzero(sig)[0]:
        if i < 300 or i < free or i + 1 >= len(d):
            continue
        g = int(sig[i])
        res = trade(a, i, g, a["_a"][0][i + 1] - g * 1.5 * atr.iloc[i], None, SPREAD[s], rr=rr)
        if res:
            out.append((d.index[i], s, res[0]))
            free = res[1] + 1
    return out


def fib_rows(s, d, ext):
    a = arrays(d)
    o, h, l, c = a["_a"]
    v = d.Volume.to_numpy(float)
    avg = d.Volume.rolling(20).mean().shift().to_numpy()
    k, out, free = 3, [], 0
    lows, highs, used = [], [], set()
    for i in range(2 * k, len(d) - 1):
        p = i - k
        if l[p] == l[p - k:i + 1].min():
            lows.append(p)
        if h[p] == h[p - k:i + 1].max():
            highs.append(p)
        if i < 300 or i < free or not (v[i] > 1.5 * avg[i] > 0):
            continue
        for g, piv, ext_px, opp in ((1, lows, h, l), (-1, highs, l, h)):
            if len(piv) < 2:
                continue
            A, C = piv[-2], piv[-1]
            if (A, C, g) in used or (opp[C] - opp[A]) * g <= 0 or C - A < 5 or i - C > 100:
                continue
            seg = ext_px[A:C + 1]
            B = A + int(seg.argmax() if g > 0 else seg.argmin())
            line = opp[C] + (opp[C] - opp[A]) / (C - A) * (i - C)
            level = ext_px[B]
            if not ((c[i] - level) * g > 0 and (c[i - 1] - level) * g <= 0 and (c[i] - line) * g > 0):
                continue
            used.add((A, C, g))
            tp = opp[A] + ext * (level - opp[A])
            res = trade(a, i, g, opp[C], tp, SPREAD[s])
            if res:
                out.append((d.index[i], s, res[0]))
                free = res[1] + 1
                break
    return out


# ---------- M5 : ORB et bandes VWAP ----------
M5 = {  # actif : (ticker Yahoo, fuseau, ouverture, fermeture, spread)
    "NAS100": ("NQ=F", "America/New_York", "09:30", "16:00", 2.0),
    "XAUUSD": ("GC=F", "America/New_York", "09:30", "16:00", 0.46),
    "BTCUSD": ("BTC-USD", "America/New_York", "09:30", "16:00", 30.0),
    "EURUSD": ("6E=F", "Europe/London", "08:00", "16:30", 0.00008),
    "GBPUSD": ("6B=F", "Europe/London", "08:00", "16:30", 0.00012),
    "USDJPY": ("6J=F", "Europe/London", "08:00", "16:30", 0.0000005),
}


def orb_rows(s, d, rr):
    _, tz, op, cl, spread = M5[s]
    x = d.tz_convert(tz).between_time(op, cl, inclusive="left")
    x = x.assign(rvol=x.Volume / x.Volume.groupby(x.index.time).transform(lambda v: v.shift().rolling(10, min_periods=5).mean()))
    out = []
    for day, g_ in x.groupby(x.index.date):
        if len(g_) < 12 or g_.index[0].strftime("%H:%M") != op:
            continue
        a = arrays(g_[["Open", "High", "Low", "Close"]].copy())
        c = a["_a"][3]
        hi, lo = g_.High.iloc[:3].max(), g_.Low.iloc[:3].min()
        typ = (g_.High + g_.Low + g_.Close) / 3
        vwap = ((typ * g_.Volume).cumsum() / g_.Volume.cumsum().replace(0, np.nan)).to_numpy()
        rv = g_.rvol.to_numpy()
        for i in range(3, len(g_) - 1):
            g = 1 if c[i] > hi else -1 if c[i] < lo else 0
            if g and rv[i] > 2 and (c[i] - vwap[i]) * g > 0:
                res = trade(a, i, g, lo if g > 0 else hi, None, spread, end=len(g_) - 1, rr=rr)
                if res is None and i + 1 == len(g_) - 1:
                    break
                if res:
                    out.append((g_.index[i], s, res[0]))
                break
    return out


def vwap_rows(s, d, rr):
    spread = M5[s][4]
    out = []
    for day, g_ in d.groupby(d.index.date):
        if len(g_) < 100 or g_.Volume.sum() <= 0:
            continue
        a = arrays(g_[["Open", "High", "Low", "Close"]].copy())
        o, h, l, c = a["_a"]
        typ, vol = (g_.High + g_.Low + g_.Close) / 3, g_.Volume.astype(float)
        cum = vol.cumsum().replace(0, np.nan)
        vw = (typ * vol).cumsum() / cum
        sd = (((typ ** 2) * vol).cumsum() / cum - vw ** 2).clip(lower=0) ** 0.5
        vw, sd = vw.to_numpy(), sd.to_numpy()
        arm, free = {1: None, -1: None}, 0
        for i in range(24, len(g_) - 1):
            for g in (1, -1):
                ext = l[i] if g > 0 else h[i]
                if (ext - (vw[i] - g * 2 * sd[i])) * g <= 0:
                    arm[g] = ext if arm[g] is None else (min(arm[g], ext) if g > 0 else max(arm[g], ext))
                elif arm[g] is not None:
                    arm[g] = min(arm[g], ext) if g > 0 else max(arm[g], ext)
                if arm[g] is None or (c[i] - vw[i]) * g <= 0:
                    continue
                rng = h[i] - l[i]
                strong = rng > 0 and ((c[i] - l[i]) if g > 0 else (h[i] - c[i])) / rng >= 0.75
                if strong and i >= free:
                    res = trade(a, i, g, arm[g], None, spread, end=len(g_) - 1, rr=rr)
                    if res:
                        out.append((g_.index[i], s, res[0]))
                        free = res[1] + 1
                arm[g] = None
    return out


if __name__ == "__main__":
    if sys.argv[1] == "h1":
        data = {s: load_h1(s) for s in SPREAD}
        for rr in (1.5, 2, 3):
            report(f"ADX TP{rr}R", [x for s, d in data.items() for x in adx_rows(s, d, rr)])
        for ext in (1.272, 1.618):
            report(f"FIB ext{ext}", [x for s, d in data.items() if s != "BTCUSD" for x in fib_rows(s, d, ext)])
    else:
        import yfinance as yf
        data = {}
        for s, cfg in M5.items():
            d = yf.download(cfg[0], period="60d", interval="5m", progress=False, auto_adjust=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d.dropna(subset=["Open", "High", "Low", "Close"])
            if len(d):
                d.index = pd.to_datetime(d.index, utc=True)
                data[s] = d
            print("donnees", s, len(d), d.index.min(), d.index.max())
        for rr in (2, 3):
            report(f"ORB TP{rr}R", [x for s, d in data.items() for x in orb_rows(s, d, rr)])
        for rr in (2, 3):
            report(f"VWAP TP{rr}R", [x for s, d in data.items() for x in vwap_rows(s, d, rr)])
