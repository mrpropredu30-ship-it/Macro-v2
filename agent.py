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

import requests

import engine as e

HERE = Path(__file__).resolve().parent
MEMORY = HERE / "agent_memory.json"
SPREAD = {"XAUUSD": 0.46, "NAS100": 2.0, "BTCUSD": 30.0, "EURUSD": 0.00008,
          "GBPUSD": 0.00012, "USDJPY": 0.012}
# +1 : l'actif monte avec le dollar ; -1 : il monte quand le dollar baisse
DOLLAR = {"XAUUSD": -1, "NAS100": -1, "BTCUSD": -1, "EURUSD": -1, "GBPUSD": -1, "USDJPY": 1}
STEP = {"H1": pd.Timedelta(hours=1), "H4": pd.Timedelta(hours=4), "D1": pd.Timedelta(days=1)}
HOLD = 48
# coûts relevés dans le MT5 le 30/12/2026, en unités de prix pour 1 unité. Glissement : part supposée du spread.
SLIPPAGE = 0.5
# swap par nuit (achat, vente) : positif = coût, négatif = crédit
SWAP = {"XAUUSD": (0.5534, 0.233), "NAS100": (6.0096, -0.7469), "BTCUSD": (30.0135, 28.1295),
        "EURUSD": (0.0000802, -0.0000061), "GBPUSD": (0.0000507, 0.0000372), "USDJPY": (-0.00797, 0.01689)}
# commission à l'ouverture : (montant fixe, part du prix)
COMMISSION = {"XAUUSD": (0.05, 0), "NAS100": (0, 0), "BTCUSD": (0, 0.0004),
              "EURUSD": (0.00005, 0), "GBPUSD": (0.00005, 0), "USDJPY": (0, 0.00005)}
# glissement total quand le stop est touché, en part du prix (mesuré fin déc. 2026 : environ 125 points sur BTC, 0,35 sur l'or)
STOP_SLIP = {"BTCUSD": 0.0025, "XAUUSD": 0.0001}
COSTS_VERSION = 3
EXITS = [(1.0, 1.0), (1.0, 2.0), (1.5, 1.5), (1.5, 2.0), (1.5, 3.0), (2.0, 2.0)]  # (stop en ATR, TP en R)
BUDGET = float(os.environ.get("AGENT_BUDGET", "420"))  # secondes de recherche par passage
DEMO_TRADES, MAX_DEMO = 100, 30
CAND_Z, MAX_CAND = 2.0, 30  # « candidate » : suivie sur papier, non prouvée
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
            h1 = real_volume(h1, sym, "730d", "1h", "h")
            d1 = real_volume(d1, sym, "10y", "1d", "D")
            h1 = keep_history(sym, h1[h1.index + STEP["H1"] <= now])
            h4 = h1.resample("4h").agg({"Open": "first", "High": "max", "Low": "min",
                                        "Close": "last", "Volume": "sum"}).dropna()
            for tf, df in (("H1", h1), ("H4", h4), ("D1", d1)):
                frames[tf][sym] = df[df.index + STEP[tf] <= now]  # bougies clôturées seulement
        except Exception as exc:
            print(f"{sym} : données indisponibles ({exc})")
    return frames


HISTORY = HERE / "history"


def keep_history(sym, df):
    """Garde les bougies H1 un mois par fichier : Yahoo oublie au-delà d'environ deux ans, pas nous."""
    HISTORY.mkdir(exist_ok=True)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    old = [pd.read_csv(f, index_col=0) for f in sorted(HISTORY.glob(f"{sym}-*.csv"))]
    if old:
        old = pd.concat(old)
        old.index = pd.to_datetime(old.index, utc=True, format="ISO8601")
        new = df[cols].copy()
        # un volume déjà enregistré n'est pas effacé quand la source ne le fournit plus
        saved = old["Volume"][~old.index.duplicated(keep="last")].reindex(new.index)
        new["Volume"] = new["Volume"].mask((new["Volume"] <= 0) & (saved > 0), saved)
        df = pd.concat([old, new])
        df = df[~df.index.duplicated(keep="last")].sort_index()  # la donnée fraîche l'emporte
    for month, part in df[cols].groupby(df.index.strftime("%Y-%m")):
        path, text = HISTORY / f"{sym}-{month}.csv", part.to_csv(float_format="%.10g")
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
    return df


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


# ====================================================================== nouvelles données
# Volume réel : les devises au comptant n'en ont pas, on prend celui du contrat à terme CME.
FUTURES = {"EURUSD": "6E=F", "GBPUSD": "6B=F", "USDJPY": "6J=F"}
# Rapport COT (CFTC) : code du contrat de chaque actif
COT_CODES = {"XAUUSD": "088691", "NAS100": "209742", "BTCUSD": "133741",
             "EURUSD": "099741", "GBPUSD": "096742", "USDJPY": "097741"}
COT_URL = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
# Surprises économiques : archive publique (2007 à avril 2025) puis calendrier gratuit récent
ARCHIVE_URL = ("https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar/"
               "resolve/main/forex_factory_cache.csv")
CAL_URL = "https://biquote.io/api/calendar"
# effet d'une bonne surprise d'une devise sur l'actif
WEIGHTS = {"XAUUSD": {"USD": -1}, "NAS100": {"USD": -1}, "BTCUSD": {"USD": -1},
           "EURUSD": {"USD": -1, "EUR": 1}, "GBPUSD": {"USD": -1, "GBP": 1}, "USDJPY": {"USD": 1, "JPY": -1}}


def real_volume(df, sym, period, interval, key):
    if sym not in FUTURES or df.empty:
        return df
    try:
        fut = clean(e.dl(FUTURES[sym], period, interval))
        vol = fut["Volume"].groupby(fut.index.floor(key)).sum()
        df = df.copy()
        df["Volume"] = vol.reindex(df.index.floor(key)).fillna(0).to_numpy()
    except Exception as exc:
        print(f"{sym} : volume indisponible ({exc})")
    return df


def load_cot(status):
    out = {}
    for sym, code in COT_CODES.items():
        try:
            r = requests.get(COT_URL, timeout=40, params={
                "$where": f"cftc_contract_market_code='{code}'", "$limit": 5000,
                "$order": "report_date_as_yyyy_mm_dd"})
            r.raise_for_status()
            df = pd.DataFrame(r.json())
            num = lambda k: pd.to_numeric(df[k], errors="coerce")
            net = (num("noncomm_positions_long_all") - num("noncomm_positions_short_all")) / num("open_interest_all")
            # arrêté le mardi, publié le vendredi : on attend le lundi pour ne jamais tricher
            net.index = pd.to_datetime(df["report_date_as_yyyy_mm_dd"], utc=True) + pd.Timedelta(days=6)
            net = net.dropna().sort_index()
            if len(net) < 60:
                raise ValueError(f"{len(net)} rapports")
            out[sym] = {"net": net, "change": net - net.shift(4),
                        "rank": net.rolling(156, min_periods=52).rank(pct=True)}
        except Exception as exc:
            print(f"COT {sym} : indisponible ({exc})")
    status["Positions des traders (COT)"] = (
        f"{len(out)}/6 actifs, dernier rapport utilisable à partir du "
        f"{max(v['net'].index[-1] for v in out.values()):%d/%m/%Y}" if out else "indisponible à ce passage")
    return out


def number(x):
    text = str(x).strip().replace(",", "").replace("%", "").replace("<", "").replace(">", "").split("|")[0]
    scale = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}.get(text[-1:].upper(), 1)
    try:
        value = float(text[:-1] if scale != 1 else text) * scale
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def release(when_, currency, name, actual, forecast):
    """[heure, devise, nom, sens] : sens +1 si le chiffre est meilleur que prévu pour la devise."""
    a, f = number(actual), number(forecast)
    if a is None or f is None or currency not in ("USD", "EUR", "GBP", "JPY"):
        return None
    sign = int(np.sign(a - f))
    if any(w in str(name) for w in ("Unemployment", "Jobless", "Claims")):
        sign = -sign
    return [pd.Timestamp(when_).tz_convert("UTC").isoformat(), currency, str(name)[:60], sign]


def recent_releases(now):
    """Calendrier récent. Les réponses inattendues sont ignorées plutôt que devinées."""
    found, ids = [], {}

    def read(items, currency=None, name=None):
        if isinstance(items, dict):
            items = items.get("data") or items.get("events") or items.get("history") or []
        for x in items if isinstance(items, list) else []:
            try:
                cur, title = x.get("currency") or currency, x.get("name") or name
                row = release(pd.to_datetime(x["time"], utc=True), cur, title,
                              x.get("actual"), x.get("forecast"))
                if row and pd.Timestamp(row[0]) <= now:
                    found.append(row)
                if x.get("eventId") and str(x.get("importance", "high")).lower() == "high":
                    ids[x["eventId"]] = (cur, title)
            except (KeyError, ValueError, TypeError, AttributeError):
                continue

    def get(url, **params):
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    for back in range(0, 100, 10):
        try:
            read(get(CAL_URL, importance="high", countries="US,EU,GB,JP",
                     **{"from": f"{now - pd.Timedelta(days=back + 10):%Y-%m-%d}",
                        "to": f"{now - pd.Timedelta(days=back):%Y-%m-%d}"}))
        except Exception as exc:
            print(f"calendrier : {exc}")
            break
    return found, ids, get, read


def load_surprises(mem, now, status):
    box = mem.setdefault("releases", {"rows": [], "history_day": None})
    found, ids, get, read = recent_releases(now)
    # historique de chaque série, une fois par jour, pour combler le trou depuis avril 2025
    if box["history_day"] != now.date().isoformat() and ids:
        for event_id, (cur, title) in list(ids.items())[:60]:
            try:
                read(get(f"{CAL_URL}/{event_id}/history"), cur, title)
            except Exception as exc:
                print(f"historique {title} : {exc}")
                break
        box["history_day"] = now.date().isoformat()
    merged = {(r[0], r[1], r[2]): r for r in box["rows"] + found}
    box["rows"] = sorted(merged.values())
    rows = list(box["rows"])
    try:
        old = pd.read_csv(ARCHIVE_URL, usecols=["DateTime", "Currency", "Impact", "Event", "Actual", "Forecast"],
                          dtype=str)
        old = old[old["Impact"].str.contains("High", na=False)].dropna(subset=["Actual", "Forecast"])
        times = pd.to_datetime(old["DateTime"], utc=True, errors="coerce", format="ISO8601")
        old = old[times >= now - pd.Timedelta(days=3700)]
        for t, x in zip(times[times >= now - pd.Timedelta(days=3700)], old.itertuples()):
            row = release(t, x.Currency, x.Event, x.Actual, x.Forecast)
            if row:
                rows.append(row)
    except Exception as exc:
        print(f"archive des surprises : indisponible ({exc})")
    if not rows:
        status["Surprises économiques"] = "indisponibles à ce passage"
        return None
    df = pd.DataFrame(rows, columns=["time", "cur", "name", "sign"])
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    df = df.sort_values("time").reset_index(drop=True)
    # couvert = au moins une publication connue dans les 10 jours précédents
    days = pd.date_range(now - pd.Timedelta(days=730), now, freq="D")
    share = np.mean(covered(df, days))
    status["Surprises économiques"] = (f"{len(df)} chiffres ; {share:.0%} des deux dernières années couvertes"
                                       + (" (le reste n'est pas testé)" if share < 0.95 else ""))
    return df


def covered(df, when_):
    known = pd.DatetimeIndex(df["time"]) + pd.Timedelta(hours=1)
    pos = known.searchsorted(when_, side="right") - 1
    last = known[np.clip(pos, 0, None)]
    return (pos >= 0) & np.asarray((when_ - last) <= pd.Timedelta(days=10))


def surprise_filters(df, sym, closes):
    weight = df["cur"].map(WEIGHTS[sym]).fillna(0).to_numpy(float) * df["sign"].to_numpy(float)
    known = pd.DatetimeIndex(df["time"]) + pd.Timedelta(hours=1)  # marge de sécurité d'une heure
    total = np.concatenate([[0.0], np.cumsum(weight)])
    count = np.concatenate([[0.0], np.cumsum(np.abs(weight))])
    now_ = known.searchsorted(closes, side="right")
    day = known.searchsorted(closes - pd.Timedelta(days=1), side="right")
    week = known.searchsorted(closes - pd.Timedelta(days=5), side="right")
    ok = covered(df, closes)
    d, w = total[now_] - total[day], total[now_] - total[week]
    quiet = ok & (count[now_] - count[day] == 0)
    return {"surprises du jour favorables": (ok & (d > 0), ok & (d < 0)),
            "surprises de la semaine favorables": (ok & (w > 0), ok & (w < 0)),
            "surprises de la semaine contraires": (ok & (w < 0), ok & (w > 0)),
            "pas de surprise depuis 24 h": (quiet, quiet)}


def cot_filters(data, sym, closes):
    side = -1 if sym == "USDJPY" else 1  # le contrat à terme est le yen
    values = {k: asof(v, closes) for k, v in data.items()}
    # un rapport de plus de 3 semaines ne compte plus
    pos = data["net"].index.searchsorted(closes, side="right") - 1
    stale = np.asarray(closes - data["net"].index[np.clip(pos, 0, None)]) > np.timedelta64(21, "D")
    for v in values.values():
        v[stale] = np.nan
    net, change = values["net"] * side, values["change"] * side
    rank = values["rank"] if side > 0 else 1 - values["rank"]
    return {"COT : spéculateurs du même côté": (net > 0, net < 0),
            "COT : position en hausse sur 4 semaines": (change > 0, change < 0),
            "COT : contre une position extrême": (rank < 0.2, rank > 0.8)}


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
    # couverture jugée depuis le premier volume connu : le contrat à terme commence plus tard que le comptant.
    # Une bougie sans volume n'est ni « forte » ni « faible » : elle ne donne aucun signal de volume.
    known = v.where(v > 0)
    usual = known.rolling(20, min_periods=15).mean()
    if (v > 0).any() and (v.loc[(v > 0).idxmax():] > 0).mean() > 0.8:
        filt["volume fort"] = both(known > 1.3 * usual)
        day = df.index.date
        vwap = ((h + l + c) / 3 * v).groupby(day).cumsum() / v.groupby(day).cumsum().replace(0, np.nan)
        if tf != "D1":
            filt["du bon côté du VWAP"] = (((c > vwap) & (v > 0)).to_numpy(), ((c < vwap) & (v > 0)).to_numpy())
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
    if "volume fort" in filt:
        filt["volume faible"] = both(known < 0.7 * usual)
        spike = known > 2 * usual.shift()
        trig["Pic de volume"] = ((spike & (body > 0)).to_numpy(bool), (spike & (body < 0)).to_numpy(bool))
    if sym in macro.get("COT", {}):
        filt.update(cot_filters(macro["COT"][sym], sym, closes))
    if macro.get("SURPRISE") is not None:
        filt.update(surprise_filters(macro["SURPRISE"], sym, closes))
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
        end = rows + 1 + np.where(lost, i, np.where(won, j, HOLD - 1))
        day = np.asarray((df.index.normalize() - df.index[0].normalize()).days)
        nights = day[np.minimum(end, n - 1)] - day[np.minimum(rows + 1, n - 1)]
        fixed, rate = COMMISSION[sym]
        cost = SPREAD[sym] * (1 + SLIPPAGE) + fixed + rate * entry + SWAP[sym][0 if g > 0 else 1] * nights
        # au stop, le glissement mesuré remplace le demi-spread déjà compté
        cost = cost + np.where(lost, np.maximum(STOP_SLIP.get(sym, 0) * entry - SPREAD[sym] * SLIPPAGE, 0), 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = ((price - entry) * g - cost) / risk
            r[~(risk > 3 * SPREAD[sym])] = np.nan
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


def passes(lab, stage, res, need, bar):
    """Compte chaque étape de l'entonnoir et la première raison d'échec."""
    box = lab.setdefault("funnel", {}).setdefault(stage, {"trades": 0, "loss": 0, "random": 0, "ok": 0})
    why = "trades" if res["n"] < need else "loss" if res["mean"] <= 0 else "random" if res["z"] < bar else "ok"
    box[why] += 1
    return why == "ok"


REASONS = {"trades": "pas assez de trades", "loss": "perdante après spread",
           "random": "pas assez mieux que le hasard"}
REPAIR_BUDGET, REPAIR_DEPTH, REPAIR_EXAMS = 60.0, 3, 5


def diagnose(res, need, bar):
    return "trades" if res["n"] < need else "loss" if res["mean"] <= 0 else "random"


def enqueue(lab, s, stage, why, gen, score):
    if gen >= REPAIR_DEPTH:
        return
    base = {k: s[k] for k in ("tf", "trigger", "filters", "k", "tp")}
    queue = [q for q in lab.get("queue", []) if key_of(q["s"]) != key_of(base)]
    queue.append({"s": base, "stage": stage, "why": why, "gen": gen, "score": score})
    lab["queue"] = sorted(queue, key=lambda q: (q["gen"], -q["score"]))[:80]


def variants(s, why, filt):
    """Une seule modification à la fois, choisie selon la raison de l'échec."""
    out = []

    def add(change, **new):
        out.append((change, dict(s, **new)))

    for f in s["filters"]:
        add(f"retirer « {f} »", filters=[x for x in s["filters"] if x != f])
    if why != "trades":
        for f in filt:
            if f in s["filters"]:
                continue
            if len(s["filters"]) < 3:
                add(f"ajouter « {f} »", filters=sorted(s["filters"] + [f]))
            else:
                for old in s["filters"]:
                    add(f"remplacer « {old} » par « {f} »",
                        filters=sorted([x for x in s["filters"] if x != old] + [f]))
    if why != "random":
        for k, tp in EXITS:
            if (k, tp) != (s["k"], s["tp"]):
                add(f"stop {k} ATR et TP {tp} R", k=k, tp=tp)
    return out


def repair(mem, markets_by_tf, budget, rng):
    """Modifie les méthodes qui ont échoué, puis leur fait repasser les trois étapes depuis le début."""
    lab = mem["lab"]
    if not lab.get("queue_seeded"):
        for p in lab["pool"][:40]:
            enqueue(lab, p, "validation", "random", 0, p["score"])
        lab["queue_seeded"] = True
    examined = set(lab.setdefault("examined", []))
    done_before = set(lab.setdefault("repaired", []))
    stop, exams = time.time() + budget, 0
    while lab.get("queue") and time.time() < stop:
        item = lab["queue"].pop(0)
        s, tf = item["s"], item["s"]["tf"]
        markets = markets_by_tf.get(tf)
        if not markets or tf not in lab["cuts"]:
            continue
        start, cut1, cut2, end = [pd.Timestamp(x) for x in lab["cuts"][tf]]
        need = 80 if tf == "D1" else 150
        options = variants(s, item["why"], sorted({k for m in markets for k in m.filt}))
        rng.shuffle(options)
        best = []
        for change, child in options[:40]:
            if key_of(child) in examined or key_of(child) in done_before:
                continue
            train = evaluate(markets, child, start, cut1)  # étape 1
            if train["n"] >= need and train["mean"] > 0 and train["z"] >= 2:
                best.append((train["z"], change, child, train))
        best.sort(key=lambda x: -x[0])
        entry = {"key": key_of(s), "stage": item["stage"], "why": item["why"], "change": None,
                 "result": "aucune modification ne passe la recherche"}
        for score, change, child, train in best[:3]:
            key = key_of(child)
            done_before.add(key)
            lab["repaired"].append(key)
            valid = evaluate(markets, child, cut1, cut2)  # étape 2
            entry["change"] = change
            if valid["n"] < need // 3 or valid["mean"] <= 0 or valid["z"] < 1.5:
                why = diagnose(valid, need // 3, 1.5)
                entry["result"] = f"échoue à la validation : {REASONS[why]}"
                if score == best[0][0]:
                    enqueue(lab, child, "validation", why, item["gen"] + 1, score)
                continue
            if exams >= REPAIR_EXAMS:  # on garde l'examen pour un prochain passage
                enqueue(lab, s, item["stage"], item["why"], item["gen"], item["score"])
                lab["repaired"].remove(key)
                entry["result"] = "passe la validation, examen remis à plus tard"
                break
            exams += 1
            lab["exams"] += 1
            examined.add(key)
            lab["examined"].append(key)
            exam = evaluate(markets, child, cut2, end)  # étape 3
            bar = NormalDist().inv_cdf(1 - 0.05 / max(lab["exams"], 20))
            why = diagnose(exam, need // 3, bar)
            # retouchée d'après les tests : jamais mieux que « candidate », seule la démo tranche
            add_candidate(lab, child, key, exam, need)
            if key in lab["found"]:
                lab["found"][key]["repaired"] = True
                entry["result"] = "a repassé les trois étapes : candidate à observer"
            else:
                entry["result"] = f"échoue à l'examen : {REASONS[why]}"
                enqueue(lab, child, "examen", why, item["gen"] + 1, score)
            break
        lab["journal"] = ([entry] + lab.get("journal", []))[:25]
    lab["repaired"] = lab["repaired"][-3000:]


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
        if not passes(lab, "search", train, need, 2):
            continue
        lab["pool"] = sorted([p for p in lab["pool"] if key_of(p) != key] + [dict(s, score=train["z"])],
                             key=lambda p: -p["score"])[:60]
        valid = evaluate(markets, s, cut1, cut2)
        if not passes(lab, "valid", valid, need // 3, 1.5):
            near = [x for x in lab["funnel"].get("near", []) if x["key"] != key]
            near.append({"key": key, "train": train, "valid": valid})
            lab["funnel"]["near"] = sorted(near, key=lambda x: -x["train"]["z"])[:5]
            enqueue(lab, s, "validation", diagnose(valid, need // 3, 1.5), 0, train["z"])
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
        passes(lab, "exam", exam, need // 3, bar)
        if exam["n"] >= need // 3 and exam["mean"] > 0 and exam["z"] >= bar:
            lab["found"][key] = dict(s, state="démo", born=datetime.now(timezone.utc).isoformat(),
                                     train=train, valid=valid, exam=exam, forward={})
        else:
            add_candidate(lab, s, key, exam, need)
            enqueue(lab, s, "examen", diagnose(exam, need // 3, bar), 0, train["z"])
    lab["seen"] = list(seen)[-30000:]
    return {"nouvelles": done, "examens": lab["exams"] - before}


def add_candidate(lab, s, key, exam, need):
    """Score correct mais sous la barre : observée à part, sans être comptée comme une réussite."""
    cands = [x for x in lab["found"].values() if x["state"] == "candidate"]
    if (exam["n"] < need // 3 or exam["mean"] <= 0 or exam["z"] < CAND_Z or len(cands) >= MAX_CAND
            or any(x["tf"] == s["tf"] and x["trigger"] == s["trigger"] for x in cands) or key in lab["found"]):
        return
    base = {k: s[k] for k in ("tf", "trigger", "filters", "k", "tp")}
    lab["found"][key] = dict(base, state="candidate", cand=True, born=datetime.now(timezone.utc).isoformat(),
                             exam=exam, forward={})


def recheck_costs(mem, markets_by_tf):
    """Quand les coûts changent, les méthodes retenues sont renotées ; celles qui ne tiennent plus sortent."""
    lab = mem["lab"]
    if lab.get("costs") == COSTS_VERSION or any(len(markets_by_tf.get(tf, [])) < len(e.ASSETS) for tf in STEP):
        return
    for s in lab["found"].values():
        if s["state"] not in ("démo", "candidate"):
            continue
        _, _, cut2, end = [pd.Timestamp(x) for x in lab["cuts"][s["tf"]]]
        exam = evaluate(markets_by_tf[s["tf"]], s, cut2, end)
        s["exam"] = exam
        if exam["mean"] <= 0 or exam["z"] < CAND_Z:
            s["state"] = "écartée avec les vrais coûts"
    lab["costs"] = COSTS_VERSION


def recover_candidates(mem, markets_by_tf):
    """Une seule fois : repêche les candidates parmi les examens déjà passés (sans nouvel examen)."""
    lab = mem["lab"]
    if lab.get("recovered") or not lab["cuts"] or any(len(markets_by_tf.get(tf, [])) < len(e.ASSETS) for tf in STEP):
        return
    past = []
    for key in lab.get("examined", []):
        tf, trigger, filters, k, tp = key.split("|")
        s = {"tf": tf, "trigger": trigger, "filters": [f for f in filters.split("+") if f],
             "k": float(k), "tp": float(tp)}
        _, _, cut2, end = [pd.Timestamp(x) for x in lab["cuts"][tf]]
        past.append((evaluate(markets_by_tf[tf], s, cut2, end), key, s))
    for exam, key, s in sorted(past, key=lambda x: -x[0]["z"]):
        add_candidate(lab, s, key, exam, 80 if s["tf"] == "D1" else 150)
    lab["recovered"] = True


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
            "events": events[:12], "calendar_ok": data.get("calendar_ok"), "news": [h.get("title", "") for h in (data.get("headlines") or [])[:8]],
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
        if s["state"] not in ("démo", "confirmée", "candidate"):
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
                trial = s["state"] == "candidate"
                if trial:
                    refus = "candidate non prouvée : suivie, pas prise"
                book["trades"].append({
                    "cand": trial,
                    "id": uid, "key": key, "tf": s["tf"], "sym": m.sym, "side": side, "k": s["k"], "tp_r": s["tp"],
                    "time": when.isoformat(), "price": price, "sl": price - g * s["k"] * float(m.atr[i]),
                    "tp": price + g * s["tp"] * s["k"] * float(m.atr[i]), "taken": refus is None, "reason": refus,
                    "money": round(book["balance"] * RISK, 2), "r": None, "closed": None,
                    "context": snapshot["time"]})
                mem["contexts"][snapshot["time"]] = snapshot  # le contexte de chaque décision est gardé
    # 3. juger les démos
    for s in lab["found"].values():
        values = list(s["forward"].values())
        if s["state"] in ("démo", "candidate") and len(values) >= DEMO_TRADES:
            margin = 2 * np.std(values, ddof=1) / len(values) ** 0.5
            bad = "candidate rejetée" if s["state"] == "candidate" else "rejetée en démo"
            s["state"] = "confirmée" if np.mean(values) > margin else bad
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
    if lab["tried"] > 3000 and not any(not x.get("cand") for x in lab["found"].values()):
        add("Testeur", "Aucune méthode n'a passé l'examen final, y compris avec volume réel, positions des "
                       "traders et surprises économiques (voir « Données utilisées »).")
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
    if snapshot.get("calendar_ok") is False:
        add("Veilleur", "Calendrier économique injoignable : vérifier sa source. Les annonces ne bloquent plus les trades.")
    elif not snapshot["events"]:
        add("Veilleur", "Aucune annonce majeure dans les 72 h au calendrier de la semaine.")
    refused = [t for t in mem["paper"]["trades"] if not t["taken"] and not t.get("cand") and t["r"] is not None]
    if len(refused) >= 30:
        mean = np.mean([t["r"] for t in refused])
        add("Exécuteur", f"Les {len(refused)} signaux refusés auraient fait {mean:+.2f} R en moyenne : "
                         + ("les règles de refus coûtent, à revoir." if mean > 0 else "les refus protègent."))
    return out


# ====================================================================== entrées du terminal et bilan
def follow_setup(bars, t, entry):
    """R obtenu avec cette entrée, même SL et TP1. 0 si jamais entré, None si pas encore tranché."""
    g = 1 if t["bias"] == "BULLISH" else -1
    sl, tp = float(t["sl"]), float(t["tp1"])
    born = pd.Timestamp(t["created_at"])
    after = bars[bars.index >= born]
    inside = None
    for when_, high, low, close in zip(after.index, after["High"], after["Low"], after["Close"]):
        adverse, favour = (low, high) if g > 0 else (high, low)
        if inside is None:
            if (adverse - entry) * g <= 0:
                inside = when_
                if (adverse - sl) * g <= 0:
                    return -1.0, True
            elif (favour - tp) * g >= 0 or when_ - born > pd.Timedelta(hours=72):
                return 0.0, False
            continue
        if (adverse - sl) * g <= 0:
            return -1.0, True
        if (favour - tp) * g >= 0:
            return (tp - entry) * g / abs(entry - sl), True
        if when_ - inside > pd.Timedelta(hours=120):
            return (close - entry) * g / abs(entry - sl), True
    return None


def compare_entries(mem, now):
    """Sur les setups du terminal : entrée prévue contre entrée à mi-chemin du prix, sur papier."""
    done = mem.setdefault("entries", {})
    log = read_json("engine_state.json").get("trade_log") or {}
    cache = {}
    for uid, t in log.items():
        key = f"{uid}|{t.get('created_at')}"
        if key in done or t.get("sym") not in e.ASSETS:
            continue
        try:
            sym = t["sym"]
            if sym not in cache:
                bars = clean(e.dl(e.ASSETS[sym]["ticker"], "60d", "15m"))
                cache[sym] = bars[bars.index + pd.Timedelta(minutes=15) <= now]
            bars = cache[sym]
            born = pd.Timestamp(t["created_at"])
            seen = bars[bars.index + pd.Timedelta(minutes=15) <= born]
            if seen.empty:
                continue
            entry, price = float(t["entry"]), float(seen["Close"].iloc[-1])
            close = entry + 0.5 * (price - entry)
            a, b = follow_setup(bars, t, entry), follow_setup(bars, t, close)
            if a and b:
                done[key] = {"planned": [round(a[0], 3), a[1]], "closer": [round(b[0], 3), b[1]]}
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
            print(f"entrées {uid} : {exc}")


# ====================================================================== stop élargi (observation seule)
WIDE_SINCE = "2027-01-02T11:00:00+00:00"  # setups nés après : données neuves
WIDE = 1.5


def compare_stops(mem, now):
    """Même entrée : stop prévu contre stop 1,5 fois plus large, TP à 1,5 R de chaque stop, coûts déduits."""
    done = mem.setdefault("stops", {})
    log = read_json("engine_state.json").get("trade_log") or {}
    cache = {}
    for uid, t in log.items():
        key = f"{uid}|{t.get('created_at')}"
        sym = t.get("sym")
        try:
            if key in done or sym not in e.ASSETS or pd.Timestamp(t["created_at"]) < pd.Timestamp(WIDE_SINCE):
                continue
            if sym not in cache:
                bars = clean(e.dl(e.ASSETS[sym]["ticker"], "60d", "15m"))
                cache[sym] = bars[bars.index + pd.Timedelta(minutes=15) <= now]
            g = 1 if t["bias"] == "BULLISH" else -1
            entry, risk = float(t["entry"]), abs(float(t["entry"]) - float(t["sl"]))
            fixed, rate = COMMISSION[sym]
            cost = SPREAD[sym] * (1 + SLIPPAGE) + fixed + rate * entry
            row = {}
            for name, width in (("normal", 1.0), ("large", WIDE)):
                plan = dict(t, sl=entry - g * risk * width, tp1=entry + g * risk * width * 1.5)
                res = follow_setup(cache[sym], plan, entry)
                if res:
                    row[name] = round(res[0] - (cost / (risk * width) if res[1] else 0.0), 3)
            if len(row) == 2:
                done[key] = row
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
            print(f"stops {uid} : {exc}")


def stops_html(mem):
    rows = list(mem.get("stops", {}).values())
    lines = "".join(f'<p><b>{label}</b> : {np.mean([x[k] for x in rows]):+.2f} R par setup</p>'
                    for k, label in (("normal", "Stop prévu"), ("large", "Stop 1,5 fois plus large"))) if rows else ""
    return card(f'<h3>Stop élargi (papier)</h3>{lines}<p class="n">{len(rows)} setups terminés depuis le 02/01. '
                'Spread et commissions déduits (ni swap, ni glissement au stop). Au moins 100 avant de conclure.</p>')


# ====================================================================== liste de contrôles (observation seule)
CHECKS = {"news": "Pas d'annonce majeure proche", "cost": "Coût d'entrée sous 10 % du risque",
          "trend": "Dans le sens de la tendance H4", "rr": "Gain visé d'au moins 1,5 fois le risque"}


def checklist(mem, frames):
    """Note chaque setup du terminal avec ce qu'on savait à sa création. N'influence aucune décision."""
    done = mem.setdefault("checklist", {})
    for uid, t in (read_json("engine_state.json").get("trade_log") or {}).items():
        key = f"{uid}|{t.get('created_at')}"
        sym = t.get("sym")
        if key in done or sym not in e.ASSETS:
            continue
        try:
            born, g = pd.Timestamp(t["created_at"]), 1 if t["bias"] == "BULLISH" else -1
            entry, sl, tp = float(t["entry"]), float(t["sl"]), float(t["tp1"])
            risk = abs(entry - sl)
            h4 = frames["H4"].get(sym)
            seen = None if h4 is None else h4[h4.index + STEP["H4"] <= born]["Close"]
            if seen is None or len(seen) <= 200:
                continue  # tendance inconnue pour l'instant : on réessaiera
            fixed, rate = COMMISSION[sym]
            cost = (SPREAD[sym] * (1 + SLIPPAGE) + fixed + rate * entry) / risk
            window = ((t.get("entry_context") or {}).get("macro_snapshot") or {}).get("events_window")
            news = None
            if window is not None:
                ccys = {"USD"} | {"EURUSD": {"EUR"}, "GBPUSD": {"GBP"}, "USDJPY": {"JPY"}}.get(sym, set())
                news = not any(ev.get("country") in ccys and -pd.Timedelta(hours=1)
                               <= pd.Timestamp(ev["date"]) - born <= pd.Timedelta(hours=2) for ev in window)
            done[key] = {"sym": sym, "side": g, "born": born.isoformat(), "cost": round(cost, 4),
                         "checks": {"news": news, "cost": bool(cost <= 0.10),
                                    "trend": bool((ema(seen, 50).iloc[-1] - ema(seen, 200).iloc[-1]) * g > 0),
                                    "rr": bool(round((tp - entry) * g / risk, 2) >= 1.5)}}
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
            print(f"contrôles {uid} : {exc}")


def checklist_html(mem):
    rows = []
    for key, c in mem.get("checklist", {}).items():
        out = mem.get("entries", {}).get(key)
        r = None
        if out:
            r, entered = out["planned"]
            r -= c["cost"] if entered else 0.0
        rows.append((c, [k for k, v in c["checks"].items() if v is False], r))
    if not rows:
        return ""

    def summary(values):
        values = [r for r in values if r is not None]
        return f"{np.mean(values):+.2f} R sur {len(values)} terminés" if values else "aucun terminé"

    body = "".join(f'<p><b>{label}</b> : {len(sel)} setups · {summary(sel)}</p>' for label, sel in
                   (("Pris", [r for _, bad, r in rows if not bad]), ("Refusés", [r for _, bad, r in rows if bad])))
    body += "".join(f'<p class="n">{esc(name)} : {sum(k in bad for _, bad, _ in rows)} refus · '
                    f'{summary([r for _, bad, r in rows if k in bad])}</p>' for k, name in CHECKS.items())
    for c, bad, r in sorted(rows, key=lambda x: x[0]["born"], reverse=True)[:8]:
        why = ", ".join("échec : " + CHECKS[k] for k in bad)
        unknown = "" if c["checks"].get("news") is not None else " (annonces non vérifiables)"
        body += (f'<p><b class="{"neg" if bad else "pos"}">{"Refusé" if bad else "Pris"}</b> · {esc(c["sym"])} '
                 f'{"achat" if c["side"] > 0 else "vente"} du {when(c["born"])}'
                 f'{"" if r is None else f" · {r:+.2f} R"}<br><span class="n">{esc(why)}{unknown}</span></p>')
    return card('<h3>Liste de contrôles (observation)</h3><p class="n">Ne bloque et ne change rien. Chaque setup du '
                'terminal est noté avec ce qu\'on savait à sa création. Résultats sur papier, coûts d\'entrée '
                'déduits (swap non compté). Il faut au moins 100 setups terminés avant de conclure.</p>' + body)


# ====================================================================== entrées Fibonacci (observation seule)
FIBO = {"0.236": "0.236", "0.382": "0.382", "0.5": "0.5", "0.618": "0.618", "0.705": "0.705 (actuelle)",
        "mix": "Mix moitié 0.618, moitié 0.705"}


FIBO_TP = (1.5, 1.0)  # TP en multiples du risque


def compare_fibo(mem, now):
    """Mêmes setups du terminal, autres niveaux d'entrée. Même SL, TP à 1,5 ou 1 fois le risque, coûts d'entrée déduits."""
    done = mem.setdefault("fibo_tp", {})
    mem.pop("fibo", None)
    cache = {}
    for uid, t in (read_json("engine_state.json").get("trade_log") or {}).items():
        key = f"{uid}|{t.get('created_at')}"
        sym = t.get("sym")
        if key in done or sym not in e.ASSETS:
            continue
        try:
            bias, a, b = str(t["setup_id"]).split("_")
            hi, lo = max(float(a), float(b)), min(float(a), float(b))
            g = 1 if bias == "BULLISH" else -1
            sl, born = float(t["sl"]), pd.Timestamp(t["created_at"])
            if sym not in cache:
                bars = clean(e.dl(e.ASSETS[sym]["ticker"], "60d", "15m"))
                cache[sym] = bars[bars.index + pd.Timedelta(minutes=15) <= now]
            bars = cache[sym]
            seen = bars[bars.index + pd.Timedelta(minutes=15) <= born]
            if seen.empty:
                continue
            price = float(seen["Close"].iloc[-1])
            found = {str(tp_r): {} for tp_r in FIBO_TP}
            levels = [n for n in FIBO if n != "mix"]
            for name in levels:
                level = float(t["entry"]) if name == "0.705" else (hi - float(name) * (hi - lo) if g > 0
                                                                   else lo + float(name) * (hi - lo))
                if (price - level) * g < 0:  # prix déjà au-delà : l'ordre serait exécuté au prix du moment
                    level = price
                risk = (level - sl) * g
                for tp_r in FIBO_TP:
                    if risk <= 0:  # prix déjà au-delà du SL : pas d'entrée
                        found[str(tp_r)][name] = [0.0, False]
                        continue
                    res = follow_setup(bars, {**t, "tp1": level + g * tp_r * risk}, level)
                    if res is None:
                        continue
                    fixed, rate = COMMISSION[sym]
                    cost = (SPREAD[sym] * (1 + SLIPPAGE) + fixed + rate * level) / risk if res[1] else 0.0
                    found[str(tp_r)][name] = [round(res[0] - cost, 3), res[1]]
            # on n'enregistre que quand toutes les variantes sont tranchées : elles portent sur les mêmes setups
            if all(len(x) == len(levels) for x in found.values()):
                for x in found.values():
                    x["mix"] = [round((x["0.618"][0] + x["0.705"][0]) / 2, 3), x["0.618"][1] or x["0.705"][1]]
                done[key] = found
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
            print(f"fibo {uid} : {exc}")


def fibo_html(mem):
    rows = list(mem.get("fibo_tp", {}).values())
    if not rows:
        return ""

    def line(tp_r, name):
        values = [x[str(tp_r)][name] for x in rows]
        taken = [r for r, filled in values if filled]
        won = f" · {100 * np.mean([r > 0 for r in taken]):.0f} % gagnants" if taken else ""
        return (f'<br><span class="n">TP {tp_r:g} R : {len(taken)} entrées{won} · total '
                f'{sum(r for r, _ in values):+.1f} R · {np.mean([r for r, _ in values]):+.2f} R par setup</span>')

    body = "".join(f'<p><b>{label}</b>{"".join(line(tp_r, k) for tp_r in FIBO_TP)}</p>' for k, label in FIBO.items())
    return card(f'<h3>Entrées Fibonacci (observation)</h3><p class="n">{len(rows)} setups terminés. Pour ne rien perdre '
                'il faut environ 40 % de gagnants à 1,5 R et 50 % à 1 R.</p>' + body + '<p class="n">Même SL. Spread, '
                'commissions et demi-spread de glissement déduits (ni swap, ni glissement au stop). Un setup sans entrée '
                'compte 0 R. Il faut au moins 100 setups avant de conclure.</p>')


def demo_results():
    """Rassemble les résultats en R de toutes les démos à partir de leurs journaux."""
    groups = {}

    def walk(node, label):
        if isinstance(node, dict):
            r = node.get("r")
            if isinstance(r, (int, float)):
                if node.get("status", "closed") == "closed" and node.get("take", True):
                    name = f"{label} · {node['var']}" if node.get("var") else label
                    groups.setdefault(name, []).append((str(node.get("time", "")), float(r)))
                return
            for k, v in node.items():
                # un nom de variante (or2) précise le groupe
                walk(v, f"{label} · {k}" if k[1:3] == ". " else label)
        elif isinstance(node, list):
            for v in node:
                walk(v, label)

    for name, label in (("or_journal.json", "Démo 1"), ("or2_journal.json", "Démo 2"), ("or3_journal.json", "Démo 3"),
                        ("or5_journal.json", "Démo 5"), ("or6_journal.json", "Démo 6"),
                        ("ia_journal.json", "Terminal IA (pris)")):
        data = read_json(name)
        walk(data.get("closed") if name == "ia_journal.json" else data.get("trades", data), label)
    return groups


def demo4_cards():
    """La démo 4 n'a pas de stop : ses résultats sont en points de base, pas en R."""
    groups = {}
    for t in (read_json("or4_journal.json") or {}).get("trades", []):
        groups.setdefault(t["label"], []).append(t)
    out = ""
    for name, trades in sorted(groups.items()):
        values = [t["bps"] for t in sorted(trades, key=lambda t: (t["exit"] or "")) if t["status"] == "closed"]
        opened = len(trades) - len(values)
        mean = np.mean(values) if values else 0.0
        figure = f'<b class="{"pos" if mean > 0 else "neg"}">{mean:+.1f} pb</b>' if values else "<b>-</b>"
        out += card(f'<div class="row"><b>Démo 4 · {esc(name)}</b>{figure}</div><p class="n">{len(values)} trades · '
                    f'total {sum(values):+.0f} pb · {opened} en cours</p>')
    return out


def record(values):
    """Total, pire série de pertes et pire recul, en R."""
    total = peak = drop = 0.0
    streak = worst = 0
    for r in values:
        total += r
        peak = max(peak, total)
        drop = max(drop, peak - total)
        streak = streak + 1 if r < 0 else 0
        worst = max(worst, streak)
    return f"{len(values)} trades · total {total:+.1f} R · pire série {worst} pertes · pire recul {drop:.1f} R"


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
.tab-btn{flex:1 1 calc(25% - 6px);min-width:80px;background:var(--card);color:var(--muted);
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


def funnel_html(lab):
    funnel = lab.get("funnel", {})
    out = ""
    for stage, name in (("search", "1. Recherche"), ("valid", "2. Validation"), ("exam", "3. Examen final")):
        box = funnel.get(stage)
        if not box:
            continue
        total = sum(box.values())
        out += (f'<p><b>{name}</b> : {box["ok"]:,} passent sur {total:,}<br><span class="n">pas assez de trades '
                f'{box["trades"]:,} · perdantes après spread {box["loss"]:,} · pas assez mieux que le hasard '
                f'{box["random"]:,}</span></p>')
    near = ""
    for x in funnel.get("near", []):
        tf, trigger, filters, k, tp = x["key"].split("|")
        near += (f'<p><b>{tf} · {esc(trigger)}</b><br><span class="n">{esc(filters.replace("+", ", ") or "sans filtre")} '
                 f'· stop {k} ATR · TP {tp} R</span><br>Recherche {x["train"]["mean"]:+.2f} R sur {x["train"]["n"]} · '
                 f'validation {x["valid"]["mean"]:+.2f} R sur {x["valid"]["n"]}</p>')
    if not out:
        return ""
    html_ = card("<h3>Entonnoir (compté depuis cette mise à jour)</h3>" + out)
    if near:
        html_ += card("<h3>Passent la recherche, échouent à la validation</h3>" + near)
    return html_


def repair_html(lab):
    rows = ""
    for x in lab.get("journal", []):
        tf, trigger, filters, k, tp = x["key"].split("|")
        change = f'Modification : {esc(x["change"])}<br>' if x["change"] else ""
        rows += (f'<p><b>{tf} · {esc(trigger)}</b><br><span class="n">{esc(filters.replace("+", ", ") or "sans filtre")}'
                 f'</span><br>Bloquée à : {x["stage"]} ({REASONS[x["why"]]})<br>{change}→ {esc(x["result"])}</p>')
    if not rows:
        return ""
    return card(f'<h3>Réparations</h3><p class="n">{len(lab.get("queue", []))} méthodes en attente. Chaque version '
                f'modifiée repart de la recherche.</p>' + rows)


def page(mem, snap, report, ideas, stats, now):
    # traductions des titres (faites par le terminal), gardées pour les décisions anciennes
    titres = mem.setdefault("titres_fr", {})
    titres.update(read_json("data.json").get("titles_fr") or {})
    for vieux in list(titres)[:-1000]:
        del titres[vieux]
    lab, book = mem["lab"], mem["paper"]
    boxes = ""
    for k, v in snap["macro"].items():
        chg = v.get("change_24h") or 0
        boxes += (f'<div class="box"><div class="n">{esc(k)}</div><div class="val">{esc(v.get("price"))}</div>'
                  f'<div class="n {"pos" if chg >= 0 else "neg"}">{chg:+}%</div></div>')

    watch = card('<p class="n">Haussier / baissier en haut à droite = structure H4 du terminal. Les étiquettes H1, H4, D1 = '
                 'moyennes EMA 50/200. Les deux peuvent se contredire. Le score n\'est pas une probabilité de gain.</p>')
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
    for key, s in sorted(lab["found"].items(),
                         key=lambda kv: (kv[1]["state"] != "confirmée", kv[1]["state"] != "démo", kv[1]["state"])):
        values = list(s["forward"].values())
        live = f"{np.mean(values):+.2f} R sur {len(values)}" if values else "rien encore"
        paper_r = [t["r"] for t in sorted(book["trades"], key=lambda t: t["time"])
                   if t["key"] == key and t["r"] is not None]
        sheet = record(paper_r) if paper_r else "aucun trade papier terminé"
        methods += card(f'<p class="n">Fiche papier : {sheet}</p>' +
                        f'<div class="row"><span class="sym">{s["tf"]} · {esc(s["trigger"])}</span>{pill(s["state"])}</div>'
                        f'<p class="n">{esc(", ".join(s["filters"]) or "sans filtre")} · stop {s["k"]} ATR · TP {s["tp"]} R</p>'
                        f'<p>Examen : {s["exam"]["mean"]:+.2f} R sur {s["exam"]["n"]}<br>Démo : {live}</p>')
    test = card(f'<div class="row"><div><div class="stat">{lab["tried"]:,}</div><div class="n">méthodes essayées</div></div>'
                f'<div><div class="stat">{lab["exams"]}</div><div class="n">examens finaux</div></div>'
                f'<div><div class="stat">{sum(x["state"] in ("démo", "confirmée") for x in lab["found"].values())}</div>'
                f'<div class="n">réussites</div></div><div><div class="stat">'
                f'{sum(x["state"] == "candidate" for x in lab["found"].values())}</div><div class="n">candidates</div></div></div>')
    if BUDGET <= 0:
        test += card('<p class="n">Recherche en pause depuis le 02/01 : seules les méthodes déjà retenues sont suivies.</p>')
    test += card('<p class="n">« Candidate » : score d\'au moins 2 à l\'examen mais sous la barre. Non prouvée, certaines '
                 'sont là par hasard. Ne pas trader.</p>')
    test += funnel_html(lab)
    test += repair_html(lab)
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
                      f'{esc(" | ".join(titres.get(x, x) for x in ctx.get("news", [])[:3]))}</p></details>')
    if not trades:
        paper += card('<p class="n">Aucun signal pour le moment.</p>')

    analysis = "".join(card(f'<div class="row"><span>{esc(a)}</span>'
                            f'<b class="{"pos" if m > 0 else "neg"}">{m:+.2f} ±{d:.2f} R</b></div>'
                            f'<p class="n">{n} trades</p>') for a, n, m, d in report)
    analysis = analysis or card('<p class="n">Il faut au moins 20 trades terminés dans un même contexte.</p>')

    events = "".join(card(f'<div class="row"><b>{esc(x["titre"])}</b>{pill(x["devise"])}</div>'
                          f'<p class="n">{when(x["date"])}</p>') for x in snap["events"])
    news = events + "".join(card(f"<p>{esc(titres.get(x, x))}</p>") for x in snap["news"])
    news = news or card('<p class="n">Aucune actualité.</p>')

    advice = "".join(card(f'<h3>{esc(w)}</h3><p>{esc(t)}</p>') for w, t in ideas)
    advice = advice or card('<p class="n">Rien à signaler.</p>')
    advice += card("<h3>Données utilisées</h3>" + "".join(
        f"<p><b>{esc(k)}</b><br><span class=n>{esc(v)}</span></p>" for k, v in snap.get("donnees", {}).items()))

    rows = ""
    for name, trades in sorted(demo_results().items()):
        values = [r for _, r in sorted(trades)]
        mean = np.mean(values)
        rows += card(f'<div class="row"><b>{esc(name)}</b><b class="{"pos" if mean > 0 else "neg"}">{mean:+.2f} R</b></div>'
                     f'<p class="n">{record(values)}</p>')
    bilan = card('<h3>Toutes les démos</h3><p class="n">Gain moyen par trade. Avec peu de trades, un bon chiffre ne '
                 'prouve rien. La démo 4 est en points de base (1 pb = 0,01 %), sans stop : '
                 '<a href="or4.html">sa page</a>.</p>')
    rows += demo4_cards()
    bilan += rows or card('<p class="n">Aucun trade terminé.</p>')
    seen = list(mem.get("entries", {}).values())
    if seen:
        lines = "".join(f'<p><b>{label}</b> : entré {sum(x[k][1] for x in seen)} fois sur {len(seen)} · '
                        f'{np.mean([x[k][0] for x in seen]):+.2f} R par setup</p>'
                        for k, label in (("planned", "Entrée prévue"), ("closer", "Entrée à mi-chemin")))
        bilan += card("<h3>Entrées du terminal (papier)</h3>" + lines +
                      '<p class="n">Même SL, sortie à TP1. Un setup sans entrée compte 0 R. Il faut au moins '
                      '100 setups avant de conclure.</p>')

    bilan += stops_html(mem)
    bilan += checklist_html(mem)
    bilan += fibo_html(mem)

    tabs = [("watch", "Veilleur", watch), ("bilan", "Bilan", bilan), ("test", "Testeur", test), ("exec", "Exécuteur", paper),
            ("ana", "Analyste", analysis), ("news", "News & Eco", news), ("imp", "Améliorations", advice)]
    buttons = "".join(f'<button class="tab-btn" data-tab="{i}">{esc(n)}</button>' for i, n, _ in tabs)
    panels = "".join(f'<div class="panel" id="{i}">{body}</div>' for i, _, body in tabs)
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<title>Alpha Agent</title><style>{CSS}</style></head><body>
<div class="topbar"><div class="row"><span class="brand">ALPHA AGENT</span>
<a class="refresh" href="agent.html" onclick="location.replace('agent.html?t='+Date.now());return false">↻ Actualiser</a></div>
<div class="row"><span class="badge">Maj {when(now.isoformat())} (heure de Paris)</span><span class="badge">{esc(snap['regime'])}</span>
<span class="badge warn">Observation</span></div>
<div class="row"><a class="badge" href="index.html">← Alpha Terminal</a><a class="badge" href="ia.html">Terminal IA</a></div></div>
<div class="strip">{boxes}</div>
<div class="tabs">{buttons}</div>{panels}
<p class="n">Prix Yahoo, différents de ton MT5. Spread, commissions et swaps de ton MT5 déduits ; glissement d\'un demi-spread, plus fort au stop sur BTC et or (mesuré sur tes trades).</p>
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
    status = {}
    ready = all(k in macro for k in e.MACRO_TICKERS)
    macro["COT"] = load_cot(status)
    macro["SURPRISE"] = load_surprises(mem, now, status)
    markets = {tf: [Market(tf, sym, df, macro) for sym, df in by.items()] for tf, by in frames.items()}
    # les périodes sont fixées une seule fois : l'examen reste toujours hors de la recherche
    complete = all(len(by) == len(e.ASSETS) for by in frames.values()) and ready
    if not mem["lab"]["cuts"] and complete:
        for tf, ms in markets.items():
            first = max(min(m.times[200] for m in ms), now - pd.Timedelta(days=3650))
            span = now - first
            mem["lab"]["cuts"][tf] = [x.isoformat() for x in (first, first + 0.6 * span, first + 0.8 * span, now)]
    with_volume = [m.sym for m in markets["H1"] if "volume fort" in m.filt]
    status["Volume réel"] = "disponible pour " + (", ".join(with_volume) or "aucun actif à ce passage")
    snapshot = watcher(frames, now)
    snapshot["donnees"] = status
    stats = tester(mem, markets, BUDGET, random.Random())
    recover_candidates(mem, markets)
    recheck_costs(mem, markets)
    repair(mem, markets, REPAIR_BUDGET if BUDGET > 0 else 0, random.Random())
    executor(mem, markets, snapshot, now)
    compare_entries(mem, now)
    try:
        compare_stops(mem, now)
    except Exception as exc:  # observation seule : une panne ici ne doit rien arrêter
        print(f"stops : {exc}")
    try:
        compare_fibo(mem, now)
    except Exception as exc:  # observation seule : une panne ici ne doit rien arrêter
        print(f"fibo : {exc}")
    try:
        checklist(mem, frames)
    except Exception as exc:  # observation seule : une panne ici ne doit rien arrêter
        print(f"liste de contrôles : {exc}")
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
