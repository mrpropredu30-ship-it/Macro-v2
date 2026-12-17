"""Quatre pistes d'une autre nature que les signaux de graphique.

1. Effet horaire : l'heure de la journée prédit-elle le sens ? (choix sur la 1re moitié, test sur la 2e)
2. Réaction à l'emploi US (premier vendredi du mois, 8 h 30 New York) : continuation ou retour ?
3. Tendance sur plusieurs jours (bougies journalières) sur 10 actifs.
4. Lien entre actifs : le dollar, les taux ou le Nasdaq annoncent-ils le mouvement suivant d'un autre actif ?

Règles fixées à l'avance. Le spread est déduit. Aucune information future. Aucune écriture dans le dépôt.
"""
import os

import numpy as np
import pandas as pd

import engine as e

NY = "America/New_York"
ASSETS = {
    "Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "Platine": ("PL=F", 1.5),
    "Nasdaq": ("NQ=F", 2.0), "S&P 500": ("ES=F", 0.5), "Pétrole": ("CL=F", 0.03),
    "EURUSD": ("EURUSD=X", 0.00008), "GBPUSD": ("GBPUSD=X", 0.00012), "USDJPY": ("USDJPY=X", 0.012),
    "Bitcoin": ("BTC-USD", 30.0),
}


def prepare(df):
    df = df[["Open", "High", "Low", "Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index, utc=True)
    return df.iloc[:-1]


def stat(x):
    """moyenne, marge (2 écarts-types de la moyenne), nombre."""
    x = pd.Series(x).dropna()
    if len(x) < 2:
        return float("nan"), float("nan"), len(x)
    return x.mean(), 2 * x.std() / len(x) ** 0.5, len(x)


def cell(x, digits=1):
    m, mg, n = stat(x)
    return "-" if n < 2 else f"{m:+.{digits}f} (±{mg:.{digits}f})"


# ------------------------------------------------------------------ 1. effet horaire
def hourly(h1, spread):
    """Rendement net de chaque bougie H1 en points de base, par heure de New York."""
    ny = h1.index.tz_convert(NY)
    ret = (h1["Close"] / h1["Open"] - 1) * 1e4
    cost = spread / h1["Open"] * 1e4
    return pd.DataFrame({"hour": ny.hour, "ret": ret.to_numpy(), "cost": cost.to_numpy()}, index=h1.index)


def section1(data):
    rows, picks_net = [], []
    for name, (h1, _) in data.items():
        spread = ASSETS[name][1]
        d = hourly(h1, spread)
        cut = d.index[len(d) // 2]
        a, b = d[d.index < cut], d[d.index >= cut]
        best = None
        for hr in range(24):
            x = a[a.hour == hr]["ret"]
            if len(x) < 100:
                continue
            t = x.mean() / (x.std() / len(x) ** 0.5)
            if best is None or abs(t) > abs(best[1]):
                best = (hr, t)
        if best is None:
            continue
        hr, t = best
        g = 1 if t > 0 else -1
        net_a = g * a[a.hour == hr]["ret"] - a[a.hour == hr]["cost"]
        net_b = g * b[b.hour == hr]["ret"] - b[b.hour == hr]["cost"]
        picks_net += list(net_b)
        rows.append(f"| {name} | {hr} h | {'achat' if g > 0 else 'vente'} | {net_a.mean():+.1f} | {cell(net_b)} | {len(net_b)} |")
    out = ["## 1. Effet horaire (H1, 2 ans)", "",
           "Pour chaque actif, on choisit l'heure de New York et le sens qui marchent le mieux sur la **1re moitié**, "
           "puis on les teste sur la **2e moitié**, jamais vue. Résultat net en points de base (1 pb = 0,01 %), après spread.", "",
           "| Actif | Heure choisie | Sens | 1re moitié (choix) | 2e moitié (test) | Trades |", "|---|---|---|---|---|---|"]
    out += rows
    out += ["", f"**Tous actifs, 2e moitié :** {cell(picks_net)} pb par trade sur {len(picks_net)} trades.", ""]
    return out


# ------------------------------------------------------------------ 2. emploi US
def section2(data):
    rows, pool = [], {"cont_12": [], "fade_12": [], "cont_16": [], "fade_16": []}
    for name, (h1, _) in data.items():
        spread = ASSETS[name][1]
        ny = h1.index.tz_convert(NY)
        df = h1.copy()
        df.index = ny
        res = {k: [] for k in pool}
        for day, g in df.groupby(df.index.date):
            ts = pd.Timestamp(day)
            if ts.weekday() != 4 or ts.day > 7:  # premier vendredi du mois
                continue
            ev = g[g.index.hour == 8]
            nxt = g[g.index.hour == 9]
            if ev.empty or nxt.empty:
                continue
            move = ev["Close"].iloc[0] - ev["Open"].iloc[0]
            if move == 0:
                continue
            side = 1 if move > 0 else -1
            entry = nxt["Open"].iloc[0]
            for label, last_h in (("12", 11), ("16", 15)):
                ex = g[g.index.hour == last_h]
                if ex.empty:
                    continue
                r = (ex["Close"].iloc[0] - entry) / entry * 1e4
                c = spread / entry * 1e4
                res["cont_" + label].append(side * r - c)
                res["fade_" + label].append(-side * r - c)
        for k in pool:
            pool[k] += res[k]
        rows.append(f"| {name} | {len(res['cont_12'])} | {cell(res['cont_12'])} | {cell(res['fade_12'])} |")
    out = ["## 2. Réaction à l'emploi US (premier vendredi du mois)", "",
           "On regarde la bougie de 8 h (New York) qui contient l'annonce de 8 h 30. À 9 h, on suit son sens (continuation) "
           "ou on joue l'inverse (retour), et on sort à 12 h. Net en points de base, après spread. "
           "Je n'ai pas de calendrier fiable pour l'inflation ou la Fed : seul l'emploi est testé.", "",
           "| Actif | Annonces | Continuation, sortie 12 h | Retour, sortie 12 h |", "|---|---|---|---|"]
    out += rows
    out += ["", f"**Tous actifs :** continuation 12 h {cell(pool['cont_12'])} · retour 12 h {cell(pool['fade_12'])} · "
                f"continuation 16 h {cell(pool['cont_16'])} · retour 16 h {cell(pool['fade_16'])} "
                f"({len(pool['cont_12'])} trades).", ""]
    return out


# ------------------------------------------------------------------ 3. tendance journalière
def trend_positions(c, kind):
    if kind == "A":  # moyennes 50 / 200
        return np.sign(c.rolling(50).mean() - c.rolling(200).mean())
    if kind == "C":  # momentum 12 mois
        return np.sign(c - c.shift(252))
    hi, lo = c.rolling(55).max().shift(1), c.rolling(55).min().shift(1)  # B : cassure de 55 jours, sortie à 20
    ex_hi, ex_lo = c.rolling(20).max().shift(1), c.rolling(20).min().shift(1)
    pos, p = [], 0.0
    for i in range(len(c)):
        v = c.iloc[i]
        if p <= 0 and v > hi.iloc[i]:
            p = 1.0
        elif p >= 0 and v < lo.iloc[i]:
            p = -1.0
        elif p > 0 and v < ex_lo.iloc[i]:
            p = 0.0
        elif p < 0 and v > ex_hi.iloc[i]:
            p = 0.0
        pos.append(p)
    return pd.Series(pos, index=c.index)


def section3(daily):
    names = {"A": "A. Moyennes 50 / 200 jours", "B": "B. Cassure de 55 jours, sortie à 20", "C": "C. Momentum 12 mois"}
    port, per = {k: {} for k in names}, {k: {} for k in names}
    for name, df in daily.items():
        spread = ASSETS[name][1]
        c = df["Close"].astype(float)
        ret = c.pct_change()
        vol = ret.rolling(20).std().shift(1)
        for k in names:
            pos = trend_positions(c, k).shift(1).fillna(0)  # décidé à la clôture, appliqué le lendemain
            gross = pos * ret / vol * 0.01  # chaque actif vise 1 % de risque par jour
            cost = pos.diff().abs().fillna(0) / 2 * spread / c.shift(1) / vol * 0.01
            net = (gross - cost).dropna()
            port[k][name] = net
            per[k][name] = net
    out = ["## 3. Tendance sur plusieurs jours (bougies journalières)", "",
           "Chaque actif est suivi à la même taille de risque, et on regarde le portefeuille des 10 actifs. "
           "Ratio de Sharpe annualisé : au-dessus de 0,5 c'est intéressant, au-dessus de 1 c'est très bon. "
           "Positif dans les deux moitiés et sur la majorité des actifs.", "",
           "| Variante | Sharpe, tout | Sharpe, 1re moitié | Sharpe, 2e moitié | Actifs positifs |", "|---|---|---|---|---|"]
    sharpe = lambda s: float("nan") if len(s) < 50 or s.std() == 0 else s.mean() / s.std() * 252 ** 0.5
    for k, label in names.items():
        p = pd.concat(port[k], axis=1).mean(axis=1, skipna=True).dropna()
        cut = p.index[len(p) // 2]
        pos_assets = sum(1 for s in per[k].values() if s.sum() > 0)
        out.append(f"| {label} | {sharpe(p):+.2f} | {sharpe(p[p.index < cut]):+.2f} | {sharpe(p[p.index >= cut]):+.2f} | "
                   f"{pos_assets} sur {len(per[k])} |")
    first = next(iter(daily.values())).index
    out += ["", f"Période : depuis le {first[0]:%d/%m/%Y}.", ""]
    return out


# ------------------------------------------------------------------ 4. lien entre actifs
PAIRS = [("Dollar US", "Or"), ("Dollar US", "Nasdaq"), ("Taux 10 ans US", "Or"),
         ("Taux 10 ans US", "Nasdaq"), ("Nasdaq", "Or"), ("Bitcoin", "Nasdaq")]
EXTRA = {"Dollar US": "DX-Y.NYB", "Taux 10 ans US": "^TNX"}


def section4(h1s):
    out = ["## 4. Lien entre actifs (H1, 2 ans)", "",
           "Quand l'actif moteur a bougé de plus d'un écart-type sur les 4 dernières heures, que fait l'actif suivi "
           "pendant les 4 heures suivantes ? Le sens est choisi sur la **1re moitié**, testé sur la **2e**. "
           "Fenêtres qui ne se chevauchent pas. Net en points de base, après spread.", "",
           "| Moteur → suivi | Sens appris | 1re moitié | 2e moitié (test) | Trades |", "|---|---|---|---|---|"]
    for drv, tgt in PAIRS:
        if drv not in h1s or tgt not in h1s:
            out.append(f"| {drv} → {tgt} | données indisponibles | - | - | - |")
            continue
        j = pd.concat([h1s[drv]["Close"].rename("d"), h1s[tgt]["Close"].rename("t")], axis=1).dropna()
        j = j.iloc[::4]  # un point sur quatre, fenêtres disjointes
        t_spread = ASSETS[tgt][1] if tgt in ASSETS else 0.0
        past = j["d"].pct_change() * 1e4
        fut = j["t"].shift(-1) / j["t"] - 1
        gap = (j.index.to_series().shift(-1) - j.index.to_series()).dt.total_seconds() / 3600
        ok = gap.le(9) & gap.ge(3)
        z = past / past.rolling(250, min_periods=100).std().shift(1)
        sig = z.abs() > 1
        cost = t_spread / j["t"] * 1e4
        d = pd.DataFrame({"sig": np.sign(z).where(sig & ok), "fut": fut * 1e4, "cost": cost}).dropna()
        if len(d) < 200:
            out.append(f"| {drv} → {tgt} | trop peu de données | - | - | {len(d)} |")
            continue
        cut = d.index[len(d) // 2]
        a, b = d[d.index < cut], d[d.index >= cut]
        corr = (a["sig"] * a["fut"]).mean()
        g = 1 if corr > 0 else -1
        net = lambda x: g * x["sig"] * x["fut"] - x["cost"]
        out.append(f"| {drv} → {tgt} | {'même sens' if g > 0 else 'sens inverse'} | {net(a).mean():+.1f} | {cell(net(b))} | {len(b)} |")
    out.append("")
    return out


# ------------------------------------------------------------------ programme
def main():
    h1_data, daily, h1_all, notes = {}, {}, {}, []
    for name, (ticker, spread) in ASSETS.items():
        try:
            h1 = prepare(e.dl(ticker, "730d", "1h"))
            dd = e.dl(ticker, "10y", "1d")[["Open", "High", "Low", "Close"]].dropna()
            dd.index = pd.to_datetime(dd.index, utc=True)
        except Exception as exc:
            notes.append(f"{name} : données indisponibles ({exc})")
            continue
        if len(h1) < 2000 or len(dd) < 800:
            notes.append(f"{name} : trop peu de bougies (H1 {len(h1)}, jour {len(dd)})")
            continue
        h1_data[name] = (h1, spread)
        h1_all[name] = h1
        daily[name] = dd
        notes.append(f"{name} : H1 depuis le {h1.index[0]:%d/%m/%Y}, jour depuis le {dd.index[0]:%d/%m/%Y}")
    for label, ticker in EXTRA.items():
        try:
            h1_all[label] = prepare(e.dl(ticker, "730d", "1h"))
        except Exception as exc:
            notes.append(f"{label} : données indisponibles ({exc})")
    if not h1_data:
        raise SystemExit("Aucune donnée disponible")
    out = ["# Quatre pistes d'une autre nature", "",
           "Une piste n'est intéressante que si elle est positive sur la **période de test jamais vue** et sur la majorité "
           "des actifs. Avec beaucoup de tests, quelques résultats positifs arrivent par hasard : seule la répétition compte.", ""]
    for fn, arg in ((section1, h1_data), (section2, h1_data), (section3, daily), (section4, h1_all)):
        try:
            out += fn(arg)
        except Exception as exc:  # une piste en échec ne bloque pas les autres
            out += [f"## {fn.__name__} : erreur ({exc})", ""]
    out += ["## Données utilisées", ""] + [f"- {n}" for n in notes]
    text = "\n".join(out)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
