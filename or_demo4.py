"""Démo 4 : cinq pistes sur bougies journalières, suivies en direct sans ordre réel.

Pistes : suivre le gap d'ouverture, acheter la nuit, RSI 2 après une chute, achat après un pic du VIX, écart entre deux actifs.
Règles identiques au backtest, fixées à l'avance, jamais modifiées. Le programme recalcule tout à chaque passage depuis
l'historique des bougies terminées (celles d'avant aujourd'hui, heure UTC) : un trade apparaît donc au plus tard le lendemain.
Les trades d'avant le début de la démo ne comptent pas dans la mesure : ils servent seulement de référence sur 10 ans.
FTSE 100 retiré le 02/01/2027 : Yahoo donne une ouverture égale à la clôture de la veille 99 % du temps.
Écrit or4_journal.json (date de début et trades depuis cette date) et or4.html.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import engine as e

HERE = Path(__file__).resolve().parent
COST_IDX = 2.0  # points de base par aller-retour sur un indice
INDICES = {"S&P 500": "^GSPC", "Nasdaq": "^IXIC", "DAX": "^GDAXI", "CAC 40": "^FCHI", "Nikkei": "^N225"}
OTHERS = {"Or": ("GC=F", 0.30), "Argent": ("SI=F", 0.03), "EURUSD": ("EURUSD=X", 0.00008), "GBPUSD": ("GBPUSD=X", 0.00012)}
STRATS = {
    "gap": "Gap suivi (5 indices)",
    "night": "Nuit : achat à la clôture, vente à l'ouverture (5 indices)",
    "rsi": "RSI 2 sous 10, au-dessus de la moyenne 200 j (5 indices)",
    "vix": "Pic du VIX : achat 5 jours (S&P 500, Nasdaq)",
    "pair_or": "Écart Or / Argent",
    "pair_nq": "Écart Nasdaq / S&P 500",
    "pair_fx": "Écart EURUSD / GBPUSD",
}


def load(ticker, today):
    df = e.dl(ticker, "10y", "1d")[["Open", "High", "Low", "Close"]].dropna().astype(float)
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_localize(None) if idx.tz is not None else idx
    df = df[~df.index.duplicated()]
    return df[df.index < pd.Timestamp(today)]  # bougies terminées seulement


def trade(strat, asset, side, d0, d1, bps, status="closed"):
    return {"strat": strat, "asset": asset, "side": int(side), "entry": d0.strftime("%Y-%m-%d"),
            "exit": None if d1 is None else d1.strftime("%Y-%m-%d"), "bps": None if bps is None else float(bps), "status": status}


# ---------------------------------------------------------------- pistes
def gap_list(name, df):
    gap = df["Open"] / df["Close"].shift(1) - 1
    z = gap / gap.rolling(60).std().shift(1)
    r = (df["Close"] / df["Open"] - 1) * 1e4
    out = []
    for d in z.index[z.abs() > 1.5]:
        s = np.sign(z[d])
        if np.isnan(r[d]):
            continue
        out.append(trade("gap", name, s, d, d, s * r[d] - COST_IDX))
    return out


def night_list(name, df):
    r = (df["Open"] / df["Close"].shift(1) - 1) * 1e4
    idx = df.index
    return [trade("night", name, 1, idx[k - 1], idx[k], r.iloc[k] - COST_IDX) for k in range(1, len(df)) if not np.isnan(r.iloc[k])]


def rsi2(c):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def rsi_list(name, df, enter=10, leave=65, max_days=10):
    c, o = df["Close"].to_numpy(), df["Open"].to_numpy()
    r = rsi2(df["Close"]).to_numpy()
    sma = df["Close"].rolling(200).mean().to_numpy()
    idx, n, out, i = df.index, len(df), [], 205
    while i < n - 1:
        if not (r[i] < enter and c[i] > sma[i]):
            i += 1
            continue
        k, j = i + 1, i + 1
        while j < n and r[j] <= leave and j - k < max_days:
            j += 1
        if j + 1 >= n:  # la sortie n'a pas encore eu lieu
            out.append(trade("rsi", name, 1, idx[k], None, None, "open"))
            break
        out.append(trade("rsi", name, 1, idx[k], idx[j + 1], (o[j + 1] / o[k] - 1) * 1e4 - COST_IDX))
        i = j + 1
    return out


def vix_list(name, df, vix):
    v = vix["Close"].reindex(df.index).ffill()
    sp = (v / v.rolling(10).mean() > 1.3).to_numpy()
    o, c, idx, n = df["Open"].to_numpy(), df["Close"].to_numpy(), df.index, len(df)
    out, i = [], 0
    while i < n - 1:
        if not sp[i]:
            i += 1
            continue
        if i + 5 >= n:
            out.append(trade("vix", name, 1, idx[i + 1], None, None, "open"))
            break
        out.append(trade("vix", name, 1, idx[i + 1], idx[i + 5], (c[i + 5] / o[i + 1] - 1) * 1e4 - COST_IDX))
        i += 6
    return out


def pair_list(strat, label, a, b, ca, cb):
    j = pd.concat([a["Close"].rename("a"), b["Close"].rename("b")], axis=1).dropna()
    lr = np.log(j["a"]) - np.log(j["b"])
    z = ((lr - lr.rolling(60).mean()) / lr.rolling(60).std()).to_numpy()
    d = (j["a"].pct_change() - j["b"].pct_change()).to_numpy()
    idx, out, p, k0, held = j.index, [], 0, 0, 0
    for k in range(len(j)):
        if np.isnan(z[k]):
            continue
        if p == 0:
            p = -1 if z[k] > 2 else 1 if z[k] < -2 else 0
            if p:
                k0, held = k, 0
        else:
            held += 1
            if abs(z[k]) < 0.5 or held >= 20:
                pnl = p * np.nansum(d[k0 + 1:k + 1]) * 1e4 - (ca + cb) * 1e4
                out.append(trade(strat, label, p, idx[k0], idx[k], pnl))
                p = 0
    if p:
        out.append(trade(strat, label, p, idx[k0], None, None, "open"))
    return out


# ---------------------------------------------------------------- page
def cell(vals):
    if not vals:
        return "0 | - | -"
    s = pd.Series(vals)
    if len(s) < 2:
        return f"1 | {100 * (s > 0).mean():.0f} % | {s.mean():+.1f}"
    return f"{len(s)} | {100 * (s > 0).mean():.0f} % | {s.mean():+.1f} (±{2 * s.std() / len(s) ** 0.5:.1f})"


def detail(all_trades, book):
    """Un tableau par piste à plusieurs actifs (les écarts n'ont qu'une ligne, déjà affichée plus haut)."""
    out = ""
    for key in ("gap", "night", "rsi", "vix"):
        rows = ""
        for asset in (("S&P 500", "Nasdaq") if key == "vix" else INDICES):
            mine = lambda x: x["strat"] == key and x["asset"] == asset and x["status"] == "closed"
            fwd = [x["bps"] for x in book if mine(x)]
            ref = [x["bps"] for x in all_trades if mine(x)]
            ref_txt = f"{len(ref)} trades, {np.mean(ref):+.1f} pb" if ref else "-"
            rows += f"<tr><td>{asset}</td><td>{cell(fwd).replace(' | ', '</td><td>')}</td><td>{ref_txt}</td></tr>"
        out += (f"<h4>{STRATS[key]}</h4><table><tr><th>Actif</th><th>Trades</th><th>Gagnants</th>"
                f"<th>Par trade</th><th>Référence 10 ans</th></tr>{rows}</table>")
    return out


def keep(book, trades, start_day):
    """Journal des trades depuis le début de la démo. Un trade clos enregistré n'est plus jamais recalculé."""
    key = lambda x: (x["strat"], x["asset"], x["entry"])
    saved = {key(x): {**x, "label": STRATS[x["strat"]]} for x in book if x["status"] == "closed" and x["asset"] != "FTSE 100"}
    for x in trades:
        if x["entry"] >= start_day:
            saved.setdefault(key(x), {**x, "label": STRATS[x["strat"]]})
    return sorted(saved.values(), key=key)


def page(all_trades, book, start_day, checked):
    rows = ""
    for key, label in STRATS.items():
        t = [x for x in all_trades if x["strat"] == key and x["status"] == "closed"]
        fwd = [x["bps"] for x in book if x["strat"] == key and x["status"] == "closed"]
        ref = [x["bps"] for x in t]
        ref_txt = f"{len(ref)} trades, {np.mean(ref):+.1f} pb" if ref else "-"
        rows += f"<tr><td>{label}</td><td>{cell(fwd).replace(' | ', '</td><td>')}</td><td>{ref_txt}</td></tr>"
    live = [x for x in book if x["status"] == "open"]
    live_html = "".join(
        f"<li>{STRATS[x['strat']]} · {x['asset']} · {'ACHAT' if x['side'] > 0 else 'VENTE'} depuis le {x['entry']}</li>" for x in live
    ) or "<li>Aucune position ouverte.</li>"
    done = sorted([x for x in book if x["status"] == "closed" and x["strat"] != "night"],
                  key=lambda x: (x["exit"], x["entry"]), reverse=True)[:40]
    hist = "".join(
        f"<li>{x['exit']} · {x['asset']} · {'achat' if x['side'] > 0 else 'vente'} (entrée {x['entry']}) · <b>{x['bps']:+.1f} pb</b></li>"
        for x in done) or "<li>Pas encore de trade clos.</li>"
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Démo 4</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:14px}}
table{{width:100%;border-collapse:collapse;margin-bottom:12px}}td,th{{border:1px solid #2a3242;padding:5px;text-align:left}}
li{{margin-bottom:6px}}.n{{color:#8b95a9;font-size:12px}}</style></head><body>
<h2>Démo 4 · cinq pistes journalières</h2>
<p class="n">Mesure depuis le {start_day}. Mise à jour {checked}. Les trades apparaissent au plus tard le lendemain de leur clôture.
Résultats en points de base (1 pb = 0,01 %) après coûts. Prix officiels d'ouverture et de clôture, sans ordre réel : de vrais ordres
auraient des écarts plus larges, surtout à l'ouverture. Les frais de nuit des CFD ne sont pas comptés. Colonne de droite : référence sur 10 ans
avec les mêmes règles. FTSE 100 retiré (prix d'ouverture Yahoo faux). Ne conclure qu'à partir de 30 à 50 trades clos par piste ; certaines pistes sont rares (quelques trades par an).</p>
<table><tr><th>Piste</th><th>Trades</th><th>Gagnants</th><th>Par trade</th><th>Référence 10 ans</th></tr>{rows}</table>
<h3>Détail par actif</h3>{detail(all_trades, book)}
<h3>En cours</h3><ul>{live_html}</ul>
<h3>Derniers trades clos (hors « nuit », 40)</h3><ul>{hist}</ul></body></html>"""


def build(today):
    ix = {n: load(t, today) for n, t in INDICES.items()}
    oth = {n: load(t, today) for n, (t, _) in OTHERS.items()}
    ix = {n: d for n, d in ix.items() if len(d) > 1000}
    trades = []
    for n, d in ix.items():
        trades += gap_list(n, d) + night_list(n, d) + rsi_list(n, d)
    try:
        vix = load("^VIX", today)
        for n in ("S&P 500", "Nasdaq"):
            if n in ix:
                trades += vix_list(n, ix[n], vix)
    except Exception as exc:
        print(f"VIX indisponible ({exc})")
    sp = lambda n: OTHERS[n][1] / float(oth[n]["Close"].iloc[-1])
    if "Or" in oth and "Argent" in oth:
        trades += pair_list("pair_or", "Or / Argent", oth["Or"], oth["Argent"], sp("Or"), sp("Argent"))
    if "Nasdaq" in ix and "S&P 500" in ix:
        trades += pair_list("pair_nq", "Nasdaq / S&P 500", ix["Nasdaq"], ix["S&P 500"], COST_IDX / 1e4, COST_IDX / 1e4)
    if "EURUSD" in oth and "GBPUSD" in oth:
        trades += pair_list("pair_fx", "EURUSD / GBPUSD", oth["EURUSD"], oth["GBPUSD"], sp("EURUSD"), sp("GBPUSD"))
    return trades


def main():
    now = datetime.now(timezone.utc)
    today = now.date()
    path = HERE / "or4_journal.json"
    try:
        journal = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        journal = {"start_day": today.isoformat()}
    trades = build(today)
    journal["checked"] = now.strftime("%d/%m/%Y %H:%M UTC")
    journal["trades"] = keep(journal.get("trades", []), trades, journal["start_day"])
    path.write_text(json.dumps(journal, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "or4.html").write_text(page(trades, journal["trades"], journal["start_day"], journal["checked"]), encoding="utf-8")


if __name__ == "__main__":
    main()
