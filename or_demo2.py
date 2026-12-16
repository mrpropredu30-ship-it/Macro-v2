"""Démo 2 sur l'or : mêmes entrées que la démo 1 (ventes seules, H1 puis M15), trois sorties testées côte à côte.

C : stop x2, TP 2 R  |  D : stop x1,5, TP au même prix qu'avec le stop normal  |  E : stop x2, TP au même prix.
Chaque variante tient son propre journal. or_demo.py n'est pas modifié : on en lit le texte et on le copie en mémoire.
Aucun ordre n'est envoyé au courtier. Écrit or2_journal.json et la page or2.html.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import engine as e

HERE = Path(__file__).resolve().parent
VARIANTS = {  # nom : (stop x, objectif en R du nouveau stop)
    "C. Stop x2, TP 2 R": (2.0, 2.0),
    "D. Stop x1,5, TP au même prix": (1.5, 2 / 1.5),
    "E. Stop x2, TP au même prix": (2.0, 1.0),
}
_LINE = "                if (c[i] - entry) * g > 0 and abs(entry - sl) > 0:\n"


def build(mult, target, sells_context):
    """Copie en mémoire de or_demo.py avec le stop élargi ; le contexte (calculé une fois) ne garde que les ventes."""
    src = (HERE / "or_demo.py").read_text(encoding="utf-8")
    if src.count(_LINE) != 1:
        raise SystemExit("or_demo.py a changé : or_demo2.py doit être adapté")
    src = src.replace(_LINE, "                sl = entry - g * abs(entry - sl) * SL_MULT\n" + _LINE)
    ns = {"__name__": "or_variant"}
    exec(compile(src, "or_demo.py", "exec"), ns)
    ns["SL_MULT"], ns["TARGET"] = mult, target
    ns["real_trend_context"] = ns["trend_context"]
    ns["trend_context"] = lambda h1: sells_context
    return ns


def sells_only(context):
    times, rows = context
    return times, [r if r and r[0] < 0 else None for r in rows]


def stats_row(ns, label, trades):
    return ns["stats"](label, trades)


def page(journals, ns):
    closed = {k: [t for t in j["trades"].values() if "r" in t] for k, j in journals.items()}
    table = "".join(stats_row(ns, k, closed[k]) for k in journals)
    blocks = []
    for k, j in journals.items():
        trades = sorted(j["trades"].values(), key=lambda t: t["time"], reverse=True)
        live = [f"<p><b>Position ouverte</b> : {ns['describe'](t)} (depuis {ns['when'](t['time'])})</p>"
                for t in trades if "r" not in t]
        if j.get("order"):
            o = j["order"]
            live.append(f"<p><b>Ordre en attente</b> : {ns['describe'](o)} (expire {ns['when'](o['expires'])})</p>")
        hist = "".join(
            f"<li>{ns['when'](t['time'])} · {ns['describe'](t)} · <b>{f'{t[chr(114)]:+.2f} R' if 'r' in t else 'en cours'}</b></li>"
            for t in trades)
        blocks.append(f"<h3>{k}</h3>{''.join(live)}<ul>{hist or '<li>Pas encore de trade.</li>'}</ul>")
    first = next(iter(journals.values()))
    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Démo or 2</title><style>
body{{font-family:sans-serif;background:#0b0e14;color:#e8ecf4;margin:16px;font-size:15px}}
table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #2a3242;padding:6px;text-align:left}}
li{{margin-bottom:8px}}.n{{color:#8b95a9;font-size:13px}}</style></head><body>
<h2>Démo or 2 · ventes · stops élargis</h2>
<p class="n">Mêmes signaux que la démo 1 (ventes seules), trois sorties testées côte à côte. Mesure depuis le
{ns['when'](first['start'])} · vérifié vers {ns['when'](first['checked'])}. Prix du contrat à terme (GC=F),
ligne « ≈ MT5 » avec un écart de {ns['MT5_OFFSET']:g} points. Aucun ordre réel. Objectif : 50 trades avant de conclure.</p>
<table><tr><th></th><th>Trades</th><th>Gagnants</th><th>Par trade</th></tr>{table}</table>
{''.join(blocks)}</body></html>"""


def main():
    now = datetime.now(timezone.utc)
    base = build(1.0, 2, None)
    h1 = base["completed"](e.dl(base["TICKER"], "90d", "1h"), pd.Timedelta(hours=1), now)
    m15 = base["completed"](e.dl(base["TICKER"], "30d", "15m"), base["M15"], now)
    if len(h1) < 300 or len(m15) < 200:
        raise SystemExit(f"Données insuffisantes ({len(h1)} H1, {len(m15)} M15)")
    context = sells_only(base["real_trend_context"](h1))
    try:
        journals = json.loads((HERE / "or2_journal.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        journals = {}
    start = next((j["start"] for j in journals.values()), now.isoformat())
    ns = None
    for name, (mult, target) in VARIANTS.items():
        ns = build(mult, target, context)
        journals[name] = ns["update"](journals.get(name, {"start": start}), m15, h1, now)
    (HERE / "or2_journal.json").write_text(json.dumps(journals, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "or2.html").write_text(page(journals, ns), encoding="utf-8")


if __name__ == "__main__":
    main()
