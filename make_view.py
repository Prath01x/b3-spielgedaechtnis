"""Write demo_view.html: the B3 demo for one decision, drawn on the field.

  python3 make_view.py --decision 2          asks the 3B model (about 1 minute)
"""

import argparse
import glob
import html
import json
import os

from demo import (BASE_EXAMPLES, ask, examples, match_records, system_prompt, to_assignments,
                  to_sample, todays_prompt, team)
from game_memory import BLUE, RED, load_cases, log_situations, mirror, retrieve

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(text):
    data = team.fast_parse(text)[0] or {}
    return data.get("assignments", data)


def field(pos, plan, title, sub, note):
    """One small field as inline SVG. plan = assignments (bot -> dict) or None."""
    X = lambda x: 14 + (x + 4.5) * 30
    Y = lambda y: 12 + (3 - y) * 30
    s = ['<svg viewBox="0 0 298 204" role="img"><title>%s</title>' % html.escape(title),
         '<rect x="14" y="12" width="270" height="180" class="ln"/><line x1="149" y1="12" x2="149" y2="192" class="ln"/>',
         '<circle cx="149" cy="102" r="18" class="ln"/><rect x="8" y="84" width="6" height="36" class="gb"/>',
         '<rect x="284" y="84" width="6" height="36" class="gr"/>']
    for bot, a in (plan or {}).items():
        bot = bot if bot in pos else bot.replace("blue", "blue_")
        if bot not in pos or not isinstance(a, dict):
            continue
        x, y = pos[bot]
        if str(a.get("action", "")).lower() == "kick":
            s.append('<circle cx="%.1f" cy="%.1f" r="12" class="kick"/>' % (X(x), Y(y)))
            if "target_x" in a:
                bx, by = pos["soccer_ball"]
                s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" class="pass" marker-end="url(#ar)"/>'
                         % (X(bx), Y(by), X(a["target_x"]), Y(a["target_y"])))
        elif "x" in a and "y" in a and abs(X(a["x"]) - X(x)) + abs(Y(a["y"]) - Y(y)) > 5:
            s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" class="mv" marker-end="url(#ar)"/>'
                     % (X(x), Y(y), X(a["x"]), Y(a["y"])))
    for r in RED:
        x, y = pos[r]
        s.append('<rect x="%.1f" y="%.1f" width="12" height="12" rx="2" class="red"/>' % (X(x) - 6, Y(y) - 6))
    for b in BLUE:
        x, y = pos[b]
        s.append('<circle cx="%.1f" cy="%.1f" r="7" class="blue"/><text x="%.1f" y="%.1f">%s</text>'
                 % (X(x), Y(y), X(x), Y(y) + 4, b[-1]))
    bx, by = pos["soccer_ball"]
    s.append('<circle cx="%.1f" cy="%.1f" r="4" class="ball"/></svg>' % (X(bx), Y(by)))
    return ('<div class="card"><h3>%s</h3><div class="sub">%s</div>%s<p>%s</p></div>'
            % (html.escape(title), html.escape(sub), "".join(s), html.escape(note)))


def next_steps_html():
    """The plan: the game memory fills itself from matches. Numbers from results/harvest_summary.json."""
    try:
        with open(os.path.join(HERE, "results", "harvest_summary.json"), encoding="utf-8") as f:
            h = json.load(f)
        t = h["total"]
        harvest = (f"{t['decisions']} Entscheidungen", f"{t['good']} gut, {t['bad']} schlecht",
                   f"{t['rule']} von Regeln verworfen")
        lint = "; ".join(h.get("lint_problems") or []) or "keine Probleme"
    except (OSError, KeyError, ValueError):
        harvest, lint = ("–", "–", "–"), "–"
    steps = [
        ("1", "Spielen", "Spiele laufen automatisch, z. B. über Nacht", "läuft: 3 gültige Spiele", "now"),
        ("2", "Ernten", "jede KI-Entscheidung steht im Log (llm_trace)", f"Prototyp: {harvest[0]}", "now"),
        ("3", "Bewerten", "was passierte in den nächsten 5 s? Ball vor, Score, Gegentor (world_trace)",
         f"Prototyp: {harvest[1]}", "now"),
        ("4", "Prüfen", "Regeln (Feld, Torwart = blue_1) + lint_samples des Teams",
         f"Prototyp: {harvest[2]} · lint: {lint}", "now"),
        ("5", "Bibliothek + RAG", "pro Situation den ähnlichsten guten Spielzug als Sample",
         "Suche läuft schon live (bisher mit Testfällen)", "half"),
        ("6", "Messen", "je 10 Spiele: ohne / mit Gedächtnis / Zufallsfall, KPIs vergleichen", "offen", "open"),
    ]
    boxes = "".join(f'<div class="ps {cls}"><div class="pn">{n}</div><b>{html.escape(title)}</b>'
                    f'<span>{html.escape(what)}</span><em>{html.escape(state)}</em></div>'
                    for n, title, what, state, cls in steps)
    return (f'<h2>Nächster Schritt: das Gedächtnis füllt sich selbst</h2>'
            f'<div class="lead">Statt Samples von Hand zu schreiben: gute Entscheidungen aus eigenen Spielen ernten, '
            f'prüfen und per RAG abrufen. Viele hundert passen nie in den Prompt (4.096 Token) – dafür braucht es die Suche.</div>'
            f'<div class="pipe">{boxes}</div>'
            f'<div class="warn"><b>Frage an Sie:</b> Woran soll ich eine gute Entscheidung messen – '
            f'Ballfortschritt, taktischer Score oder kein Gegentor?</div>')


MATCHES = [("kpis_match_1211.json", "12.11., 120 s, ohne"), ("kpis_match_600", "26.11., 600 s, ohne Gedächtnis"),
           ("kpis_match_600_memory", "26.11., 600 s, MIT Gedächtnis")]


def kpi_table():
    """KPIs of my own matches (team version, no memory), computed with the team's tools/analyze_trace.py."""
    runs = []
    for folder, label in MATCHES:
        files = glob.glob(os.path.join(HERE, folder, "*.json"))
        if files:
            with open(files[0], encoding="utf-8") as f:
                d = json.load(f)
            runs.append((label, d["world_kpis"], d["llm_kpis"]))
    if not runs:
        return ""
    rows = [("Tore (blau : rot)", lambda w, l: f"{w['goals_for_blue']} : {w['goals_for_red']}"),
            ("KI-Entscheidungen", lambda w, l: l["llm_calls"]),
            ("Latenz p50 / p95", lambda w, l: f"{l['latency_p50'] / 1000:.1f} s / {l['latency_p95'] / 1000:.1f} s"),
            ("Ballbesitz blau", lambda w, l: f"{w['ball_possession_blue_pct']} %"),
            ("Torwart untätig", lambda w, l: f"{w['goalie_idle_pct']} %"),
            ("Schüsse aufs Tor (davon aufs Tor)", lambda w, l: f"{w['shots_on_goal']} ({w['shots_on_target']})"),
            ("Pässe (angekommen)", lambda w, l: f"{w['pass_attempts']} ({w['pass_completion_pct']} %)"),
            ("Roboter im Haufen / außerhalb", lambda w, l: f"{w['cluster_pct']} % / {w['oob_pct']} %"),
            ("Parse-Fehler", lambda w, l: f"{l['parse_error_rate']} %")]
    head = "".join(f"<th>{html.escape(label)}</th>" for label, _, _ in runs)
    body = "".join("<tr><td>%s</td>%s</tr>" % (html.escape(name), "".join(
        f"<td>{html.escape(str(fn(w, l)))}</td>" for _, w, l in runs)) for name, fn in rows)
    return ('<table><tr><th>Gewonnene Daten: KPIs meiner Testspiele (3vs3_attack_center, '
            f'{runs[0][2]["model"]}, Laptop-GPU 4 GB; je 1 Spiel, keine Statistik)</th>{head}</tr>{body}</table>')


def lines(plan, pos):
    out = []
    for b in BLUE:
        a = plan.get(b) or plan.get(b.replace("_", "")) or {}
        if str(a.get("action", "")).lower() == "kick":
            out.append(f"{b}: Kick" + (f" zu ({a['target_x']}, {a['target_y']})" if "target_x" in a else ""))
        elif "x" in a:
            d = ((a["x"] - pos[b][0]) ** 2 + (a["y"] - pos[b][1]) ** 2) ** 0.5
            out.append(f"{b}: Move ({a['x']}, {a['y']}), {d:.1f} m")
        else:
            out.append(f"{b}: -")
    return " · ".join(out)


CSS = """
:root{--bg:#faf9f5;--card:#fff;--tx:#1f1e1d;--mu:#6b6a65;--bd:#dedcd4;--blue:#2f7fd1;--red:#d64545;--amb:#e8930c}
@media (prefers-color-scheme:dark){:root{--bg:#1f1e1d;--card:#2a2928;--tx:#f0eee6;--mu:#a8a69e;--bd:#45443f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:16px/1.6 system-ui,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px}h1{font-size:24px;font-weight:600;margin:0}
.lead{color:var(--mu);margin:4px 0 18px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(250px,100%),1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:12px 14px}
.card h3{margin:0;font-size:16px}.sub{font-size:13px;color:var(--mu)}.card p{font-size:13px;color:var(--mu);margin:8px 0 0}
svg{width:100%;display:block;margin-top:6px}.ln{fill:none;stroke:var(--bd);stroke-width:1}.gb{fill:none;stroke:var(--blue)}.gr{fill:none;stroke:var(--red)}
.blue{fill:var(--blue)}.red{fill:var(--red)}.ball{fill:var(--amb)}text{font-size:11px;fill:#fff;text-anchor:middle}
.mv{stroke:var(--blue);stroke-width:1.6}.pass{stroke:var(--amb);stroke-width:1.6;stroke-dasharray:4 3}.kick{fill:none;stroke:var(--amb);stroke-width:2.2}
.flow{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 18px}.step{border:1px solid var(--bd);border-radius:8px;padding:6px 12px;background:var(--card);font-size:14px}
.step b{color:var(--blue)}table{border-collapse:collapse;width:100%;font-size:14px;margin-top:18px;background:var(--card);border-radius:12px;overflow:hidden}
td,th{border-bottom:1px solid var(--bd);padding:8px 10px;text-align:left;vertical-align:top}th{color:var(--mu);font-weight:500}
h2{font-size:20px;font-weight:600;margin:28px 0 2px}
.pipe{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(170px,100%),1fr));gap:10px}
.ps{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:10px 12px;display:flex;flex-direction:column;gap:4px;font-size:13px}
.ps b{font-size:15px}.ps span{color:var(--mu)}.ps em{font-style:normal;font-size:12px;margin-top:auto;padding-top:4px;border-top:1px solid var(--bd)}
.pn{width:24px;height:24px;border-radius:50%;background:var(--bd);display:grid;place-items:center;font-size:13px;font-weight:600}
.ps.now .pn{background:var(--blue);color:#fff}.ps.half .pn{background:var(--amb);color:#fff}.ps.now em{color:var(--blue)}
.legend{font-size:13px;color:var(--mu);margin:0 0 14px;display:flex;gap:16px;flex-wrap:wrap}.warn{margin-top:18px;border-left:3px solid var(--amb);padding:8px 14px;background:var(--card)}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision", type=int, default=2)
    args = ap.parse_args()
    cases = load_cases()
    name, snaps = log_situations()
    pos = snaps[args.decision - 1]
    record = match_records(name)[args.decision - 1]
    top = retrieve(pos, cases)
    dist, mirrored, best = top[0]
    case_pos = mirror(best["pos"]) if mirrored else best["pos"]
    case_plan = to_assignments(best, case_pos, mirrored)["assignments"]
    ex = examples()
    without = ask(todays_prompt(), pos)
    with_mem = ask(system_prompt([ex[i] for i in sorted(ex) if i in BASE_EXAMPLES] + [to_sample(best, mirrored)]), pos)
    real, p0, p1 = parse(record["raw_response"]), parse(without["response"]), parse(with_mem["response"])
    same = "identisch mit dem echten Spiel" if p0 == real else "weicht vom echten Spiel ab"

    cards = [
        field(pos, None, "1 · Lage", f"Entscheidung {args.decision} aus dem Spiel vom 12.11.",
              "Echter Spielmoment aus dem Log. Nur Positionen, sonst nichts."),
        field(case_pos, case_plan, "2 · R: ähnlichster Testfall", f"{best['id']} · Abstand {dist:.2f} m",
              "Von 15 Testfällen der ähnlichste nach Positionen. Pfeile = seine Lösung (Output to bridge)."),
        field(pos, p0, "3 · G: ohne Gedächtnis", f"8 feste Samples · {without['prompt_eval_count']} Token",
              f"Antwort der KI, {same}."),
        field(pos, p1, "4 · G: mit Gedächtnis", f"4 feste + 1 gefundenes · {with_mem['prompt_eval_count']} Token",
              "Antwort der KI, wenn der gefundene Fall als Beispiel im Prompt steht."),
    ]
    ranking = "".join(f"<tr><td>{i}</td><td>{c['id']}</td><td>{d:.2f} m</td></tr>" for i, (d, _, c) in enumerate(top, 1))
    page = f"""<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B3 Spielgedächtnis</title><style>{CSS}</style></head><body><main>
<svg width="0" height="0" style="position:absolute"><defs><marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5"/></marker></defs></svg>
<h1>B3 · Spielgedächtnis</h1><div class="lead">Pratham Malhotra · Advanced Robotics · Demo 26.11.2026</div>
<div class="flow"><span class="step"><b>Lage</b> echter Spielmoment</span><span class="step"><b>R</b> ähnlichsten Testfall finden</span>
<span class="step"><b>A</b> als Sample in den Prompt</span><span class="step"><b>G</b> 3B-Modell antwortet</span></div>
<div class="legend"><span>● blau = unser Roboter (1 = Torwart)</span><span>■ rot = Gegner</span><span>● gelb = Ball</span><span>Pfeil = Move</span><span>Ring = Kick</span><span>Unser Tor links</span></div>
<div class="grid">{''.join(cards)}</div>
<table><tr><th>R: Rang</th><th>Testfall</th><th>Mittlerer Abstand</th></tr>{ranking}</table>
<table><tr><th>Antwort</th><th>Befehle</th></tr>
<tr><td>Echtes Spiel (Log)</td><td>{html.escape(lines(real, pos))}</td></tr>
<tr><td>Ohne Gedächtnis</td><td>{html.escape(lines(p0, pos))}</td></tr>
<tr><td>Mit Gedächtnis</td><td>{html.escape(lines(p1, pos))}</td></tr></table>
{kpi_table()}
{next_steps_html()}
<div class="warn"><b>Ehrlich:</b> Die Kette läuft vom echten Spielmoment bis zur Antwort. Anders heißt nicht besser –
ein Nutzen ist noch nicht gezeigt. Nächster Schritt: ganze Spiele, mehrere Läufe, Kontrollarme (kein Fall, zufälliger Fall),
Startszenario aus dem Gedächtnis entfernt.</div>
</main></body></html>"""
    out = os.path.join(HERE, "demo_view.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print("written", out)


if __name__ == "__main__":
    main()
