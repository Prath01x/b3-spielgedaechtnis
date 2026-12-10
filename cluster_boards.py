"""Classification card (KW 48–50): equivalence classes of game situations.

Step 1  Ground truth: every 3vs3 tactic board (scenario/3vs3_*/analysis.md) and every 3vs3
        Umschaltmoment (scenario/emp_*/) -> positions, Expert analysis, Oracle, commands
        -> results/ground_truth.csv
Step 2  Cluster analysis: descriptive features from the positions (no thresholds, no tactical rules),
        standardised, hierarchical clustering (Ward). Checks: silhouette, and how the known
        Umschalt types (ball_won, clearance, cluster, pass, restart) fall into the clusters.
Step 3  Expert check: prepared, not automated. cluster_view.html shows each cluster with its boards and
        Expert words, and leaves the name for the football expert (prof / soccer-knowledge power file).
Step 4  Detection prototype: every AI decision of a recorded match is assigned to the nearest cluster
        centre, plus the game state from match_state (score difference, time) -> results/detection.csv

  python3 cluster_boards.py [--k K] [--match RUN_ID]
"""

import argparse
import collections
import csv
import glob
import html
import io
import json
import math
import os
import re
import sys

import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from game_memory import BLUE, KEYS, RED, REPO, load_cases, positions, section  # noqa: E402

OWN_GOAL = (-4.5, 0.0)
FEATURES = [
    ("ball_x", "Ball x (−4,5 eigenes Tor … +4,5 gegnerisches Tor)"),
    ("ball_abs_y", "Ball |y| (Mitte … Flügel)"),
    ("blue_height", "mittleres x der blauen Feldspieler"),
    ("red_height", "mittleres x der roten Spieler"),
    ("blue_to_ball", "Abstand nächster Blauer zum Ball"),
    ("red_to_ball", "Abstand nächster Roter zum Ball"),
    ("ball_control", "roter minus blauer Abstand zum Ball (positiv = Blau näher)"),
    ("reds_goal_side", "Rote zwischen Ball und eigenem Tor"),
    ("crowding", "mittlerer Abstand aller 6 Roboter zum Ball"),
    ("blue_spread", "Abstand blue_2 – blue_3"),
    ("goalie_out", "Abstand Torwart zum eigenen Tor"),
]
DEFAULT_MATCH = "3vs3_attack_center_strat_aggro_20261126_011232"  # 10-min baseline, no memory


def features(p):
    ball = p["soccer_ball"]
    d = lambda k: math.dist(p[k], ball)
    nb, nr = min(d(b) for b in BLUE), min(d(r) for r in RED)
    return [ball[0], abs(ball[1]), (p["blue_2"][0] + p["blue_3"][0]) / 2, sum(p[r][0] for r in RED) / 3,
            nb, nr, nr - nb, sum(p[r][0] < ball[0] for r in RED), sum(d(k) for k in BLUE + RED) / 6,
            math.dist(p["blue_2"], p["blue_3"]), math.dist(p["blue_1"], OWN_GOAL)]


def load_ground_truth():
    """Tactic boards (hand-made) + Umschaltmomente (from real matches), 3vs3 only."""
    items = []
    for c in load_cases():
        text = open(os.path.join(REPO, "scenario", c["id"], "analysis.md"), encoding="utf-8").read()
        items.append({"id": c["id"], "short": c["id"].replace("3vs3_", ""), "source": "Taktiktafel", "type": "",
                      "pos": c["pos"], "expert": section(text, "Expert").split("```")[0].strip(),
                      "oracle": c["oracle"], "commands": " | ".join(c["commands"])})
    for folder in sorted(glob.glob(os.path.join(REPO, "scenario", "emp_*"))):
        name = os.path.basename(folder)
        try:
            pos = positions(json.load(open(os.path.join(folder, "scenario.json"), encoding="utf-8"))["entities"])
            text = open(os.path.join(folder, "analysis.md"), encoding="utf-8").read()
        except (OSError, KeyError, ValueError):
            continue
        if not pos:
            continue  # the one 2vs2 moment
        m = re.match(r"emp_(empirical-proven|regression-anti)_([a-z_]+)_(\d+)", name)
        items.append({"id": name, "short": f"U{m.group(3)}", "source": "Umschaltmoment",
                      "type": m.group(2), "tag": "proven" if "proven" in m.group(1) else "anti", "pos": pos,
                      "expert": section(text, "Expert").split("```")[0].strip(),
                      "oracle": section(text, "Oracle").split("```")[0].strip(),
                      "commands": section(text, "Output to bridge").replace("```", "").strip().replace("\n", " | ")})
    return items


def silhouette(D, labels):
    s = []
    for i, li in enumerate(labels):
        same = [D[i, j] for j, lj in enumerate(labels) if lj == li and j != i]
        if not same:
            s.append(0.0)
            continue
        a = np.mean(same)
        b = min(np.mean([D[i, j] for j, lj in enumerate(labels) if lj == c]) for c in set(labels) if c != li)
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def top_words(texts):
    """Most characteristic football words of a group of Expert texts (coordinates, robot names removed)."""
    stop = set("the a an of to and in is at on with by from for it its as be are was that this into than then "
               "their there they not no or but has have which who both all one two only also so can will just "
               "closest ball blue red umschalt type possession".split())
    words = collections.Counter()
    for t in texts:
        t = re.sub(r"\(\s*-?[\d.]+\s*,\s*-?[\d.]+\s*\)|(blue|red)_\d|-?\d+(\.\d+)?m?", " ", t.lower())
        words.update(w for w in re.findall(r"[a-z]+", t) if w not in stop and len(w) > 3)
    return [w for w, _ in words.most_common(7)]


def detect(run, centers, mean, std):
    """Step 4: assign every AI decision of a match to the nearest cluster centre + game state."""
    logs = os.path.join(REPO, "logs")
    world = [json.loads(l) for l in open(os.path.join(logs, f"world_trace_{run}.jsonl"), encoding="utf-8")]
    t0, t_end = world[0]["t_wall"], world[-1]["t_wall"]
    rows, j = [], 0
    for line in open(os.path.join(logs, f"llm_trace_{run}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        snap = r.get("world_snapshot")
        snap = snap if isinstance(snap, dict) else json.loads(str(snap).replace("'", '"'))
        p = positions(snap)
        if not p:
            continue
        while j < len(world) - 1 and world[j]["t_wall"] < r["t"]:
            j += 1
        ms = world[j].get("match_state", {})
        z = (np.array(features(p)) - mean) / std
        cls = int(np.argmin(((centers - z) ** 2).sum(1))) + 1
        diff = ms.get("blue", 0) - ms.get("red", 0)
        rows.append({"t_s": round(r["t"] - t0, 1), "class": cls, "status": ms.get("status", ""),
                     "score": f"{ms.get('blue', 0)}:{ms.get('red', 0)}",
                     "state": "Führung" if diff > 0 else "Rückstand" if diff < 0 else "Unentschieden",
                     "time_left_s": round(t_end - r["t"])})
    return rows


def mini_field(p, frame):
    X = lambda x: 10 + (x + 4.5) * 20
    Y = lambda y: 8 + (3 - y) * 20
    s = [f'<svg viewBox="0 0 200 136" role="img"><rect x="10" y="8" width="180" height="120" class="ln {frame}"/>'
         '<line x1="100" y1="8" x2="100" y2="128" class="ln"/><rect x="5" y="56" width="5" height="24" class="gb"/>'
         '<rect x="190" y="56" width="5" height="24" class="gr"/>']
    for r in RED:
        s.append(f'<rect x="{X(p[r][0]) - 5:.1f}" y="{Y(p[r][1]) - 5:.1f}" width="10" height="10" rx="2" class="red"/>')
    for b in BLUE:
        s.append(f'<circle cx="{X(p[b][0]):.1f}" cy="{Y(p[b][1]):.1f}" r="6" class="blue"/>'
                 f'<text x="{X(p[b][0]):.1f}" y="{Y(p[b][1]) + 3.5:.1f}">{b[-1]}</text>')
    bx, by = p["soccer_ball"]
    s.append(f'<circle cx="{X(bx):.1f}" cy="{Y(by):.1f}" r="3.5" class="ball"/></svg>')
    return "".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, help="number of clusters (default: best silhouette for k = 3..7)")
    ap.add_argument("--match", default=DEFAULT_MATCH)
    args = ap.parse_args()
    items = load_ground_truth()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    # Step 1: ground truth table
    F = np.array([features(it["pos"]) for it in items], dtype=float)
    with open(os.path.join(HERE, "results", "ground_truth.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "type"] + [f"{k}_{a}" for k in KEYS for a in "xy"] + [k for k, _ in FEATURES]
                   + ["expert", "oracle", "commands"])
        for it, row in zip(items, F):
            w.writerow([it["id"], it["source"], it["type"]] + [v for k in KEYS for v in it["pos"][k]]
                       + [round(float(v), 3) for v in row] + [it["expert"], it["oracle"], it["commands"]])

    # Step 2: clustering
    mean, std = F.mean(0), F.std(0) + 1e-12
    Z = (F - mean) / std
    D = squareform(pdist(Z))
    L = linkage(Z, "ward")
    sil = {k: silhouette(D, list(fcluster(L, k, "maxclust"))) for k in range(2, 9)}
    k = args.k or max(range(3, 8), key=lambda c: sil[c])
    labels = list(fcluster(L, k, "maxclust"))
    centers = np.array([Z[[i for i, l in enumerate(labels) if l == c]].mean(0) for c in range(1, k + 1)])

    clusters = []
    for c in range(1, k + 1):
        idx = [i for i, l in enumerate(labels) if l == c]
        z = centers[c - 1]
        top = sorted(range(len(FEATURES)), key=lambda j: -abs(z[j]))[:3]
        clusters.append({"cluster": c, "n": len(idx),
                         "boards": [items[i]["short"] for i in idx if items[i]["source"] == "Taktiktafel"],
                         "moments": dict(collections.Counter(items[i]["type"] for i in idx if items[i]["type"])),
                         "typical": [(FEATURES[j][1], round(float(F[idx, j].mean()), 2), "hoch" if z[j] > 0 else "niedrig")
                                     for j in top],
                         "words": top_words([items[i]["expert"] for i in idx]), "idx": idx})

    # Step 4: detection on a real match
    det = detect(args.match, centers, mean, std) if args.match else []
    if det:
        with open(os.path.join(HERE, "results", "detection.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(det[0]))
            w.writeheader()
            w.writerows(det)

    result = {"n_items": len(items), "n_boards": sum(it["source"] == "Taktiktafel" for it in items),
              "n_moments": sum(it["source"] == "Umschaltmoment" for it in items), "k": k,
              "silhouette": {str(a): round(b, 3) for a, b in sil.items()},
              "clusters": [{x: v for x, v in c.items() if x != "idx"} for c in clusters],
              "detection_share": dict(collections.Counter(r["class"] for r in det)), "match": args.match}
    with open(os.path.join(HERE, "results", "clusters.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 3.4))
    dendrogram(L, labels=[it["short"] for it in items], ax=ax, leaf_rotation=70, leaf_font_size=8,
               color_threshold=L[-(k - 1), 2])
    ax.set_ylabel("Unähnlichkeit")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=True)
    svg = buf.getvalue()
    write_page(result, items, clusters, svg[svg.index("<svg"):], det)
    print(json.dumps({x: v for x, v in result.items() if x != "clusters"}, ensure_ascii=False))
    for c in result["clusters"]:
        print(c["cluster"], c["n"], c["boards"], c["moments"], [t[0][:30] + " " + t[2] for t in c["typical"]], c["words"])


def write_page(result, items, clusters, svg, det):
    colors = ["#2f7fd1", "#e8930c", "#3b9b5a", "#c94040", "#8a5cc2", "#1f9aa0", "#b0802a"]
    blocks = []
    for c in clusters:
        typical = "".join(f"<li>{html.escape(t[0])}: <b>{t[2]}</b> (Ø {t[1]})</li>" for t in c["typical"])
        moments = ", ".join(f"{t} ×{n}" for t, n in sorted(c["moments"].items())) or "keine"
        figs = "".join(
            f'<figure>{mini_field(items[i]["pos"], "tb" if items[i]["source"] == "Taktiktafel" else "um")}'
            f'<figcaption>{html.escape(items[i]["short"] if items[i]["source"] == "Taktiktafel" else items[i]["short"] + " · " + items[i]["type"])}</figcaption></figure>'
            for i in c["idx"])
        col = colors[(c["cluster"] - 1) % len(colors)]
        blocks.append(f'<div class="card" style="border-top:4px solid {col}"><h3>Klasse {c["cluster"]} · {c["n"]} Situationen</h3>'
                      f'<div class="sub">Taktiktafeln: {html.escape(", ".join(c["boards"]) or "keine")} · Umschaltmomente: {html.escape(moments)}</div>'
                      f'<ul>{typical}</ul><div class="sub">Häufige Wörter in den Expert-Analysen: {html.escape(", ".join(c["words"]))}</div>'
                      f'<div class="figs">{figs}</div><div class="name">Name (Fußballexperte): ______________________</div></div>')
    timeline = ""
    if det:
        t_max = max(r["t_s"] for r in det) or 1
        bars = "".join(f'<div title="t={r["t_s"]} s · Klasse {r["class"]} · {r["score"]}" '
                       f'style="left:{100 * r["t_s"] / t_max:.2f}%;background:{colors[(r["class"] - 1) % len(colors)]}"></div>'
                       for r in det)
        share = " · ".join(f"Klasse {c}: {n} ({100 * n / len(det):.0f} %)" for c, n in sorted(result["detection_share"].items()))
        states = collections.Counter(r["state"] for r in det)
        timeline = (f'<h2>Schritt 4 · Detektion (Prototyp)</h2><div class="lead">Jede der {len(det)} KI-Entscheidungen meines '
                    f'10-Minuten-Spiels ({html.escape(result["match"])}) wird der nächsten Klasse zugeordnet; dazu der Spielstand aus '
                    f'<code>match_state</code>.</div><div class="tl">{bars}</div><div class="sub">0 s → {t_max:.0f} s · {share}</div>'
                    f'<div class="sub">Spielstand bei den Entscheidungen: {", ".join(f"{k} {v}" for k, v in states.items())}</div>')
    sil = ", ".join(f"k={a}: {b}" for a, b in result["silhouette"].items())
    feats = "".join(f"<li><code>{k}</code>: {html.escape(v)}</li>" for k, v in FEATURES)
    page = f"""<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Äquivalenzklassen</title><style>
:root{{--bg:#faf9f5;--card:#fff;--tx:#1f1e1d;--mu:#6b6a65;--bd:#dedcd4;--blue:#2f7fd1;--red:#d64545;--amb:#e8930c}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#1f1e1d;--card:#2a2928;--tx:#f0eee6;--mu:#a8a69e;--bd:#45443f}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--tx);font:16px/1.6 system-ui,"Segoe UI",sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px 48px}}h1{{font-size:26px;margin:0}}h2{{font-size:20px;margin:30px 0 6px}}
.lead,.sub{{color:var(--mu)}}.sub{{font-size:14px}}.card{{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:12px 16px;margin:12px 0}}
.card h3{{margin:0 0 4px;font-size:17px}}ul{{margin:4px 0 8px;padding-left:20px;font-size:14px}}
.steps{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(220px,100%),1fr));gap:10px}}.steps div{{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:10px 12px;font-size:14px}}
.figs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(150px,100%),1fr));gap:8px;margin-top:8px}}
figure{{margin:0}}figcaption{{font-size:12px;text-align:center;color:var(--mu)}}svg{{width:100%;display:block}}
.ln{{fill:none;stroke:var(--bd)}}.tb{{stroke:var(--blue);stroke-width:2}}.um{{stroke:var(--amb);stroke-width:2;stroke-dasharray:4 3}}
.gb{{fill:none;stroke:var(--blue)}}.gr{{fill:none;stroke:var(--red)}}.blue{{fill:var(--blue)}}.red{{fill:var(--red)}}.ball{{fill:var(--amb)}}
figure text{{font-size:8px;fill:#fff;text-anchor:middle}}.dendro{{overflow-x:auto}}.dendro svg{{min-width:760px}}.dendro svg text{{fill:var(--tx)!important}}
.name{{margin-top:8px;font-size:14px;color:var(--mu)}}.box{{border-left:4px solid var(--amb);background:var(--card);padding:10px 14px;margin-top:12px}}
.tl{{position:relative;height:34px;background:var(--card);border:1px solid var(--bd);border-radius:8px;margin:8px 0}}.tl div{{position:absolute;top:4px;bottom:4px;width:4px;border-radius:2px}}
code{{font-family:ui-monospace,Consolas,monospace;font-size:13px}}
</style></head><body><main>
<h1>Äquivalenzklassen der Spielsituationen · erster Entwurf</h1>
<div class="lead">B3 · Klassifikation (KW 48–50) · {result["n_boards"]} Taktiktafeln (3vs3) + {result["n_moments"]} Umschaltmomente aus echten Spielen</div>
<div class="steps"><div><b>1 · Ground Truth</b><br>Positionen + Expert-Analyse aller Situationen in einer Tabelle</div>
<div><b>2 · Clusteranalyse</b><br>ähnliche Situationen gruppieren, nur gemessene Merkmale, keine Regeln</div>
<div><b>3 · Expertenprüfung</b><br>Sie benennen die Klassen und prüfen, ob sie fußballerisch Sinn ergeben</div>
<div><b>4 · Detektion</b><br>im Spiel: Klasse der aktuellen Lage + Spielstand</div></div>
<h2>Schritt 2 · {result["k"]} Klassen</h2>
<div class="lead">Hierarchisches Clustering (Ward), k nach Silhouette ({sil}). Werte um 0,2–0,3 heißen: Gruppen erkennbar, aber nicht scharf getrennt.
Blau umrandet = Taktiktafel, gelb gestrichelt = Umschaltmoment (mit Typ aus dem echten Spiel).</div>
<div class="card dendro">{svg}</div>
{''.join(blocks)}
{timeline}
<h2>Merkmale (nur gemessen, keine Schwellenwerte)</h2><ul>{feats}</ul>
<div class="box"><b>Grenzen:</b> wenige Daten ({result["n_items"]} Situationen); Spielstand und Restzeit stehen nicht in den Taktiktafeln
(kommen bei der Detektion aus <code>match_state</code>). Die überarbeiteten 18 Taktiktafeln ersetzen die Daten, die Methode bleibt gleich.<br>
<b>Fragen:</b> Sind das sinnvolle Äquivalenzklassen? Wie heißen sie? Fehlt eine Klasse (z. B. Gegenangriff, Zusammenballung)?</div>
</main></body></html>"""
    with open(os.path.join(HERE, "cluster_view.html"), "w", encoding="utf-8") as f:
        f.write(page)


if __name__ == "__main__":
    main()
