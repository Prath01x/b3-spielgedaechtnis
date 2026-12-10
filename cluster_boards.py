"""Classification card (KW 48–50): equivalence classes of game situations.

Step 1  Ground truth: every 3vs3 tactic board (scenario/3vs3_*/analysis.md) and every 3vs3
        Umschaltmoment (scenario/emp_*/) -> positions, Expert analysis, Oracle, commands
        -> results/ground_truth.csv
Step 2  Cluster analysis: descriptive features from the positions (no thresholds, no tactical rules),
        standardised, hierarchical clustering (Ward), k by silhouette. Two runs:
          A  only the tactic boards (the prof's basis)
          B  tactic boards + Umschaltmomente (more data, real match moments)
Step 3  Football expert: football_expert.py lets an LLM (Expert analysis + positions + soccer-knowledge
        power file) put every situation into one of the prof's classes -> results/expert_labels.json.
        Here: agreement expert vs. clusters (adjusted Rand index) and a name proposal per cluster
        (majority of the expert labels). The prof confirms.
Step 4  Detection prototype: every AI decision of a recorded match is assigned to the nearest cluster
        centre (A and B), plus the game state: score (Führung/Unentschieden/Rückstand) x phase
        (Schlussphase = last 120 s) -> Spielweise NORMAL / DRÜCKEN / SICHERN.
        Equivalence class = situation class x Spielweise -> results/detection.csv

  python3 cluster_boards.py [--k K] [--k-boards K] [--match RUN_ID] [--match-length 600]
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
ENDGAME_S = 120  # prof: "hinten liegen und noch zwei Minuten"
DATE = "10.12.2026"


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


def game_state(blue, red, time_left_s):
    """Prof, 26.11.: behind with 2 minutes left -> 'Ball nach vorne und drücken';
    leading near the end -> secure the result. Everything else: normal play."""
    diff = blue - red
    state = "Führung" if diff > 0 else "Rückstand" if diff < 0 else "Unentschieden"
    phase = "Schlussphase" if time_left_s <= ENDGAME_S else "Spiel läuft"
    style = ("DRÜCKEN" if state == "Rückstand" else "SICHERN" if state == "Führung" else "NORMAL") \
        if phase == "Schlussphase" else "NORMAL"
    return state, phase, style


def detect(run, models, match_length):
    """Step 4: assign every AI decision of a match to the nearest cluster centre (per model) + game state."""
    logs = os.path.join(REPO, "logs")
    world = [json.loads(l) for l in open(os.path.join(logs, f"world_trace_{run}.jsonl"), encoding="utf-8")]
    t0 = world[0]["t_wall"]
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
        row = {"t_s": round(r["t"] - t0, 1)}
        f = np.array(features(p))
        for name, m in models.items():
            z = (f - m["mean"]) / m["std"]
            row[f"class_{name}"] = int(np.argmin(((m["centers"] - z) ** 2).sum(1))) + 1
        time_left = max(0, round(match_length - (r["t"] - t0)))
        state, phase, style = game_state(ms.get("blue", 0), ms.get("red", 0), time_left)
        row.update({"status": ms.get("status", ""), "score": f"{ms.get('blue', 0)}:{ms.get('red', 0)}",
                    "time_left_s": time_left, "state": state, "phase": phase, "style": style})
        rows.append(row)
    return rows


def ari(a, b):
    """Adjusted Rand index: 1 = same grouping, 0 = no better than chance."""
    comb = lambda n: n * (n - 1) / 2
    cont = collections.Counter(zip(a, b))
    s_ij = sum(comb(v) for v in cont.values())
    s_a = sum(comb(v) for v in collections.Counter(a).values())
    s_b = sum(comb(v) for v in collections.Counter(b).values())
    expected = s_a * s_b / comb(len(a))
    top = (s_a + s_b) / 2 - expected
    return float((s_ij - expected) / top) if top else 0.0


def cluster(items, k=None, k_range=(3, 8)):
    """Ward clustering of the given situations; k by silhouette unless given."""
    F = np.array([features(it["pos"]) for it in items], dtype=float)
    mean, std = F.mean(0), F.std(0) + 1e-12
    Z = (F - mean) / std
    D = squareform(pdist(Z))
    L = linkage(Z, "ward")
    sil = {c: silhouette(D, list(fcluster(L, c, "maxclust"))) for c in range(2, min(9, len(items)))}
    k = k or max((c for c in range(*k_range) if c in sil), key=lambda c: sil[c])
    labels = [int(x) for x in fcluster(L, k, "maxclust")]
    centers = np.array([Z[[i for i, l in enumerate(labels) if l == c]].mean(0) for c in range(1, k + 1)])
    groups = []
    for c in range(1, k + 1):
        idx = [i for i, l in enumerate(labels) if l == c]
        z = centers[c - 1]
        top = sorted(range(len(FEATURES)), key=lambda j: -abs(z[j]))[:3]
        groups.append({"cluster": c, "n": len(idx),
                       "boards": [items[i]["short"] for i in idx if items[i]["source"] == "Taktiktafel"],
                       "moments": dict(collections.Counter(items[i]["type"] for i in idx if items[i]["type"])),
                       "typical": [(FEATURES[j][1], round(float(F[idx, j].mean()), 2), "hoch" if z[j] > 0 else "niedrig")
                                   for j in top],
                       "words": top_words([items[i]["expert"] for i in idx]), "idx": idx})
    return {"items": items, "F": F, "mean": mean, "std": std, "L": L, "k": k, "labels": labels,
            "centers": centers, "silhouette": {str(a): round(b, 3) for a, b in sil.items()}, "groups": groups}


def add_expert(model, expert):
    """Step 3: compare the clusters with the football expert's classes; name proposal = majority."""
    have = [i for i, it in enumerate(model["items"]) if it["id"] in expert]
    model["expert_n"] = len(have)
    model["ari"] = round(ari([model["labels"][i] for i in have], [expert[model["items"][i]["id"]]["klasse"] for i in have]), 3) \
        if len(have) > 2 else None
    for g in model["groups"]:
        votes = collections.Counter(expert[model["items"][i]["id"]]["klasse"] for i in g["idx"] if model["items"][i]["id"] in expert)
        g["expert_votes"] = dict(votes.most_common())
        if votes:
            name, n = votes.most_common(1)[0]
            g["proposal"] = {"name": name, "share": f"{n}/{sum(votes.values())}"}


def knn_check(model, expert, k=3):
    """Can the expert class be predicted from the 11 position features? Leave-one-out k-NN vs. majority guess."""
    idx = [i for i, it in enumerate(model["items"]) if it["id"] in expert]
    if len(idx) <= k:
        return None
    y = [expert[model["items"][i]["id"]]["klasse"] for i in idx]
    Z = (model["F"][idx] - model["mean"]) / model["std"]
    ok = 0
    for a in range(len(idx)):
        d = ((Z - Z[a]) ** 2).sum(1)
        d[a] = np.inf
        ok += collections.Counter(y[j] for j in np.argsort(d)[:k]).most_common(1)[0][0] == y[a]
    top, n = collections.Counter(y).most_common(1)[0]
    return {"knn": ok / len(idx), "majority": n / len(idx), "majority_class": top, "n": len(idx)}


def dendro_svg(model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11 if len(model["items"]) > 20 else 7, 3.2))
    dendrogram(model["L"], labels=[it["short"] for it in model["items"]], ax=ax, leaf_rotation=70, leaf_font_size=8,
               color_threshold=model["L"][-(model["k"] - 1), 2])
    ax.set_ylabel("Unähnlichkeit")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=True)
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index("<svg"):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, help="clusters for B (default: best silhouette for k = 3..7)")
    ap.add_argument("--k-boards", type=int, help="clusters for A (default: best silhouette for k = 3..5)")
    ap.add_argument("--match", default=DEFAULT_MATCH)
    ap.add_argument("--match-length", type=int, default=600, help="seconds (match_state has no clock)")
    args = ap.parse_args()
    items = load_ground_truth()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    # Step 1: ground truth table
    with open(os.path.join(HERE, "results", "ground_truth.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "type"] + [f"{k}_{a}" for k in KEYS for a in "xy"] + [k for k, _ in FEATURES]
                   + ["expert", "oracle", "commands"])
        for it in items:
            w.writerow([it["id"], it["source"], it["type"]] + [v for k in KEYS for v in it["pos"][k]]
                       + [round(float(v), 3) for v in features(it["pos"])] + [it["expert"], it["oracle"], it["commands"]])

    # Step 2: clustering, A = boards only (prof's basis), B = boards + Umschaltmomente
    models = {"boards": cluster([it for it in items if it["source"] == "Taktiktafel"], args.k_boards, (3, 6)),
              "all": cluster(items, args.k)}

    # Step 3: football expert (cached LLM labels from football_expert.py)
    path = os.path.join(HERE, "results", "expert_labels.json")
    expert = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    for m in models.values():
        add_expert(m, expert)

    # Step 4: detection on a real match
    det = detect(args.match, models, args.match_length) if args.match else []
    if det:
        with open(os.path.join(HERE, "results", "detection.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(det[0]))
            w.writeheader()
            w.writerows(det)

    result = {"n_items": len(items), "n_boards": sum(it["source"] == "Taktiktafel" for it in items),
              "n_moments": sum(it["source"] == "Umschaltmoment" for it in items), "match": args.match,
              "match_length": args.match_length, "endgame_s": ENDGAME_S, "expert_n": len(expert),
              "expert_model": next(iter(expert.values()))["model"] if expert else None, "models": {}}
    for name, m in models.items():
        result["models"][name] = {
            "k": m["k"], "silhouette": m["silhouette"], "ari_expert": m.get("ari"),
            "clusters": [{x: v for x, v in g.items() if x != "idx"} for g in m["groups"]],
            "detection_share": dict(collections.Counter(r[f"class_{name}"] for r in det))}
    result["styles"] = dict(collections.Counter(r["style"] for r in det))
    with open(os.path.join(HERE, "results", "clusters.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)

    write_page(result, models, expert, det)
    for name, m in result["models"].items():
        print(f"== {name}: k={m['k']} silhouette={m['silhouette']} ARI(expert)={m['ari_expert']} detection={m['detection_share']}")
        for c in m["clusters"]:
            print(" ", c["cluster"], c["n"], c.get("proposal"), c.get("expert_votes"), c["boards"], c["moments"])
    print("styles:", result["styles"], "expert labels:", len(expert))


CLASS_DE = {"ANGRIFF": "Angriff", "GEGENANGRIFF": "Gegenangriff","VERTEIDIGUNG": "Verteidigung", "SPIELAUFBAU": "Spielaufbau",
            "ZUSAMMENBALLUNG": "Zusammenballung", "UNTER_BEDROHUNG": "unter Bedrohung"}
COLORS = ["#2f7fd1", "#e8930c", "#3b9b5a", "#c94040", "#8a5cc2", "#1f9aa0", "#b0802a"]


def class_cards(model, expert, prefix):
    items, blocks = model["items"], []
    for g in model["groups"]:
        typical = "".join(f"<li>{html.escape(t[0])}: <b>{t[2]}</b> (Ø {t[1]})</li>" for t in g["typical"])
        moments = ", ".join(f"{t} ×{n}" for t, n in sorted(g["moments"].items())) or "keine"
        figs = []
        for i in g["idx"]:
            it = items[i]
            cap = it["short"] if it["source"] == "Taktiktafel" else f'{it["short"]} · {it["type"]}'
            e = expert.get(it["id"])
            tip = f' title="{html.escape(e["begruendung"])}"' if e else ""
            lab = f'<br><span class="ex">{CLASS_DE[e["klasse"]]}</span>' if e else ""
            figs.append(f'<figure{tip}>{mini_field(it["pos"], "tb" if it["source"] == "Taktiktafel" else "um")}'
                        f'<figcaption>{html.escape(cap)}{lab}</figcaption></figure>')
        col = COLORS[(g["cluster"] - 1) % len(COLORS)]
        prop = g.get("proposal")
        votes = ", ".join(f"{CLASS_DE[k]} {v}" for k, v in g.get("expert_votes", {}).items())
        name = (f'<div class="name">Vorschlag Fußballexperte: <b>{CLASS_DE[prop["name"]]}</b> ({prop["share"]}; Stimmen: {votes}) · '
                f'Bestätigt: ______</div>') if prop else '<div class="name">Name (Fußballexperte): ______</div>'
        title = f'{prefix}{g["cluster"]}' + (f' · {CLASS_DE[prop["name"]]}?' if prop else "")
        blocks.append(f'<div class="card" style="border-top:4px solid {col}"><h3>Klasse {title} · {g["n"]} Situationen</h3>'
                      f'<div class="sub">Taktiktafeln: {html.escape(", ".join(g["boards"]) or "keine")} · Umschaltmomente: {html.escape(moments)}</div>'
                      f'<ul>{typical}</ul><div class="sub">Häufige Wörter in den Expert-Analysen: {html.escape(", ".join(g["words"]))}</div>'
                      f'<div class="figs">{figs and "".join(figs)}</div>{name}</div>')
    return "".join(blocks)


def class_name(model, c):
    p = model["groups"][c - 1].get("proposal")
    return f'{c} {CLASS_DE[p["name"]]}' if p else str(c)


def write_page(result, models, expert, det):
    A, B = models["boards"], models["all"]
    sil = lambda m: ", ".join(f"k={a}: {b}" for a, b in m["silhouette"].items())
    ari_txt = lambda m: f'{m["ari"]:.2f}' if m.get("ari") is not None else "–"

    # expert table
    if expert:
        rows = "".join(
            f'<tr><td>{html.escape(e["short"])}</td><td>{e["source"]}</td><td><b>{CLASS_DE[e["klasse"]]}</b></td>'
            f'<td>{html.escape(", ".join(e["prinzipien"]))}</td><td>{html.escape(e["begruendung"])}</td></tr>'
            for e in sorted(expert.values(), key=lambda e: (e["source"] != "Taktiktafel", e["short"])))
        dist = collections.Counter(e["klasse"] for e in expert.values())
        kc = knn_check(B, expert)
        knn_html = (f'<div class="grid2"><div class="kpi"><b>{kc["knn"]:.0%}</b>Experten-Klasse aus den Positionen erraten '
                    f'(3 nächste Nachbarn, leave-one-out)</div><div class="kpi"><b>{kc["majority"]:.0%}</b>immer '
                    f'„{CLASS_DE[kc["majority_class"]]}“ raten</div></div>') if kc else ""
        finding = (f'<div class="box"><b>Befund:</b> Die Positions-Cluster und die Klassen des Fußballexperten stimmen kaum überein, '
                   f'und aus den 11 Positionsmerkmalen lässt sich die Experten-Klasse nicht besser erraten als mit „immer {CLASS_DE[kc["majority_class"]]}“. '
                   'Der Experte urteilt vor allem danach, <b>wer den Ball hat und wohin das Spiel geht</b>; ein Positions-Schnappschuss zeigt das nicht. '
                   f'Außerdem sind die Daten einseitig: {dist.get("VERTEIDIGUNG", 0)} von {len(expert)} Situationen sind Verteidigung, '
                   'für Angriff, Gegenangriff und Zusammenballung gibt es nur 2–5 Beispiele. Mehrere Tafeln mit Angriffsnamen '
                   '(attack_center, long_shot, wing_switch) stuft der Experte als Verteidigung ein, weil Rot laut Analyse näher am Ball ist.<br>'
                   '<b>Vorschlag:</b> Die Klassen des Fußballexperten als Äquivalenzklassen nehmen (Ihre Begriffe), und für die Detektion '
                   'Ballbesitz und Ballrichtung ergänzen (stehen live im Worldstate: <code>ball_possession_fact</code>, <code>ball_velocity</code>).</div>') if kc else ""
        expert_html = (f'<div class="lead">{result["expert_n"]} von {result["n_items"]} Situationen klassifiziert · Modell '
                       f'<code>{html.escape(result["expert_model"])}</code> (lokal, Temperatur 0) · Verteilung: '
                       + ", ".join(f"{CLASS_DE[k]} {v}" for k, v in dist.most_common()) + '</div>'
                       f'<div class="grid2"><div class="kpi"><b>{ari_txt(A)}</b>Übereinstimmung Experte ↔ Cluster A (nur Taktiktafeln)</div>'
                       f'<div class="kpi"><b>{ari_txt(B)}</b>Übereinstimmung Experte ↔ Cluster B (Tafeln + Umschaltmomente)</div></div>'
                       '<div class="sub">Adjusted Rand Index: 1 = gleiche Einteilung, 0 = nicht besser als Zufall.</div>'
                       + knn_html + finding +
                       f'<details><summary>Alle Urteile des Fußballexperten</summary><div class="tw"><table><tr><th>Situation</th><th>Quelle</th>'
                       f'<th>Klasse</th><th>Prinzipien</th><th>Begründung</th></tr>{rows}</table></div></details>')
    else:
        expert_html = '<div class="lead">Noch keine Urteile: <code>python3 football_expert.py</code> ausführen.</div>'

    # game state matrix (B)
    matrix = ""
    if det:
        styles = ["NORMAL", "DRÜCKEN", "SICHERN"]
        cnt = collections.Counter((r["class_all"], r["style"]) for r in det)
        head = "".join(f"<th>{s}</th>" for s in styles)
        body = "".join(f'<tr><td>B{class_name(B, c)}</td>' + "".join(
            f'<td class="{"hit" if cnt[(c, s)] else "gap"}">{cnt[(c, s)] or "–"}</td>' for s in styles) + "</tr>"
                       for c in range(1, B["k"] + 1))
        matrix = (f'<h2>Spielstand × Spielsituation = Äquivalenzklasse</h2>'
                  f'<div class="lead">Wie in der Besprechung: „Hinten liegen, noch zwei Minuten → Ball nach vorne und drücken“; '
                  f'„vorne liegen, Spiel gleich zu Ende → sichern“. Schlussphase = letzte {result["endgame_s"]} s.</div>'
                  '<div class="tw"><table class="small"><tr><th></th><th>Spiel läuft</th><th>Schlussphase</th></tr>'
                  '<tr><td>Führung</td><td>NORMAL</td><td><b>SICHERN</b></td></tr>'
                  '<tr><td>Unentschieden</td><td>NORMAL</td><td>NORMAL</td></tr>'
                  '<tr><td>Rückstand</td><td>NORMAL</td><td><b>DRÜCKEN</b></td></tr></table></div>'
                  f'<div class="lead">Äquivalenzklasse = Spielsituation (Cluster B) × Spielweise. Je Zelle 1–2 Few-Shot-Samples. '
                  f'Zahlen = KI-Entscheidungen in meinem Spiel, die in die Zelle fallen:</div>'
                  f'<div class="tw"><table class="small"><tr><th>Spielsituation</th>{head}</tr>{body}</table></div>'
                  '<div class="box">Die Taktiktafeln haben keinen Spielstand und keine Restzeit. Für DRÜCKEN und SICHERN gibt es '
                  f'deshalb weder Testfälle noch Samples. Im Testspiel: DRÜCKEN {result["styles"].get("DRÜCKEN", 0)}×, '
                  f'SICHERN {result["styles"].get("SICHERN", 0)}× (Endstand {det[-1]["score"]}). In diesen Momenten bekommt die KI heute '
                  'dieselben Samples wie sonst. Dafür bräuchte es Taktiktafeln mit vorgegebenem Spielstand und Restzeit.</div>')

    timeline = ""
    if det:
        t_max = max(r["t_s"] for r in det) or 1
        def bars(name):
            return "".join(f'<div title="t={r["t_s"]} s · Klasse {r[f"class_{name}"]} · {r["score"]} · {r["style"]}" '
                           f'style="left:{100 * r["t_s"] / t_max:.2f}%;background:{COLORS[(r[f"class_{name}"] - 1) % len(COLORS)]}"></div>'
                           for r in det)
        def share(name, prefix):
            m = models[name]
            s = result["models"][name]["detection_share"]
            return " · ".join(f"{prefix}{class_name(m, c)}: {n} ({100 * n / len(det):.0f} %)" for c, n in sorted(s.items()))
        states = collections.Counter(r["state"] for r in det)
        timeline = (f'<h2>Schritt 4 · Detektion (Prototyp)</h2><div class="lead">Jede der {len(det)} KI-Entscheidungen meines '
                    f'10-Minuten-Spiels ({html.escape(result["match"])}) wird der nächsten Klasse zugeordnet, dazu Spielstand und Restzeit.</div>'
                    f'<div class="sub">A · nur Taktiktafeln</div><div class="tl">{bars("boards")}</div><div class="sub">{share("boards", "A")}</div>'
                    f'<div class="sub" style="margin-top:10px">B · Tafeln + Umschaltmomente</div><div class="tl">{bars("all")}</div>'
                    f'<div class="sub">{share("all", "B")}</div>'
                    f'<div class="sub">Spielstand: {", ".join(f"{k} {v}" for k, v in states.items())} · Spielweise: '
                    f'{", ".join(f"{k} {v}" for k, v in result["styles"].items())}</div>')

    from method_section import method_html, possession_html
    poss_de = possession_html("de", B["items"], expert) if expert else ""
    poss_en = possession_html("en", B["items"], expert) if expert else ""
    method_de = method_html("de", models, expert, FEATURES, "attack_center")
    method_en = method_html("en", models, expert, FEATURES, "attack_center")
    page = f"""<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Äquivalenzklassen</title><style>
:root{{--bg:#faf9f5;--card:#fff;--tx:#1f1e1d;--mu:#6b6a65;--bd:#dedcd4;--blue:#2f7fd1;--red:#d64545;--amb:#e8930c;--ok:#e3f1e6;--gap:#f6f1e7}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#1f1e1d;--card:#2a2928;--tx:#f0eee6;--mu:#a8a69e;--bd:#45443f;--ok:#25402c;--gap:#3a352b}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--tx);font:16px/1.6 system-ui,"Segoe UI",sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px 48px}}h1{{font-size:26px;margin:0}}h2{{font-size:20px;margin:30px 0 6px}}
.lead,.sub{{color:var(--mu)}}.sub{{font-size:14px}}.card{{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:12px 16px;margin:12px 0}}
.card h3{{margin:0 0 4px;font-size:17px}}ul{{margin:4px 0 8px;padding-left:20px;font-size:14px}}
.steps,.grid2{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(220px,100%),1fr));gap:10px}}.steps div,.kpi{{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:10px 12px;font-size:14px}}
.kpi b{{display:block;font-size:26px}}
.figs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(150px,100%),1fr));gap:8px;margin-top:8px}}
figure{{margin:0}}figcaption{{font-size:12px;text-align:center;color:var(--mu);line-height:1.3}}.ex{{color:var(--tx);font-weight:600}}svg{{width:100%;display:block}}
.ln{{fill:none;stroke:var(--bd)}}.tb{{stroke:var(--blue);stroke-width:2}}.um{{stroke:var(--amb);stroke-width:2;stroke-dasharray:4 3}}
.gb{{fill:none;stroke:var(--blue)}}.gr{{fill:none;stroke:var(--red)}}.blue{{fill:var(--blue)}}.red{{fill:var(--red)}}.ball{{fill:var(--amb)}}
figure text{{font-size:8px;fill:#fff;text-anchor:middle}}.dendro{{overflow-x:auto}}.dendro svg{{min-width:640px}}.dendro svg text{{fill:var(--tx)!important}}
.name{{margin-top:8px;font-size:14px;color:var(--mu)}}.box{{border-left:4px solid var(--amb);background:var(--card);padding:10px 14px;margin-top:12px}}
.tl{{position:relative;height:30px;background:var(--card);border:1px solid var(--bd);border-radius:8px;margin:4px 0}}.tl div{{position:absolute;top:4px;bottom:4px;width:4px;border-radius:2px}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;font-size:13px;margin:8px 0;background:var(--card)}}th,td{{border:1px solid var(--bd);padding:4px 8px;text-align:left;vertical-align:top}}
table.small td,table.small th{{text-align:center}}td.hit{{background:var(--ok)}}td.gap{{background:var(--gap);color:var(--mu)}}
details{{margin-top:8px}}.math{{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:10px 14px;margin:8px 0;font:17px/1.8 Cambria,Georgia,serif;overflow-x:auto}}.f{{display:inline-flex;flex-direction:column;vertical-align:middle;text-align:center;margin:0 4px}}.f>span:first-child{{border-bottom:1px solid currentColor;padding:0 4px}}h3{{font-size:17px;margin:20px 0 4px}}.steps-ol{{font-size:14px;margin:4px 0 8px}}nav.top{{font-size:14px;margin:6px 0}}summary{{cursor:pointer;color:var(--blue)}}code{{font-family:ui-monospace,Consolas,monospace;font-size:13px}}
</style></head><body><main>
<h1>Äquivalenzklassen der Spielsituationen · Entwurf 2</h1>
<div class="lead">B3 · Klassifikation (KW 48–50) · {result["n_boards"]} Taktiktafeln (3vs3) + {result["n_moments"]} Umschaltmomente · Stand {DATE}</div>
<nav class="top"><a href="#method">→ Methode: so wird gerechnet</a></nav>
<div class="steps"><div><b>1 · Ground Truth</b><br>Positionen + Expert-Analyse aller Situationen in einer Tabelle</div>
<div><b>2 · Clusteranalyse</b><br>A: nur Taktiktafeln · B: Tafeln + Umschaltmomente · nur gemessene Merkmale</div>
<div><b>3 · Fußballexperte</b><br>LLM mit Soccer-Knowledge-Powerfile + Expert-Analyse ordnet jede Situation ein und schlägt Namen vor; Sie bestätigen</div>
<div><b>4 · Detektion</b><br>im Spiel: Spielsituation × Spielstand/Restzeit = Äquivalenzklasse</div></div>

<h2>Schritt 3 · Fußballexperte</h2>
<div class="lead">Für jede Situation liest ein lokales LLM die Expert-Analyse, die Positionen und Layer 1 des Soccer-Knowledge-Powerfiles
(<code>ros2k_knowledge/8_C3_SOCCER_KNOWLEDGE.md</code>, Prinzipien P-C/P-A/P-D/P-T) und wählt genau eine Klasse aus Ihrer Liste:
Angriff vor dem Strafraum, Gegenangriff, Verteidigung, Spielaufbau (freier Passpunkt), Zusammenballung, unter Bedrohung. Das Match-Modell qwen2.5:3b bleibt unverändert.</div>
{expert_html}
{poss_de}

<h2>Schritt 2A · nur Taktiktafeln · {A["k"]} Klassen</h2>
<div class="lead">Ihre Basis. Ward-Clustering, k nach Silhouette ({sil(A)}).</div>
<div class="card dendro">{dendro_svg(A)}</div>
{class_cards(A, expert, "A")}

<h2>Schritt 2B · Taktiktafeln + Umschaltmomente · {B["k"]} Klassen</h2>
<div class="lead">Mehr Daten, auch echte Spielmomente. k nach Silhouette ({sil(B)}). Blau umrandet = Taktiktafel, gelb gestrichelt = Umschaltmoment.</div>
<div class="card dendro">{dendro_svg(B)}</div>
{class_cards(B, expert, "B")}
{matrix}
{timeline}
{method_de}
<div class="box"><b>Grenzen:</b> wenige Daten ({result["n_boards"]} bzw. {result["n_items"]} Situationen); der Fußballexperte ist ein lokales LLM,
seine Urteile sind ein Vorschlag. Restzeit: <code>match_state</code> hat keine Spieluhr, gerechnet mit {result["match_length"]} s Spiellänge.
Konter und freier Anspielpunkt sind noch keine eigenen Merkmale. Die überarbeiteten 18 Taktiktafeln ersetzen die Daten, die Methode bleibt gleich.<br>
<b>Fragen:</b> Stimmen die vorgeschlagenen Namen? Fehlt eine Klasse? Sollen wir A (nur Tafeln) oder B (mit Umschaltmomenten) nehmen?
Kann es Taktiktafeln mit Spielstand und Restzeit geben (für DRÜCKEN / SICHERN)?</div>
</main></body></html>"""
    with open(os.path.join(HERE, "cluster_view.html"), "w", encoding="utf-8") as f:
        f.write(page)
    from page_en import to_english
    to_english(os.path.join(HERE, "cluster_view.html"), os.path.join(HERE, "cluster_view_en.html"),
               [(method_de, method_en), (poss_de, poss_en), ("→ Methode: so wird gerechnet", "→ Method: how the math works")])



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


if __name__ == "__main__":
    main()
