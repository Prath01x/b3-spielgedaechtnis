"""Classification card, draft 3 (after the prof's feedback on 10.12.2026).

Feedback -> change
  "Metriken umbenennen, anpassen"          -> features named with the team vocabulary (c3_vocabulary_dictionary.md,
                                              8_C3_SOCCER_KNOWLEDGE.md): goal area, midfield, wing, free man, cover, mark ...
  "Bezug zu den KPIs klären"               -> same definitions as the team code: possession = closest team (KPI ball_possession_blue_pct),
                                              cluster < 0.5 m (analyze_trace.py cluster_pct), goal area |x|>3.5,|y|<1
                                              (referee_node.py), goal posts |y|<0.9 (referee_node.py)
  "Cluster, Striker sind doppelt"          -> removed blue_to_ball / red_to_ball / ball_control (striker, 3x the same)
                                              and crowding / blue_spread (cluster, 2x) -> one possession, one cluster feature
  "Ball x zu grob, taktische Regionen"     -> ball_zone: own goal area / own third / midfield / opponent third / opp. goal area
  "Flügel nur im Angriff relevant"         -> attack_lane: own half / centre / wing (wing only in the opponent half)
  "Blau mit 2, Rot mit 3 Spielern"         -> every feature uses all robots of a team, goalie included
  "Raum- vs Manndeckung, Spielaufbau vs
   Kick-and-Rush, Dribbling"               -> mark_distance, cover, free_man, pass_length, dribble_space, shot_lane
  "nach HAC die Klassen zuweisen"          -> slicing by silhouette, then every cluster gets a class from its profile
                                              (documented rules below), the football expert checks it

Distance: Gower (mixed categorical / ordinal / numeric features), HAC with average linkage, k by silhouette.

  python3 classes_v2.py [--k K] [--match RUN_ID]  ->  klassen_v3.html (de), klassen_v3_en.html (en), results/v3_*.{json,csv}
"""

import argparse
import collections
import csv
import html
import io
import json
import math
import os
import sys

import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cluster_boards import (DEFAULT_MATCH, ENDGAME_S, ari, game_state, load_ground_truth, mini_field,  # noqa: E402
                            silhouette)
from game_memory import BLUE, RED, REPO, positions  # noqa: E402

# --- team definitions (source in brackets) -------------------------------------------------------------
GOAL_AREA_X, GOAL_AREA_Y = 3.5, 1.0     # referee_node.py GOAL_AREA_X / GOAL_AREA_Y
GOAL_POST_Y = 0.9                        # referee_node.py GOAL_Y_MAX
CLUSTER_M = 0.5                          # analyze_trace.py CLUSTER_THRESHOLD (KPI cluster_pct)
NEAR_BALL_M = 1.5                        # P-A5 "numbers advantage near the ball"
THIRD = 1.5                              # field length 9 m -> thirds at x = -1.5 / +1.5
OWN_GOAL, RED_GOAL = (-4.5, 0.0), (4.5, 0.0)
ROBOTS = BLUE + RED

ZONES = ["own_goal_area", "own_third", "midfield", "opponent_third", "opponent_goal_area"]
LANES = ["own_half", "centre", "wing"]
POSS = ["blue", "red"]

# name, kind (ord / cat / num / bin), source of the definition, de, en
FEATURES = [
    ("ball_zone", "ord", "referee_node.py, KB: goal area / midfield",
     "Zone des Balls: eigener Torraum · eigenes Drittel · Mittelfeld · gegnerisches Drittel · gegnerischer Torraum",
     "Ball zone: own goal area · own third · midfield · opponent third · opponent goal area"),
    ("attack_lane", "cat", "KB: wing; Prof: Flügel nur im Angriff",
     "Angriffsweg: eigene Hälfte · Mitte · Flügel (|y| ≥ 1 m, nur in der gegnerischen Hälfte)",
     "Attack lane: own half · centre · wing (|y| ≥ 1 m, only in the opponent half)"),
    ("possession", "cat", "analyze_trace.py ball_possession_blue_pct",
     "Ballbesitz: Team des Roboters, der dem Ball am nächsten ist (gleiche Definition wie KPI ball_possession_blue_pct)",
     "Possession: team of the robot closest to the ball (same definition as KPI ball_possession_blue_pct)"),
    ("numbers_at_ball", "num", "KB P-A5 numbers advantage",
     "Überzahl am Ball: Blaue minus Rote im Umkreis von 1,5 m",
     "Numbers at the ball: blue minus red robots within 1.5 m"),
    ("free_man", "num", "KB: free man (einziger steuernder Begriff)",
     "Freier Mann: Abstand des freiesten Blauen zum nächsten Roten (ohne den Blauen am Ball und ohne den, der das Tor deckt)",
     "Free man: distance of the freest blue robot to his nearest red (without the blue at the ball and the one covering the goal)"),
    ("pass_length", "num", "Prof: Spielaufbau vs. Kick-and-Rush",
     "Passlänge zum freien Mann: kurz = Spielaufbau, lang = Kick-and-Rush",
     "Pass length to the free man: short = build-up, long = kick-and-rush"),
    ("dribble_space", "num", "Prof: Dribbling; KB P-A1 free time",
     "Dribbelraum: Abstand vom Ball zum nächsten Roten vor dem Ball (Richtung rotes Tor)",
     "Dribble space: distance from the ball to the nearest red in front of it (towards the red goal)"),
    ("shot_lane", "num", "referee_node.py Pfosten |y| < 0,9",
     "Schussweg: Anzahl Rote im Dreieck Ball – gegnerische Pfosten (0 = frei)",
     "Shot lane: number of reds in the triangle ball – opponent posts (0 = free)"),
    ("mark_distance", "num", "KB: mark X; Prof: Manndeckung",
     "Manndeckung: Median über alle Roten, Abstand zum nächsten Blauen (klein = Manndeckung)",
     "Man marking: median over all reds of the distance to the nearest blue (small = man marking)"),
    ("cover", "num", "KB: cover, P-C4 defense = between ball and own goal",
     "Raumdeckung: Anzahl Blaue zwischen Ball und eigenem Tor (Torwart eingeschlossen)",
     "Zonal cover: number of blue robots between the ball and the own goal (goalie included)"),
    ("blue_cluster", "bin", "analyze_trace.py cluster_pct (< 0,5 m)",
     "Zusammenballung: zwei Blaue näher als 0,5 m (gleiche Definition wie KPI cluster_pct)",
     "Bunching: two blue robots closer than 0.5 m (same definition as KPI cluster_pct)"),
    ("goal_cover", "num", "KB: cover the goal line; Prof: Torwart ist verhandelbar",
     "Torabdeckung: Abstand des Blauen, der dem eigenen Tor am nächsten ist",
     "Goal cover: distance of the blue robot closest to the own goal"),
    ("red_threat", "num", "Prof/Karte: Bedrohung durch Rot",
     "Bedrohung: Abstand des Roten, der unserem Tor am nächsten ist",
     "Threat: distance of the red robot closest to our goal"),
]
NAMES = [f[0] for f in FEATURES]
KIND = {f[0]: f[1] for f in FEATURES}

# KPI relation (feature -> team KPI)
KPI_LINK = {
    "possession": "ball_possession_blue_pct",
    "blue_cluster": "cluster_pct",
    "ball_zone": "tactical_score (progression_score = 1,5 · ball_x)",
    "free_man": "pass_attempts, pass_completion_pct",
    "pass_length": "pass_attempts, pass_completion_pct",
    "shot_lane": "shots_on_goal, shots_on_target",
    "goal_cover": "goalie_tactical_pct",
    "red_threat": "goals_for_red",
}


def in_triangle(p, a, b, c):
    def side(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = side(p, a, b), side(p, b, c), side(p, c, a)
    return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))


def features(p):
    ball = p["soccer_ball"]
    bx, by = ball
    d = lambda k: math.dist(p[k], ball)
    zone = (0 if bx < -GOAL_AREA_X and abs(by) < GOAL_AREA_Y else 4 if bx > GOAL_AREA_X and abs(by) < GOAL_AREA_Y
            else 1 if bx < -THIRD else 3 if bx > THIRD else 2)
    lane = "own_half" if bx < 0 else "wing" if abs(by) >= GOAL_AREA_Y else "centre"
    nb, nr = min(BLUE, key=d), min(RED, key=d)
    poss = "blue" if d(nb) <= d(nr) else "red"
    numbers = sum(d(b) < NEAR_BALL_M for b in BLUE) - sum(d(r) < NEAR_BALL_M for r in RED)
    keeper = min(BLUE, key=lambda b: math.dist(p[b], OWN_GOAL))  # whoever covers the goal (not fixed)
    free = {b: min(math.dist(p[b], p[r]) for r in RED) for b in BLUE if b not in (nb, keeper)} \
        or {b: min(math.dist(p[b], p[r]) for r in RED) for b in BLUE if b != nb}
    fm = max(free, key=free.get)
    ahead = [math.dist(p[r], ball) for r in RED if p[r][0] > bx]
    dribble = min(ahead) if ahead else RED_GOAL[0] - bx
    shot = sum(in_triangle(p[r], ball, (4.5, -GOAL_POST_Y), (4.5, GOAL_POST_Y)) for r in RED)
    mark = float(np.median([min(math.dist(p[r], p[b]) for b in BLUE) for r in RED]))
    cover = sum(p[b][0] < bx for b in BLUE)
    cluster = int(min(math.dist(p[a], p[b]) for i, a in enumerate(BLUE) for b in BLUE[i + 1:]) < CLUSTER_M)
    goal_cover = min(math.dist(p[b], OWN_GOAL) for b in BLUE)
    threat = min(math.dist(p[r], OWN_GOAL) for r in RED)
    return {"ball_zone": zone, "attack_lane": lane, "possession": poss, "numbers_at_ball": numbers,
            "free_man": free[fm], "pass_length": math.dist(ball, p[fm]), "dribble_space": dribble, "shot_lane": shot,
            "mark_distance": mark, "cover": cover, "blue_cluster": cluster, "goal_cover": goal_cover, "red_threat": threat}


def gower(rows, ranges):
    """Gower distance: average over features of |a-b|/range (numeric, ordinal) or 0/1 mismatch (categorical, binary)."""
    n = len(rows)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = gower_pair(rows[i], rows[j], ranges)
    return D


def gower_pair(a, b, ranges):
    s = 0.0
    for k in NAMES:
        if KIND[k] in ("cat", "bin"):
            s += a[k] != b[k]
        else:
            s += abs(a[k] - b[k]) / ranges[k] if ranges[k] else 0.0
    return s / len(NAMES)


def ranges_of(rows):
    return {k: (max(r[k] for r in rows) - min(r[k] for r in rows)) if KIND[k] in ("num", "ord") else 1 for k in NAMES}


# --- class assignment after slicing ---------------------------------------------------------------------
RULES = [  # (class, de rule, en rule) checked in this order on the cluster profile
    ("UNTER_BEDROHUNG", "Ballbesitz Rot und Ball im eigenen Torraum/Drittel",
     "red possession and ball in our goal area/third"),
    ("ANGRIFF", "Ballbesitz Blau und Ball im gegnerischen Drittel / Torraum",
     "blue possession and ball in the opponent third / goal area"),
    ("ZUSAMMENBALLUNG", "mind. die Hälfte der Situationen mit Zusammenballung (KPI-Definition &lt; 0,5 m)",
     "at least half of the situations with bunching (KPI definition &lt; 0.5 m)"),
    ("GEGENANGRIFF", "Ballbesitz Blau, Ball ab Mittelfeld und Dribbelraum ≥ 1,5 m (freier Raum vor dem Ball)",
     "blue possession, ball from midfield on, dribble space ≥ 1.5 m (space in front of the ball)"),
    ("SPIELAUFBAU", "Ballbesitz Blau und Ball in eigener Hälfte/Mittelfeld",
     "blue possession and ball in own half/midfield"),
    ("VERTEIDIGUNG", "sonst (Ballbesitz Rot ab Mittelfeld)", "otherwise (red possession from midfield on)"),
]


def profile(rows):
    med = lambda k: float(np.median([r[k] for r in rows]))
    poss = collections.Counter(r["possession"] for r in rows).most_common(1)[0][0]
    return {"n": len(rows), "possession": poss, "zone": int(round(med("ball_zone"))),
            "lane": collections.Counter(r["attack_lane"] for r in rows).most_common(1)[0][0],
            "cluster_share": sum(r["blue_cluster"] for r in rows) / len(rows),
            **{k: med(k) for k in NAMES if KIND[k] == "num"}}


def assign_class(pr):
    if pr["possession"] == "red" and pr["zone"] <= 1:
        cls = "UNTER_BEDROHUNG"
    elif pr["possession"] == "blue" and pr["zone"] >= 3:
        cls = "ANGRIFF"
    elif pr["cluster_share"] >= 0.5:
        cls = "ZUSAMMENBALLUNG"
    elif pr["possession"] == "blue" and pr["zone"] >= 2 and pr["dribble_space"] >= 1.5:
        cls = "GEGENANGRIFF"
    elif pr["possession"] == "blue":
        cls = "SPIELAUFBAU"
    else:
        cls = "VERTEIDIGUNG"
    # style (prof: Raum- vs Manndeckung, Spielaufbau vs Kick-and-Rush)
    if pr["possession"] == "red":
        style = "MANN" if pr["mark_distance"] < 1.0 else "RAUM"
    elif cls in ("SPIELAUFBAU", "ANGRIFF", "GEGENANGRIFF", "ZUSAMMENBALLUNG") and pr["possession"] == "blue":
        style = "AUFBAU" if pr["pass_length"] < 3.0 else "KICK_RUSH"
    else:
        style = ""
    options = [o for o, ok in (("DRIBBLING", pr["dribble_space"] >= 1.5), ("PASS", pr["free_man"] >= 1.0),
                                ("SCHUSS", pr["zone"] >= 3 and pr["shot_lane"] < 1)) if ok]
    return cls, style, options


def run_hac(items, k=None, k_range=(3, 9)):
    rows = [features(it["pos"]) for it in items]
    rng = ranges_of(rows)
    D = gower(rows, rng)
    L = linkage(squareform(D, checks=False), "average")
    sil = {c: silhouette(D, [int(x) for x in fcluster(L, c, "maxclust")]) for c in range(2, min(10, len(items)))}
    k = k or max((c for c in range(*k_range) if c in sil), key=lambda c: sil[c])
    labels = [int(x) for x in fcluster(L, k, "maxclust")]
    groups = []
    for c in sorted(set(labels)):
        idx = [i for i, l in enumerate(labels) if l == c]
        pr = profile([rows[i] for i in idx])
        cls, style, options = assign_class(pr)
        groups.append({"cluster": c, "idx": idx, "profile": pr, "class": cls, "style": style, "options": options})
    return {"items": items, "rows": rows, "ranges": rng, "D": D, "L": L, "k": k, "labels": labels,
            "silhouette": {str(a): round(b, 3) for a, b in sil.items()}, "groups": groups}


def check_expert(model, expert):
    have = [i for i, it in enumerate(model["items"]) if it["id"] in expert]
    assigned = {i: g["class"] for g in model["groups"] for i in g["idx"]}
    y = [expert[model["items"][i]["id"]]["klasse"] for i in have]
    pred = [assigned[i] for i in have]
    model["agree"] = sum(a == b for a, b in zip(y, pred)) / len(have) if have else None
    model["ari"] = round(ari([model["labels"][i] for i in have], y), 3) if len(have) > 2 else None
    model["majority"] = collections.Counter(y).most_common(1)[0][1] / len(y) if y else None
    for g in model["groups"]:
        g["votes"] = dict(collections.Counter(expert[model["items"][i]["id"]]["klasse"] for i in g["idx"]
                                              if model["items"][i]["id"] in expert).most_common())


def detect(run, model, match_length):
    """Every AI decision -> features -> cluster with the smallest average Gower distance (average linkage) + game state."""
    logs = os.path.join(REPO, "logs")
    world = [json.loads(l) for l in open(os.path.join(logs, f"world_trace_{run}.jsonl"), encoding="utf-8")]
    t0, j, out = world[0]["t_wall"], 0, []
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
        f = features(p)
        dist = {g["cluster"]: np.mean([gower_pair(f, model["rows"][i], model["ranges"]) for i in g["idx"]]) for g in model["groups"]}
        c = min(dist, key=dist.get)
        g = next(g for g in model["groups"] if g["cluster"] == c)
        tl = max(0, round(match_length - (r["t"] - t0)))
        state, phase, style = game_state(ms.get("blue", 0), ms.get("red", 0), tl)
        out.append({"t_s": round(r["t"] - t0, 1), "cluster": c, "class": g["class"], "play_style": style,
                    "score": f"{ms.get('blue', 0)}:{ms.get('red', 0)}", "time_left_s": tl, "state": state,
                    "possession": f["possession"], "ball_zone": ZONES[f["ball_zone"]]})
    return out


# --- page ---------------------------------------------------------------------------------------------
CLASS = {"ANGRIFF": ("Angriff vor dem Strafraum", "attack in front of the penalty area"),
         "GEGENANGRIFF": ("Gegenangriff", "counterattack"), "SPIELAUFBAU": ("Spielaufbau", "build-up"),
         "ZUSAMMENBALLUNG": ("Zusammenballung", "bunching"), "UNTER_BEDROHUNG": ("Bedrohung durch Rot", "threat by red"),
         "VERTEIDIGUNG": ("Verteidigung", "defence")}
STYLE = {"MANN": ("Manndeckung", "man marking"), "RAUM": ("Raumdeckung", "zonal marking"),
         "AUFBAU": ("Spielaufbau (kurz)", "build-up (short)"), "KICK_RUSH": ("Kick-and-Rush (lang)", "kick-and-rush (long)"), "": ("–", "–")}
OPT = {"DRIBBLING": ("Dribbling", "dribbling"), "PASS": ("Pass", "pass"), "SCHUSS": ("Schuss", "shot")}
ZONE_T = {"own_goal_area": ("eigener Torraum", "own goal area"), "own_third": ("eigenes Drittel", "own third"),
          "midfield": ("Mittelfeld", "midfield"), "opponent_third": ("gegnerisches Drittel", "opponent third"),
          "opponent_goal_area": ("gegnerischer Torraum", "opponent goal area")}
POSS_T = {"blue": ("Blau", "blue"), "red": ("Rot", "red")}
LANE_T = {"own_half": ("eigene Hälfte", "own half"), "centre": ("Mitte", "centre"), "wing": ("Flügel", "wing")}
PLAY_T = {"NORMAL": ("NORMAL", "NORMAL"), "DRÜCKEN": ("DRÜCKEN", "PUSH"), "SICHERN": ("SICHERN", "SECURE")}

T = {
    "title": ("Äquivalenzklassen · Entwurf 3 (nach Feedback 10.12.)", "Equivalence classes · draft 3 (after feedback 10.12.)"),
    "lead": ("B3 · Klassifikation · {nb} Taktiktafeln (3vs3) + {nm} Umschaltmomente · HAC mit Gower-Abstand · Klassen nach dem Slicing zugewiesen",
             "B3 · Classification · {nb} tactic boards (3vs3) + {nm} transition moments · HAC with Gower distance · classes assigned after slicing"),
    "fb": ("Was ich nach Ihrem Feedback geändert habe", "What I changed after the feedback"),
    "fbh": ("<th>Feedback</th><th>Änderung</th>", "<th>Feedback</th><th>Change</th>"),
    "fbrows": ([("Metriken umbenennen", "Namen aus dem C3-Vokabular und der Knowledge Base (goal area, midfield, wing, free man, cover, mark)"),
                ("Bezug zu den KPIs klären", "gleiche Definitionen wie im Team-Code: Ballbesitz = Team des nächsten Roboters (KPI ball_possession_blue_pct), Zusammenballung &lt; 0,5 m (KPI cluster_pct), Torraum und Pfosten aus referee_node.py; Tabelle unten"),
                ("Striker doppelt", "blue_to_ball, red_to_ball und ball_control entfernt (dreimal dieselbe Information), ersetzt durch <code>possession</code>"),
                ("Cluster doppelt", "crowding und blue_spread entfernt, ersetzt durch <code>blue_cluster</code> mit der KPI-Definition"),
                ("Ball-x zu grob, taktische Regionen", "<code>ball_zone</code>: eigener Torraum, eigenes Drittel, Mittelfeld, gegnerisches Drittel, gegnerischer Torraum"),
                ("Flügel nur im Angriff relevant", "<code>attack_lane</code>: Mitte/Flügel nur in der gegnerischen Hälfte, sonst „eigene Hälfte“"),
                ("Blau mit 2, Rot mit 3 Spielern", "alle Merkmale mit allen Robotern eines Teams, Torwart eingeschlossen"),
                ("Mittelwert nicht sinnvoll", "Mittelwerte der Höhe entfernt; stattdessen situationsbezogene Merkmale (freier Mann, Deckung)"),
                ("Raum- vs. Manndeckung, Spielaufbau vs. Kick-and-Rush, Dribbling", "<code>mark_distance</code>, <code>cover</code>, <code>pass_length</code>, <code>free_man</code>, <code>dribble_space</code>, <code>shot_lane</code>"),
                ("Ähnlichkeitsfunktion", "Gower-Abstand (gemischte Merkmale: Kategorie = 0/1, Zahl = |Differenz| / Spannweite), HAC mit Average-Linkage"),
                ("Nach HAC Klassen zuweisen", "Slicing über Silhouette, dann bekommt jeder Cluster aus seinem Profil eine Klasse (Regeln unten), der Fußballexperte prüft")],
               [("Rename the metrics", "names from the C3 vocabulary and the knowledge base (goal area, midfield, wing, free man, cover, mark)"),
                ("Clarify the relation to the KPIs", "same definitions as the team code: possession = team of the closest robot (KPI ball_possession_blue_pct), bunching &lt; 0.5 m (KPI cluster_pct), goal area and posts from referee_node.py; table below"),
                ("Striker twice", "removed blue_to_ball, red_to_ball and ball_control (three times the same information), replaced by <code>possession</code>"),
                ("Cluster twice", "removed crowding and blue_spread, replaced by <code>blue_cluster</code> with the KPI definition"),
                ("Ball x too coarse, tactical regions", "<code>ball_zone</code>: own goal area, own third, midfield, opponent third, opponent goal area"),
                ("Wing only relevant in attack", "<code>attack_lane</code>: centre/wing only in the opponent half, otherwise “own half”"),
                ("Blue with 2, red with 3 players", "every feature uses all robots of a team, goalie included"),
                ("Average is not meaningful", "removed the average heights; situation features instead (free man, marking)"),
                ("Zonal vs. man marking, build-up vs. kick-and-rush, dribbling", "<code>mark_distance</code>, <code>cover</code>, <code>pass_length</code>, <code>free_man</code>, <code>dribble_space</code>, <code>shot_lane</code>"),
                ("Similarity function", "Gower distance (mixed features: category = 0/1, number = |difference| / range), HAC with average linkage"),
                ("Assign classes after HAC", "slicing by silhouette, then every cluster gets a class from its profile (rules below), the football expert checks")]),
    "feat": ("1 · Merkmale (13, ohne Doppelungen)", "1 · Features (13, no duplicates)"),
    "feath": ("<th>Merkmal</th><th>Typ</th><th>Bedeutung</th><th>Quelle der Definition</th><th>KPI-Bezug</th>",
              "<th>Feature</th><th>Type</th><th>Meaning</th><th>Source of the definition</th><th>KPI relation</th>"),
    "kind": ({"ord": "Ordinal", "cat": "Kategorie", "num": "Zahl", "bin": "ja/nein"}, {"ord": "ordinal", "cat": "category", "num": "number", "bin": "yes/no"}),
    "math": ("2 · Ähnlichkeit und HAC", "2 · Similarity and HAC"),
    "mtxt": ("Die Merkmale sind gemischt (Kategorien, Rangstufen, Zahlen). Deshalb Gower-Abstand: pro Merkmal ein Wert zwischen 0 und 1, dann der Mittelwert.",
             "The features are mixed (categories, ranks, numbers). Therefore Gower distance: per feature a value between 0 and 1, then the average."),
    "mcases": ("Kategorie/ja-nein: 0 wenn gleich, 1 wenn verschieden · Zahl und Rangstufe: |a − b| / Spannweite des Merkmals",
               "category/yes-no: 0 if equal, 1 if different · number and rank: |a − b| / range of the feature"),
    "hac": ("HAC (agglomerativ, reihenfolgeunabhängig): Start mit jeder Situation als eigenem Cluster, immer die zwei ähnlichsten Cluster verschmelzen. "
            "Average-Linkage: Abstand zweier Cluster = mittlerer Gower-Abstand aller Paare (Ward setzt euklidische Abstände voraus, passt nicht zu Gower). "
            "Slicing: Schnitt bei k = 6 Clustern, weil Ihre Liste 6 Situationstypen hat. Die Silhouette ist dort 0,30 (beste: 0,43 bei k = 2, zu grob). Mehrere Cluster können dieselbe Klasse bekommen.",
            "HAC (agglomerative, order-independent): start with every situation as its own cluster, always merge the two most similar clusters. "
            "Average linkage: distance of two clusters = average Gower distance of all pairs (Ward needs Euclidean distances, does not fit Gower). "
            "Slicing: cut at k = 6 clusters, because your list has 6 situation types. The silhouette there is 0.30 (best: 0.43 at k = 2, too coarse). Several clusters can get the same class."),
    "sil": ("Silhouette je Anzahl Klassen", "Silhouette per number of classes"),
    "rules": ("3 · Klassen zuweisen (nach dem Slicing)", "3 · Assigning the classes (after slicing)"),
    "rtxt": ("Jeder Cluster bekommt aus seinem Profil (Mehrheit bzw. Median der Merkmale) eine Klasse aus Ihrer Liste. Die Regeln werden der Reihe nach geprüft:",
             "Every cluster gets a class from your list, based on its profile (majority or median of the features). The rules are checked in order:"),
    "rstyle": ("Dazu die Spielweise: bei Ballbesitz Rot Manndeckung (Median mark_distance &lt; 1 m) oder Raumdeckung; bei Ballbesitz Blau Spielaufbau (Passlänge &lt; 3 m) "
               "oder Kick-and-Rush; Optionen: Dribbling (Dribbelraum ≥ 1,5 m), Pass (freier Mann ≥ 1 m), Schuss (gegnerisches Drittel und Schussweg frei).",
               "Plus the style: with red possession man marking (median mark_distance &lt; 1 m) or zonal marking; with blue possession build-up (pass length &lt; 3 m) "
               "or kick-and-rush; options: dribbling (dribble space ≥ 1.5 m), pass (free man ≥ 1 m), shot (opponent third and shot lane free)."),
    "cls": ("4 · Ergebnis: {k} Cluster → {c} Klassen", "4 · Result: {k} clusters → {c} classes"),
    "card": ("Cluster {c} → {name}", "Cluster {c} → {name}"),
    "n": ("{n} Situationen", "{n} situations"),
    "prof": ("Profil: Ballbesitz {poss} · Zone {zone} · Angriffsweg {lane} · Spielweise {style} · Optionen {opt}",
             "Profile: possession {poss} · zone {zone} · lane {lane} · style {style} · options {opt}"),
    "num": ("Median: freier Mann {fm} m · Passlänge {pl} m · Dribbelraum {ds} m · Manndeckung {md} m · Raumdeckung {cv} · Bedrohung {rt} m",
            "Median: free man {fm} m · pass length {pl} m · dribble space {ds} m · marking {md} m · cover {cv} · threat {rt} m"),
    "votes": ("Fußballexperte (LLM): {v}", "Football expert (LLM): {v}"),
    "check": ("5 · Prüfung durch den Fußballexperten", "5 · Check by the football expert"),
    "ctxt": ("Zugewiesene Klasse und Urteil des Fußballexperten (LLM mit Soccer-Knowledge-Powerfile) stimmen bei <b>{a}</b> der Situationen überein "
             "(immer „Verteidigung“ raten: {m}). ARI Cluster ↔ Experte: {ari}.",
             "Assigned class and the football expert's judgement (LLM with the soccer-knowledge power file) agree for <b>{a}</b> of the situations "
             "(always guessing “defence”: {m}). ARI clusters ↔ expert: {ari}."),
    "boards": ("Nur die 15 Taktiktafeln (Ihre Basis): {k} Klassen, Silhouette {s}, Übereinstimmung mit dem Experten {a}.",
               "Only the 15 tactic boards (your basis): {k} classes, silhouette {s}, agreement with the expert {a}."),
    "det": ("6 · Detektion im Spiel + Spielstand", "6 · Detection in a match + score"),
    "dtxt": ("Jede der {n} KI-Entscheidungen meines 10-Minuten-Spiels → Merkmale → Cluster mit dem kleinsten mittleren Gower-Abstand → Klasse; "
             "dazu die Spielweise aus Spielstand und Restzeit (Rückstand ≤ 120 s → DRÜCKEN, Führung ≤ 120 s → SICHERN).",
             "Each of the {n} AI decisions of my 10-minute match → features → cluster with the smallest average Gower distance → class; "
             "plus the play style from score and time left (behind ≤ 120 s → PUSH, ahead ≤ 120 s → SECURE)."),
    "eq": ("Äquivalenzklasse = Klasse × Spielweise. Zahlen = Entscheidungen im Testspiel:", "Equivalence class = class × play style. Numbers = decisions in the test match:"),
    "limits": ("<b>Grenzen:</b> 47 Situationen sind wenig; Regeln und Schwellen der Klassenzuweisung sind ein Vorschlag und gehören geprüft. "
               "Taktiktafeln haben keinen Spielstand, für DRÜCKEN/SICHERN gibt es keine Samples. Die überarbeiteten Taktiktafeln ersetzen die Daten, die Methode bleibt.",
               "<b>Limits:</b> 47 situations are few; the rules and thresholds of the class assignment are a proposal and need checking. "
               "Tactic boards have no score, so there are no samples for PUSH/SECURE. The revised tactic boards will replace the data; the method stays."),
}


def tr(key, L):
    return T[key][L]


def fmt(v, L, d=1):
    s = f"{v:.{d}f}"
    return s.replace(".", ",") if L == 0 else s


def dendro_svg(model, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11 if len(model["items"]) > 20 else 7, 3.2))
    dendrogram(model["L"], labels=[it["short"] for it in model["items"]], ax=ax, leaf_rotation=70, leaf_font_size=8,
               color_threshold=model["L"][-(model["k"] - 1), 2])
    ax.set_ylabel(["Gower-Abstand", "Gower distance"][L])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=True)
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index("<svg"):]


COLORS = ["#2f7fd1", "#e8930c", "#3b9b5a", "#c94040", "#8a5cc2", "#1f9aa0", "#b0802a", "#6b6a65"]


def page(L, model, boards, expert, det):
    items = model["items"]
    nb = sum(it["source"] == "Taktiktafel" for it in items)
    fb = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in T["fbrows"][L])
    feats = "".join(f"<tr><td><code>{n}</code></td><td>{T['kind'][L][k]}</td><td>{[de, en][L]}</td><td>{html.escape(src)}</td>"
                    f"<td>{html.escape(KPI_LINK.get(n, '–'))}</td></tr>" for n, k, src, de, en in FEATURES)
    sil = ", ".join(f"k={a}: {fmt(b, L, 3)}" for a, b in model["silhouette"].items())
    rules = "".join(f"<li><b>{CLASS[c][L]}</b>: {[de, en][L]}</li>" for c, de, en in RULES)
    cards = []
    for g in model["groups"]:
        pr = g["profile"]
        figs = "".join(
            f'<figure title="{html.escape(expert[items[i]["id"]]["begruendung"]) if items[i]["id"] in expert else ""}">'
            f'{mini_field(items[i]["pos"], "tb" if items[i]["source"] == "Taktiktafel" else "um")}'
            f'<figcaption>{html.escape(items[i]["short"])}'
            + (f'<br><span class="ex">{CLASS[expert[items[i]["id"]]["klasse"]][L]}</span>' if items[i]["id"] in expert else "")
            + "</figcaption></figure>" for i in g["idx"])
        votes = ", ".join(f"{CLASS[k][L]} {v}" for k, v in g.get("votes", {}).items()) or "–"
        cards.append(
            f'<div class="card" style="border-top:4px solid {COLORS[(g["cluster"] - 1) % len(COLORS)]}">'
            f'<h3>{tr("card", L).format(c=g["cluster"], name=CLASS[g["class"]][L])} · {STYLE[g["style"]][L]}</h3>'
            f'<div class="sub">{tr("n", L).format(n=pr["n"])}</div>'
            f'<div>{tr("prof", L).format(poss=POSS_T[pr["possession"]][L], zone=ZONE_T[ZONES[pr["zone"]]][L], lane=LANE_T[pr["lane"]][L], style=STYLE[g["style"]][L], opt=", ".join(OPT[o][L] for o in g["options"]) or "–")}</div>'
            f'<div class="sub">{tr("num", L).format(fm=fmt(pr["free_man"], L), pl=fmt(pr["pass_length"], L), ds=fmt(pr["dribble_space"], L), md=fmt(pr["mark_distance"], L), cv=fmt(pr["cover"], L, 0), rt=fmt(pr["red_threat"], L))}</div>'
            f'<div class="sub">{tr("votes", L).format(v=votes)}</div><div class="figs">{figs}</div></div>')
    pct = lambda x: f"{x:.0%}" if x is not None else "–"
    check = tr("ctxt", L).format(a=pct(model.get("agree")), m=pct(model.get("majority")), ari=fmt(model["ari"], L, 2) if model.get("ari") is not None else "–")
    check += "<br>" + tr("boards", L).format(k=boards["k"], s=fmt(boards["silhouette"][str(boards["k"])], L, 3), a=pct(boards.get("agree")))
    detect_html = ""
    if det:
        t_max = max(r["t_s"] for r in det) or 1
        color = {g["cluster"]: COLORS[(g["cluster"] - 1) % len(COLORS)] for g in model["groups"]}
        bars = "".join(f'<div title="t={r["t_s"]} s · {CLASS[r["class"]][L]} · {r["score"]} · {PLAY_T[r["play_style"]][L]}" '
                       f'style="left:{100 * r["t_s"] / t_max:.2f}%;background:{color[r["cluster"]]}"></div>' for r in det)
        share = collections.Counter(r["class"] for r in det)
        share_txt = " · ".join(f"{CLASS[c][L]}: {n} ({100 * n / len(det):.0f} %)" for c, n in share.most_common())
        cnt = collections.Counter((r["class"], r["play_style"]) for r in det)
        classes = [c for c in CLASS if any(g["class"] == c for g in model["groups"])]
        mat = "".join(f"<tr><td>{CLASS[c][L]}</td>" + "".join(
            f'<td class="{"hit" if cnt[(c, s)] else "gap"}">{cnt[(c, s)] or "–"}</td>' for s in PLAY_T) + "</tr>" for c in classes)
        detect_html = (f'<h2>{tr("det", L)}</h2><div class="lead">{tr("dtxt", L).format(n=len(det))}</div><div class="tl">{bars}</div>'
                       f'<div class="sub">{share_txt}</div><div class="lead">{tr("eq", L)}</div><div class="tw"><table class="small"><tr><th></th>'
                       + "".join(f"<th>{PLAY_T[s][L]}</th>" for s in PLAY_T) + f"</tr>{mat}</table></div>")
    return f"""<!doctype html><html lang="{['de', 'en'][L]}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{tr('title', L)}</title><style>
:root{{--bg:#faf9f5;--card:#fff;--tx:#1f1e1d;--mu:#6b6a65;--bd:#dedcd4;--blue:#2f7fd1;--red:#d64545;--amb:#e8930c;--ok:#e3f1e6;--gap:#f6f1e7}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1f1e1d;--card:#2a2928;--tx:#f0eee6;--mu:#a8a69e;--bd:#45443f;--ok:#25402c;--gap:#3a352b}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--tx);font:16px/1.6 system-ui,"Segoe UI",sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px 48px}}h1{{font-size:26px;margin:0}}h2{{font-size:20px;margin:30px 0 6px}}h3{{margin:0 0 4px;font-size:17px}}
.lead,.sub{{color:var(--mu)}}.sub{{font-size:14px}}.card{{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:12px 16px;margin:12px 0}}
.figs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(140px,100%),1fr));gap:8px;margin-top:8px}}figure{{margin:0}}
figcaption{{font-size:12px;text-align:center;color:var(--mu);line-height:1.3}}.ex{{color:var(--tx);font-weight:600}}svg{{width:100%;display:block}}
.ln{{fill:none;stroke:var(--bd)}}.tb{{stroke:var(--blue);stroke-width:2}}.um{{stroke:var(--amb);stroke-width:2;stroke-dasharray:4 3}}
.gb{{fill:none;stroke:var(--blue)}}.gr{{fill:none;stroke:var(--red)}}.blue{{fill:var(--blue)}}.red{{fill:var(--red)}}.ball{{fill:var(--amb)}}
figure text{{font-size:8px;fill:#fff;text-anchor:middle}}.dendro{{overflow-x:auto}}.dendro svg{{min-width:640px}}.dendro svg text{{fill:var(--tx)!important}}
.box{{border-left:4px solid var(--amb);background:var(--card);padding:10px 14px;margin-top:12px}}.math{{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:10px 14px;margin:8px 0;font:17px/1.8 Cambria,Georgia,serif;overflow-x:auto}}
.tl{{position:relative;height:30px;background:var(--card);border:1px solid var(--bd);border-radius:8px;margin:6px 0}}.tl div{{position:absolute;top:4px;bottom:4px;width:4px;border-radius:2px}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;font-size:13px;margin:8px 0;background:var(--card)}}th,td{{border:1px solid var(--bd);padding:4px 8px;text-align:left;vertical-align:top}}
table.small td,table.small th{{text-align:center}}td.hit{{background:var(--ok)}}td.gap{{background:var(--gap);color:var(--mu)}}code{{font-family:ui-monospace,Consolas,monospace;font-size:13px}}
</style></head><body><main>
<h1>{tr('title', L)}</h1><div class="lead">{tr('lead', L).format(nb=nb, nm=len(items) - nb)}</div>
<h2>{tr('fb', L)}</h2><div class="tw"><table><tr>{tr('fbh', L)}</tr>{fb}</table></div>
<h2>{tr('feat', L)}</h2><div class="tw"><table><tr>{tr('feath', L)}</tr>{feats}</table></div>
<h2>{tr('math', L)}</h2><div class="lead">{tr('mtxt', L)}</div>
<div class="math">d(i, j) = (1 / 13) · Σ<sub>f</sub> d<sub>f</sub>(i, j)</div><div class="sub">{tr('mcases', L)}</div>
<div class="lead">{tr('hac', L)}</div><div class="sub">{tr('sil', L)}: {sil}</div><div class="card dendro">{dendro_svg(model, L)}</div>
<h2>{tr('rules', L)}</h2><div class="lead">{tr('rtxt', L)}</div><ol>{rules}</ol><div class="lead">{tr('rstyle', L)}</div>
<h2>{tr('cls', L).format(k=model['k'], c=len({g['class'] for g in model['groups']}))}</h2>{''.join(cards)}
<h2>{tr('check', L)}</h2><div class="lead">{check}</div>
{detect_html}
<div class="box">{tr('limits', L)}</div>
</main></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6, help="slice level; 6 = the six situation types on the Trello card, 0 = best silhouette")
    ap.add_argument("--match", default=DEFAULT_MATCH)
    ap.add_argument("--match-length", type=int, default=600)
    args = ap.parse_args()
    items = load_ground_truth()
    model = run_hac(items, args.k or None)
    boards = run_hac([it for it in items if it["source"] == "Taktiktafel"], None, (3, 7))
    path = os.path.join(HERE, "results", "expert_labels.json")
    expert = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    check_expert(model, expert)
    check_expert(boards, expert)
    det = detect(args.match, model, args.match_length) if args.match else []

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "v3_features.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "cluster", "class"] + NAMES)
        cls = {i: (g["cluster"], g["class"]) for g in model["groups"] for i in g["idx"]}
        for i, (it, r) in enumerate(zip(items, model["rows"])):
            w.writerow([it["id"], it["source"], *cls[i]] + [round(r[k], 3) if isinstance(r[k], float) else r[k] for k in NAMES])
    if det:
        with open(os.path.join(HERE, "results", "v3_detection.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(det[0]))
            w.writeheader()
            w.writerows(det)
    summary = {"k": model["k"], "silhouette": model["silhouette"], "agree_expert": model.get("agree"), "ari": model.get("ari"),
               "majority": model.get("majority"),
               "classes": [{"cluster": g["cluster"], "class": g["class"], "style": g["style"], "options": g["options"],
                            "n": g["profile"]["n"], "members": [items[i]["short"] for i in g["idx"]], "votes": g.get("votes"),
                            "profile": g["profile"]} for g in model["groups"]],
               "boards_only": {"k": boards["k"], "silhouette": boards["silhouette"], "agree_expert": boards.get("agree"),
                               "classes": [{"class": g["class"], "members": [boards["items"][i]["short"] for i in g["idx"]]} for g in boards["groups"]]},
               "detection": dict(collections.Counter((r["class"], r["play_style"]) for r in det).most_common()) if det else {}}
    summary["detection"] = {f"{a} / {b}": n for (a, b), n in collections.Counter((r["class"], r["play_style"]) for r in det).items()}
    with open(os.path.join(HERE, "results", "v3_classes.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=float)
    for L, name in ((0, "klassen_v3.html"), (1, "klassen_v3_en.html")):
        with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
            f.write(page(L, model, boards, expert, det))
    print(json.dumps({k: v for k, v in summary.items() if k != "classes"}, ensure_ascii=False, default=float))
    for c in summary["classes"]:
        print(c["cluster"], c["class"], c["style"], c["options"], c["n"], c["votes"], c["members"][:12])


if __name__ == "__main__":
    main()
