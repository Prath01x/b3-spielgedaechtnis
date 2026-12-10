"""English copy of cluster_view.html (the German page is the one for the prof).

cluster_boards.py calls to_english() after writing the German page -> cluster_view_en.html.
Plain phrase replacement, longest phrases first, so both pages always show the same numbers.
"""

import os
import re

PHRASES = [
    # head + steps
    ('<html lang="de">', '<html lang="en">'),
    ("<title>Äquivalenzklassen</title>", "<title>Equivalence classes</title>"),
    ("Äquivalenzklassen der Spielsituationen · Entwurf 2", "Equivalence classes of game situations · draft 2"),
    ("B3 · Klassifikation (KW 48–50)", "B3 · Classification (weeks 48–50)"),
    ("Taktiktafeln (3vs3)", "tactic boards (3vs3)"),
    (" · Stand ", " · as of "),
    ("Positionen + Expert-Analyse aller Situationen in einer Tabelle",
     "Positions + expert analysis of all situations in one table"),
    ("<b>2 · Clusteranalyse</b>", "<b>2 · Cluster analysis</b>"),
    ("A: nur Taktiktafeln · B: Tafeln + Umschaltmomente · nur gemessene Merkmale",
     "A: tactic boards only · B: boards + transition moments · measured features only"),
    ("<b>3 · Fußballexperte</b>", "<b>3 · Football expert</b>"),
    ("LLM mit Soccer-Knowledge-Powerfile + Expert-Analyse ordnet jede Situation ein und schlägt Namen vor; Sie bestätigen",
     "LLM with the soccer-knowledge power file + expert analysis classifies each situation and proposes names; the prof confirms"),
    ("<b>4 · Detektion</b>", "<b>4 · Detection</b>"),
    ("im Spiel: Spielsituation × Spielstand/Restzeit = Äquivalenzklasse",
     "in a match: game situation × score/time left = equivalence class"),
    # step 3
    ("Schritt 3 · Fußballexperte", "Step 3 · Football expert"),
    ("Für jede Situation liest ein lokales LLM die Expert-Analyse, die Positionen und Layer 1 des Soccer-Knowledge-Powerfiles",
     "For every situation a local LLM reads the expert analysis, the positions and layer 1 of the soccer-knowledge power file"),
    ("Prinzipien P-C/P-A/P-D/P-T) und wählt genau eine Klasse aus Ihrer Liste:",
     "principles P-C/P-A/P-D/P-T) and picks exactly one class from the prof's list:"),
    ("Angriff vor dem Strafraum, Gegenangriff, Verteidigung, Spielaufbau (freier Passpunkt), Zusammenballung, unter Bedrohung. "
     "Das Match-Modell qwen2.5:3b bleibt unverändert.",
     "attack in front of the penalty area, counterattack, defence, build-up (free passing point), bunching, under threat. "
     "The match model qwen2.5:3b stays unchanged."),
    ("Situationen klassifiziert · Modell", "situations classified · model"),
    ("(lokal, Temperatur 0) · Verteilung:", "(local, temperature 0) · distribution:"),
    ("Übereinstimmung Experte ↔ Cluster A (nur Taktiktafeln)", "Agreement expert ↔ clusters A (tactic boards only)"),
    ("Übereinstimmung Experte ↔ Cluster B (Tafeln + Umschaltmomente)", "Agreement expert ↔ clusters B (boards + transition moments)"),
    ("Adjusted Rand Index: 1 = gleiche Einteilung, 0 = nicht besser als Zufall.",
     "Adjusted Rand index: 1 = same grouping, 0 = no better than chance."),
    ("Experten-Klasse aus den Positionen erraten (3 nächste Nachbarn, leave-one-out)",
     "Guess the expert class from the positions (3 nearest neighbours, leave-one-out)"),
    ("immer „", "always guess “"), ("“ raten", "”"),
    ("<b>Befund:</b> Die Positions-Cluster und die Klassen des Fußballexperten stimmen kaum überein, "
     "und aus den 11 Positionsmerkmalen lässt sich die Experten-Klasse nicht besser erraten als mit „immer ",
     "<b>Finding:</b> The position clusters and the football expert's classes hardly agree, and the 11 position "
     "features cannot guess the expert class better than “always "),
    ("“. Der Experte urteilt vor allem danach, <b>wer den Ball hat und wohin das Spiel geht</b>; ein Positions-Schnappschuss zeigt das nicht. "
     "Außerdem sind die Daten einseitig: ",
     "”. The expert mainly judges <b>who has the ball and where play is going</b>; a snapshot of positions does not show that. "
     "Also, the data is one-sided: "),
    (" Situationen sind Verteidigung, für Angriff, Gegenangriff und Zusammenballung gibt es nur 2–5 Beispiele. "
     "Mehrere Tafeln mit Angriffsnamen (attack_center, long_shot, wing_switch) stuft der Experte als Verteidigung ein, "
     "weil Rot laut Analyse näher am Ball ist.",
     " situations are defence; attack, counterattack and bunching have only 2–5 examples each. Several boards with attacking "
     "names (attack_center, long_shot, wing_switch) are rated defence by the expert, because their own analysis says red is "
     "closer to the ball."),
    ("<b>Vorschlag:</b> Die Klassen des Fußballexperten als Äquivalenzklassen nehmen (Ihre Begriffe), und für die Detektion "
     "Ballbesitz und Ballrichtung ergänzen (stehen live im Worldstate:",
     "<b>Proposal:</b> use the football expert's classes as the equivalence classes (the prof's terms), and add ball "
     "possession and ball direction for detection (available live in the world state:"),
    ("Alle Urteile des Fußballexperten", "All judgements of the football expert"),
    ("<th>Situation</th><th>Quelle</th><th>Klasse</th><th>Prinzipien</th><th>Begründung</th>",
     "<th>Situation</th><th>Source</th><th>Class</th><th>Principles</th><th>Reason</th>"),
    # step 2
    ("Schritt 2A · nur Taktiktafeln", "Step 2A · tactic boards only"),
    ("Schritt 2B · Taktiktafeln + Umschaltmomente", "Step 2B · tactic boards + transition moments"),
    ("Ihre Basis. Ward-Clustering, k nach Silhouette", "The prof's basis. Ward clustering, k by silhouette"),
    ("Mehr Daten, auch echte Spielmomente. k nach Silhouette", "More data, including real match moments. k by silhouette"),
    ("Blau umrandet = Taktiktafel, gelb gestrichelt = Umschaltmoment.",
     "Blue frame = tactic board, yellow dashed = transition moment."),
    ("Häufige Wörter in den Expert-Analysen:", "Common words in the expert analyses:"),
    ("Vorschlag Fußballexperte:", "Football expert proposes:"),
    ("; Stimmen:", "; votes:"), ("Bestätigt: ______", "Confirmed: ______"),
    ("Name (Fußballexperte): ______", "Name (football expert): ______"),
    ("Taktiktafeln: keine", "Tactic boards: none"), ("Umschaltmomente: keine", "Transition moments: none"),
    ("Taktiktafeln:", "Tactic boards:"), ("Umschaltmomente:", "Transition moments:"),
    (" Situationen</h3>", " situations</h3>"), (" Klassen</h2>", " classes</h2>"), ("<h3>Klasse ", "<h3>Class "),
    ("<b>hoch</b>", "<b>high</b>"), ("<b>niedrig</b>", "<b>low</b>"),
    ("Unähnlichkeit", "Dissimilarity"),
    # game state
    ("Spielstand × Spielsituation = Äquivalenzklasse", "Score × game situation = equivalence class"),
    ("Wie in der Besprechung: „Hinten liegen, noch zwei Minuten → Ball nach vorne und drücken“; "
     "„vorne liegen, Spiel gleich zu Ende → sichern“. Schlussphase = letzte ",
     "As agreed in the meeting: “behind, two minutes left → ball forward and push”; "
     "“ahead, match almost over → secure the result”. End phase = last "),
    ("Äquivalenzklasse = Spielsituation (Cluster B) × Spielweise. Je Zelle 1–2 Few-Shot-Samples. "
     "Zahlen = KI-Entscheidungen in meinem Spiel, die in die Zelle fallen:",
     "Equivalence class = game situation (clusters B) × play style. 1–2 few-shot samples per cell. "
     "Numbers = AI decisions in my match that fall into the cell:"),
    ("<th>Spielsituation</th>", "<th>Game situation</th>"),
    ("Die Taktiktafeln haben keinen Spielstand und keine Restzeit. Für DRÜCKEN und SICHERN gibt es deshalb weder Testfälle noch Samples. "
     "Im Testspiel: ",
     "The tactic boards have no score and no time left, so there are no test cases and no samples for PUSH and SECURE. "
     "In the test match: "),
    ("(Endstand ", "(final score "),
    ("In diesen Momenten bekommt die KI heute dieselben Samples wie sonst. Dafür bräuchte es Taktiktafeln mit vorgegebenem Spielstand und Restzeit.",
     "In these moments the AI currently gets the same samples as always. This needs tactic boards with a preset score and time left."),
    # step 4
    ("Schritt 4 · Detektion (Prototyp)", "Step 4 · Detection (prototype)"),
    ("Jede der ", "Each of the "),
    (" KI-Entscheidungen meines 10-Minuten-Spiels", " AI decisions of my 10-minute match"),
    (" wird der nächsten Klasse zugeordnet, dazu Spielstand und Restzeit.", " is assigned to the nearest class, plus score and time left."),
    (">A · nur Taktiktafeln<", ">A · tactic boards only<"), (">B · Tafeln + Umschaltmomente<", ">B · boards + transition moments<"),
    ("Spielstand: ", "Score: "), (" · Spielweise: ", " · Play style: "),
    # features + limits
    ("Merkmale (nur gemessen, keine Schwellenwerte)", "Features (measured only, no thresholds)"),
    ("Ball x (−4,5 eigenes Tor … +4,5 gegnerisches Tor)", "Ball x (−4.5 own goal … +4.5 opponent goal)"),
    ("Ball |y| (Mitte … Flügel)", "Ball |y| (centre … wing)"),
    ("mittleres x der blauen Feldspieler", "average x of the blue field players"),
    ("mittleres x der roten Spieler", "average x of the red players"),
    ("Abstand nächster Blauer zum Ball", "distance of the nearest blue to the ball"),
    ("Abstand nächster Roter zum Ball", "distance of the nearest red to the ball"),
    ("roter minus blauer Abstand zum Ball (positiv = Blau näher)", "red minus blue distance to the ball (positive = blue closer)"),
    ("Rote zwischen Ball und eigenem Tor", "reds between the ball and their own goal"),
    ("mittlerer Abstand aller 6 Roboter zum Ball", "average distance of all 6 robots to the ball (high = spread out)"),
    ("Abstand blue_2 – blue_3", "distance blue_2 – blue_3"),
    ("Abstand Torwart zum eigenen Tor", "goalie's distance from own goal"),
    ("<b>Grenzen:</b> wenige Daten (", "<b>Limits:</b> little data ("),
    (" bzw. ", " and "),
    ("Situationen); der Fußballexperte ist ein lokales LLM,\nseine Urteile sind ein Vorschlag. Restzeit:",
     "situations); the football expert is a local LLM,\nits judgements are a proposal. Time left:"),
    ("hat keine Spieluhr, gerechnet mit ", "has no match clock, computed with a match length of "),
    (" s Spiellänge.", " s."),
    ("Konter und freier Anspielpunkt sind noch keine eigenen Merkmale. Die überarbeiteten 18 Taktiktafeln ersetzen die Daten, die Methode bleibt gleich.",
     "Counterattack and free passing point are not features yet. The revised 18 tactic boards will replace the data; the method stays the same."),
    ("<b>Fragen:</b> Stimmen die vorgeschlagenen Namen? Fehlt eine Klasse? Sollen wir A (nur Tafeln) oder B (mit Umschaltmomenten) nehmen?",
     "<b>Questions:</b> Are the proposed names right? Is a class missing? Should we use A (boards only) or B (with transition moments)?"),
    ("Kann es Taktiktafeln mit Spielstand und Restzeit geben (für DRÜCKEN / SICHERN)?",
     "Can there be tactic boards with a score and time left (for PUSH / SECURE)?"),
    (" · Klasse ", " · class "),
    ("Noch keine Urteile:", "No judgements yet:"), (" ausführen.", "."),
    # two expert reasons the LLM wrote in German
    ("sind nur 0.4m voneinander entfernt, was zu taktischer Verstopfung führt und die Optionen begrenzt, "
     "während der Ball in Blaus Halbfeld liegt und von Blue kontrolliert wird.",
     "are only 0.4 m apart, which causes tactical congestion and limits the options, while the ball is in blue's half "
     "and controlled by blue."),
]
# single words: class names, game state (after the phrases above)
WORDS = [("unter Bedrohung", "under threat"), ("Gegenangriff", "counterattack"), ("Verteidigung", "defence"),
         ("Spielaufbau", "build-up"), ("Zusammenballung", "bunching"), ("Angriff", "attack"),
         ("Spiel läuft", "match running"), ("Schlussphase", "end phase"), ("Unentschieden", "draw"),
         ("Führung", "ahead"), ("Rückstand", "behind"), ("DRÜCKEN", "PUSH"), ("SICHERN", "SECURE"),
         ("Taktiktafeln", "tactic boards"), ("Umschaltmomente", "transition moments"),
         ("Taktiktafel", "tactic board"), ("Umschaltmoment", "transition moment")]


def to_english(src, dst, blocks=()):
    page = open(src, encoding="utf-8").read()
    for de, en in blocks:  # whole blocks first (built in both languages)
        page = page.replace(de, en)
    for de, en in sorted(PHRASES, key=lambda p: -len(p[0])):
        page = page.replace(de, en)
    page = re.sub(r"(\d+) von (\d+)", r"\1 of \2", page)
    page = re.sub(r"Blue_(\d) und blue_(\d)", r"Blue_\1 and blue_\2", page)
    for de, en in WORDS:
        page = re.sub(rf"(?<![\w-]){re.escape(de)}(?![\w-])", en, page)
    with open(dst, "w", encoding="utf-8") as f:
        f.write(page)
    return page
