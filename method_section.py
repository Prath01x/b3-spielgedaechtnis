"""'Method' section of cluster_view.html: how the math works, with a worked example from the real data.

method_html(lang, models, expert, features, example) -> HTML block (lang "de" or "en").
All example numbers are computed here from the same data as the page, so text and numbers always match.
"""

import html
import math

import numpy as np

CALC = {  # feature -> (calculation, meaning) per language
    "ball_x": (("x des Balls", "x of the ball"),
               ("negativ = Ball in unserer Hälfte, positiv = in der roten", "negative = ball in our half, positive = in red's half")),
    "ball_abs_y": (("|y| des Balls", "|y| of the ball"),
                   ("0 = Mitte, 3 = Flügel", "0 = centre, 3 = wing")),
    "blue_height": (("(x<sub>blue_2</sub> + x<sub>blue_3</sub>) / 2", "(x<sub>blue_2</sub> + x<sub>blue_3</sub>) / 2"),
                    ("wie weit vorne Blau steht (ohne Torwart)", "how far forward blue stands (without goalie)")),
    "red_height": (("(x<sub>red_1</sub> + x<sub>red_2</sub> + x<sub>red_3</sub>) / 3", "(x<sub>red_1</sub> + x<sub>red_2</sub> + x<sub>red_3</sub>) / 3"),
                   ("hoch = Rot steht tief in der eigenen Hälfte", "high = red stands deep in its own half")),
    "blue_to_ball": (("min Abstand(Blauer, Ball)", "min distance(blue robot, ball)"),
                     ("klein = ein Blauer ist am Ball", "small = a blue robot is at the ball")),
    "red_to_ball": (("min Abstand(Roter, Ball)", "min distance(red robot, ball)"),
                    ("klein = ein Roter ist am Ball", "small = a red robot is at the ball")),
    "ball_control": (("red_to_ball − blue_to_ball", "red_to_ball − blue_to_ball"),
                     ("positiv = Blau näher am Ball, negativ = Rot näher", "positive = blue closer to the ball, negative = red closer")),
    "reds_goal_side": (("Anzahl Rote mit x < x<sub>Ball</sub>", "number of reds with x < x<sub>ball</sub>"),
                       ("Rote zwischen Ball und unserem Tor (0–3)", "reds between the ball and our goal (0–3)")),
    "crowding": (("Mittelwert der Abstände aller 6 Roboter zum Ball", "average distance of all 6 robots to the ball"),
                 ("klein = alle zusammengeballt, groß = verteilt", "small = everyone bunched up, large = spread out")),
    "blue_spread": (("Abstand(blue_2, blue_3)", "distance(blue_2, blue_3)"),
                    ("klein = die zwei Feldspieler stehen sich im Weg", "small = the two field players are in each other's way")),
    "goalie_out": (("Abstand(blue_1, Tor (−4,5 | 0))", "distance(blue_1, goal (−4.5 | 0))"),
                   ("groß = Torwart hat das Tor verlassen", "large = goalie has left the goal")),
}

T = {
    "title": ("Methode · so wird gerechnet", "Method · how the math works"),
    "intro": ("Alle Zahlen in diesem Abschnitt stammen aus denselben Daten wie oben. Beispiel durchgehend: ",
              "All numbers in this section come from the same data as above. Running example: "),
    "s1": ("1 · Elf Merkmale pro Situation", "1 · Eleven features per situation"),
    "s1t": ("Aus den Positionen der 6 Roboter und des Balls werden 11 Zahlen berechnet. Feld: x von −4,5 (unser Tor) bis +4,5 (rotes Tor), "
            "y von −3 bis +3. Nur diese 11 Zahlen sieht die Clusteranalyse, keine Namen und keine Texte.",
            "From the positions of the 6 robots and the ball, 11 numbers are computed. Field: x from −4.5 (our goal) to +4.5 (red goal), "
            "y from −3 to +3. The cluster analysis only sees these 11 numbers, no names and no texts."),
    "th1": ("<th>Merkmal</th><th>Berechnung</th><th>Bedeutung</th><th>{ex}</th>",
            "<th>Feature</th><th>Calculation</th><th>Meaning</th><th>{ex}</th>"),
    "s2": ("2 · Standardisieren", "2 · Standardise"),
    "s2t": ("Die Merkmale haben verschiedene Einheiten (Meter, Anzahl). Damit kein Merkmal nur wegen seiner Größe dominiert, wird jedes "
            "in „Standardabweichungen vom Mittelwert“ umgerechnet:",
            "The features have different units (metres, counts). So that no feature dominates just because of its size, each one is "
            "converted to “standard deviations from the average”:"),
    "s2w": ("μ = Mittelwert, σ = Standardabweichung über alle {n} Situationen (Cluster B).",
            "μ = average, σ = standard deviation over all {n} situations (clusters B)."),
    "th2": ("<th>Merkmal</th><th>Wert x</th><th>μ</th><th>σ</th><th>z</th>", "<th>Feature</th><th>Value x</th><th>μ</th><th>σ</th><th>z</th>"),
    "s3": ("3 · Abstand zwischen zwei Situationen", "3 · Distance between two situations"),
    "s3t": ("Ähnlichkeit = euklidischer Abstand der z-Werte, wie mit dem Lineal, nur in 11 Dimensionen statt 2:",
            "Similarity = Euclidean distance of the z-values, like a ruler, just in 11 dimensions instead of 2:"),
    "s3e": ("Im Beispiel: der ähnlichste Nachbar von <b>{ex}</b> ist <b>{nn}</b> (d = {dnn}), der unähnlichste ist <b>{far}</b> (d = {dfar}).",
            "In the example: the most similar neighbour of <b>{ex}</b> is <b>{nn}</b> (d = {dnn}), the least similar is <b>{far}</b> (d = {dfar})."),
    "s4": ("4 · Gruppen bilden: Ward-Verfahren", "4 · Building the groups: Ward's method"),
    "s4t": ("Start: jede Situation ist eine eigene Gruppe. In jedem Schritt werden die zwei Gruppen A und B verschmolzen, deren Vereinigung "
            "die Streuung innerhalb der Gruppen am wenigsten erhöht. Streuung = Summe der quadrierten Abstände zum Gruppenmittelpunkt. Zuwachs:",
            "Start: every situation is its own group. In each step, the two groups A and B are merged whose union increases the spread "
            "inside the groups the least. Spread = sum of squared distances to the group centre. Increase:"),
    "s4n": ("n = Anzahl Situationen in der Gruppe, c = Mittelpunkt der Gruppe. Kleine, nahe Gruppen werden zuerst verschmolzen. "
            "Das wiederholt sich, bis nur eine Gruppe übrig ist; das ergibt den Baum (Dendrogramm oben, Höhe = Unähnlichkeit beim Verschmelzen). "
            "Dann wird der Baum bei k Gruppen abgeschnitten.",
            "n = number of situations in the group, c = centre of the group. Small, close groups are merged first. "
            "This repeats until only one group is left; that gives the tree (dendrogram above, height = dissimilarity at the merge). "
            "Then the tree is cut at k groups."),
    "s4x": ("Mini-Beispiel mit nur einem Merkmal, 5 Situationen mit den Werten 1, 2, 10, 11, 12:",
            "Mini example with only one feature, 5 situations with the values 1, 2, 10, 11, 12:"),
    "steps": (["Start: {1} {2} {10} {11} {12}", "Schritt 1: {1,2} (Δ = 0,5, nächstes Paar)", "Schritt 2: {10,11} (Δ = 0,5)",
               "Schritt 3: {10,11,12} (Δ = 1,5)", "Schritt 4: {1,2,10,11,12} (Δ = 108,3, sehr teuer, die Gruppen sind weit auseinander)",
               "Schnitt bei k = 2 → {1,2} und {10,11,12}"],
              ["Start: {1} {2} {10} {11} {12}", "Step 1: {1,2} (Δ = 0.5, closest pair)", "Step 2: {10,11} (Δ = 0.5)",
               "Step 3: {10,11,12} (Δ = 1.5)", "Step 4: {1,2,10,11,12} (Δ = 108.3, very expensive, the groups are far apart)",
               "Cut at k = 2 → {1,2} and {10,11,12}"]),
    "s5": ("5 · Wie viele Gruppen? Silhouetten-Koeffizient", "5 · How many groups? Silhouette coefficient"),
    "s5t": ("Für jede Situation i: a = mittlerer Abstand zu den anderen in der eigenen Gruppe (soll klein sein), b = mittlerer Abstand zur "
            "nächstgelegenen anderen Gruppe (soll groß sein).",
            "For each situation i: a = average distance to the others in its own group (should be small), b = average distance to the "
            "nearest other group (should be large)."),
    "s5r": ("Wertebereich −1 … 1. Über 0,5 = klare Gruppen, 0,25–0,5 = Gruppen erkennbar, überlappend, unter 0,25 = kaum Struktur. "
            "Der Wert der ganzen Einteilung ist der Mittelwert über alle Situationen. Für k = 2 … 8 wird er berechnet und das beste k genommen.",
            "Range −1 … 1. Above 0.5 = clear groups, 0.25–0.5 = groups visible but overlapping, below 0.25 = hardly any structure. "
            "The value of the whole grouping is the average over all situations. It is computed for k = 2 … 8 and the best k is taken."),
    "th5": ("<th>a</th><th>b</th><th>s</th><th>Bedeutung</th>", "<th>a</th><th>b</th><th>s</th><th>Meaning</th>"),
    "toy": ([("1,0", "3,0", "0,67", "klar in der richtigen Gruppe"), ("2,0", "2,5", "0,20", "liegt an der Grenze"),
             ("3,0", "2,0", "−0,33", "passt besser in die andere Gruppe")],
            [("1.0", "3.0", "0.67", "clearly in the right group"), ("2.0", "2.5", "0.20", "sits near the border"),
             ("3.0", "2.0", "−0.33", "fits better in the other group")]),
    "s5e": ("Im Beispiel (Cluster B, Klasse B{c}): <b>{ex}</b> hat a = {a}, b = {b} → s = ({b} − {a}) / {m} = <b>{s}</b>.",
            "In the example (clusters B, class B{c}): <b>{ex}</b> has a = {a}, b = {b} → s = ({b} − {a}) / {m} = <b>{s}</b>."),
    "s5k": ("Ergebnis: B (Tafeln + Umschaltmomente) bestes k = {kb} mit {sb}; A (nur Tafeln) bestes k = {ka} mit {sa}.",
            "Result: B (boards + transition moments) best k = {kb} with {sb}; A (boards only) best k = {ka} with {sa}."),
    "s6": ("6 · Vergleich mit dem Fußballexperten", "6 · Comparison with the football expert"),
    "s6t": ("<b>Namensvorschlag</b>: pro Cluster die häufigste Experten-Klasse (Mehrheit). "
            "<b>Adjusted Rand Index (ARI)</b>: zählt alle Paare von Situationen und prüft, ob Cluster und Experte sie gleich behandeln "
            "(beide „gleiche Gruppe“ oder beide „verschiedene Gruppen“). Der Anteil wird so korrigiert, dass Zufall 0 ergibt: "
            "1 = identische Einteilung, 0 = wie Zufall. "
            "<b>k-NN-Test</b>: für jede Situation die 3 ähnlichsten anderen (Abstand aus Schritt 3) suchen und deren häufigste Experten-Klasse "
            "als Vorhersage nehmen (die Situation selbst bleibt draußen, leave-one-out). Vergleich mit „immer die häufigste Klasse raten“.",
            "<b>Name proposal</b>: per cluster the most common expert class (majority). "
            "<b>Adjusted Rand index (ARI)</b>: looks at all pairs of situations and checks whether clusters and expert treat them the same "
            "(both “same group” or both “different groups”). The share is corrected so that chance gives 0: "
            "1 = identical grouping, 0 = like chance. "
            "<b>k-NN test</b>: for each situation, find the 3 most similar others (distance from step 3) and take their most common expert "
            "class as the prediction (the situation itself is left out, leave-one-out). Compared with “always guess the most common class”."),
    "s7": ("7 · Detektion im Spiel", "7 · Detection in a match"),
    "s7t": ("Für jede KI-Entscheidung: Positionen → 11 Merkmale → mit μ und σ aus Schritt 2 standardisieren → die Klasse mit dem "
            "nächsten Mittelpunkt:",
            "For each AI decision: positions → 11 features → standardise with μ and σ from step 2 → the class with the "
            "nearest centre:"),
    "s7g": ("Dazu der Spielstand aus <code>match_state</code> und die Restzeit (Spiellänge − verstrichene Zeit): Rückstand und ≤ 120 s → DRÜCKEN, "
            "Führung und ≤ 120 s → SICHERN, sonst NORMAL. Äquivalenzklasse = Klasse × Spielweise.",
            "Plus the score from <code>match_state</code> and the time left (match length − elapsed time): behind and ≤ 120 s → PUSH, "
            "ahead and ≤ 120 s → SECURE, otherwise NORMAL. Equivalence class = class × play style."),
}


def frac(top, bottom):
    return f'<span class="f"><span>{top}</span><span>{bottom}</span></span>'


def num(v, lang, d=2):
    s = f"{v:.{d}f}".replace("-", "−")
    return s.replace(".", ",") if lang == "de" else s


def method_html(lang, models, expert, features, example):
    L = 0 if lang == "de" else 1
    t = lambda k: T[k][L]
    B, A = models["all"], models["boards"]
    items = B["items"]
    i = next(n for n, it in enumerate(items) if it["short"] == example)
    Z = (B["F"] - B["mean"]) / B["std"]
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    names = [k for k, _ in features]

    rows1 = "".join(f"<tr><td><code>{k}</code></td><td>{CALC[k][0][L]}</td><td>{CALC[k][1][L]}</td><td>{num(B['F'][i, j], lang)}</td></tr>"
                    for j, k in enumerate(names))
    rows2 = "".join(f"<tr><td><code>{k}</code></td><td>{num(B['F'][i, j], lang)}</td><td>{num(B['mean'][j], lang)}</td>"
                    f"<td>{num(B['std'][j], lang)}</td><td><b>{num(Z[i, j], lang)}</b></td></tr>" for j, k in enumerate(names))
    d = D[i].copy()
    d[i] = np.inf
    nn = int(np.argmin(d))
    d[i] = -np.inf
    far = int(np.argmax(d))

    lab = B["labels"]
    own = [D[i, j] for j in range(len(items)) if lab[j] == lab[i] and j != i]
    a = float(np.mean(own)) if own else 0.0
    b = min(float(np.mean([D[i, j] for j in range(len(items)) if lab[j] == c])) for c in set(lab) if c != lab[i])
    m = max(a, b)
    s = (b - a) / m if m else 0.0
    toy = "".join(f"<tr><td>{x}</td><td>{y}</td><td><b>{z}</b></td><td>{w}</td></tr>" for x, y, z, w in T["toy"][L])
    best = lambda mdl: (mdl["k"], mdl["silhouette"][str(mdl["k"])])
    (kb, sb), (ka, sa) = best(B), best(A)

    return f"""<section id="method"><h2>{t('title')}</h2>
<div class="lead">{t('intro')}<b>{html.escape(example)}</b>.</div>
<h3>{t('s1')}</h3><div class="lead">{t('s1t')}</div>
<div class="tw"><table><tr>{t('th1').format(ex=html.escape(example))}</tr>{rows1}</table></div>
<h3>{t('s2')}</h3><div class="lead">{t('s2t')}</div>
<div class="math">z = {frac('x − μ', 'σ')}</div><div class="sub">{t('s2w').format(n=len(items))}</div>
<div class="tw"><table><tr>{t('th2')}</tr>{rows2}</table></div>
<h3>{t('s3')}</h3><div class="lead">{t('s3t')}</div>
<div class="math">d(i, j) = √( (z<sub>1,i</sub> − z<sub>1,j</sub>)² + (z<sub>2,i</sub> − z<sub>2,j</sub>)² + … + (z<sub>11,i</sub> − z<sub>11,j</sub>)² )</div>
<div class="lead">{t('s3e').format(ex=html.escape(example), nn=html.escape(items[nn]['short']), dnn=num(D[i, nn], lang),
                                     far=html.escape(items[far]['short']), dfar=num(D[i, far], lang))}</div>
<h3>{t('s4')}</h3><div class="lead">{t('s4t')}</div>
<div class="math">Δ(A, B) = {frac('n<sub>A</sub> · n<sub>B</sub>', 'n<sub>A</sub> + n<sub>B</sub>')} · ‖c<sub>A</sub> − c<sub>B</sub>‖²</div>
<div class="lead">{t('s4n')}</div><div class="lead">{t('s4x')}</div>
<ol class="steps-ol">{''.join(f'<li>{html.escape(x)}</li>' for x in T['steps'][L])}</ol>
<h3>{t('s5')}</h3><div class="lead">{t('s5t')}</div>
<div class="math">s(i) = {frac('b − a', 'max(a, b)')}</div>
<div class="tw"><table class="small"><tr>{t('th5')}</tr>{toy}</table></div>
<div class="lead">{t('s5r')}</div>
<div class="lead">{t('s5e').format(c=lab[i], ex=html.escape(example), a=num(a, lang), b=num(b, lang), m=num(m, lang), s=num(s, lang))}</div>
<div class="lead">{t('s5k').format(kb=kb, sb=num(sb, lang, 3), ka=ka, sa=num(sa, lang, 3))}</div>
<h3>{t('s6')}</h3><div class="lead">{t('s6t')}</div>
<h3>{t('s7')}</h3><div class="lead">{t('s7t')}</div>
<div class="math">Klasse = argmin<sub>c</sub> ‖z − c<sub>c</sub>‖</div><div class="lead">{t('s7g')}</div></section>""".replace(
        "Klasse = argmin", "Klasse = argmin" if L == 0 else "class = argmin")
