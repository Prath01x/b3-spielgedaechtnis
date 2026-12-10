"""Step 3 of the classification card: the "football expert" (prof, 26.11.: "einen Fußballexperten bauen").

For every situation of the ground truth (tactic boards + Umschaltmomente) an LLM reads
  - the Expert analysis of the situation (facts written by the scenario author),
  - the positions (ground truth),
  - Layer 1 of the soccer-knowledge power file (ros2k_knowledge/8_C3_SOCCER_KNOWLEDGE.md, §1.1-1.4)
and picks ONE situation class from the prof's list. The output is fixed by a JSON schema (enum),
temperature 0. Results are cached in results/expert_labels.json (key = id + prompt hash), so
cluster_boards.py can compare the expert classes with the position clusters without calling the LLM.

  python3 football_expert.py [--model qwen3:14b] [--only ID ...] [--force]

The match model qwen2.5:3b stays untouched; this runs offline, before a match.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from game_memory import BLUE, RED, REPO  # noqa: E402

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
KNOWLEDGE = os.path.join(REPO, "ros2k_knowledge", "8_C3_SOCCER_KNOWLEDGE.md")
OUT = os.path.join(HERE, "results", "expert_labels.json")

# The classes on the Trello card (agreed with the prof, 26.11.), seen from the blue team.
CLASSES = {
    "ANGRIFF": "Blue attacks in front of the penalty area: the ball is in RED's half near the RED goal and blue "
               "has it or fights for it there (\"Angriff vor dem Strafraum\").",
    "GEGENANGRIFF": "Counterattack: blue has just won the ball and red is still out of position, so there is "
                    "open space towards the RED goal for a fast attack (\"Gegenangriff\").",
    "VERTEIDIGUNG": "Red attacks, blue defends: red has the ball (or reaches it first) in midfield or in BLUE's "
                    "half and moves towards the BLUE goal; blue players stand between ball and own goal "
                    "(\"umgekehrt: Rot greift an\"). A ball deep in RED's half is never VERTEIDIGUNG.",
    "SPIELAUFBAU": "Blue builds up play: blue has the ball in its own half or midfield, a free "
                   "teammate is available for a pass (\"Spiel im Aufbau, freier Passpunkt\").",
    "ZUSAMMENBALLUNG": "Bunching: several robots of BOTH teams are close together around the ball, "
                       "the ball is contested (\"alle zusammengeballt\").",
    "UNTER_BEDROHUNG": "Under threat: red is dangerously close to the BLUE goal, blue is outnumbered, "
                       "out of position or the goalie is away from the goal (\"Rot steht bedrohlich nahe\").",
}
SCHEMA = {"type": "object", "properties": {
    "klasse": {"type": "string", "enum": list(CLASSES)},
    "prinzipien": {"type": "array", "items": {"type": "string"}},
    "begruendung": {"type": "string"}}, "required": ["klasse", "prinzipien", "begruendung"]}


def knowledge_layer1():
    text = open(KNOWLEDGE, encoding="utf-8").read()
    start = text.index("## 1. Layer 1")
    end = text.index("### 1.5")
    return text[start:end].strip()


def system_prompt():
    classes = "\n".join(f"- {k}: {v}" for k, v in CLASSES.items())
    return (
        "You are a football (soccer) expert for 3 vs 3 robot soccer. Blue is our team; blue_1 is the goalie.\n"
        "Field: x from -4.5 (BLUE goal) to +4.5 (RED goal), y from -3 to +3.\n\n"
        "Use this soccer knowledge:\n\n" + knowledge_layer1() + "\n\n"
        "Task: put the given game situation into exactly ONE of these situation classes:\n" + classes + "\n\n"
        "Decide from the facts (ball position, who is closer to the ball, where the robots stand), not from "
        "the scenario name. Answer as JSON: klasse, prinzipien (the IDs of the 1-3 principles above that "
        "matter most, e.g. P-D1), begruendung (one short sentence)."
    )


def situation_text(it):
    p = it["pos"]
    pos = ", ".join(f"{k} ({p[k][0]:.1f}, {p[k][1]:.1f})" for k in BLUE + RED + ["soccer_ball"])
    return f"Positions: {pos}\n\nExpert analysis:\n{it['expert']}"


def ask(model, system, user):
    body = {"model": model, "system": system, "prompt": user, "stream": False, "format": SCHEMA, "think": False,
            "keep_alive": "30m", "options": {"temperature": 0, "seed": 1, "num_ctx": 8192, "num_predict": 300}}
    req = urllib.request.Request(f"{OLLAMA}/api/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(json.loads(r.read())["response"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--only", nargs="*", help="only these ids")
    ap.add_argument("--force", action="store_true", help="ignore the cache")
    args = ap.parse_args()
    from cluster_boards import load_ground_truth
    items = load_ground_truth()
    if args.only:
        items = [it for it in items if it["id"] in args.only or it["short"] in args.only]
    system = system_prompt()
    cache = json.load(open(OUT, encoding="utf-8")) if os.path.isfile(OUT) else {}
    for n, it in enumerate(items, 1):
        user = situation_text(it)
        key = hashlib.sha1((args.model + system + user).encode()).hexdigest()[:12]
        if not args.force and cache.get(it["id"], {}).get("key") == key:
            continue
        t = time.time()
        ans = ask(args.model, system, user)
        cache[it["id"]] = {"key": key, "model": args.model, "short": it["short"], "source": it["source"],
                           "klasse": ans["klasse"], "prinzipien": ans.get("prinzipien", []),
                           "begruendung": ans.get("begruendung", ""), "seconds": round(time.time() - t, 1)}
        print(f"[{n}/{len(items)}] {it['short']:<22} {ans['klasse']:<16} {time.time() - t:5.1f}s  {ans.get('begruendung', '')[:90]}",
              flush=True)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
