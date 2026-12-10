"""B3 demo: Retrieve -> Augment -> Generate for one decision of a recorded match.

  python3 demo.py --decision 3                  retrieve + augment (no model needed)
  python3 demo.py --decision 3 --ask            also asks the 3B model with and without memory
"""

import argparse
import json
import math
import os
import re
import urllib.request

from game_memory import BLUE, KEYS, REPO, fmt, load_cases, log_situations, mirror, mirrored_command, retrieve

URL = os.environ.get("R2K_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL = "qwen2.5:3b"
BASE_EXAMPLES = {1, 2, 3, 6}  # goalie and defence examples that always stay
END = "CRITICAL: Output ONLY valid JSON. Output ONLY the 'assignments' key. End immediately after closing bracket."


def fragment(name):
    with open(os.path.join(REPO, "strategy", "fragments", name), encoding="utf-8") as f:
        return f.read().strip()


def examples():
    parts = [p.strip() for p in re.split(r"(?=--- EXAMPLE \d+)", fragment("samples_3vs3.txt")) if p.strip()]
    return {int(re.match(r"--- EXAMPLE (\d+)", p).group(1)): p for p in parts if p.startswith("--- EXAMPLE")}


def to_assignments(case, pos, mirrored):
    """Turn 'Output to bridge' lines into the OUTPUT format of the samples."""
    nearest = min(BLUE, key=lambda b: math.dist(pos[b], pos["soccer_ball"]))
    result = {}
    for line in case["commands"]:
        line = mirrored_command(line) if mirrored else line
        bot = line.split()[0]
        role = "goalie" if bot == "blue_1" else "attacker" if bot == nearest else "defender"
        xy = re.search(r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", line)
        if re.search(r"\bkick\b", line):
            result[bot] = {"role": role, "action": "Kick"}
        elif xy:
            result[bot] = {"role": role, "action": "Move", "x": float(xy.group(1)), "y": float(xy.group(2))}
        elif "hold" in line:
            x, y = pos[bot]
            result[bot] = {"role": role, "action": "Move", "x": round(x, 1), "y": round(y, 1)}
        else:
            raise ValueError(f"unknown command in {case['id']}: {line}")
    if sorted(result) != BLUE:
        raise ValueError(f"incomplete commands in {case['id']}: {result}")
    return {"assignments": result}


def to_sample(case, mirrored):
    pos = mirror(case["pos"]) if mirrored else case["pos"]
    return (f"--- EXAMPLE: RETRIEVED CASE {case['id'].upper()} ---\n"
            f"INPUT: {fmt(pos)}\nOUTPUT: {json.dumps(to_assignments(case, pos, mirrored), indent=2)}")


def system_prompt(samples):
    header = fragment("header.txt").replace("{{EXPLAIN_INSTRUCTION}}", "- Output ONLY the 'assignments' key.")
    return "\n\n".join([header, fragment("rules_core.txt"), fragment("rules_3vs3.txt"), *samples])


def ask(system, pos):
    body = {"model": MODEL, "system": system, "prompt": f"{fmt(pos)}\n\n{END}", "stream": False,
            "keep_alive": "1h", "options": {"temperature": 0.0, "num_predict": 150, "num_ctx": 4096}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


def short(reply, pos):
    """One readable line per robot."""
    try:
        data = json.loads(reply["response"])["assignments"]
    except (ValueError, KeyError, TypeError):
        return ["INVALID JSON: " + reply["response"][:150].replace("\n", " ")]
    lines = []
    for bot in BLUE:
        a = data.get(bot)
        if not isinstance(a, dict):
            lines.append(f"{bot}: no command")
        elif a.get("action") == "Move" and "x" in a and "y" in a:
            way = math.dist(pos[bot], (a["x"], a["y"]))
            lines.append(f"{bot}: Move to ({a['x']}, {a['y']}), {way:.1f} m")
        else:
            target = f" to ({a['target_x']}, {a['target_y']})" if "target_x" in a else ""
            lines.append(f"{bot}: {a.get('action')}{target}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decision", type=int, default=3)
    parser.add_argument("--ask", action="store_true")
    args = parser.parse_args()
    cases = load_cases()
    name, snaps = log_situations()
    if not 1 <= args.decision <= len(snaps):
        parser.error(f"the log has decisions 1 to {len(snaps)}")
    pos = snaps[args.decision - 1]
    print(f"B3 - Spielgedaechtnis | {len(cases)} Testcases | Log: {name} | Entscheidung {args.decision}")
    print("\n[LAGE]")
    for k in KEYS:
        print(f"  {k:12s} ({pos[k][0]:5.1f}, {pos[k][1]:5.1f})")

    top = retrieve(pos, cases)
    print("\n[R] RETRIEVE: aehnlichste Faelle")
    for i, (dist, mirrored, case) in enumerate(top, 1):
        print(f"  {i}. {case['id']:26s} Abstand {dist:.2f} m{' (gespiegelt)' if mirrored else ''}")
    dist, mirrored, best = top[0]
    print(f"  Oracle: {best['oracle']}")

    sample = to_sample(best, mirrored)
    all_ex = examples()
    without = system_prompt([all_ex[i] for i in sorted(all_ex)])
    with_mem = system_prompt([all_ex[i] for i in sorted(all_ex) if i in BASE_EXAMPLES] + [sample])
    print("\n[A] AUGMENT: dieses Sample kommt in den Prompt\n")
    print("\n".join("  " + line for line in sample.splitlines()))
    print(f"\n  ohne Gedaechtnis: {len(all_ex)} feste Samples | mit: {len(BASE_EXAMPLES)} feste + 1 abgerufenes")

    if args.ask:
        print("\n[G] GENERATE: Antwort des 3B-Modells")
        for title, prompt in (("ohne Gedaechtnis", without), ("mit Gedaechtnis", with_mem)):
            reply = ask(prompt, pos)
            print(f"  {title} ({reply['prompt_eval_count']} Token, {reply['total_duration'] / 1e9:.1f} s)")
            for line in short(reply, pos):
                print(f"    {line}")


if __name__ == "__main__":
    main()
