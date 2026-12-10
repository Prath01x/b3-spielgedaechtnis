"""B3 demo: Retrieve -> Augment -> Generate for one decision of a recorded match.

  python3 demo.py --decision 3                  retrieve + augment (no model needed)
  python3 demo.py --decision 3 --ask            also asks the 3B model with and without memory
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import urllib.request

sys.dont_write_bytecode = True
from game_memory import (BLUE, KEYS, REPO, fmt, load_cases, log_situations, positions, retrieve,  # noqa: F401
                         samples_text, split_samples, to_assignments, to_sample)

URL = os.environ.get("R2K_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL = "qwen2.5:3b"
BASE_EXAMPLES = {1, 2, 3, 6}  # goalie and defence examples that always stay
END = "CRITICAL: Output ONLY valid JSON. Output ONLY the 'assignments' key. End immediately after closing bracket."


# The team's own evaluator: its prompt builder and parser are reused, not copied.
sys.path.insert(0, os.path.join(REPO, "ai_tactics"))
import r2k_evaluator as team  # noqa: E402

ORIGINAL_READ = team._read_fragment


def examples():
    return split_samples(ORIGINAL_READ("samples_3vs3.txt"))[1]


def system_prompt(samples):
    """Let the team's _assemble_prompt() build the prompt, only with other 3vs3 samples."""
    text = samples_text(split_samples(ORIGINAL_READ("samples_3vs3.txt"))[0], samples)
    team._read_fragment = lambda name: text if name == "samples_3vs3.txt" else ORIGINAL_READ(name)
    try:
        return team._assemble_prompt("playing", "3vs3", 3)
    finally:
        team._read_fragment = ORIGINAL_READ


def todays_prompt():
    """Exactly the prompt of a normal match today."""
    return team._assemble_prompt("playing", "3vs3", 3)


def prompt_hash(prompt):
    return hashlib.sha1(prompt.encode()).hexdigest()[:16]


def match_records(name):
    with open(os.path.join(REPO, "logs", name), encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if positions(r.get("world_snapshot") or {})]


def ask(system, pos):
    body = {"model": MODEL, "system": system, "prompt": f"{fmt(pos)}\n\n{END}", "stream": False,
            "keep_alive": "1h", "options": {"temperature": 0.0, "num_predict": 150, "num_ctx": 4096,
                                             "stop": ["<|im_end|>", "<|endoftext|>"]}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


def short(reply, pos):
    """One readable line per robot."""
    try:
        data = team.fast_parse(reply["response"])[0]["assignments"]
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
    without = todays_prompt()
    record = match_records(name)[args.decision - 1]
    same = prompt_hash(without) == record["sys_prompt_hash"]
    with_mem = system_prompt([all_ex[i] for i in sorted(all_ex) if i in BASE_EXAMPLES] + [sample])
    print("\n[A] AUGMENT: dieses Sample kommt in den Prompt\n")
    print("\n".join("  " + line for line in sample.splitlines()))
    print(f"\n  ohne Gedaechtnis: {len(all_ex)} feste Samples | mit: {len(BASE_EXAMPLES)} feste + 1 abgerufenes")

    print(f"  Prompt ohne Gedaechtnis identisch mit dem echten Match: {'ja' if same else 'NEIN'}")

    if args.ask:
        print("\n[G] GENERATE: Antwort des 3B-Modells")
        print("  im echten Match am 12.11. (aus dem Log)")
        for line in short({"response": record["raw_response"]}, pos):
            print(f"    {line}")
        for title, prompt in (("ohne Gedaechtnis", without), ("mit Gedaechtnis", with_mem)):
            reply = ask(prompt, pos)
            print(f"  {title} ({reply['prompt_eval_count']} Token, {reply['total_duration'] / 1e9:.1f} s)")
            for line in short(reply, pos):
                print(f"    {line}")


if __name__ == "__main__":
    main()
