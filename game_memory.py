"""B3 game memory: find the test cases most similar to a 3vs3 situation.

No tactical rules: a situation is a vector of positions, similarity is distance.
Standard library only, CPU only.

  python3 game_memory.py                 situations from the newest 3vs3 match log
  python3 game_memory.py --stability     how often the result changes under noise
"""

import argparse
import glob
import itertools
import json
import math
import os
import random
import re
import time

REPO = os.environ.get("R2K_SRC", "/root/R2K-HSL/core/src")
BLUE = ["blue_1", "blue_2", "blue_3"]
RED = ["red_1", "red_2", "red_3"]
KEYS = ["soccer_ball"] + BLUE + RED


def positions(entities):
    if any(k not in entities for k in KEYS):
        return None
    return {k: (entities[k]["x"], entities[k]["y"]) for k in KEYS}


def section(text, name):
    match = re.search(rf"^## {name}[^\n]*\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return match.group(1).strip() if match else ""


def load_cases():
    """The hand-made 3vs3 test cases: start positions + Expert + Oracle + commands."""
    cases = []
    for folder in sorted(glob.glob(os.path.join(REPO, "scenario", "3vs3_*", ""))):
        files = [os.path.join(folder, f) for f in ("scenario.json", "analysis.md")]
        if not all(os.path.isfile(f) for f in files):
            continue
        with open(files[0], encoding="utf-8") as f:
            pos = positions(json.load(f).get("entities", {}))
        with open(files[1], encoding="utf-8") as f:
            text = f.read()
        commands = section(text, "Output to bridge").replace("```", "").strip()
        if pos and commands:
            cases.append({"id": os.path.basename(folder.rstrip("/")), "pos": pos,
                          "oracle": section(text, "Oracle").split("```")[0].strip(),
                          "commands": commands.splitlines()})
    return cases


def goalie_consistent(case):
    """In the team blue_1 is always the goalie. A case fits only if blue_1 is also its deepest blue robot.
    (pressing_trap and fast_counter put blue_1 in midfield; as samples they pull our goalie out of the goal.)"""
    return min(BLUE, key=lambda b: case["pos"][b][0]) == "blue_1"


def mirror(pos):
    return {k: (x, -y) for k, (x, y) in pos.items()}


def distance(a, b):
    """Mean distance per object. Red robots are interchangeable, the field is symmetric."""
    best = (math.inf, False)
    for mirrored in (False, True):
        c = mirror(b) if mirrored else b
        fixed = sum(math.dist(a[k], c[k]) for k in ["soccer_ball"] + BLUE)
        red = min(sum(math.dist(a[r], c[p]) for r, p in zip(RED, perm))
                  for perm in itertools.permutations(RED))
        best = min(best, ((fixed + red) / len(KEYS), mirrored))
    return best


def retrieve(pos, cases, k=3):
    ranked = sorted(((*distance(pos, c["pos"]), c) for c in cases), key=lambda r: r[0])
    return ranked[:k]


def mirrored_command(line):
    return re.sub(r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)",
                  lambda m: f"({m.group(1)}, {-float(m.group(2)) + 0.0:.1f})", line)


def fmt(pos):
    return json.dumps({k: {"x": round(x, 1), "y": round(y, 1)} for k, (x, y) in pos.items()})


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


def split_samples(text):
    """(text before the first example, {number: example}) of a samples file."""
    parts = re.split(r"(?=--- EXAMPLE \d+)", text)
    intro = parts.pop(0) if not parts[0].startswith("--- EXAMPLE") else ""
    return intro, {int(re.match(r"--- EXAMPLE (\d+)", p).group(1)): p for p in parts}


def samples_text(intro, samples):
    return intro + "".join(p.rstrip() + "\n\n" for p in samples)


DEMO_LOG = "llm_trace_3vs3_attack_center_strat_aggro_20261112_164104.jsonl"  # the match shown in the demo


def log_situations(name=None):
    """Situations the AI saw in a match log (default: the demo match of 12.11.; 'newest' = latest 3vs3 log)."""
    name = name or os.environ.get("B3_LOG", DEMO_LOG)
    if name == "newest":
        logs = sorted(glob.glob(os.path.join(REPO, "logs", "llm_trace_3vs3_*.jsonl")), key=os.path.getmtime)
        if not logs:
            return None, []
        name = os.path.basename(logs[-1])
    with open(os.path.join(REPO, "logs", name), encoding="utf-8") as f:
        snaps = [positions(json.loads(line).get("world_snapshot") or {}) for line in f]
    return name, [s for s in snaps if s]


def show(pos, cases, title):
    start = time.perf_counter()
    top = retrieve(pos, cases)
    ms = (time.perf_counter() - start) * 1000
    print(f"\n=== {title}\nSituation: {fmt(pos)}\nSearch time: {ms:.1f} ms, no GPU, no 3B call")
    for rank, (dist, mirrored, case) in enumerate(top, 1):
        note = " (mirrored)" if mirrored else ""
        print(f"\n  {rank}. {case['id']}{note}   mean distance {dist:.2f} m")
        print(f"     Oracle: {case['oracle'][:170]}")
        for line in case["commands"]:
            print(f"     {mirrored_command(line) if mirrored else line}")


def stability(cases, draws=200):
    random.seed(1)
    path = os.path.join(REPO, "tests/synthetic_worldstates/corpus_overnight.jsonl")
    with open(path, encoding="utf-8") as f:
        tests = [p for p in (positions(json.loads(line).get("entities", {})) for line in f) if p]
    print(f"\nStability on {len(tests)} situations, {draws} noisy copies each")
    for sigma in (0.1, 0.2, 0.3):
        top1 = in_top3 = total = 0
        for pos in tests:
            base = retrieve(pos, cases, 1)[0][2]["id"]
            for _ in range(draws):
                noisy = {k: (x + random.gauss(0, sigma), y + random.gauss(0, sigma)) for k, (x, y) in pos.items()}
                ids = [c["id"] for _, _, c in retrieve(noisy, cases)]
                top1 += ids[0] != base
                in_top3 += base in ids
                total += 1
        print(f"  noise {sigma} m: best case changes {100 * top1 / total:.1f}%, still in top 3 {100 * in_top3 / total:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stability", action="store_true")
    parser.add_argument("--draws", type=int, default=20)
    args = parser.parse_args()
    cases = load_cases()
    print(f"Memory: {len(cases)} test cases (3vs3)")
    if args.stability:
        stability(cases, args.draws)
    else:
        name, snaps = log_situations()
        print(f"Log: {name}, {len(snaps)} AI decisions")
        for i, pos in enumerate(snaps, 1):
            show(pos, cases, f"Decision {i}")
