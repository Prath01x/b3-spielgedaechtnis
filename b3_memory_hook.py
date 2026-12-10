"""B3 game memory inside the live r2k_evaluator (switch: R2K_MEMORY=1).

Called once per AI decision with the positions the 3B is about to see. It finds the most
similar hand-made 3vs3 test case and builds the team's normal prompt with
  the base samples (R2K_MEMORY_BASE, default 1,2,3,6) + that case as one extra sample.
Everything else (header, rules, user prompt, parser, bridge) stays the team's code.

Fairness: the scenario the match started from is removed from the memory (leave-one-out),
plus anything in R2K_MEMORY_EXCLUDE (comma separated).
Every decision is logged to b3_demo/results/memory_trace_<R2K_RUN_ID>.jsonl.
"""

import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from game_memory import (KEYS, goalie_consistent, load_cases, retrieve, samples_text,  # noqa: E402
                         split_samples, to_sample)

BASE = [int(x) for x in os.getenv("R2K_MEMORY_BASE", "1,2,3,6").split(",") if x.strip()]
TRACE = os.path.join(HERE, "results", f"memory_trace_{os.getenv('R2K_RUN_ID', 'run')}.jsonl")
_cases = None
_excluded = []


def _load(team):
    global _cases, _excluded
    excluded = {x.strip() for x in os.getenv("R2K_MEMORY_EXCLUDE", "").split(",") if x.strip()}
    try:
        with open(team.SCENARIO_PATH, encoding="utf-8") as f:
            excluded.add(json.load(f).get("scenario_name", ""))
    except (OSError, ValueError):
        pass
    cases = load_cases()
    if os.getenv("R2K_MEMORY_GOALIE_CHECK", "1") == "1":  # 0 = the first, unfiltered memory run
        excluded |= {c["id"] for c in cases if not goalie_consistent(c)}
    _excluded = sorted(x for x in excluded if x)
    _cases = [c for c in cases if c["id"] not in excluded]
    os.makedirs(os.path.dirname(TRACE), exist_ok=True)
    print(f"🧠 [B3 memory] {len(_cases)} test cases, excluded: {_excluded or 'none'}, base samples {BASE}", flush=True)


def prompt(team, sys_prompt, min_ents, status, mode):
    """Return the prompt with memory, or the unchanged static prompt if memory does not apply."""
    if mode != "3vs3" or status != "playing" or any(k not in min_ents for k in KEYS):
        return sys_prompt
    if _cases is None:
        _load(team)
    start = time.perf_counter()
    pos = {k: (min_ents[k]["x"], min_ents[k]["y"]) for k in KEYS}
    dist, mirrored, best = retrieve(pos, _cases, 1)[0]
    original = team._read_fragment
    intro, examples = split_samples(original("samples_3vs3.txt"))
    text = samples_text(intro, [examples[i] for i in BASE if i in examples] + [to_sample(best, mirrored)])
    team._read_fragment = lambda name: text if name == "samples_3vs3.txt" else original(name)
    try:
        new_prompt = team._assemble_prompt(status, mode, 3)
    finally:
        team._read_fragment = original
    ms = (time.perf_counter() - start) * 1000
    with open(TRACE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "case": best["id"], "distance_m": round(dist, 3), "mirrored": mirrored,
                            "memory_ms": round(ms, 2), "sys_prompt_hash": hashlib.sha1(new_prompt.encode()).hexdigest()[:16],
                            "excluded": _excluded, "base": BASE}) + "\n")
    return new_prompt
