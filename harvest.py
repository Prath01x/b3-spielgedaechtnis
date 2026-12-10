"""Harvest good AI decisions from match logs as candidate few-shot samples (prototype).

For every AI decision: what happened in the next WINDOW seconds (world log)?
  good = no goal against  AND  (goal for  OR  ball at least PROGRESS m closer to the red goal
                                OR  tactical score up by at least SCORE)
plus automatic checks: valid JSON, all 3 robots, Move targets inside the field, blue_1 is the goalie
(deepest blue robot, as in the memory library). Matches with time gaps (laptop sleep) are skipped.
Then the team's lint_samples() reports the balance of the harvested set.

  python3 harvest.py            all 3vs3 matches in the logs
"""

import argparse
import glob
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from game_memory import BLUE, KEYS, REPO, fmt, positions  # noqa: E402

LOGS = os.path.join(REPO, "logs")


def snapshot(raw):
    return raw if isinstance(raw, dict) else json.loads(str(raw).replace("'", '"'))


def check(answer, pos):
    """Automatic rule check of one AI answer. Returns a problem or None."""
    a = answer.get("assignments", answer) if isinstance(answer, dict) else None
    if not isinstance(a, dict) or sorted(k for k in a if k in BLUE) != BLUE:
        return "not all 3 robots"
    for bot in BLUE:
        c = a[bot]
        if not isinstance(c, dict) or str(c.get("action", "")).lower() not in ("move", "kick"):
            return f"{bot}: unknown action"
        if str(c.get("action")).lower() == "move":
            if not (-4.5 <= float(c.get("x", 99)) <= 4.5 and -3.0 <= float(c.get("y", 99)) <= 3.0):
                return f"{bot}: target outside field"
    if min(BLUE, key=lambda b: pos[b][0]) != "blue_1":
        return "blue_1 is not the deepest robot (goalie role)"
    return None


def harvest(run, window, progress, score_gain):
    world = [json.loads(l) for l in open(os.path.join(LOGS, f"world_trace_{run}.jsonl"), encoding="utf-8")]
    times = [w["t_wall"] for w in world]
    if any(b - a > 5 for a, b in zip(times, times[1:])):
        return None  # laptop slept or simulation froze: not a fair match
    stats, good = {"decisions": 0, "skipped": 0, "rule": 0, "bad": 0, "good": 0}, []
    j = 0
    for line in open(os.path.join(LOGS, f"llm_trace_{run}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        stats["decisions"] += 1
        pos = positions(snapshot(r.get("world_snapshot") or {}))
        while j < len(world) and world[j]["t_wall"] < r["t"]:
            j += 1
        later = [w for w in world[j:] if w["t_wall"] <= r["t"] + window]
        if not pos or r.get("parse_code") != 0 or len(later) < window * 5 \
                or later[0]["match_state"].get("status") != "playing":
            stats["skipped"] += 1
            continue
        try:
            answer = json.loads(r["raw_response"])
        except ValueError:
            stats["skipped"] += 1
            continue
        problem = check(answer, pos)
        if problem:
            stats["rule"] += 1
            continue
        s0, s1 = later[0]["match_state"], later[-1]["match_state"]
        goal_for = s1.get("blue", 0) > s0.get("blue", 0)
        goal_against = s1.get("red", 0) > s0.get("red", 0)
        ball = (later[-1]["entities"]["soccer_ball"]["x"] - later[0]["entities"]["soccer_ball"]["x"])
        ts = (later[-1]["tactical_score"].get("current_numerical_score", 0)
              - later[0]["tactical_score"].get("current_numerical_score", 0))
        if not goal_against and (goal_for or ball >= progress or ts >= score_gain):
            stats["good"] += 1
            good.append({"run": run, "t": r["t"], "input": pos, "output": answer.get("assignments", answer),
                         "ball_progress_m": round(ball, 2), "score_delta": round(ts, 2), "goal_for": goal_for})
        else:
            stats["bad"] += 1
    return stats, good


def as_samples_text(cands):
    return "".join(f"--- EXAMPLE {i}: HARVESTED ---\nINPUT: {fmt(c['input'])}\nOUTPUT: "
                   f"{json.dumps({'assignments': c['output']})}\n" for i, c in enumerate(cands, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=5.0, help="seconds after the decision")
    ap.add_argument("--progress", type=float, default=1.0, help="ball metres toward the red goal")
    ap.add_argument("--score", type=float, default=1.0, help="tactical score gain")
    args = ap.parse_args()
    runs = sorted(os.path.basename(p)[len("llm_trace_"):-len(".jsonl")]
                  for p in glob.glob(os.path.join(LOGS, "llm_trace_3vs3_*.jsonl")))
    memory_runs = {os.path.basename(p)[len("memory_trace_"):-len(".jsonl")]
                   for p in glob.glob(os.path.join(HERE, "results", "memory_trace_*.jsonl"))}
    total, all_good = {}, []
    print(f"window {args.window} s | good = no goal against and (goal or ball +{args.progress} m or score +{args.score})\n")
    for run in runs:
        res = harvest(run, args.window, args.progress, args.score)
        kind = "with memory" if run in memory_runs else "normal"
        if res is None:
            print(f"{run}  ({kind}): SKIPPED, time gaps (laptop sleep)")
            continue
        stats, good = res
        print(f"{run}  ({kind}): {stats}")
        for k, v in stats.items():
            total[k] = total.get(k, 0) + v
        all_good += good
    print(f"\nTOTAL: {total}")
    out = os.path.join(HERE, "results", "harvest_candidates.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for c in all_good:
            f.write(json.dumps(c) + "\n")
    print(f"written {len(all_good)} candidates to {out}")
    violations = None
    try:
        sys.path.insert(0, os.path.join(REPO, "tools"))
        from s1_variants import lint_samples
        report, violations = lint_samples(as_samples_text(all_good), "harvested")
        print(f"\nteam lint_samples on the harvested set: kicks {report['kickers']}, goalie kicks "
              f"{report['goalie_kicks']}, ball y +/- {report['ball_y_pos']}/{report['ball_y_neg']}")
        print("problems:", violations or "none")
    except Exception as e:  # lint is a bonus, never block the harvest
        print("lint_samples not available:", e)
    with open(os.path.join(HERE, "results", "harvest_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"criteria": vars(args), "total": total, "lint_problems": violations}, f, indent=1)


if __name__ == "__main__":
    main()
