"""Is the 3B repeatable? Same prompt several times, and compared with the logged match answer."""

from demo import BASE_EXAMPLES, ask, examples, match_records, short, system_prompt, to_sample, todays_prompt
from game_memory import load_cases, log_situations, retrieve

cases = load_cases()
name, snaps = log_situations()
records = match_records(name)
ex = examples()
base = [ex[i] for i in sorted(ex) if i in BASE_EXAMPLES]
for n in (2, 3, 4, 5):
    pos = snaps[n - 1]
    dist, mirrored, best = retrieve(pos, cases)[0]
    print(f"\nDecision {n}")
    print("  logged match    | " + " | ".join(short({"response": records[n - 1]["raw_response"]}, pos)))
    for title, prompt in (("today's prompt", todays_prompt()), ("with memory", system_prompt(base + [to_sample(best, mirrored)]))):
        for run in range(3):
            print(f"  {title:14s} {run + 1} | " + " | ".join(short(ask(prompt, pos), pos)))
