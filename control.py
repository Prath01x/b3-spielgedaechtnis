"""Control: is the effect caused by the retrieved case or only by removing samples?"""

from demo import BASE_EXAMPLES, ask, examples, short, system_prompt, to_sample, todays_prompt
from game_memory import load_cases, log_situations, retrieve

cases = load_cases()
_, snaps = log_situations()
ex = examples()
base = [ex[i] for i in sorted(ex) if i in BASE_EXAMPLES]
for n in (2, 3, 4, 5):
    pos = snaps[n - 1]
    ranked = retrieve(pos, cases, len(cases))
    arms = [("8 fixed samples (today)", None),
            ("4 fixed, no case", base),
            ("4 fixed + best case " + ranked[0][2]["id"], base + [to_sample(ranked[0][2], ranked[0][1])]),
            ("4 fixed + LEAST similar case " + ranked[-1][2]["id"], base + [to_sample(ranked[-1][2], ranked[-1][1])])]
    print(f"\nDecision {n}")
    for title, samples in arms:
        reply = ask(todays_prompt() if samples is None else system_prompt(samples), pos)
        print(f"  {title:58s} | " + " | ".join(short(reply, pos)))
