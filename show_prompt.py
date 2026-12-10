"""Write the real system prompt (today) and the one with memory to text files."""

import os

from demo import BASE_EXAMPLES, END, examples, prompt_hash, system_prompt, to_sample, todays_prompt
from game_memory import fmt, load_cases, log_situations, retrieve

here = os.path.dirname(os.path.abspath(__file__))
name, snaps = log_situations()
pos = snaps[1]  # decision 2
dist, mirrored, best = retrieve(pos, load_cases())[0]
ex = examples()
prompts = {"prompt_today.txt": todays_prompt(),
           "prompt_with_memory.txt": system_prompt([ex[i] for i in sorted(ex) if i in BASE_EXAMPLES] + [to_sample(best, mirrored)])}
user = f"{fmt(pos)}\n\n{END}"
for file, system in prompts.items():
    with open(os.path.join(here, file), "w", encoding="utf-8") as f:
        f.write(f"===== SYSTEM PROMPT (hash {prompt_hash(system)}) =====\n{system}\n\n===== USER PROMPT (decision 2) =====\n{user}\n")
    print(file, len(system), "chars", prompt_hash(system))
