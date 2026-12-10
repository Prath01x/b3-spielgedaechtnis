# B3 – Spielgedächtnis / situationsabhängige Few-Shot-Samples

Advanced Robotics WS 26/27, HS Kaiserslautern (Prof. Adrian Müller) · Pratham Malhotra
Works with the R-ZWEI KICKERS repo [R2K-HSL](https://github.com/AK-Smart-Machines-HS-KL/R2K-HSL) (ROS2K, `core/src`).
Temporary repo until the code moves into the KICKERS git.

## Plan (agreed with the prof on 26.11.)
1. **Klassifikation**: equivalence classes of game situations via cluster analysis of the tactic boards
   (ground truth), checked by a football expert. Game state (Spielstand, Restzeit) as context.
2. **Few-Shot-Samples**: 1–2 samples per class.
3. **Dependency**: the prof's revised 18 tactic boards and his baseline.
4. **Optimisation**: beat the baseline by rating samples good/bad and swapping them dynamically (RAG at the end).

Qwen (qwen2.5:3b) and the simulation stay unchanged.

## Status (10.12.)
| Step | File | Status |
|---|---|---|
| Ground truth of 15 tactic boards + 32 Umschaltmomente (3vs3) | `cluster_boards.py` → `results/ground_truth.csv` | first version |
| Cluster analysis (11 position features, Ward, silhouette): A = boards only, B = boards + moments | `cluster_boards.py` → `results/clusters.json`, `cluster_view.html` | draft 2 |
| Football expert: LLM + soccer-knowledge power file + Expert analysis classifies every situation, proposes class names | `football_expert.py` → `results/expert_labels.json` | draft, prof confirms |
| Equivalence class = situation class × game state (Führung/Unentschieden/Rückstand × Schlussphase → NORMAL/DRÜCKEN/SICHERN) | `cluster_boards.py` | draft |
| Detection: class of the current situation + game state | `cluster_boards.py` → `results/detection.csv` | prototype on a 10-min match |
| **Draft 3 (feedback 10.12.)**: 13 features in team vocabulary (no duplicates, KPI definitions), Gower distance + HAC (average), slicing at k = 6, every cluster gets a class, zonal/man marking + build-up/kick-and-rush | `classes_v2.py` → `klassen_v3.html`, `klassen_v3_en.html`, `results/v3_*` | draft 3 |
| Rerun with the 18 revised boards | – | waiting for the boards |

## Files
| File | What it does |
|---|---|
| `cluster_boards.py` | Classification card: ground truth, clustering (A/B), expert comparison, game state, detection, writes `cluster_view.html` |
| `classes_v2.py` | Draft 3 after the prof's feedback: new features, Gower + HAC, slicing, class assignment, expert check, detection; writes `klassen_v3.html` (de) and `klassen_v3_en.html` (en) |
| `method_section.py` | The "Methode / Method" section of the page: formulas + worked example with the real numbers |
| `page_en.py` | Makes the English copy `cluster_view_en.html` of the German result page |
| `football_expert.py` | The "football expert": local LLM (default `qwen3:14b` via Ollama) labels each situation with one of the prof's classes |
| `game_memory.py` | Shared helpers: load test cases, position distance, retrieval, sample format |
| `b3_memory_hook.py` | Live hook for the evaluator: swaps the most similar case into the samples (leave-one-out, goalie check) |
| `repo_patch/r2k_evaluator_memory_hook.patch` | The 19-line change to `r2k_evaluator.py` that calls the hook (only active with `R2K_MEMORY=1`) |
| `demo.py`, `show_prompt.py`, `control.py`, `repeat.py` | First demo (26.11.): same prompt as the evaluator, with/without memory |
| `harvest.py` | Prototype: rate logged decisions good/bad (for the optimisation step) |
| `make_view.py`, `make_replay.py` | Generate `demo_view.html` and the match replays |
| `b3_plan_en.html`, `b3_plan.html` | Plan page from the first demo |
| `kpis_match_*` | KPIs from `src/tools/analyze_trace.py` (baseline 600 s, memory v1) |
| `old/` | First demo version |

## Run (WSL, with R2K-HSL in `/root/R2K-HSL`)
```bash
python3 football_expert.py          # once, ~1 min per situation on a laptop GPU, cached
python3 cluster_boards.py            # k chosen by silhouette
python3 cluster_boards.py --k 5 --match <RUN_ID>
```
`R2K_SRC` overrides the repo path (default `/root/R2K-HSL/core/src`).

Memory hook in a match (optional):
```bash
cd /root/R2K-HSL && git apply /path/to/repo_patch/r2k_evaluator_memory_hook.patch
R2K_MEMORY=1 R2K_MEMORY_DIR=/path/to/this/repo <start match as usual>
```
