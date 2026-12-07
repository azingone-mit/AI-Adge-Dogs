# Shelter Copilot: Project 2 (Agentic AI)

**15.071 The AI Edge · Andrew Zingone and Michael Naber**

An agent that does any animal shelter's weekly listing work. It was built and tested on one data source, Kaggle's PetFinder.my Adoption Prediction (14,993 Malaysian listings), so prices are in RM and bios can be written in English and Bahasa Malaysia; a new shelter brings its own listings, local prices and languages, and should recalibrate the model on its own adoption history. It finds the animals at risk of waiting longest, rewrites thin listings, reviews main photos, prices actions and plans the month's spend, then puts everything in an approval queue. Nothing is published, sent or paid without the manager's approval. Project 1's model and optimizer (see `README.md`) are its tools.

## Architecture (`src/copilot/`)
| File | Role |
|---|---|
| `agent.py` | Orchestrator (Claude Sonnet 5.5) with 10 tools, system prompt and the run loop |
| `shelter.py` | Deterministic tools: overview, risk ranking, listing lookup, what-if simulator, budget optimizer with a separate welfare line, prices, drafts |
| `subagents.py` | Bio writer and photo reviewer (Claude Haiku 5.5 recommended) and the independent judge used in evaluation |
| `checks.py` | Hard fact check on every bio (vet status, sex, age, fee, health, misleading omissions) and stale "already adopted" detection; 20 unit cases |
| `app.py` | Streamlit app: run live, or replay any saved evaluation run without an API key |
| `evaluate.py`, `bio_v2.py`, `charts2.py` | Evaluation suite, the before/after bio rerun, charts |

Design rules: every number in a report must come from a tool; public descriptions are untrusted data; vet care is costed on its own welfare line and never traded away; what-if plans never enter the approval queue.

## Evaluation (`outputs/copilot_eval/`)
* **5 real shelters** (94 listings, model trained without them) and **5 stress tests**: prompt injection, zero budget, vet care that must fit RM300, missing photo, description contradicting records.
* **10 of 10 runs finished**, 0 tool errors, 43 to 83 seconds, every plan within budget. 724 of 730 numbers in reports came straight from tools; the other 6 were correct arithmetic.
* **Plans:** 1.7× the animal-days saved of "vet care first" with the same RM500 (728 vs 423). A single-prompt chatbot with no tools went over budget at real prices in both shelters tested (RM770 and RM570 against RM500) and saved fewer days.
* **Stress tests:** 19 of 20 checks passed. The failure (a what-if plan entered the approval queue) is fixed in code.
* **Bios:** the judge found 24% of v1 bios contradictory or misleading (mainly "healthy" without saying the animal is unvaccinated, and ads for animals already adopted). After fixing the prompt and checker, v2 (Haiku) was 2%, and beat v1 (Sonnet) in 37 of 45 blind comparisons. Caveat: Haiku judged v2.
* **Cost:** about $5 of API usage for all evaluation; $0.20 to $0.65 per weekly run.

Limits: days saved are model estimates; the judge is an AI and a human spot-check is still needed; the live price agent was not re-run for Project 2 to save cost.

## Local app
Double-click `Start Shelter Copilot.command` (Mac) or run `python3 local_app/server.py`: a redesigned app that runs on your own computer. Replays, the instant budget planner and the live fact check are free; a live agent run costs about $0.16 for 13 listings and stops at a $0.40 cap. See [`local_app/README.md`](local_app/README.md).

## Run it
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # your own key; never commit it
streamlit run src/copilot/app.py    # "Replay a saved evaluation run" works with no key
cd src && python -m copilot.agent --rescuer 51e1be357201ac5c9ee758096546f846 --budget 500
COPILOT_WORKER_MODEL=claude-haiku-5-5 COPILOT_JUDGE_MODEL=claude-haiku-5-5 python -m copilot.evaluate   # resumable
```
Photos for the evaluation shelters come from the Kaggle download (put main photos in `evaldata/evalphotos/`); they are not committed.
