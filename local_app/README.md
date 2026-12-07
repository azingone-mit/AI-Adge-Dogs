# Shelter Copilot: local app

**Start:** double-click `Start Shelter Copilot.command` (Mac), or run `python3 local_app/server.py` from the repo root on any computer with Python 3.9 or newer and `pip install -r local_app/requirements.txt`. It opens http://127.0.0.1:8765.

**What's free:** everything except a live run. Predictions for six PetFinder.my shelters are precomputed in `bundle/`, so the budget plan re-optimizes instantly on your machine, the fact check runs as you edit a bio, and the 10 saved evaluation runs replay with no API key.

**Live runs:** press *Run Copilot*, paste an Anthropic key (kept in memory, never saved) or set `ANTHROPIC_API_KEY`. Claude Sonnet 5.5 plans and Claude Haiku 5.5 writes; a 13-listing shelter cost $0.16 in testing. Every run stops at a hard $0.40 cap and can be stopped at any time.

**Views:** This week (longest predicted waits and the agent's brief) · Review drafts (old vs new bio, live fact check, approve with A, reject with R, J/K to move, download approved as CSV) · Photos (weakest first, with reshoot advice) · Budget plan (drag the budget, toggle whether vet care must fit) · What the agent did (every tool call and draft message).

Photos in `bundle/photos/` come from the Kaggle download and are not committed; run `python -m copilot.make_bundle` from `src/` with the full pipeline to rebuild the bundle.
