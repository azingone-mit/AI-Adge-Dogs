"""Local engine: loads the precomputed bundle and exposes the app's features."""
import json, os, threading, time, uuid
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "bundle"
PHOTOS = BUNDLE / "photos"
from copilot.shelter import Shelter, STATE        # noqa: E402
from copilot.checks import check_bio, looks_adopted  # noqa: E402
from copilot import llm                           # noqa: E402
import actions as A                               # noqa: E402

SHELTERS = json.loads((BUNDLE / "shelters.json").read_text())
RUNS = json.loads((BUNDLE / "runs.json").read_text())
PRICE = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.0, 20.0)}  # USD per M tokens
DEFAULT_CAP = 0.40
JOBS = {}


class LocalShelter(Shelter):
    def _photo_path(self, i):
        f = PHOTOS / f"{self.k0.PetID.iloc[i]}.jpg"
        return f if f.exists() and int(self.k0.PhotoAmt.iloc[i]) > 0 else None


def load(name) -> LocalShelter:
    s = SHELTERS[name]
    k = pd.DataFrame(s["listings"])
    k["RescuerID"] = s["rescuer"]
    cand = pd.DataFrame(s["candidates"], columns=["i", "actions", "pro", "days"])
    cand["actions"] = cand.actions.map(tuple)
    cand["combo"] = range(len(cand))
    cand["animal_days"] = cand.days * k.Quantity.values[cand.i.values]
    cand["cost"] = 0.0
    return LocalShelter(k, None, PHOTOS, name=name, base_days=s["base_days"], candidates=cand, bio_days=s["bio_days"])


_cache = {}
def shelter(name):
    if name not in _cache:
        _cache[name] = load(name)
    return _cache[name]


def cost_usd(usage):
    return round(sum(PRICE.get(m, (2, 10))[0] * u["in"] / 1e6 + PRICE.get(m, (2, 10))[1] * u["out"] / 1e6
                     for m, u in usage.items()), 4)


def has_key():
    try:
        llm._load_key(); return True
    except Exception:
        return False


def home():
    out = []
    for name in SHELTERS:
        sh = shelter(name); o = sh.overview()
        out.append({"name": name, "listings": o["listings"], "animals": o["animals"], "dogs": o["dogs"], "cats": o["cats"],
                    "state": o["state"], "days": o["predicted_days_mean"]})
    return {"shelters": out, "runs": [{"i": i, "name": r["name"], "kind": r["kind"], "shelter": r["shelter"]} for i, r in enumerate(RUNS)],
            "live": {"key": has_key(), "cap": DEFAULT_CAP, "models": {"planner": llm.ORCHESTRATOR_MODEL, "writer": llm.WORKER_MODEL}}}


def shelter_view(name):
    sh = shelter(name); k = sh.k0; o = sh.overview()
    rows = []
    for i in np.argsort(-sh.base_days):
        f = sh.facts(int(i)); d = sh._desc(int(i))
        fixes = [A.LABELS[a] for a in A.FREE_ACTIONS if A.eligible(k.iloc[[int(i)]], a)[0]]
        rows.append({"pet_id": f["pet_id"], "name": f["name"], "species": f["species"], "age": f["age_months"], "n": f["number_of_animals"],
                     "sex": f["sex"], "days": round(float(sh.base_days[i]), 1), "bio_days": round(float(sh._bio_days[i]), 1),
                     "appeal": None if pd.isna(k.PhotoAppeal.iloc[i]) else round(float(k.PhotoAppeal.iloc[i])),
                     "photos": int(k.PhotoAmt.iloc[i]), "words": int(k.DescWords.iloc[i]), "desc": d, "stale": looks_adopted(d),
                     "vaccinated": f["vaccinated"], "dewormed": f["dewormed"], "sterilized": f["sterilized"], "health": f["health"],
                     "fee": f["adoption_fee_rm"], "breed": f["breed"], "fixes": fixes,
                     "photo": (PHOTOS / f"{f['pet_id']}.jpg").exists()})
    return {"overview": o, "listings": rows, "welfare": sh.welfare_needs(), "prices": pd.read_csv(sh.costs_path).to_dict("records")}


def plan(name, budget, welfare_mode="separate"):
    sh = shelter(name)
    p = sh.optimize_plan(budget, welfare_mode, proposal=False)
    sh.queue.clear()
    return p


def check(name, pet_id, text):
    sh = shelter(name)
    return {"violations": check_bio(text, sh.k0.iloc[sh._i(pet_id)])}


def replay(i):
    return RUNS[i]


def set_key(key):
    key = (key or "").strip()
    if not key.startswith("sk-ant-"):
        return {"ok": False, "error": "That doesn't look like an Anthropic key."}
    os.environ["ANTHROPIC_API_KEY"] = key   # memory only: never written to disk
    llm._client = None
    return {"ok": True}


class CostCap(Exception):
    pass


def start_live(name, budget, note, bilingual, cap):
    from copilot.agent import run
    run_id = uuid.uuid4().hex[:10]
    job = {"events": [], "done": False, "stop": False}
    JOBS[run_id] = job
    sh = load(name)                    # fresh state for each run
    extra = (" Write bios in both English and Bahasa Malaysia." if bilingual else "") + (" " + note if note else "")

    def on_event(tool, inp, err, secs):
        usd = cost_usd(llm.USAGE)
        job["events"].append({"type": "tool", "tool": tool, "input": inp, "error": err, "seconds": secs, "cost": usd})
        if job["stop"]:
            raise CostCap("stopped by you")
        if usd > cap:
            raise CostCap(f"cost cap of ${cap:.2f} reached")

    def work():
        llm.reset_usage(); t0 = time.time(); status = "done"
        try:
            run(sh, budget, extra.strip(), max_turns=14, verbose=False, on_event=on_event)
        except CostCap as e:
            status = f"stopped: {e}"
        except Exception as e:
            status = f"error: {type(e).__name__}: {str(e)[:200]}"
        result = {"report": sh.report, "bios": sh.bios, "photo_reviews": sh.photo_reviews, "plan": sh.plan, "outbox": sh.outbox,
                  "listings": {p: {"orig": sh._desc(sh._i(p)), **sh.facts(sh._i(p))} for p in sh.bios},
                  "events": sh.events, "meta": {"seconds": round(time.time() - t0, 1)}, "task": f"Live run · budget RM{budget:.0f}",
                  "shelter": name, "name": f"Live run: {name}", "kind": "live"}
        job["events"].append({"type": "done", "status": status, "cost": cost_usd(llm.USAGE), "result": result})
        job["done"] = True
        log = HERE / "runs_local"; log.mkdir(exist_ok=True)
        (log / f"{time.strftime('%Y%m%d-%H%M%S')}_{run_id}.json").write_text(json.dumps(result, default=str, ensure_ascii=False))

    threading.Thread(target=work, daemon=True).start()
    return {"id": run_id}


def stop_live(run_id):
    if run_id in JOBS:
        JOBS[run_id]["stop"] = True
    return {"ok": True}
