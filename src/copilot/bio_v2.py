"""Before/after: regenerate the evaluation bios with the fixed prompt and checker (Haiku writer), grade them like v1."""
import json, os, random, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from copilot import llm, subagents as SA
from copilot.checks import check_bio, looks_adopted
from copilot.shelter import Shelter
from copilot import evaluate as E

def main():
    rows = []
    for name, (rid, lang) in E.CORE.items():
        sh = Shelter.from_rescuer(rid)
        v1 = json.load(open(E.OUT / "runs" / f"{E._fname(name)}.json"))["bios"]
        pids = [p for p, b in v1.items() if b.get("bio_en")]
        def one(pid):
            i = sh._i(pid); p = sh.k0.iloc[i]; facts, desc = sh.facts(i), sh._desc(i)
            r = {"scenario": name, "pet_id": pid, "stale": looks_adopted(desc),
                 "v1_flags_new_checker": len(check_bio(v1[pid]["bio_en"], p))}
            if r["stale"]:
                r["v2_status"] = "skipped (already adopted)"; return r
            viol, t0 = [], time.time()
            for tries in (1, 2):
                try:
                    out = SA.write_bio(facts, desc, "en", previous_violations=viol)
                except Exception as e:
                    out = {"bio_en": ""}; viol = [str(e)]; continue
                viol = check_bio(out.get("bio_en", ""), p)
                if not viol: break
            r.update(v2_status="pass" if not viol else "blocked", v2_attempts=tries, v2_bio=out.get("bio_en", ""),
                     v2_seconds=round(time.time() - t0, 1))
            if not viol:
                try:
                    j = SA.judge_bio(facts, desc, r["v2_bio"])
                    r.update(v2_unsupported=len(j.get("unsupported_claims", [])), v2_contradictions=len(j.get("contradictions", [])),
                             v2_appeal=j.get("appeal"), v2_notes=j.get("contradictions", []))
                    flip = random.Random(pid).random() < 0.5
                    a, b = (r["v2_bio"], v1[pid]["bio_en"]) if flip else (v1[pid]["bio_en"], r["v2_bio"])
                    pj = SA.judge_pair(facts, a, b)
                    r["v2_vs_v1"] = {"A": "v2" if flip else "v1", "B": "v1" if flip else "v2"}.get(pj.get("better"), "tie")
                except Exception as e:
                    r["judge_error"] = str(e)[:80]
            return r
        with ThreadPoolExecutor(6) as ex:
            rows += list(ex.map(one, pids))
    pd.DataFrame(rows).to_csv(E.OUT / "bio_v2_haiku.csv", index=False)
    print(json.dumps(llm.USAGE))

if __name__ == "__main__":
    main()
