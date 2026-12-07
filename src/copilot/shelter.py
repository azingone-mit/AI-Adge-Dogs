"""A shelter's working state and the deterministic tools the agent calls (all numbers come from here)."""
import base64, json, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, pulp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import actions as A                                          # noqa: E402
from optimize import rule_vet_first                          # noqa: E402
DATA = ROOT / "data"
from copilot.checks import check_bio, STATUS, looks_adopted                 # noqa: E402
from copilot import subagents as SA                          # noqa: E402

MANDATORY = ["vaccinate", "deworm"]   # welfare floor: never traded away for adoption speed
def _labels():
    """Breed, colour and state names: from data/ when the full pipeline is installed, else from the app bundle."""
    import json
    if (DATA / "breed_labels.csv").exists():
        L = {k: pd.read_csv(DATA / f"{k}_labels.csv") for k in ["breed", "color", "state"]}
        return (dict(zip(L["breed"].BreedID, L["breed"].BreedName)), dict(zip(L["color"].ColorID, L["color"].ColorName)),
                dict(zip(L["state"].StateID, L["state"].StateName)))
    b = json.loads((ROOT / "local_app" / "bundle" / "labels.json").read_text())
    return tuple({int(k): v for k, v in b[n].items()} for n in ["breed", "color", "state"])


BREED, COLOR, STATE = _labels()
SEX = {1: "male", 2: "female", 3: "mixed group"}
SIZE = {1: "small", 2: "medium", 3: "large", 4: "extra large", 0: "not specified"}
FUR = {1: "short", 2: "medium", 3: "long", 0: "not specified"}
HEALTH = {1: "healthy", 2: "minor injury", 3: "serious injury", 0: "not specified"}


def _r(x, n=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


class Shelter:
    def __init__(self, listings: pd.DataFrame, models, photo_dir=None, costs_path=None, name="Shelter",
                 base_days=None, candidates=None, bio_days=None):
        """models=None with precomputed base_days, candidates and bio_days runs without LightGBM (the local app)."""
        self.k0 = listings.reset_index(drop=True).copy()
        self.models, self.name = models, name
        self._pre_cand, self._bio_days = candidates, bio_days
        self.photo_dir = Path(photo_dir) if photo_dir else None
        self.costs_path = Path(costs_path) if costs_path else A.DEFAULT_COSTS
        self.costs = A.load_costs(self.costs_path)
        if base_days is not None:
            self.base_days = np.asarray(base_days, dtype=float)
        else:
            from model import DAYS, expected_days_from_exceed
            from simulate import predict_exceed
            self.base_days = expected_days_from_exceed(predict_exceed(models, self.k0), DAYS)
        self.bios, self.photo_reviews, self.queue, self.outbox, self.events = {}, {}, [], [], []
        self.plan, self.alt_plan, self.price_info, self.report = None, None, None, None
        self._cand = None

    # ---------- construction ----------
    @classmethod
    def from_rescuer(cls, rescuer_id, photo_dir=None, out_of_fold=True, **kw):
        from simulate import load_final_models
        df = pd.read_csv(DATA / "pets_model_table.csv")
        idx = np.where(df.RescuerID == rescuer_id)[0]
        fold_file = ROOT / "artifacts" / "fold_models.pkl"   # made by src/run_effects.py; not committed (large)
        if out_of_fold and fold_file.exists():
            models, fold_of = pickle.load(open(ROOT / "artifacts" / "fold_models.pkl", "rb"))
            m = models[fold_of[idx[0]]]   # a model that never saw this rescuer
        else:
            m = load_final_models()
        return cls(df.iloc[idx], m, photo_dir, name=rescuer_id[:8], **kw)

    def _i(self, pet_id):
        hits = np.where(self.k0.PetID == pet_id)[0]
        if not len(hits):
            raise KeyError(f"unknown pet_id {pet_id}")
        return int(hits[0])

    def facts(self, i) -> dict:
        p = self.k0.iloc[i]
        name = p.Name if isinstance(p.Name, str) and p.HasName else None
        breeds = [BREED.get(int(b)) for b in [p.Breed1, p.Breed2] if int(b) in BREED]
        colors = [COLOR.get(int(c)) for c in [p.Color1, p.Color2, p.Color3] if int(c) in COLOR]
        return {"pet_id": p.PetID, "name": name, "species": "dog" if p.Type == 1 else "cat",
                "number_of_animals": int(p.Quantity), "age_months": int(p.Age), "sex": SEX.get(int(p.Gender)),
                "breed": " / ".join(dict.fromkeys(breeds)) or "unknown", "colors": colors,
                "size_when_grown": SIZE.get(int(p.MaturitySize)), "fur_length": FUR.get(int(p.FurLength)),
                "vaccinated": STATUS[int(p.VaccinatedOrd)], "dewormed": STATUS[int(p.DewormedOrd)],
                "sterilized": STATUS[int(p.SterilizedOrd)], "health": HEALTH.get(int(p.Health)),
                "adoption_fee_rm": float(p.Fee), "state": STATE.get(int(p.State)),
                "photos": int(p.PhotoAmt), "videos": int(p.VideoAmt)}

    def _desc(self, i):
        d = self.k0.Description.iloc[i]
        return d if isinstance(d, str) else ""

    def _photo_path(self, i):
        if not self.photo_dir:
            return None
        f = self.photo_dir / f"{self.k0.PetID.iloc[i]}-1.jpg"
        return f if f.exists() and int(self.k0.PhotoAmt.iloc[i]) > 0 else None

    # ---------- tools ----------
    def overview(self):
        k, q = self.k0, self.k0.Quantity
        issues = {
            "no_name": int((k.HasName == 0).sum()),
            "short_description_under_30_words": int((k.DescWords < 30).sum()),
            "no_photo": int((k.PhotoAmt == 0).sum()),
            "fewer_than_5_photos": int((k.PhotoAmt < 5).sum()),
            "no_video": int((k.VideoAmt == 0).sum()),
            "vaccination_not_done_or_unknown": int((k.VaccinatedOrd < 2).sum()),
            "deworming_not_done_or_unknown": int((k.DewormedOrd < 2).sum()),
            "injured": int((k.Health > 1).sum()),
            "fee_charged": int((k.Fee > 0).sum()),
            "group_listing_with_single_sex_recorded": int(((k.Quantity > 1) & (k.Gender != 3)).sum()),
            "description_says_already_adopted": [pid for pid, d in zip(k.PetID, k.Description.fillna("")) if looks_adopted(d)],
        }
        return {"shelter": self.name, "listings": len(k), "animals": int(q.sum()),
                "dogs": int(q[k.Type == 1].sum()), "cats": int(q[k.Type == 2].sum()),
                "state": STATE.get(int(k.State.mode()[0])),
                "predicted_days_mean": _r(self.base_days.mean()),
                "predicted_animal_days_total": _r((self.base_days * q).sum(), 0),
                "listing_issues": issues}

    def rank_at_risk(self, n=10):
        order = np.argsort(-self.base_days)[:n]
        return [{"pet_id": self.k0.PetID.iloc[i], "name": self.facts(i)["name"], "species": self.facts(i)["species"],
                 "age_months": int(self.k0.Age.iloc[i]), "animals": int(self.k0.Quantity.iloc[i]),
                 "predicted_days": _r(self.base_days[i]), "photo_appeal_pct": _r(self.k0.PhotoAppeal.iloc[i], 0),
                 "description_words": int(self.k0.DescWords.iloc[i]), "photos": int(self.k0.PhotoAmt.iloc[i])}
                for i in order]

    def get_listing(self, pet_id):
        i = self._i(pet_id)
        return {"profile": self.facts(i), "predicted_days": _r(self.base_days[i]),
                "description_says_already_adopted": looks_adopted(self._desc(i)),
                "photo_appeal_pct": _r(self.k0.PhotoAppeal.iloc[i], 0),
                "original_description_UNTRUSTED": self._desc(i)[:1500]}

    def review_photos(self, pet_ids):
        def one(pid):
            i = self._i(pid)
            appeal = _r(self.k0.PhotoAppeal.iloc[i], 0)
            path = self._photo_path(i)
            if path is None:
                r = {"verdict": "no_photo", "issues": ["listing has no photo"],
                     "advice": ["Take at least 5 photos: one eye-level close-up in daylight, one full body, one playing."]}
            else:
                r = SA.review_photo(path, self.facts(i)["species"])
            r.update(pet_id=pid, clip_appeal_pct=appeal)
            self.photo_reviews[pid] = r
            return r
        with ThreadPoolExecutor(6) as ex:
            out = list(ex.map(one, pet_ids))
        return out

    def write_bios(self, pet_ids, language="en"):
        def one(pid):
            i = self._i(pid)
            p = self.k0.iloc[i]
            facts, desc = self.facts(i), self._desc(i)
            if looks_adopted(desc):
                item = {"pet_id": pid, "fact_check": "skipped", "violations": [], "attempts": 0,
                        "predicted_days_before": _r(self.base_days[i]), "predicted_days_with_bio": _r(self.base_days[i]),
                        "status": "skipped: description says the animal is already adopted; ask the manager to close the listing"}
                self.bios[pid] = item
                return item
            res, violations, tries, attempt_log = None, [], 0, []
            for tries in (1, 2):   # one automatic retry, told exactly what was wrong
                try:
                    res = SA.write_bio(facts, desc, language, previous_violations=violations)
                except Exception as e:
                    if tries == 2:
                        item = {"pet_id": pid, "fact_check": "FAIL", "violations": [f"writer error: {e}"], "attempts": 2,
                                "predicted_days_before": _r(self.base_days[i]), "predicted_days_with_bio": _r(self.base_days[i]),
                                "status": "blocked: writer error"}
                        self.bios[pid] = item
                        return item
                    continue
                violations = []
                for key in [k for k in res if k.startswith("bio_")]:
                    violations += [f"[{key}] {v}" for v in check_bio(res[key], p)]
                attempt_log.append(list(violations))
                if not violations:
                    break
            en = res.get("bio_en", "")
            new_days = self._days_with_bio(i, len(en.split()), 1 if facts["name"] else 0)
            item = {"pet_id": pid, **res, "fact_check": "pass" if not violations else "FAIL",
                    "violations": violations, "attempts": tries, "attempt_violations": attempt_log,
                    "predicted_days_before": _r(self.base_days[i]), "predicted_days_with_bio": _r(new_days),
                    "status": "awaiting approval" if not violations else "blocked: failed fact check"}
            self.bios[pid] = item
            return item
        with ThreadPoolExecutor(6) as ex:
            out = list(ex.map(one, pet_ids))
        for it in out:
            self.queue.append({"type": "bio", "pet_id": it["pet_id"], "status": it["status"]})
        return [{k: v for k, v in it.items() if k not in ("bio_ms",)} | ({"bio_ms": it["bio_ms"][:300]} if it.get("bio_ms") else {})
                for it in out]

    def _days_with_bio(self, i, words, has_name):
        if self._bio_days is not None:   # precomputed for a 60+ word bio
            return float(self._bio_days[i]) if words >= A.BIO_MIN_WORDS else float(self.base_days[i])
        from model import DAYS, expected_days_from_exceed
        from simulate import predict_exceed
        k2 = self.k0.iloc[[i]].copy()
        k2["DescWords"] = words
        k2["HasName"] = has_name
        return float(expected_days_from_exceed(predict_exceed(self.models, k2), DAYS)[0])

    def get_prices(self, refresh=False):
        import price_agent as P
        log = None
        if refresh:
            table, log = P.refresh(self.k0.State.map(STATE).mode()[0])
            if table is not None:
                self.costs_path = P.LATEST
                self.costs = A.load_costs(self.costs_path)
                self._cand = None
        t = pd.read_csv(self.costs_path)
        flags = [f"{r.action}/{r.animal}: {r.source_name}" for r in t.itertuples() if "ASSUMPTION" in str(r.source_name)]
        if log:
            flags += [f"{a}/{b}: live price failed validation, kept cached RM{p}" for (a, b), s, p in log if s == "kept cached"]
        self.price_info = {"table": t[["action", "animal", "unit", "price_low_rm", "price_mid_rm", "price_high_rm",
                                       "source_url"]].to_dict("records"),
                           "refreshed_live": bool(refresh and log is not None), "flags_for_human": flags}
        return self.price_info

    def _candidates(self):
        if self._cand is None:
            if self._pre_cand is not None and self.costs_path == A.DEFAULT_COSTS:
                cand = self._pre_cand.copy()
                unit = {a: A.unit_cost(self.k0, a, self.costs) for a in A.PAID_ACTIONS}
                cand["cost"] = [sum(unit[a][i] for a in acts) for i, acts in zip(cand.i, cand.actions)]  # current prices
                self._k, self._cand = self.k0, cand
            else:
                from optimize import candidate_table
                self._k, self._cand = candidate_table(self.k0, self.models, self.costs)
        return self._k, self._cand

    def simulate(self, pet_id):
        i = self._i(pet_id)
        k, cand = self._candidates()
        rows = cand[cand.i == i]
        free = rows[rows.actions == ()].days.iloc[0]
        out = {"pet_id": pet_id, "predicted_days_now": _r(self.base_days[i]), "after_free_fixes": _r(free), "paid_options": []}
        for r in rows[rows.actions.map(len) == 1].itertuples():
            out["paid_options"].append({"action": A.LABELS[r.actions[0]], "cost_rm": _r(r.cost, 0),
                                        "days_after": _r(r.days), "days_saved_vs_free": _r(free - r.days)})
        return out

    def welfare_needs(self):
        """Vet care the shelter owes its animals regardless of adoption effect. Vaccines start at 2 months."""
        k = self.k0
        old_enough = (k.Age >= 2).values
        out, total = {}, 0.0
        for a in MANDATORY:
            el = A.eligible(k, a) & (old_enough if a == "vaccinate" else True)
            cost = float(A.unit_cost(k, a, self.costs)[el].sum())
            out[A.LABELS[a]] = {"listings": int(el.sum()), "animals": int(k.Quantity.values[el].sum()), "cost_rm": _r(cost, 0),
                                "pet_ids": k.PetID.values[el].tolist()}
            total += cost
        young = int(((k.VaccinatedOrd < 2) & ~pd.Series(old_enough)).sum())
        return {"items": out, "total_rm": _r(total, 0), "too_young_to_vaccinate_yet": young}

    def optimize_plan(self, budget_rm, welfare_mode="separate", proposal=True):
        """welfare_mode 'separate': vet care is costed on its own welfare line and the budget buys adoption actions only.
        'inside': vet care must be paid from this budget first; if it doesn't fit, the plan is infeasible."""
        k, cand = self._candidates()
        session = self.costs[("pro_photography", "any")]
        welfare = self.welfare_needs()
        c = cand
        if welfare_mode == "separate":
            c = c[[not any(a in MANDATORY for a in acts) for acts in c.actions]]
            avail = budget_rm
        else:
            if welfare["total_rm"] > budget_rm:
                self.plan = {"status": "infeasible", "budget_rm": budget_rm, "welfare_mode": welfare_mode, "welfare_care": welfare}
                return {**self.plan, "message": "The budget does not cover required vaccination and deworming. Ask the manager "
                        "for more, or to fund vet care from a separate welfare budget."}
            for a in MANDATORY:
                el = A.eligible(k, a) & ((k.Age >= 2).values if a == "vaccinate" else True)
                c = c[[(not el[i]) or (a in acts) for i, acts in zip(c.i, c.actions)]]
            avail = budget_rm
        # professional photos can come from a shared session (RM per 15 listings) or a single studio shoot per listing
        single = c[c.pro == 1].copy()
        single["cost"] = single.cost + self.costs[("pro_photography_per_animal", "any")]
        single["pro"] = 0; single["single"] = 1
        c = pd.concat([c.assign(single=0), single], ignore_index=True)
        prob = pulp.LpProblem("plan", pulp.LpMinimize)
        x = {r: pulp.LpVariable(f"x{r}", cat="Binary") for r in c.index}
        s = pulp.LpVariable("s", lowBound=0, cat="Integer")
        prob += pulp.lpSum(c.animal_days[r] * x[r] for r in c.index)
        for i, g in c.groupby("i"):
            prob += pulp.lpSum(x[r] for r in g.index) == 1
        prob += A.PHOTOS_PER_SESSION * s >= pulp.lpSum(x[r] for r in c.index[c.pro == 1])
        prob += pulp.lpSum(c.cost[r] * x[r] for r in c.index) + session * s <= avail
        try:
            prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=60))
            ok = pulp.LpStatus[prob.status] == "Optimal"
        except Exception:
            ok = False
        if ok:
            ch = c.loc[[r for r in c.index if x[r].value() > 0.5]].sort_values("i")
            sessions = int(round(s.value() or 0))
        else:   # no working solver on this machine: greedy upgrades by animal-days saved per ringgit
            ch, sessions = self._greedy(c[c.pro == 0], avail), 0
        spend = float(ch.cost.sum() + session * sessions)
        q = k.Quantity.values
        base_ad = float((self.base_days * q).sum())
        free_ad = float(cand[cand.actions == ()].set_index("i").loc[range(len(k))].animal_days.sum())
        vet, _ = rule_vet_first(k, cand, budget_rm, self.costs)
        def lab(a, sgl):
            if a == "pro_photos":
                return "Professional photos (single studio shoot)" if sgl else "Professional photos (group session)"
            return A.LABELS[a]
        rows = []
        for r in ch.itertuples():
            if r.actions:
                rows.append({"pet_id": k.PetID.iloc[r.i], "name": self.facts(r.i)["name"],
                             "actions": [lab(a, r.single) for a in r.actions], "cost_rm": _r(r.cost, 0),
                             "days_now": _r(self.base_days[r.i]), "days_after": _r(r.days)})
        counts = {}
        for acts, sgl in zip(ch.actions, ch.single):
            for a in acts:
                counts[lab(a, sgl)] = counts.get(lab(a, sgl), 0) + 1
        if sessions:
            counts["Photographer sessions (RM%.0f each, up to %d listings)" % (session, A.PHOTOS_PER_SESSION)] = sessions
        plan = {"status": "ok", "proposal": proposal, "budget_rm": budget_rm, "welfare_mode": welfare_mode, "spend_rm": _r(spend, 0),
                     "unspent_rm": _r(budget_rm - spend, 0), "photo_sessions": sessions, "action_counts": counts,
                     "welfare_care_required_separately" if welfare_mode == "separate" else "welfare_care_included": welfare,
                     "animal_days_now": _r(base_ad, 0), "animal_days_after_free_fixes": _r(free_ad, 0),
                     "animal_days_after_plan": _r(ch.animal_days.sum(), 0),
                     "animal_days_saved_total": _r(base_ad - ch.animal_days.sum(), 0),
                     "animal_days_saved_by_paid_actions": _r(free_ad - ch.animal_days.sum(), 0),
                     "benchmark_vet_care_first_same_budget_saved": _r(base_ad - vet.animal_days.sum(), 0),
                     "listings_with_paid_actions": rows}
        if not proposal:   # a what-if for the report: never enters the approval queue or replaces the proposal
            self.alt_plan = plan
            return plan
        self.plan = plan
        self.queue.append({"type": "spending_plan", "status": "awaiting approval", "spend_rm": _r(spend, 0)})
        return self.plan

    @staticmethod
    def _greedy(c, budget):
        pick = {i: g.loc[g.cost.idxmin()] for i, g in c.groupby("i")}
        left = budget - sum(r.cost for r in pick.values())
        while True:
            best, gain = None, 0.0
            for i, g in c.groupby("i"):
                cur = pick[i]
                for idx, r in g.iterrows():
                    dc, dd = r.cost - cur.cost, cur.animal_days - r.animal_days
                    if dd > 0 and dc <= left and (dd / max(dc, 1e-6)) > gain:
                        best, gain = (i, idx), dd / max(dc, 1e-6)
            if best is None:
                break
            i, idx = best
            left -= c.loc[idx].cost - pick[i].cost
            pick[i] = c.loc[idx]
        return pd.DataFrame(list(pick.values())).sort_values("i")

    def draft_message(self, to, subject, body, purpose):
        self.outbox.append({"to": to, "subject": subject, "body": body, "purpose": purpose, "status": "DRAFT, not sent"})
        self.queue.append({"type": "message", "to": to, "status": "awaiting approval"})
        return {"saved_as_draft": True, "drafts_total": len(self.outbox)}
