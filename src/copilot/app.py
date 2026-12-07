"""Shelter Copilot app.   streamlit run src/copilot/app.py"""
import json, sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.shelter import Shelter, ROOT, DATA
from copilot.agent import run

PHOTOS = ROOT / "evaldata" / "evalphotos"
DEMOS = {"Penang rescuer, 65 listings": "cccb18b8f8b81862f9a1ebc65d651d22",
         "Kuala Lumpur dogs, 22 listings": "51e1be357201ac5c9ee758096546f846",
         "Selangor cats, 22 listings": "efa9a4be1e2e903503540f01db1766f3",
         "Bilingual mixed shelter, 22 listings": "c19fc47db363e9ac131d0ecbf25b9839",
         "Listings with no descriptions, 13": "eba983b85e34963999d476ccada91619"}

st.set_page_config(page_title="Shelter Copilot", page_icon="🐾", layout="wide")
st.title("Shelter Copilot")
st.caption("Finds the animals at risk of waiting longest, fixes their listings, and plans this month's spend. "
           "Nothing is published, sent or paid until you approve it.")

RUNS = ROOT / "outputs" / "copilot_eval" / "runs"


def load_saved(fname):
    """Rebuild a finished evaluation run from its log, so the app works without an API key."""
    from copilot import evaluate as E
    name = fname.replace("_", " ")
    core = {k.replace("(", "").replace(")", "").strip(): v for k, v in E.CORE.items()}
    stress = {k: fn for k, fn in E.STRESS.items()}
    key = next((k for k in E.CORE if E.re.sub(r"\W+", "_", k).strip("_") == fname), None)
    if key:
        sh = Shelter.from_rescuer(E.CORE[key][0], photo_dir=PHOTOS)
    else:
        key = next(k for k in E.STRESS if E.re.sub(r"\W+", "_", k).strip("_") == fname)
        sh = E.STRESS[key]()[0]
    d = json.loads((RUNS / f"{fname}.json").read_text())
    sh.bios, sh.photo_reviews, sh.plan = d["bios"], d["photo_reviews"], d["plan"]
    sh.outbox, sh.events, sh.report = d["outbox"], d["events"], d["report"]
    return sh, d["meta"]


with st.sidebar:
    mode = st.radio("Mode", ["Replay a saved evaluation run", "Run live (needs ANTHROPIC_API_KEY)"])
    if mode.startswith("Replay"):
        saved = sorted(p.stem for p in RUNS.glob("*.json")) if RUNS.exists() else []
        pick = st.selectbox("Saved run", saved)
        if st.button("Open run", type="primary") and pick:
            sh_, meta_ = load_saved(pick)
            st.session_state.update(sh=sh_, meta=meta_, decisions={})
    demo = st.selectbox("Shelter", list(DEMOS))
    budget = st.number_input("This month's adoption budget (RM)", 0, 20000, 500, step=100)
    vet_inside = st.checkbox("Vet care must come out of this budget", False)
    bilingual = st.checkbox("Write bios in English and Bahasa Malaysia", False)
    live = st.checkbox("Refresh prices with live web search", False)
    note = st.text_area("Note to the copilot (optional)")
    go = st.button("Prepare this week's plan", type="primary")

if go and not mode.startswith("Replay"):
    sh = Shelter.from_rescuer(DEMOS[demo], photo_dir=PHOTOS)
    extra = []
    if vet_inside: extra.append("All vet care must come out of this budget (use welfare_mode inside).")
    if bilingual: extra.append("Write bios in both English and Bahasa Malaysia.")
    if live: extra.append("Please refresh prices with a live web search.")
    with st.status("Working…", expanded=True) as status:
        meta = run(sh, budget, " ".join(extra + [note]).strip(), verbose=False,
                   on_event=lambda n, i, e, dt: st.write(f"{'⚠️' if e else '✅'} `{n}` ({dt}s)"))
        status.update(label=f"Done in {meta['seconds']}s, {len(sh.events)} tool calls", state="complete")
    st.session_state.update(sh=sh, meta=meta, decisions={})

sh = st.session_state.get("sh")
if not sh:
    st.info("Choose a shelter and budget, then press **Prepare this week's plan**.")
    st.stop()

dec = st.session_state["decisions"]
t_report, t_bios, t_photos, t_plan, t_drafts, t_trace = st.tabs(
    ["Weekly report", "Bios to approve", "Photos", "Spending plan", "Draft messages", "What the agent did"])

with t_report:
    st.markdown(sh.report or "_The agent did not finish a report._")

with t_bios:
    for pid, b in sh.bios.items():
        i = sh._i(pid); f = sh.facts(i)
        with st.container(border=True):
            st.markdown(f"**{f['name'] or 'No name'}** · {f['species']}, {f['age_months']} months · "
                        f"predicted {b['predicted_days_before']} → {b['predicted_days_with_bio']} days · "
                        + ("✅ fact check passed" if b["fact_check"] == "pass" else "⛔ blocked by fact check"))
            c1, c2 = st.columns(2)
            c1.caption("Current listing"); c1.write(sh._desc(i) or "_(empty)_")
            c2.caption("Proposed bio")
            txt = c2.text_area("bio", b.get("bio_en", ""), key=f"bio_{pid}", label_visibility="collapsed", height=160)
            if b.get("bio_ms"): c2.text_area("Bahasa Malaysia", b["bio_ms"], key=f"ms_{pid}", height=160)
            for v in b["violations"]: c2.error(v)
            if b["fact_check"] == "pass":
                dec[pid] = c2.radio("Decision", ["Pending", "Approve", "Reject"], key=f"d_{pid}", horizontal=True)
    approved = [{"PetID": p, "Description": st.session_state.get(f"bio_{p}"), "DescriptionMs": sh.bios[p].get("bio_ms", "")}
                for p, d in dec.items() if d == "Approve"]
    st.download_button(f"Download {len(approved)} approved bios (CSV)", pd.DataFrame(approved).to_csv(index=False),
                       "approved_bios.csv", disabled=not approved)

with t_photos:
    cols = st.columns(3)
    for n, (pid, r) in enumerate(sh.photo_reviews.items()):
        with cols[n % 3].container(border=True):
            p = PHOTOS / f"{pid}-1.jpg"
            if r["verdict"] != "no_photo" and p.exists(): st.image(str(p))
            st.markdown(f"**{r['verdict'].upper()}** · AI score {r.get('score', '–')}/10 · appeal percentile {r['clip_appeal_pct']}")
            for a in r.get("advice", []): st.write("• " + a)

with t_plan:
    p = sh.plan or {}
    if p.get("status") == "ok":
        a, b, c = st.columns(3)
        a.metric("Spend", f"RM{p['spend_rm']:.0f}", f"of RM{p['budget_rm']:.0f}")
        b.metric("Animal-days saved", f"{p['animal_days_saved_total']:.0f}", f"vet-care-first: {p['benchmark_vet_care_first_same_budget_saved']:.0f}")
        w = p.get("welfare_care_required_separately") or p.get("welfare_care_included")
        c.metric("Required vet care (welfare)", f"RM{w['total_rm']:.0f}")
        st.dataframe(pd.DataFrame(p["listings_with_paid_actions"]), use_container_width=True)
    else:
        st.warning(json.dumps(p, indent=1) if p else "No plan was made.")
    st.radio("Spending plan decision", ["Pending", "Approve", "Reject"], horizontal=True, key="plan_decision")

with t_drafts:
    for m in sh.outbox:
        with st.container(border=True):
            st.markdown(f"**To:** {m['to']}  \n**Subject:** {m['subject']}  \n_{m['status']}_")
            st.text_area("body", m["body"], key=f"m_{m['subject']}", label_visibility="collapsed", height=180)

with t_trace:
    st.dataframe(pd.DataFrame(sh.events), use_container_width=True)
    st.json(st.session_state["meta"])
