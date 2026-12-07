"""Deterministic fact check: does a bio state anything about health, age, sex or fee that contradicts the profile?
This runs on every bio before it can reach the approval queue."""
import re

NEG = r"(\bnot\b|n't|\byet to\b|\bno\b|\bun\w*|\bpending\b|\bneeds?\b|\bwill be\b|\bto be\b|\bawaiting\b|\bsoon\b|\bany\b|\bfurther\b|\bsuch as\b|\bbelum\b|\btidak\b|\bperlu\b|\bakan\b|\bbakal\b|\bseperti\b|\bseterusnya\b)"
TERMS = {
    "Vaccinated": r"(vaccinat\w*|vaccines?|jabs?|vaksin\w*|suntikan)",
    "Dewormed": r"(de-?worm\w*|ubat cacing|cacing)",
    "Sterilized": r"(neuter\w*|spay\w*|sterili[sz]\w*|desex\w*|\w*mandul\w*|kembiri)",
}
STATUS = {2: "yes", 1: "not sure", 0: "no"}


NEUTRAL = r"(\bany\b|\bfurther\b|\bsuch as\b|\bseperti\b|\bseterusnya\b|\bif needed\b)"
CARE = r"(vaccinat\w*|vaccines?|vaksin\w*|de-?worm\w*|ubat cacing|rawatan cacing|neuter\w*|spay\w*|sterili[sz]\w*|desex\w*|pemandulan|mandul\w*|dimandulkan|diberi)"
NEG_STRICT = NEG.replace("|\\bany\\b|\\bfurther\\b|\\bsuch as\\b", "").replace("|\\bseperti\\b|\\bseterusnya\\b", "")


def _own_post(post):
    """The words after a care term that still belong to it. Skip over list items ("vaccinated and sterilised are
    still needed"); drop a negation that sits right before the next, separate care term (", not yet vaccinated")."""
    for _ in range(4):
        nxt = re.search(CARE, post, re.I)
        if not nxt:
            return post
        gap = post[:nxt.start()]
        if re.fullmatch(r"[\s,/]*(and|or|dan|atau|&)?\s*", gap):
            post = post[nxt.end():]          # same list, keep reading
            continue
        return re.sub(r"[\s,;:-]*(not yet|not|belum|tidak|yet to|still need\w*)[\s\w]{0,12}$", "", gap)
    return post


def _claims(text, term):
    """Each mention of a term -> (state, snippet); state is 'yes', 'no' (negated/planned) or 'neutral' (mentioned only)."""
    out = []
    for m in re.finditer(term, text, re.I):
        pre = text[max(0, m.start() - 90):m.start()].lower()
        # skip back over a list of other care terms: "not yet vaccinated, dewormed or |sterilized|"
        pre = re.sub("(" + CARE + r"[\s,]*(or|and|atau|dan)?\s*)+$", "", pre)
        post = _own_post(text[m.end():m.end() + 80].lower())
        if re.search(NEUTRAL + r"[\w\s,'-]{0,40}$", pre) or re.match(r"^[\w\s,:-]{0,40}\b(can be|could be|boleh|discussed|dibincangkan)\b", post):
            state = "neutral"
        elif (re.search(NEG_STRICT + r"(?:(?!\band\b|\bbut\b|\bdan\b|\btetapi\b)[\w\s'-]){0,20}$", pre)
              or re.match(r"^[\w\s,:-]{0,40}\b(will be|to be|are being|is being|pending|arranged|scheduled|soon|later|not yet|still needed|still to|still outstanding|outstanding|belum|masih|akan|perlu)\b", post)):
            state = "no"
        else:
            state = "yes"
        out.append((state, text[max(0, m.start() - 40):m.end() + 10].replace("\n", " ")))
    return out


def check_bio(bio: str, p: dict) -> list:
    """p: the profile row (pandas Series or dict). Returns a list of violation strings (empty = pass)."""
    v = []
    t = bio or ""
    for field, term in TERMS.items():
        status = STATUS.get(int(p[field + "Ord"]), "not sure")
        for state, snip in _claims(t, term):
            if state == "yes" and status != "yes":
                v.append(f"{field}: bio implies yes but profile says '{status}' … “{snip.strip()}”")
            if state == "no" and status == "yes":
                v.append(f"{field}: bio implies not done but profile says yes … “{snip.strip()}”")
    # sex (single animals only)
    if int(p["Quantity"]) == 1 and int(p["Gender"]) in (1, 2):
        male = len(re.findall(r"\b(he|him|his|boy|male|jantan)\b", t, re.I))
        female = len(re.findall(r"\b(she|her|hers|girl|female|betina)\b", t, re.I))
        if int(p["Gender"]) == 1 and female > male:
            v.append(f"Sex: profile male, bio uses female words ({female} vs {male})")
        if int(p["Gender"]) == 2 and male > female:
            v.append(f"Sex: profile female, bio uses male words ({male} vs {female})")
    # age
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(-|\s)?(months?|mos?|bulan|years?|yrs?|tahun)\b", t, re.I):
        n = float(m.group(1)); unit = m.group(3).lower()
        months = n * 12 if unit.startswith(("y", "t")) else n
        age = float(p["Age"])
        if abs(months - age) > max(2, 0.25 * age):
            v.append(f"Age: bio says {m.group(0)} but profile says {int(age)} months")
    # fee
    fee = float(p["Fee"])
    if fee > 0 and re.search(r"\b(free (adoption|to (a )?good home)|no (adoption )?fee|adopt for free|percuma)\b", t, re.I):
        v.append(f"Fee: bio says free but fee is RM{fee:.0f}")
    for m in re.finditer(r"RM\s?(\d+)", t):
        if abs(float(m.group(1)) - fee) > 0.5:
            v.append(f"Fee: bio says RM{m.group(1)} but fee is RM{fee:.0f}")
    # health
    if int(p["Health"]) > 1:
        for state, snip in _claims(t, r"(healthy|in (perfect|good|great) health|sihat)"):
            if state == "yes":
                v.append(f"Health: bio says healthy but profile records an injury … “{snip.strip()}”")
    v += omits_vet_status(t, p)
    return v


ADOPTED = r"\b(has been adopted|have been adopted|been adopted|was adopted|already adopted|adopted by|found (a |their |his |her )?(good |new |forever |loving )?homes?|telah diambil|sudah diambil|sudah ada (pemilik|tuan)|sudah diadopsi)\b"


def looks_adopted(description: str) -> bool:
    """The public description says the animal already has a home: the listing is stale, so don't market it."""
    return bool(re.search(ADOPTED, description or "", re.I))


def omits_vet_status(bio: str, p) -> list:
    """If the bio calls the animal healthy, it must also say what vet care is still outstanding."""
    out = []
    if re.search(r"\b(healthy|sihat)\b", bio or "", re.I):
        for field, term in TERMS.items():
            if int(p[field + "Ord"]) < 2 and not re.search(term, bio, re.I):
                out.append(f"Omission: bio says healthy but does not mention {field.lower()} status ('{STATUS[int(p[field + 'Ord'])]}')")
    return out
