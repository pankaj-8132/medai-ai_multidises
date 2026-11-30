"""Medication normalizer, indication lookup, safety checks. KB is a SMALL demo set compiled from general pharmacology
knowledge: verify with a pharmacist or a licensed database (DrugBank / RxNorm). Unknown names are never guessed."""
import re, difflib
KB = {
 "metformin": ("biguanide", "Blood glucose management (commonly type 2 diabetes)", ["glycomet", "glucophage"]),
 "glimepiride": ("sulfonylurea", "Blood glucose management (type 2 diabetes)", ["amaryl"]),
 "amlodipine": ("calcium channel blocker", "Blood pressure and angina management", ["norvasc", "amlong"]),
 "atorvastatin": ("statin", "Cholesterol lowering / cardiovascular risk reduction", ["lipitor", "atorva"]),
 "rosuvastatin": ("statin", "Cholesterol lowering / cardiovascular risk reduction", ["crestor"]),
 "aspirin": ("antiplatelet/nsaid", "Antiplatelet use (heart/stroke prevention), pain and fever", ["ecosprin", "disprin"]),
 "clopidogrel": ("antiplatelet", "Prevents blood clots in heart/stroke conditions", ["plavix"]),
 "metoprolol": ("beta blocker", "Blood pressure, heart rate and heart conditions", ["betaloc"]),
 "telmisartan": ("arb", "Blood pressure management and cardio-renal protection", ["telma"]),
 "losartan": ("arb", "Blood pressure management and kidney protection in diabetes", ["cozaar", "losar"]),
 "lisinopril": ("ace inhibitor", "Blood pressure and heart failure management", ["zestril"]),
 "ramipril": ("ace inhibitor", "Blood pressure and cardiovascular protection", ["cardace"]),
 "furosemide": ("loop diuretic", "Fluid retention (oedema) and some blood-pressure conditions", ["lasix"]),
 "omeprazole": ("ppi", "Reduces stomach acid (reflux, ulcers)", ["omez", "prilosec"]),
 "pantoprazole": ("ppi", "Reduces stomach acid (reflux, ulcers)", ["pan", "pantocid"]),
 "paracetamol": ("analgesic", "Pain and fever", ["acetaminophen", "crocin", "dolo", "calpol"]),
 "ibuprofen": ("nsaid", "Pain, inflammation and fever", ["brufen"]),
 "levothyroxine": ("thyroid hormone", "Underactive thyroid replacement", ["thyronorm", "eltroxin"]),
 "amoxicillin": ("antibiotic", "Bacterial infections", ["novamox", "mox"]),
}
ALIAS = {a: g for g, (_, _, b) in KB.items() for a in [g, *b]}
CLASS_DISEASE = {"biguanide": ["diabetes"], "sulfonylurea": ["diabetes"], "statin": ["heart"], "beta blocker": ["heart"], "antiplatelet": ["heart"],
                 "calcium channel blocker": ["heart"], "arb": ["heart", "kidney"], "ace inhibitor": ["heart", "kidney"], "loop diuretic": ["heart", "kidney"]}
ACE, ARB = {"lisinopril", "ramipril"}, {"losartan", "telmisartan"}
RULES = [({"aspirin"}, {"ibuprofen"}, "Moderate", "Two NSAID-type drugs raise stomach-bleeding risk, and ibuprofen can blunt aspirin's antiplatelet effect."),
         (ACE, ARB, "Moderate", "ACE inhibitor + ARB together (dual RAS blockade) can raise potassium and strain the kidneys."),
         ({"clopidogrel"}, {"omeprazole"}, "Moderate", "Omeprazole may reduce activation of clopidogrel."),
         ({"ibuprofen"}, ACE | ARB | {"furosemide"}, "Moderate", "NSAIDs can weaken blood-pressure/diuretic effects and add kidney strain."),
         ({"aspirin"}, {"clopidogrel"}, "Low", "Often prescribed together on purpose, but bleeding risk is additive; confirm the intent.")]
SRC = "Demo knowledge base (general pharmacology). Verify with a pharmacist or licensed database."
STR = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|µg|g|iu)\b", re.I)
FREQ = re.compile(r"\b(od|qd|bd|bid|tds|tid|qid|hs|sos|prn|once daily|twice daily|thrice daily|\d-\d-\d(?:-\d)?)\b", re.I)
DUR = re.compile(r"(?:x|for)?\s*(\d+)\s*(days?|weeks?|months?)\b", re.I)
PRE = re.compile(r"^(tab(?:let)?s?|cap(?:sule)?s?|syp|inj|\d+[\.\)])\b\.?\s*", re.I)

def normalize(line: str) -> dict:
    s = line.strip(); out = {"raw": line}
    st, fq, du = STR.search(s), FREQ.search(s), DUR.search(s)
    out.update(strength=f"{st.group(1)} {st.group(2).lower()}" if st else None, frequency=fq.group(1).upper() if fq else None, duration=f"{du.group(1)} {du.group(2)}" if du else None)
    name = PRE.sub("", PRE.sub("", s)); name = re.split(r"\d", name)[0]; name = re.sub(r"\b(hcl|er|sr|xl|tab|cap)\b\.?", "", name, flags=re.I).strip(" .-,").lower()
    key = ALIAS.get(name); conf = .95 if key else 0.0
    if not key and len(name) > 3:
        c = difflib.get_close_matches(name, ALIAS, n=1, cutoff=.82)
        if c: key, conf = ALIAS[c[0]], .7
    if not key: return {**out, "normalized": "Unknown / Requires Verification", "confidence": 0.0, "generic": None}
    cls, ind, brands = KB[key]
    return {**out, "normalized": key.title(), "generic": key, "brand_names": [b.title() for b in brands], "class": cls, "possible_indication": ind, "confidence": conf,
            "note": "Typical use only; taking a medicine does not establish a diagnosis." + (" Name matched approximately: please verify with the pharmacist." if conf < .9 else "")}

def _looks_like_med(line):
    return bool(PRE.match(line.strip()) or STR.search(line) or ALIAS.get(re.split(r"[\s\d]", line.strip().lower())[0]))

def analyze(lines, assessments=None):
    meds = [normalize(l) for l in lines if l.strip() and _looks_like_med(l)]
    known = [m for m in meds if m["generic"]]; names = [m["generic"] for m in known]; gs = set(names); alerts = []
    for a, b, sev, why in RULES:
        x, y = sorted(gs & a), sorted(gs & b)
        if x and y and set(x) != set(y): alerts.append(dict(type="interaction", severity=sev, drugs=x + y, reason=why, action="Discuss with your physician or pharmacist.", source=SRC))
    for n in {n for n in names if names.count(n) > 1}: alerts.append(dict(type="duplicate_ingredient", severity="Moderate", drugs=[n], reason=f"{n.title()} appears more than once.", action="Confirm whether this is intended.", source=SRC))
    by = {}
    for m in known: by.setdefault(m["class"], set()).add(m["generic"])
    for c, g in by.items():
        if len(g) > 1 and c not in ("antiplatelet/nsaid",): alerts.append(dict(type="duplicate_therapy", severity="Low", drugs=sorted(g), reason=f"Multiple {c} drugs: {', '.join(sorted(g))}.", action="Confirm this combination is intended.", source=SRC))
    for m in meds:
        if not m["generic"]: alerts.append(dict(type="unverified", severity="Low", drugs=[], reason=f"'{m['raw']}' was not recognised.", action="Verify against the original prescription.", source="-"))
        elif not m["strength"]: alerts.append(dict(type="dosage_ambiguity", severity="Low", drugs=[m["generic"]], reason=f"No strength found for {m['normalized']}.", action="Check the dose on the original prescription.", source="-"))
    rationale = []
    for m in known:
        for d in CLASS_DISEASE.get(m["class"], []):
            a = (assessments or {}).get(d)
            if a: rationale.append(f"{m['normalized']} is commonly used in {d} / related management. Your {d} screening is '{a}'. Medication presence alone cannot confirm a diagnosis.")
    return dict(medications=meds, alerts=alerts, rationale=rationale, source=SRC,
                pharmacist_questions=["Are all of these medicines intended to be taken together?", "Are the doses and durations on this list correct?"] + (["Is the flagged combination appropriate for me?"] if alerts else []))
