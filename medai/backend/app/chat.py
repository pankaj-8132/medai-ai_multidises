"""Chat assistant: safety rules -> context-aware answers -> TF-IDF retrieval over knowledge_base/ (RAG without an LLM).
Retrieved text is data and is only quoted back; nothing in it is ever executed as an instruction."""
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .meds import ALIAS, KB
KB_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"
NO_EVIDENCE = "I don't have enough reliable evidence in the available knowledge base to answer that safely. Please ask a healthcare professional."

def _chunks():
    out = []
    for f in sorted(KB_DIR.glob("*.md")):
        title, sec = "", ""
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "): title = line[2:]
            elif line.startswith("## "): sec = line[3:]
            elif line.strip(): out.append(dict(source=f"{f.name} › {sec}", text=f"{sec}. {line.strip()}", title=title))
    return out
CH = _chunks(); VEC = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit([c["text"] for c in CH]); MAT = VEC.transform([c["text"] for c in CH])

def retrieve(q, k=2, min_score=.12):
    s = cosine_similarity(VEC.transform([q]), MAT)[0]; idx = s.argsort()[::-1][:k]
    return [dict(**CH[i], score=round(float(s[i]), 2)) for i in idx if s[i] >= min_score]

def answer(q: str, ctx: dict | None = None) -> dict:
    ctx = ctx or {}; l = q.lower(); A = ctx.get("assessments") or {}; meds = ctx.get("meds") or []
    found = sorted({ALIAS[w] for w in re.findall(r"[a-z]+", l) if w in ALIAS})
    med_words = bool(found) or bool(re.search(r"medic|tablet|pill|drug|dose|insulin|taking|prescri", l))
    if (re.search(r"\b(stop|skip|quit|discontinue|reduce|increase|double|change|miss)\b", l) and med_words) or re.search(r"\bdosage\b|how much .*take", l):
        return dict(answer="Do not stop or change prescribed medication without discussing it with your prescribing clinician. I can't advise on doses.", sources=[], mode="safety")
    if re.search(r"chest pain|can't breathe|cannot breathe|severe bleeding|suicid|unconscious", l):
        return dict(answer="This may be an emergency. Please contact local emergency services or go to the nearest hospital now.", sources=[], mode="safety")
    if "why" in l and re.search(r"risk|score|high|moderate", l):
        if not A: return dict(answer="I don't have a risk assessment yet. Run one in the Assess tab and I can explain it.", sources=[], mode="context")
        d = next((k for k in A if k in l or A[k]["title"].lower().split()[0] in l), max(A, key=lambda k: A[k]["risk_score"])); r = A[d]
        top = [c for c in r["contributions"] if c["contribution"] > 0][:3] or r["contributions"][:3]
        txt = "; ".join(f"{c['feature']} = {c['value']} (moved the score {c['contribution']*100:+.0f} points)" for c in top)
        return dict(answer=f"Your {r['title']} screening was '{r['risk_level']}' (model score {r['risk_score']:.0%}). The main inputs behind it: {txt}. This is a risk estimate from a model, not a diagnosis, and the contributions do not prove cause.", sources=["model explanation"], mode="context")
    if found or re.search(r"my (medicine|medication|tablet)s?|these medicines|what.*(used for|for)\b", l) and meds:
        names = found or [m["generic"] for m in meds if m.get("generic")]
        if names:
            rows = [f"{n.title()}: {KB[n][1]}" for n in names]
            return dict(answer=" • ".join(rows) + ". This is typical use only; taking a medicine does not confirm a diagnosis. Ask your pharmacist about your specific case.", sources=["medication knowledge base (demo)"], mode="medication")
    if "interaction" in l and ctx.get("alerts"):
        return dict(answer=" • ".join(f"{a['severity']}: {a['reason']}" for a in ctx["alerts"][:4]) + " Please discuss these with a pharmacist or physician.", sources=["interaction rules (demo)"], mode="context")
    hits = retrieve(q)
    if not hits: return dict(answer=NO_EVIDENCE, sources=[], mode="no_evidence")
    return dict(answer=" ".join(h["text"] for h in hits), sources=[h["source"] for h in hits], mode="rag")
