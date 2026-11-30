"""Lab text parser. Reference ranges are taken ONLY from the report text; never invented."""
import re
ROW = re.compile(r"^(?P<test>[A-Za-z][A-Za-z0-9 /\-\(\)]{1,40}?)\s*[:\-]?\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%|[A-Za-zµ/]+(?:/[A-Za-z]+)?)?\s*(?:\(?\s*(?P<lo>\d+(?:\.\d+)?)\s*[-–]\s*(?P<hi>\d+(?:\.\d+)?)\s*\)?)?\s*$")

def parse_labs(text: str) -> dict:
    results, skipped = [], []
    for line in filter(None, (l.strip() for l in text.splitlines())):
        m = ROW.match(line)
        if not m: skipped.append(line); continue
        v = float(m["value"])
        if m["lo"] and m["hi"]:
            lo, hi = float(m["lo"]), float(m["hi"]); status = "Below reference range" if v < lo else "Above reference range" if v > hi else "Within reference range"; rng = f"{lo}-{hi}"
        else: status, rng = "No reference range in report; not flagged", None
        results.append(dict(test=m["test"].strip(), value=v, unit=m["unit"], reference_range=rng, status=status))
    return dict(results=results, unparsed_lines=skipped)

def trend(values):
    if len(values) < 3: return "Insufficient data (need 3+ values)"
    d = [b - a for a, b in zip(values, values[1:])]
    return "Increasing" if all(x > 0 for x in d) else "Decreasing" if all(x < 0 for x in d) else "Mixed / stable"
