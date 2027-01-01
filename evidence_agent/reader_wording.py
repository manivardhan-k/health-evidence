"""Conservative copy edits for a complete sentence from a cited paper."""

import re

# Expand ambiguous abbreviations only when the same passage or its title names the term.
ABBREVIATIONS = (
    ("CABG", r"coronary (?:artery )?bypass (?:surgery|graft)", "coronary bypass surgery"),
    ("SVG", r"saphenous vein graft", "saphenous vein graft"),
    ("SBP", r"systolic blood pressure", "systolic blood pressure"),
    ("DBP", r"diastolic blood pressure", "diastolic blood pressure"),
    ("RCT", r"randomi[sz]ed controlled trial", "randomized controlled trial"),
    ("HGG", r"high[- ]grade gliomas?", "high-grade glioma"),
)
# Each edit preserves the original comparison, population, quantities and uncertainty.
TERMS = (
    (r"the results of this randomized clinical trial found no meaningful benefit of using treatment with",
     "this randomized trial found no meaningful benefit from"),
    (r"LDL-C", "LDL cholesterol"),
    (r"non-comorbid insomnia", "insomnia without other conditions"),
    (r"sleep onset latency", "the time it took to fall asleep"),
    (r"total sleep time", "time spent asleep"),
    (r"sleep efficiency", "the proportion of time in bed spent asleep"),
    (r"vertebral fractures", "spine fractures"),
    (r"subgroup analyses demonstrated", "analyses of separate groups found"),
    (r"(?:was|were) not significantly reduced", "showed no clear decrease"),
    (r"was not significantly effective in improving", "showed no clear improvement in"),
    (r"was only significantly effective in", "significantly improved only"),
    (r"had no significant effects? on", "showed no clear effect on"),
    (r"no significant differences? in", "no clear difference in"),
    (r"in adults group", "in adults"),
    (r"following the index surgery", "after the original surgery"),
    (r"patients who underwent", "patients who had"),
    (r"substantial LDL cholesterol lowering", "a substantial drop in LDL cholesterol"),
    (r"(\d+(?:[.,]\d+)* (?:IU|mcg|mg|g))/day (?=vitamin)", r"\1 per day of "),
    (r"vitamin (D3?) supplementation", r"vitamin \1 supplements"),
    (r"aerobic training", "aerobic exercise"),
    (r"based on the combined results of", "in the combined results of"),
    (r"as a secondary analysis", "in a secondary analysis"),
)
COMPILED_TERMS = [(re.compile(r"\b(?:" + pattern + r")\b", re.I), replacement)
                  for pattern, replacement in TERMS]


def reader_wording(sentence: str, citation: dict) -> str:
    """Return the same finding in simpler words, without removing clauses or statistics."""
    text = sentence
    context = f"{citation.get('title', '')} {citation.get('text', '')}"
    for abbreviation, expansion, plain in ABBREVIATIONS:
        if re.search(r"\b" + expansion + r"\b", context, re.I):
            text = re.sub(r"\b" + abbreviation + r"\b", plain, text)
    # RT can also denote radiotherapy or reaction time. Accept only an explicit
    # definition, or an unambiguous training comparison in a resistance-training paper.
    if (re.search(r"\bresistance training\b", context, re.I)
            and not re.search(r"radiation|radiotherap|reaction time|reverse transcript", context, re.I)):
        if re.search(r"resistance training\s*\(RT\)|RT\s*\(resistance training\)", context, re.I):
            text = re.sub(r"\bRT\b", "strength training", text)
        else:
            text = re.sub(r"\bRT(?= (?:and|versus|vs\.?) aerobic (?:training|exercise)\b)", "strength training", text)
    for pattern, replacement in COMPILED_TERMS:
        text = pattern.sub(lambda m: m.expand(replacement), text)
    if text and sentence[:1].isupper():
        text = text[:1].upper() + text[1:]
    return text
