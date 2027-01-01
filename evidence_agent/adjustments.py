"""Match explicitly requested statistical adjustments to the cited analysis."""
import re


ADJUSTMENT = re.compile(
    r"\b(?:adjust(?:ed|ing|ment)? for|account(?:ed|ing)? for|control(?:led|ling)? for|"
    r"independent(?:ly)? of)\s+", re.I,
)
END = re.compile(r"[?.!;:()\[\]]|\bthere (?:was|were|is|are)\b|,\s*(?!and\b)(?=(?:with|the|there|we|which|showed|was|were)\b)"
                 r"|\b(?:with a|in (?:this|the) (?:study|analysis)|was|were|showed|remained)\b", re.I)
ASSOCIATION_ENDPOINT = re.compile(
    r"\b(?:associated with|linked to|related to)\s+([\w -]{2,60}?)\s*,?\s+"
    r"(?:even\s+)?(?:after\s+(?:adjustment|adjusting|accounting|controlling)\s+for|independent(?:ly)? of)\b", re.I,
)


def adjusted_endpoint(question: str) -> re.Pattern | None:
    """Identify a named outcome in 'associated with X after adjusting for Y' questions."""
    match = ASSOCIATION_ENDPOINT.search(question)
    if not match:
        return None
    phrase = re.sub(r"^(?:the |an? )?(?:(?:higher|lower|increased|decreased) )?"
                    r"(?:(?:risk|incidence|odds|likelihood) of )?", "", match[1].strip().lower())
    phrase = re.sub(r" (?:risk|incidence|odds)$", "", phrase)
    if not phrase or len(phrase.split()) > 4 or re.search(r"\b(?:or|and|in|among|risk|it|outcomes?)\b", phrase):
        return None
    equivalents = {
        "stroke": r"strokes?|cerebrovascular accidents?",
        "heart attack": r"heart attacks?|myocardial infarctions?",
        "myocardial infarction": r"heart attacks?|myocardial infarctions?",
        "death": r"deaths?|mortality", "mortality": r"deaths?|mortality",
    }
    return re.compile(r"\b(?:" + equivalents.get(phrase, re.escape(phrase)) + r")\b", re.I)


def adjustment_terms(text: str) -> set[str]:
    terms = set()
    for match in ADJUSTMENT.finditer(text):
        if re.search(r"\b(?:not|never|without|no)\s+(?:being\s+|further\s+)?$", text[:match.start()], re.I):
            continue
        phrase = END.split(text[match.end():], maxsplit=1)[0]
        for term in re.split(r",|\band\b", phrase.casefold()):
            term = re.sub(r"\b(?:the|their|baseline levels? of|existing)\b", " ", term)
            term = re.sub(r"\bbmi\b", "body mass index", term)
            term = re.sub(r"\bbody weight\b", "weight", term)
            term = re.sub(r"\b(?:bp|sbp|dbp)\b", lambda m: {"bp": "blood pressure", "sbp": "systolic blood pressure",
                          "dbp": "diastolic blood pressure"}[m[0]], term)
            term = re.sub(r"\baverage\b", "mean", term)
            if term == "mean pressure" and re.search(r"\b(?:blood pressure|[sd]?bp)\b", text, re.I):
                term = "mean blood pressure"
            term = re.sub(r"\b(blood pressure) levels?\b", r"\1", term)
            if term := " ".join(term.strip(" ,-").split()):
                terms.add(term)
    return terms


def supports_adjustment(text: str, required: set[str]) -> bool:
    return required <= adjustment_terms(text)
