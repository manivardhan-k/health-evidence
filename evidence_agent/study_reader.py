"""Read an indexed abstract as one article while preserving source coordinates."""
from __future__ import annotations

import re
from collections import Counter

from .retrieval import SENTENCE_BREAK


def study_windows(parts: list[dict], abstract: str) -> list[dict]:
    """Rejoin token-budget splits only when the original contains the exact span.

    The first ID anchors the window. All component IDs are retained for tracing.
    Never infer a missing word, join sections, or use context from a second paper.
    """
    if not abstract:
        return parts
    windows = []
    for part in parts:
        if windows:
            prev = windows[-1]
            ids = prev.get("source_passage_ids", [prev["passage_id"]])
            prefix, _, last = ids[-1].rpartition(":")
            current, _, number = part["passage_id"].rpartition(":")
            if (prefix == current == part["pmid"] == prev["pmid"]
                    and last.isdecimal() and number.isdecimal() and int(number) == int(last) + 1
                    and prev.get("heading") == part.get("heading")):
                left, right = prev["text"], part["text"]
                joined = left + " " + right
                if not SENTENCE_BREAK.match(joined, len(left)) and joined in abstract:
                    windows[-1] = {**prev, "source_passage_ids": [*ids, part["passage_id"]], "text": joined}
                    continue
        windows.append(part)
    return windows


def intact_result(text: str) -> bool:
    """A sentence edge inside an estimate is not a safe extraction boundary."""
    if re.search(r"\b(?:vs\s*\.|versus|compared (?:to|with)|and|or)\s*$", text, re.I):
        return False
    # Exclude starts in the middle of an estimate and dangling openings.
    # A surplus closing mark later in the original can be a typesetting error.
    return all(text.count(a) <= text.count(b) and (b not in text or 0 <= text.find(a) < text.find(b))
               for a, b in ("()", "[]"))


def terms(text: str) -> set[str]:
    def singular(w):
        if w.endswith("ies"):
            return w[:-3] + "y"
        return w if w.endswith(("is", "us", "ss")) else w.removesuffix("s")

    return {singular(w) for w in re.findall(r"[^\W_]+", text.casefold()) if len(w) >= 4}


_REPORT = re.compile(r"\b(?:trial|study|cohort|review|meta-analysis|experiment|comparison)\b", re.I)
_GENERIC = {
    "cohort", "clinical", "review", "analysis", "randomized", "randomised", "treatment", "intervention",
    "participant", "patient", "control", "compared", "versus", "follow", "using", "adult", "people",
    "different", "examining", "comparing", "plus", "question", "study", "trial",
}
_DESIGN_WORDS = {
    "pilot", "controlled", "prospective", "random", "blind", "blinded", "double", "placebo", "systematic",
    "meta", "phase",
}


def topic_words(question: str) -> set[str]:
    """For a descriptive label before 'trial', require some shared subject matter.

    Unlike a named arm or registry code, an adjective need not match literally.
    A shared visit alone cannot establish an otherwise unrelated topic.
    """
    lead = re.match(r"^(?:in|for|from|according to)\s+(?:the\s+)?", question, re.I)
    if not lead:
        return set()
    label = _REPORT.search(question.split(",", 1)[0], lead.end())
    if not label:
        return set()
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    prefix = question[lead.end():label.start()]
    words = terms(re.sub(r"\b\w+-(?:minute|hour|day|week|month|year)s?\b", "", prefix, flags=re.I))
    words = {w for w in words if w.isalpha()} - ENGLISH_STOP_WORDS - _GENERIC - _DESIGN_WORDS
    return words if len(words) >= 2 else set()


def study_subject(question: str) -> set[str]:
    """Extract descriptors of a particular study, independently of the requested finding."""
    context, comma, request = question.partition(",")
    if not comma or not re.match(r"^(?:in|for|from|according to)\b", context, re.I):
        # In a count question, a trailing "trial of …" can carry the
        # entire study identity even when the requested value comes first.
        if not re.match(r"^how many\b", question, re.I):
            return set()
        context, request = re.split(r"\s+(?:was|were|is|are|did|do|does|had)\s+", question,
                                    maxsplit=1, flags=re.I)[0], ""
    label = _REPORT.search(context)
    if not label:
        return set()
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    common = {w for w in terms(context) & terms(request) if len(w) >= 6}
    # The object of "study of ..." is evidence about identity. The question
    # after the comma must not contribute new required words to this phrase.
    description = re.match(
        r"\s+(?:(?:of|on|using|testing|evaluating|comparing)\s+|(?=(?:adding|combining|pairing)\s))(.+)",
        context[label.end():], re.I,
    )
    if description:
        # An introductory action can describe how the arms differ. Ground
        # the objects on both sides even when the report uses a different verb.
        subject, paired = re.subn(
            r"^(?:adding|combining|pairing|comparing)\s+(?=.+\s(?:to|with|against|versus)\s)",
            "", description[1], flags=re.I,
        )
        # Verbs introducing a search date range are not part of the study title.
        subject = re.sub(r"\b\w+ing\s+(?=(?:\w+\s+)?\d{4}\b)", "", subject)
        # Codes in the object of "study of ..." are often the only way to
        # distinguish two interventions. A quantity like 10mg is not a code.
        common.update(w for w in terms(subject) if w[0].isalpha())
        common.update(x.casefold() for x in re.findall(r"\b[A-Z]{2,3}\b", subject))
        if paired:
            common.update(re.findall(r"\b[a-z][a-z0-9]{2}\b", subject.casefold()))
    return common - ENGLISH_STOP_WORDS - _GENERIC


def declared_terms(context: str, background: list[str]) -> set[str]:
    """Use explicit local definitions only when the abbreviation recurs in the study."""
    found = terms(context)
    labels = set(re.findall(r"\b[A-Z]{2,}\b", context))
    # Short product names can distinguish two arms sharing a manufacturer.
    found.update(w.casefold() for w in labels)
    found.update(re.findall(r"\b[a-z][a-z0-9]{2}\b", context.casefold()))
    for paragraph in background:
        for match in re.finditer(r"\(([A-Z]{2,})\)", paragraph):
            short = match[1]
            if short not in labels:
                continue
            words = re.findall(r"[^\W\d_]+", paragraph[:match.start()])[-len(short):]
            if "".join(w[0].upper() for w in words) == short:
                found.update(terms(" ".join(words)))
    return found


def has_descriptors(subject: set[str], words: set[str]) -> bool:
    """Keep article labels exact, allowing regular English inflections in descriptive prose."""
    stems = set(words)
    for word in words:
        if word.endswith("ed") and len(word) >= 6:
            stems.update((word[:-1], word[:-2]))
    for missing in subject - stems:
        # terms() has already removed a final plural s.
        if missing.endswith(("che", "she", "xe", "sse")) and missing[:-1] in stems:
            continue
        if missing.endswith("ing") and len(missing) >= 7 and {missing[:-3], missing[:-3]+"e"} & stems:
            continue
        return False
    return True


def select_windows(question, hits, papers, limit):
    """Rank documents by query coverage, then add their result passages.

    A top-ranked title or methods hit can be the only match for a named study.
    Retain passage rank within each report and give other reports a chance when
    descriptions are ambiguous. No answer key, article ID or study-specific weights.
    """
    query = terms(question)
    cover = {pmid: query & terms(parts[0]["title"] + " " + " ".join(p["text"] for p in parts))
             for pmid, parts in papers.items() if parts}
    frequency = Counter(word for words in cover.values() for word in words)
    ranks = {h["passage_id"]: i for i, h in enumerate(hits)}
    order = {}
    for h in hits:
        order.setdefault(h["pmid"], len(order))

    def score(pmid):
        # Reward distinctive words while retaining the original reranker's prior.
        return sum(1 / frequency[t] for t in sorted(cover[pmid])) + 1 / (1 + order.get(pmid, 0))

    def priority(p):
        ids = p.get("source_passage_ids", [p["passage_id"]])
        rank = min(ranks.get(i, len(hits)) for i in ids)
        result = bool(re.match(r"results?|findings|outcomes?", p.get("heading", ""), re.I))
        return (not result, rank, -len(terms(p["text"]) & query), p["passage_id"])

    selected = []
    for pmid in sorted(cover, key=score, reverse=True):
        selected.extend(sorted(papers[pmid], key=priority))
        if len(selected) >= limit:
            break
    return selected[:limit]
