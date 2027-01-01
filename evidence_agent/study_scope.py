"""Bind a saved-study question to its paper and observed visit before displaying evidence."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal

from .question import HUMAN_POPULATION, LAB_MODELS, animal_population
from .retrieval import SENTENCE_BREAK
from .study_reader import declared_terms, has_descriptors, intact_result, study_subject, terms, topic_words

_DASH = str.maketrans({c: "-" for c in "‐‑‒–—−"})
_PMID = re.compile(r"\bPMID\s*:?\s*(\d+)\b", re.I)
_REGISTRY = re.compile(r"\b(?:(?:NCT|ISRCTN)[ -]?\d{8}|ACTRN[ -]?\d{14})\b", re.I)
# Preserve numbered series as a unit, including mixed-case trial acronyms.
_EDITION = r"(?:\d+|[IVX]+)"
_ACRONYM = r"[A-Z](?=[a-zA-Z0-9]*[A-Z0-9])[A-Za-z0-9]{2,}(?:-[A-Za-z0-9]+)*"
# A trial label can include a title-cased prefix or edition. Keep it
# attached to the acronym so that sister trials remain distinguishable.
_SERIES_LABEL = re.compile(
    rf"^(?i:in|from|for) (?:the )?((?:{_ACRONYM}|[A-Z][a-z]+)(?: +{_ACRONYM})+"
    r"(?: +(?!Trial\b|Study\b|Report\b|Analysis\b|Cohort\b)[A-Z][a-z]+)?)"
    r"(?=,| (?:[\w-]+ ){0,2}(?i:report|analysis|trial|study|cohort)\b)"
)
# Capture names in a study-name position, never arbitrary capitalized outcomes or drugs.
_NAME = re.compile(
    rf"\b(?P<label>[^\W\d_][^\W_]*(?:-[^\W_]+)*(?: +{_EDITION})?)"
    r"\s+(?i:trial|study|cohort)\b"
    rf"|^(?i:in|from|for)\s+(?i:the\s+)?(?P<short>{_ACRONYM}(?: +{_EDITION})?)"
    r"(?=\s*[,?]|\s+(?i:for|among|in)\s+[^,]+,)"
)
# A distinctively labelled study may be embedded in a question without
# "trial". Do not treat "risk of ABC," in a result as local study identity.
_EMBEDDED_NAME = re.compile(
    rf"\b(?:in|from) ({_ACRONYM}(?: +{_EDITION})?)(?= and |[?,])"
)
_POST_NAME = re.compile(rf"\b(?i:trial|study|cohort)\s+(?:called |named )?({_ACRONYM}(?: +{_EDITION})?)\b")
# In a multi-study analysis the paper must account for every named study.
# A shared location or an individual member does not identify the pool.
_ORGANIZATION = re.compile(
    r"\b(?:(?!(?:In|From|For|The|Of|A|Using|Pooled|Combined|Analysis)\b)[A-Z][\w-]+ ){1,6}"
    r"(?:Consortium|Biobank|Registry|Collaboration)\b"
)
_POOLED_REQUEST = re.compile(r"\b(?:pooled|combined|joint)\b[^,?]*\b(?:analys[ie]s|data|results)\b", re.I)
_POOLED_SOURCE = re.compile(
    r"\b(?:pooled|pooling|(?:combined|joint) (?:analys[ie]s|data|results)|meta-analysis)\b", re.I,
)
_NO_POOLING = re.compile(
    r"\b(?:not|no|without|against|unable to|didn['’]t)\s+(?:be |a )?(?:pool\w*|combin\w*|meta-analysis)\b"
    r"|\bpooling was (?:not|impossible|inappropriate)\b", re.I,
)
_PAIR = re.compile(rf"\b({_ACRONYM}(?: +\d+)?)\s*(?:\band\b|&|/)\s*({_ACRONYM}(?: +\d+)?)\b")
_SHARED_PREFIX = re.compile(
    r"\b(?P<stem>[A-Z][A-Z0-9]{2,})[- ](?P<first>\d+)(?:\s*/\s*| and )-?(?P<second>\d+)\b"
)
_NUMBERED = re.compile(r"\b(?:study|trial)\s+(\d+)\b", re.I)
_ENROLLED = r"(?:persons?|people|participants?|patients?|adults?|children|volunteers?|subjects?|individuals?)"
_SAMPLE = re.compile(
    rf"\b(\d+)[- ]{_ENROLLED}\s+(?:study|trial|cohort|experiment)\b"
    rf"|\b(?:study|trial|cohort|experiment)\s+of\s+(\d+)\s+{_ENROLLED}\b", re.I,
)


def _digits(text: str) -> str:
    return re.sub(r"(?<=\d)[,\s](?=\d{3}\b)", "", text)


def _has_sample(text: str, number: str) -> bool:
    return bool(re.search(
        rf"(?<![\w.]){number}[- ]{_ENROLLED}\b"
        rf"|\b(?:randomi[sz]ed|included|enrolled|recruited|sample of|n\s*=)\s*{number}\b(?!\.\d)",
        _digits(text), re.I,
    ))


_DESIGN = re.compile(
    r"(?:the|a|an|this|that|which|what|one|in|clinical|controlled|randomi[sz]ed|pilot|"
    r"crossover|multicent\w+|phase|prospective|retrospective|double-blind|placebo-controlled|"
    r"new|same|first|second|third|of|on|for|and|or|to|by|at|from|with|did|was|is|how)", re.I,
)
_INTRO = re.compile(r"^(?:background|introduction|objectives?|rationale|aims?|purpose)\b", re.I)
_PRIOR = re.compile(r"\b(?:previous(?:ly)?|earlier|prior|unlike|in contrast to|another|compared with the)\b", re.I)
_SETUP = re.compile(
    r"^(?:methods?|materials and methods|(?:study )?design|setting|participants|protocol)\b", re.I,
)
_OBSERVED = re.compile(
    r"\b(?:observed|found|occurred|increased|decreased|improved|declined|reduced)\b"
    r"|\d\s*%|\bp\s*[=<>\u2264\u2265]\s*[.\d]", re.I,
)


def _setup_only(heading: str, sentence: str) -> bool:
    """A combined Methods and Results section can contain both plans and observations."""
    if not _SETUP.match(heading):
        return False
    return not (re.search(r"\b(?:results?|findings)\b", heading, re.I)
                and _OBSERVED.search(sentence)
                and not re.search(r"\b(?:planned|target|expected|power|assumed|hypothesized)\b", sentence, re.I))


_ENROLLMENT = re.compile(
    r"\b(?:recruited|enrolled|included|underwent|participated|randomi[sz]ed|assigned|allocated|"
    r"crossover|cross-over|consumed|received|completed)\b", re.I,
)


def study_setup(question: str, passages: list[dict]) -> list[dict]:
    """Return up to two short, verbatim design sentences with their original coordinates."""
    candidates = []
    topic = terms(question)
    for p in passages:
        heading = p.get("heading", "")
        if heading and not (_SETUP.match(heading) or re.search(r"\bmethods?\s*$", heading, re.I)):
            continue
        for sentence in SENTENCE_BREAK.split(p["text"].strip()):
            if (len(sentence) > 320 or _PRIOR.search(sentence) or _PLAN.search(sentence)
                    or _OBSERVED.search(sentence) or LAB_MODELS.search(sentence) or animal_population(sentence)):
                continue
            population = HUMAN_POPULATION.search(sentence) or re.search(rf"\b{_ENROLLED}\b", sentence, re.I)
            if not _ENROLLMENT.search(sentence) and not (heading and population):
                continue
            overlap = len(topic & terms(sentence))
            score = overlap + int(bool(population))
            if score:
                candidates.append((score, {**p, "text": sentence}))
    return [part for _, part in sorted(candidates, key=lambda pair: -pair[0])[:2]]


_PLAN = re.compile(
    r"\b(?:will (?:be |have )?|planned to |scheduled to |aim(?:ed|s) to |designed to )"
    r"|\b(?:planned|scheduled|proposed) (?:assessment|visit|follow-up|endpoint)\b", re.I,
)
_REFERENCE = re.compile(r"^(?:at|by|during) (?:this|that|the same) (?:point|time(?: point)?|visit|assessment)\b", re.I)
_RESTRICTED = re.compile(
    r"\b(?:(?:specifically|only|exclusively) (?:in|among|for)|(?:among|for|in) only)"
    r" (?:the )?([\w-]+(?: [\w-]+){0,5}?)(?=[,?.]| (?:in|at|after|during|with|versus)\b|$)"
    r"|\b(?:for|in|among|did|were|was|(?:percent(?:age)?|number|fraction|proportion|count) of) (?:the )?"
    r"([\w-]+(?: (?!for |among |in |did |were |was )[\w-]+){0,4}?) (?:alone|only)\b", re.I,
)


def _subgroup_terms(question: str) -> set[str]:
    """Require a label on a result explicitly requested for a subgroup alone."""
    terms = set()
    for match in _RESTRICTED.finditer(question):
        if match.group(2) and re.match(r"\s+(?:versus|vs\.?|compared (?:with|to))\s", question[match.end():], re.I):
            # "with training alone versus training plus diet" names the first arm.
            continue
        phrase = (match.group(1) or match.group(2)).casefold()
        words = re.findall(r"\w+", phrase)
        if words and words[-1] in {"group", "arm", "patients", "participants", "recipients", "subgroup"}:
            words.pop()
        terms.update(word.removesuffix("s") for word in words if word not in {"the", "of", "a", "an"})
    return terms
_UNITS = {
    "minute": ("minutes", 1), "hour": ("minutes", 60), "day": ("minutes", 1440),
    "week": ("minutes", 10080), "month": ("months", 1), "year": ("months", 12),
    "visit": ("visit", 1),
}
_SHORT_UNITS = {"min": "minute", "hr": "hour", "wk": "week", "mo": "month", "yr": "year"}
# "HR 0.8" is an effect estimate. "8 hr" is a duration.
_SHORT = re.compile(r"\b(?!HRs?\b)(?i:(min|hr|wk|mo|yr)s?)\b\.?")
_WORDS = {word: str(i) for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split()
)}
_NUM = r"(?:\d+(?:\.\d+)?|" + "|".join(_WORDS) + ")"
_UNIT = r"(?:" + "|".join(_UNITS) + r")s?"
_JOIN = r"\s*(?:-|to|through|until|and|or)\s*"
# Both 'week 3' and 'three weeks', including ranges and coordinated visits.
_TIME = re.compile(
    rf"\b(?:(?P<u>{_UNIT})[ -]+(?P<a>{_NUM})(?:(?P<link>{_JOIN})(?:(?P=u)\s+)?(?P<b>{_NUM})(?![ -]+{_UNIT}\b))?"
    rf"|(?P<x>{_NUM})(?:(?P<join>{_JOIN})(?P<y>{_NUM}))?[ -]+(?P<unit>{_UNIT}))\b", re.I,
)
_DURATION = re.compile(
    r"^[- ](?:of (?:treatment|therapy|training|dosing|intervention)|course|regimen|trial|study|"
    r"intervention|program(?:me)?|run-in|washout|treatment|therapy|training|dosing|prescription)\b", re.I,
)
_AGE = re.compile(r"\b(?:age[d]?|ages|years? of age|mean age (?:of|was))(?: \([^\)]*\))?:?\s*$", re.I)
# A duration can be the value of an outcome. Only discount it for explicit
# amount constructions. "By day 7" and "by 7 days" alone can be deadlines.
_AMOUNT_BEFORE = re.compile(
    r"(?<![\w])[-+±]$"
    r"|\b(?:fell|rose|dropped|changed|decreased|increased|declined|improved|shortened|extended)"
    r"\s+by\s*$"
    r"|\b(?:difference|change|gain|drop|decrease|increase|reduction|decline|duration|length of stay|"
    r"time to [\w-]+(?: [\w-]+){0,2})"
    r"\s+(?:of|was|is|averaged)\s*$", re.I,
)
_AMOUNT_AFTER = re.compile(r"^ (?:difference|gain|drop|decrease|increase|reduction|decline)\s+(?:in|of)\b", re.I)
_ARTICLE = re.compile(r"\b(?:a|an|the|this|of)\s+$", re.I)
# A timed instrument or task describes the outcome. A visit describes when
# it was assessed. Keep explicit follow-up labels separate from both.
_MEASUREMENT = re.compile(
    r"^ (?:[\w-]+ ){0,2}(?:test|task|distance|recording|monitoring|collection|procedure)\b"
    r"|^ (?:and|versus|vs\.?) (?:office|clinic|home|ambulatory|resting) (?:[\w-]+ ){0,2}"
    r"(?:blood pressure|BP|SBP|DBP|heart rate|pulse|glucose)\b", re.I,
)
_DESIGN_PHRASE = re.compile(
    r"^(?:,?\s+(?!(?:in|at|from|for|by|of|after|before|during|to|and|or|on|with|the|a)\b)"
    r"[\w-]+){1,9},?\s+(?:trial|study|cohort|intervention|training|program(?:me)?s?)\b", re.I,
)
_FREQUENCY = re.compile(r"\bevery[ -]$", re.I)
_RATE_UNIT = re.compile(r"^(?:\s*/\s*| per )(?:day|week|month|year|wk|mo|yr)s?\b", re.I)
_FOLLOW_UP_DURATION = re.compile(r"^\s+of follow[- ]?up\b", re.I)
_FOLLOW_UP_SUMMARY = re.compile(r"\b(?:mean|median|average) (?:[\w-]+ ){0,3}follow[- ]?up of $", re.I)
_ONSET = re.compile(r", with (?:effects?|benefits?|improvements?) (?:starting |seen )?from $", re.I)
_THRESHOLD = re.compile(
    r"\b(?:variability|duration|deviation|threshold|cut[- ]?off|delay|latency)"
    r"\s+(?:of |(?:above|over|below|under|more than|less than|at least|at most) )$",
    re.I,
)
_FOLLOWED = re.compile(r"\b(?:follow[- ]?up|followed for)\b", re.I)
_MASS = r"(?:mg|mcg|[μµu]g|milligrams?|micrograms?)"
_DOSE = re.compile(
    rf"(?<![\w.,])(?:(\d+(?:[.·]\d+)?)\s+(?:and|or|vs\.?|versus)\s+)?"
    rf"(\d+(?:[.·]\d+)?)[\s-]*({_MASS})\b"
    r"(?!\s*(?:/\s*|per\s+)(?:[dm]?l|kg|m[²2]|(?:milli|deci)?lit(?:er|re)s?|kilograms?)\b)", re.I,
)
_RANGE_END = re.compile(rf"\d\s*(?:{_MASS}\s*)?(?:-|to)\s*$", re.I)
_RANGE_START = re.compile(r"^\s*(?:-|to)\s*\d", re.I)
_ALLOCATION = re.compile(
    r"^(?:we (?:gave|assigned|allocated|randomi[sz]ed|administered)|"
    r"(?:\d+ )?(?:patients|participants|subjects) were (?:assigned|allocated|randomi[sz]ed))\b", re.I,
)


def _doses(text: str) -> set[Decimal]:
    """Mass doses in micrograms. Exclude concentrations and weight-adjusted amounts."""
    text = text.translate(_DASH)
    doses = set()
    for m in _DOSE.finditer(text):
        if _RANGE_END.search(text[:m.start()]) or _RANGE_START.match(text[m.end():]):
            continue
        scale = 1000 if m[3].lower().startswith(("mg", "milli")) else 1
        doses.update(Decimal(n.replace("·", ".")) * scale for n in (m[1], m[2]) if n)
    return doses


def _registry(text: str) -> set[str]:
    return {re.sub(r"[- ]", "", m.group().upper()) for m in _REGISTRY.finditer(text)}


def _expand_series(text: str) -> str:
    """Expand shorthand for matching only. Never change the source shown to the reader."""
    return _SHARED_PREFIX.sub(r"\g<stem>-\g<first> and \g<stem>-\g<second>", text)


def _names(text: str) -> set[str]:
    # Numeric identifiers are already checked literally. They are not aliases
    # that must also appear in the title (e.g. "For PMID 123, …").
    text = _PMID.sub(" ", _REGISTRY.sub(" ", text))
    names = set(_ORGANIZATION.findall(text))
    text = _ORGANIZATION.sub(" ", text)
    if label := _SERIES_LABEL.match(text):
        names.add(label[1])
    if _POOLED_REQUEST.search(text):
        for pair in _PAIR.findall(_expand_series(text.split(",", 1)[0])):
            names.update(pair)
    names.update(name for name in _POST_NAME.findall(text) if not _DESIGN.fullmatch(name) and not _REGISTRY.fullmatch(name))
    names.update(_EMBEDDED_NAME.findall(text))
    for m in _NAME.finditer(text):
        name = m.group("label") or m.group("short")
        if _DESIGN.fullmatch(name.split()[0]) or _REGISTRY.fullmatch(name) or _TIME.fullmatch(name):
            continue
        if name[0].isupper() or (m.group("label") and re.search(r"\bthe\s+$", text[:m.start()], re.I)):
            names.add(name)
    return names


def _name_pattern(name: str) -> re.Pattern:
    parts = re.split(r"[ -]+", name)
    # A bare acronym is not evidence for a numbered sister trial, or vice versa.
    return re.compile(r"(?<![\w-])" + r"[ -]*".join(map(re.escape, parts)) + rf"(?![\w-]| +{_EDITION}\b)", re.I)


def trial_label(reference: str) -> str:
    """Recognize an acronym in a study name, including a descriptive suffix."""
    match = re.search(
        rf"\b({_ACRONYM}(?: +{_EDITION})?)(?: +[a-z-]+){{0,3}} +(?i:trial|study)$",
        reference.translate(_DASH),
    )
    return match[1] if match and not _DESIGN.fullmatch(match[1]) else ""


def mentions_trial(label: str, record: dict) -> bool:
    """PubMed searches ignore case. A common word alone is not a trial acronym."""
    names = " ".join(record.get("collective_authors", ()))
    text = f"{record['title']}\n{record['abstract']}\n{names}".translate(_DASH)
    for match in _name_pattern(label).finditer(text):
        if (not label.isupper() or match[0].isupper()
                or re.match(r"\s+(?:trial|study|investigators|research group)\b", text[match.end():], re.I)):
            return True
    return False


def _modified_acronym(question: str, name: str, text: str) -> bool:
    """Match a prefixed abbreviation only with its actual expansion and repeated short form."""
    if not name.isalpha() or not name.isupper():
        return False
    match = re.search(rf"\b([a-z]{{4,}}) {name} (?:trial|study|cohort)\b", question)
    if not match:
        return False
    modifier = match[1]
    expansion = r"[\s-]+".join(char + r"[a-z]*" for char in name)
    return bool(re.search(rf"\b{modifier[0]}{name}\b", text)
                and re.search(rf"\b{modifier}[\s-]+{expansion}\b", text, re.I))


def _amount(text: str) -> Decimal:
    return Decimal(_WORDS.get(text.lower(), text))


# Calendar months cannot safely be approximated by a fixed number of days.
Visit = tuple[str, Decimal | None, Decimal]


def _times(text: str, *, design: bool) -> dict[Visit, str]:
    """Keep study duration, time-valued outcomes and measurement times separate."""
    result = {}
    text = re.sub(r"\s+", " ", re.sub(r"(?<=\d)·(?=\d)", ".", text))
    # In a participant flow statement the opening denominator describes
    # eligibility for the later visit. The numerator supplies the result.
    if not design:
        text = re.sub(
            rf"^Of (?:the )?[\d,]+ {_ENROLLED} (?:completing|who completed) [^,]+,\s+"
            rf"(?=\d.+\b(?:entered|completed|finished|remained)\b)",
            "", text, flags=re.I,
        )
    text = re.sub(r"(?<=\d)-(?= and \d)", "", text.translate(_DASH))
    # Normalize numeric hour units only in the comparison key. Preserve
    # hyphenated modifiers, the original quotation and unrelated H/HR labels.
    text = re.sub(r"\b(\d+(?:\.\d+)?)([ -]?)h\b", lambda m: m[1] + (m[2] or " ") + "hour", text)
    text = _SHORT.sub(lambda m: _SHORT_UNITS[m[1].lower()] + ("s" if "s" in m[0].lower() else ""), text)
    for m in _TIME.finditer(text):
        before, after = text[:m.start()], text[m.end():]
        if _AGE.search(before) or re.match(r"^[- ](?:old|of age)\b", after, re.I):
            continue
        if m["x"] and (_FREQUENCY.search(before) or _THRESHOLD.search(before) or re.search(r"\bper $", before, re.I)):
            continue
        # Exposure rates and their short-duration categories are not visits.
        if m["x"] and (_RATE_UNIT.match(after) or (
            result and m["unit"].lower().rstrip("s") in {"minute", "hour"}
            and re.search(r"\bfor (?:[<>≤≥]?\d+ to )?[<>≤≥]\s*$", before, re.I)
        )):
            continue
        # Preserve the time of the quantified result. A trailing description
        # of sustained onset cannot supply an estimate at the earlier visit.
        if result and _ONSET.search(before) and re.match(r"^ sustained\b[^\d]*$", after, re.I):
            continue
        if m["x"] and "-" in m.group() and re.match(
            r"^ (?:[\w-]+ ){0,2}(?:counts?|episodes?|events?|frequency)\b", after, re.I,
        ):
            continue
        if m["x"] and "-" in m.group() and re.match(r"^ (?:point[- ]prevalence|recall period)\b", after, re.I):
            continue
        # "How did the two days compare?" counts conditions, not elapsed time.
        between = bool(re.search(r"\bbetween (?:the )?$", before, re.I))
        if m["x"] and not m["y"] and (between or (
            re.search(r"\bthe $", before, re.I) and re.match(r"^ (?:compare|differ)\b", after, re.I)
        )):
            continue
        if (m["x"] and "-" in m.group() and m["unit"].lower().rstrip("s") in {"minute", "hour"}
                and _MEASUREMENT.match(after) and not re.match(r"^ (?:visit|follow.up|assessment)\b", after, re.I)):
            continue
        if m["x"] and (_AMOUNT_BEFORE.search(before) or (
            re.search(r"\b(?:a|an)\s+$", before, re.I) and _AMOUNT_AFTER.match(after)
        )):
            continue
        # Only treat a hyphenated duration as a design modifier when it
        # belongs to the same noun phrase as the study.
        design_label = (m["x"] and "-" in m.group() and (not before or _ARTICLE.search(before))
                        and _DESIGN_PHRASE.match(after))
        follow_up = _FOLLOW_UP_DURATION.match(after)
        initial_window = (m["x"] and not m["y"] and
                          re.search(r"\b(?:in|within|over|during|for) (?:the )?first $", before, re.I))
        duration = bool(design_label or _DURATION.match(after) or follow_up or _FOLLOW_UP_SUMMARY.search(before))
        if m["u"] and re.match(r"^ (?:treatment|intervention|therapy) (?:differences?|effects?|responses?)\b", after, re.I):
            duration = False
        if re.match(r"^ of ", after, re.I) and re.search(r"\b(?:at|after|by)\s+$", before, re.I):
            duration = False
        if follow_up and (initial_window or re.search(r"\b(?:during|over)\s+$", before, re.I)):
            duration = False
        # A completed course can anchor an observed time. An offset after
        # that course is a different time, and assignment alone proves none.
        if duration and re.match(r"^(?:after|following|at the end of) (?:a |an |the )?$", before, re.I):
            duration = False
        if duration != design:
            continue
        unit = (m["u"] or m["unit"]).lower().rstrip("s")
        kind, factor = _UNITS[unit]
        start = _amount(m["a"] or m["x"]) * factor
        end = m["b"] or m["y"]
        link = (m["link"] or m["join"] or "").strip().lower()
        if initial_window:
            result[kind, Decimal(0), start] = f"first {m.group()}"
        elif end and (link not in {"and", "or"} or (between and link == "and")):
            result[kind, start, _amount(end) * factor] = m.group()
        else:
            for value in (m["a"] or m["x"], end):
                if value:
                    result[kind, None, _amount(value) * factor] = f"{unit} {value}" if end else m.group()
    return result


def visits(text: str) -> dict[Visit, str]:
    """Return comparable measurement keys and readable labels for gap messages."""
    return _times(text, design=False)


_DATED_RESULT = re.compile(
    r"^(?:at|by|after|during) [^,]+, (?P<subject>[\w -]+?) "
    r"(?:rose|fell|changed|decreased|increased|improved|declined|was|were) "
    r"(?:by |to )?[+−-]?\d[\d.·]*(?P<unit>%| [\w/-]+)?[.]?$", re.I,
)


def _independent_visits(sentence: str) -> list[str]:
    """Split only parallel, independently dated measurements with the same explicit subject."""
    parts = sentence.split("; ")
    if len(parts) < 2:
        return [sentence]
    subjects = set()
    for part in parts:
        match = _DATED_RESULT.fullmatch(part)
        if not match or len(visits(part.split(",", 1)[0])) != 1 or len(visits(part)) != 1:
            return [sentence]
        subject = match["subject"].casefold()
        if subject in {"it", "this", "they", "these", "that", "those"}:
            return [sentence]
        subjects.add((subject, match["unit"]))
    return parts if len(subjects) == 1 else [sentence]


_INTERVAL = re.compile(r"\b(?:CIs?|confidence intervals?)\b", re.I)
_BOUND = re.compile(
    r"^(?:(?:since|because|as) )?the (?:upper|lower) (?:bound|limit) of (?:the )?(?:\d+(?:\.\d+)?% )?"
    r"(?:CI|confidence interval)\b", re.I,
)


def _explains_interval(result: str, following: str) -> bool:
    """A statistical decision about the just-reported interval shares its observation time."""
    if not _BOUND.match(following) or not _INTERVAL.search(result):
        return False
    sentence = SENTENCE_BREAK.split(following, maxsplit=1)[0]
    return (not visits(sentence) and not _names(sentence)
            and not re.search(r"\b(?:among|subgroup|secondary|instead|other|separate|only)\b", sentence, re.I)
            and bool(re.search(r"\b(?:non[- ]?inferiority|equivalence|superiority)\b", sentence, re.I)))


# Some abstracts omit the space between a parenthesized estimate and the
# next sentence. A zero-width boundary preserves both exact source spans.
_EVIDENCE_BREAK = re.compile(SENTENCE_BREAK.pattern + r"|(?<=\)\.)(?=[A-Z][a-zA-Z])")


def evidence_spans(text: str) -> list[str]:
    """Keep a dependent time reference with its adjacent anchor, never across passages."""
    text = text.strip()
    spans = []
    start, joined = 0, False
    for boundary in _EVIDENCE_BREAK.finditer(text):
        result, following = text[start:boundary.start()], text[boundary.end():]
        if (not joined and (_REFERENCE.match(following) or _explains_interval(result, following))
                and len(visits(result)) == 1):
            joined = True
            continue
        spans.append(text[start:boundary.start()])
        start, joined = boundary.end(), False
    spans.append(text[start:])
    return [unit for span in spans for unit in _independent_visits(span)]


_ESTIMATE = re.compile(r"\s+\(([^()]*\d[^()]*)\)")
_OUTCOME = re.compile(r"(?:,\s+(?:and )?| and )([\w-]+(?: [\w-]+){0,3})", re.I)


def focused_result(text: str, question: str) -> str:
    """Only shorten lists of parallel estimates with a requested first outcome.

    Keep the entire lead including its original comparison and uncertainty.
    A final shared qualifier or an ambiguous trailing clause keeps the list intact.
    """
    estimates = list(_ESTIMATE.finditer(text))
    if len(estimates) < 2 or text[estimates[-1].end():] not in {"", "."}:
        return text
    first = estimates[0]
    label = re.search(r"\b(?:in|for|on) ([\w-]+(?: [\w-]+){0,3})$", text[:first.start()], re.I)
    if (not label or not re.search(r"\b" + re.escape(label[1]) + r"\b", question, re.I)
            or re.search(r"\b(?:all|other|each|additional|remaining|both|also|else)\b", question, re.I)
            or not intact_result(text[:first.end()])):
        return text
    # Match parallel statistical fields rather than generic parentheses or
    # a list of treatment arms. Never drop caveats or shared end conditions.
    def fields(m):
        return re.findall(r"[^\W\d_]+", m[1].casefold())

    signature = fields(first)
    if not {"ci", "p"} & set(signature) or visits(text[first.end():]) or _doses(text[first.end():]):
        return text
    requested = set(re.findall(r"\w+", question.casefold()))
    for left, right in zip(estimates, estimates[1:]):
        other = _OUTCOME.fullmatch(text[left.end():right.start()])
        if not other or fields(right) != signature:
            return text
        if requested.intersection(re.findall(r"\w+", other[1].casefold())) or re.search(
            r"\b(?:except|only|not|without|compared|arm|group|placebo|control|among|in|at|for|after|before|"
            r"adjusted|unadjusted|versus|vs|respectively|overall|baseline|subgroup)\b|\d", other[1], re.I,
        ):
            return text
    return text[:first.end()]


def exact_quote(quote: str, text: str, *, question: str = "") -> bool:
    """A focused excerpt must be reproducible from its original sentence and question."""
    sentences = SENTENCE_BREAK.split(text.strip())
    return (quote in sentences or quote in evidence_spans(text)
            or bool(question and any(quote == focused_result(s, question) for s in sentences)))


@dataclass
class StudyScope:
    """Per-request constraints and audit trail. No state crosses chat turns."""

    question: str
    siblings: Callable[[str], list[dict]]
    rejected: dict[str, set[str]] = field(default_factory=dict, init=False)
    _papers: dict[str, bool] = field(default_factory=dict, init=False)
    _title_match: str | None = field(default=None, init=False)

    def __post_init__(self):
        text = self.question.translate(_DASH)
        self.pmids = set(_PMID.findall(text))
        self.registrations = _registry(text)
        self.numbers = set(_NUMBERED.findall(text))
        self.names = {name: _name_pattern(name) for name in sorted(_names(text))}
        self.pooled = bool(self.names and _POOLED_REQUEST.search(text.split(",", 1)[0]))
        self.times = visits(text)
        self.durations = _times(text, design=True)
        self.subgroup = _subgroup_terms(text)
        self.doses = _doses(text)
        self.design_doses = set()
        # A comparison can identify a report while the question asks only
        # about total enrollment. Still require all arms in that paper.
        if self.doses:
            lead, _, request = text.partition(",")
            if (re.search(r"\b(?:trial|study|comparison)\b", lead, re.I)
                    and re.match(r"\s*how many\b", request, re.I)
                    and re.search(r"\b(?:enrolled|randomi[sz]ed|received|completed|finished)\b", request, re.I)
                    and not re.search(r"\b(?:each|arm|group|dose|placebo)\b", request, re.I)
                    and not _doses(request)):
                self.design_doses, self.doses = self.doses, set()
        self.subject = study_subject(text) if not (self.pmids or self.registrations) else set()
        # A lower-case common noun in "the … study" is a descriptive
        # keyword, not a registered name. Keep numbered labels literal.
        for name in list(self.names):
            if name.isalpha() and name.islower() and len(name) >= 4:
                self.subject.update(terms(name))
                del self.names[name]
        self.topic = topic_words(text) if not (self.pmids or self.registrations or self.names) else set()
        self.sample_sizes = {a or b for a, b in _SAMPLE.findall(_digits(text))}

    @property
    def identified(self) -> bool:
        return bool(self.pmids or self.names or self.registrations or self.numbers or self.durations
                    or self.subject or self.topic or self.sample_sizes or self.design_doses)

    def _identity(self, citation: dict) -> bool:
        pmid = str(citation.get("pmid", ""))
        if self.pmids and pmid not in self.pmids:
            return False
        if self._title_match and pmid != self._title_match:
            return False
        if not (self.names or self.registrations or self.durations or self.subject or self.topic
                or self.sample_sizes or self.design_doses):
            return True
        if not pmid:
            return False
        if pmid in self._papers:
            return self._papers[pmid]
        title = citation.get("title", "").translate(_DASH)
        sections = [p for p in [citation, *self.siblings(pmid)] if str(p.get("pmid", "")) == pmid]
        if self.subject or self.topic or self.sample_sizes or self.design_doses:
            body, background = [title], []
            for p in sections:
                destination = background if _INTRO.match(p.get("heading", "")) else body
                destination.append(p["text"])
            context = "\n".join(body)
            words = declared_terms(context, background)
            if (not has_descriptors(self.subject, words) or (self.topic and self.topic.isdisjoint(words))
                    or (self.design_doses and not self.design_doses <= _doses(context))
                    or not all(_has_sample(context, n) for n in self.sample_sizes)):
                self._papers[pmid] = False
                return False

        def match(text, observed=()):
            if self.pooled:
                pooled = any(_POOLED_SOURCE.search(line) and not _NO_POOLING.search(line)
                             for line in text.splitlines())
                if not pooled:
                    return False
                text = _expand_series(text)
            return (
                (not self.registrations or bool(self.registrations & _registry(text)))
                and all(pattern.search(text) or _modified_acronym(self.question, name, text)
                        for name, pattern in self.names.items())
                and (not self.durations or self.durations.keys() <= (_times(text, design=True).keys() | set(observed)))
            )

        if match(title):
            self._papers[pmid] = True
            return True
        # Look for trial declarations in this paper only. Background mentions are not identity.
        pieces, followups = [title], set()
        for part in sections:
            if _INTRO.match(part.get("heading", "")):
                continue
            for sentence in SENTENCE_BREAK.split(part["text"]):
                # Registration footers can share a sentence with a conclusion.
                # Inspect only the parenthetical declaration, not its surrounding prose.
                for note in re.findall(r"\(([^()]+)\)\.?\s*$", sentence):
                    if _registry(note) and not _PRIOR.search(note):
                        pieces.append(note.translate(_DASH))
                followup = _FOLLOWED.search(sentence)
                if (followup and not _PRIOR.search(sentence[:followup.start()]) and not _PLAN.search(sentence)
                        and re.match(r"^(results?|findings)\b", part.get("heading", ""), re.I)):
                    measured = visits(sentence)
                    if len(measured) == 1:
                        followups.update(measured)
                if not _PRIOR.search(sentence) and (
                    _SETUP.match(part.get("heading", "")) or _registry(sentence)
                    or re.search(r"\b(?:trial|cohort|study|randomi[sz]ed|registration)\b", sentence, re.I)
                ):
                    pieces.append(sentence.translate(_DASH))
        declarations = "\n".join(pieces)
        # An observed follow-up can identify an unnamed study when its
        # declared duration is absent, never override a conflicting design.
        self._papers[pmid] = match(declarations, () if _times(declarations, design=True) else followups)
        return self._papers[pmid]

    def paper(self, citation: dict) -> bool:
        if self._identity(citation):
            return True
        self.rejected.setdefault("study_unconfirmed", set()).add(citation["passage_id"])
        return False

    def match_titles(self, papers: dict[str, list[dict]]) -> None:
        """Keep one paper when just one title contains all the study descriptors.

        Resolve the study before filtering visits. A missing result in that
        study must not cause the reader to switch to a different one.
        """
        if self._title_match or not self.topic or len(papers) < 2:
            return
        matches = {pid for pid, parts in papers.items()
                   if parts and self.topic <= terms(parts[0]["title"])}
        if len(matches) == 1:
            self._title_match = matches.pop()

    def _local_study(self, text: str) -> bool:
        """A paper can report several trials. An explicit local attribution takes priority."""
        text = text.translate(_DASH)
        if self.numbers and not self.numbers.intersection(_NUMBERED.findall(text)):
            return False
        if self.registrations and (ids := _registry(text)) and ids.isdisjoint(self.registrations):
            return False
        if self.pooled and len(self.names) > 1:
            text = _expand_series(text)
            named = [pattern.search(text) for pattern in self.names.values()]
            if any(named) and not all(named):
                return False
        if self.names and _names(text) and not any(pattern.search(text) for pattern in self.names.values()):
            return False
        return True

    def _eligible(self, text: str, heading: str) -> bool:
        if not self._local_study(text):
            return False
        if self.subgroup and not self._subgroup_result(text):
            return False
        if self.doses and not self._dose_result(text, heading):
            return False
        if not self.times:
            return True
        if _INTRO.match(heading) or _setup_only(heading, text) or _PLAN.search(text) or _REFERENCE.match(text):
            return False
        return self._compatible(set(visits(text)))

    def _dose_result(self, text: str, heading: str) -> bool:
        # A mention in the design cannot legitimize a different dose's result.
        if _INTRO.match(heading) or _setup_only(heading, text) or _PLAN.search(text):
            return False
        if re.match(r"^(?:the |our )?(?:study )?(?:design|protocol|plan)\b", text, re.I):
            return False
        if _ALLOCATION.match(text) and not re.search(r"[,;]|\b(?:and|who|but) (?:had|showed|achieved|reported)\b", text, re.I):
            return False
        return bool(self.doses & _doses(text))

    def _subgroup_result(self, text: str) -> bool:
        terms = {word.removesuffix("s") for word in re.findall(r"\w+", text.casefold())}
        return self.subgroup <= terms

    def _compatible(self, found: set[Visit]) -> bool:
        # A concurrent baseline-to-visit window may explain an explicit point estimate.
        # A window alone is not a measurement at its endpoint.
        shared = found & self.times.keys()
        return bool(shared) and all(
            start == 0 and (unit, None, end) in shared
            for unit, start, end in found - shared
        )

    def results(self, passage: dict) -> list[str]:
        return [s for s in evidence_spans(passage["text"]) if self._eligible(s, passage.get("heading", ""))]

    def observed_results(self, passage: dict) -> list[str]:
        """Require an actual observation before using another excerpt to describe the study."""
        heading = passage.get("heading", "")
        if _INTRO.match(heading):
            return []
        return [
            s for s in self.results(passage)
            if not _setup_only(heading, s) and not _PLAN.search(s)
            and (_OBSERVED.search(s) or re.search(r"\b(?:results?|findings|conclusions?)\b", heading, re.I))
        ]

    def accepts_passage(self, passage: dict) -> bool:
        if not self.paper(passage):
            return False
        if not self.results(passage):
            if self.doses and not any(self._dose_result(s, passage.get("heading", ""))
                                      for s in evidence_spans(passage["text"])):
                reason = "dose_unconfirmed"
            elif self.subgroup and not any(self._subgroup_result(s) for s in evidence_spans(passage["text"])):
                reason = "subgroup_unconfirmed"
            else:
                reason = "time_unconfirmed" if self.times else "study_unconfirmed"
            self.rejected.setdefault(reason, set()).add(passage["passage_id"])
            return False
        return True

    def allows(self, item: dict) -> bool:
        cites = item["citations"]
        if not cites or not all(self.paper(c) for c in cites):
            return False
        statement = item["statement"]
        selected_doses = self.doses & _doses(statement) if self.doses else set()
        if self.doses and not selected_doses:
            self.rejected.setdefault("dose_unconfirmed", set()).update(c["passage_id"] for c in cites)
            return False
        if self.subgroup and not self._subgroup_result(statement):
            self.rejected.setdefault("subgroup_unconfirmed", set()).update(c["passage_id"] for c in cites)
            return False
        if not self._local_study(statement):
            self.rejected.setdefault("study_unconfirmed", set()).update(c["passage_id"] for c in cites)
            return False
        claimed = set(visits(statement)) if self.times else set()
        if self.times and (not claimed and len(self.times) > 1 or claimed and not self._compatible(claimed)):
            self.rejected.setdefault("time_unconfirmed", set()).update(c["passage_id"] for c in cites)
            return False
        expected = claimed or self.times.keys()
        for c in cites:
            # The writer can copy a visit from the question. Require it in the source result.
            if exact_quote(statement, c["text"], question=self.question):
                if self._eligible(statement, c.get("heading", "")):
                    return True
            elif any(expected <= visits(s).keys() and (not selected_doses or selected_doses <= _doses(s))
                     for s in self.results(c)):
                return True
        reason = "time_unconfirmed" if self.times else "study_unconfirmed"
        self.rejected.setdefault(reason, set()).update(c["passage_id"] for c in cites)
        return False

    def finish(self, report: dict) -> dict:
        """Check the final wording too, including post-verification recovery and edits."""
        kept = [item for item in report["statements"] if self.allows(item)]
        flow = dict(report["workflow"])
        flow["study_scope"] = {
            "pmids": sorted(self.pmids), "registry_ids": sorted(self.registrations),
            "title_match": self._title_match,
            "names": list(self.names), "trial_numbers": sorted(self.numbers), "visits": list(self.times.values()),
            "pooled": self.pooled,
            "durations": list(self.durations.values()),
            "doses_micrograms": [str(n) for n in sorted(self.doses)],
            "design_doses_micrograms": [str(n) for n in sorted(self.design_doses)],
            "subgroup_terms": sorted(self.subgroup),
            "subject_terms": sorted(self.subject),
            "sample_sizes": sorted(self.sample_sizes),
            "rejected_passages": {why: sorted(ids) for why, ids in self.rejected.items()},
        }
        report = {**report, "workflow": flow}
        if not kept:
            timing = " at the requested time" if self.times else ""
            return {**report, "status": "insufficient_evidence", "statements": [], "limitations": [],
                    "reason": f"I couldn’t verify a result for that study{timing} in the available passages."}
        visible = [s for s in kept if not s.get("verbatim") or s.get("quote_for_question") == self.question]
        if len(self.times) > 1 and visible:
            covered = {time for s in visible for time in visits(s["statement"])}
            missing = [label for time, label in self.times.items() if time not in covered]
            if missing:
                report = {**report, "partial": True,
                          "unanswered_parts": list(dict.fromkeys([*report.get("unanswered_parts", []), *missing]))}
        return {**report, "statements": kept}
