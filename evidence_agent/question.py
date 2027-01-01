"""Analyze user questions into structured clinical facets, synonyms, and search plans."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QUESTION_START = re.compile(
    r"^(?:what|how|does|do|did|can|could|is|are|was|were|will|would|should|which|why|when|where|who)\b",
    re.I,
)

ANIMAL_POPULATIONS = {
    "rats": re.compile(r"\b(?:rats|rat (?:models?|pups?)|wistar|sprague[ -]dawley)\b", re.I),
    "mice": re.compile(r"\b(?:mice|mouse models?|murine)\b", re.I),
    "rabbits": re.compile(r"\brabbits?\b", re.I),
    "animals": re.compile(r"\b(?:animals|animal (?:models?|studies)|rodents?|monkeys)\b", re.I),
}
HUMAN_POPULATION = re.compile(
    r"(?<!not )(?<!never )\b(?:in|among) (?:humans|people|patients|children|"
    r"(?:(?:healthy|human|older|young|U\.?S\.?) )?adults)\b"
    r"|\b\d+(?:[,\u2009\u202f ]\d{3})*\s+(?:(?:healthy|older|young)\s+)?"
    r"(?:participants|patients|volunteers|adults|children|women|men)\b"
    r"|\b(?:individuals|participants) in (?:parallel(?:-group)? )?"
    r"(?:RCTs?\b|randomi[sz]ed (?:controlled )?(?:clinical )?trials?\b)",
    re.I,
)
LAB_MODELS = re.compile(r"\b(?:in vitro|cell cultures?|cultured cells|cell lines?)\b", re.I)


def animal_population(text: str) -> str | None:
    matches = [name for name, pattern in ANIMAL_POPULATIONS.items() if pattern.search(text)]
    if "animals" in matches and len(matches) > 1:
        matches.remove("animals")
    return matches[0] if len(matches) == 1 else "animals" if matches else None


def asks_about_people(question: str) -> bool:
    return bool(HUMAN_POPULATION.search(question)) or animal_population(question) is None


def study_populations(title: str, abstract: str, mesh_terms: list[str] | tuple[str, ...] = ()) -> tuple[bool, str | None]:
    """Identify human participants and preclinical study populations independently."""
    context = f"{title}\n{abstract}"
    humans = "Humans" in mesh_terms or bool(HUMAN_POPULATION.search(context))
    animals = animal_population(context) or ("animals" if "Animals" in mesh_terms else None)
    return humans, animals or ("lab models" if LAB_MODELS.search(context) else None)


def nonhuman_study_population(title: str, abstract: str) -> str | None:
    humans, nonhuman = study_populations(title, abstract)
    return None if humans else nonhuman


PREVALENCE_QUESTION = re.compile(
    r"^(?:is|are|was|were) (?P<outcome>[\w -]+?) (?:more|less) (?:common|frequent|prevalent) "
    r"(?:in|among) (?P<group>women|men|children|adults|people|patients|individuals) "
    r"(?:with|diagnosed with) (?P<condition>[\w -]+?)[?.! ]*$", re.I,
)


def prevalence_question(question: str) -> re.Match | None:
    match = PREVALENCE_QUESTION.fullmatch(question.strip())
    if match and not re.search(r"\b(?:than|versus|or|compared)\b", match["condition"], re.I):
        return match
    return None


def prevalence_finding(item: dict, scope: re.Match) -> bool:
    """Require the named outcome and condition in the reported population result."""
    sentence = item["statement"].casefold()
    source = " ".join(f"{c.get('title', '')} {c['text']}" for c in item["citations"]).casefold()
    def aliases_for(name: str) -> str:
        term = name.lower().strip()
        aliases = [term]
        # Use an acronym only if the cited source actually defines it.
        aliases.extend(re.findall(r"\b" + re.escape(term) + r"\s*\(([a-z]{2,8})\)", source))
        return "(?:" + "|".join(map(re.escape, aliases)) + ")"

    if not re.search(rf"\b{aliases_for(scope['outcome'])}\b", sentence):
        return False
    demographics = {"women": r"women|woman|females?", "men": r"men|man|males?",
                    "children": r"children|child|pediatric|paediatric", "adults": r"adults?"}
    group = demographics.get(scope["group"].lower(), r"people|patients?|individuals?|participants?|women|men|adults?|children")
    condition = aliases_for(scope["condition"])
    # Require the diagnosis in the population role. Merely mentioning both
    # conditions also matches the inverse question, which has a different denominator.
    return bool(re.search(
        rf"\b(?:{group})\s+(?:(?:living |diagnosed )?with|who (?:have|had))\s+"
        rf"(?:and without\s+)?{condition}\b|\b(?:{group})\s+{condition}\s+patients?\b",
        sentence,
    ))

# Curated lay-to-clinical and clinical-abbreviation mappings used for both
# query expansion (finding the right papers) and verifier normalization
# (preventing false rejections of faithful plain-language paraphrases).
CLINICAL_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("bigger muscles", "muscle hypertrophy"),
    ("muscle growth", "muscle hypertrophy"),
    ("muscle size", "muscle hypertrophy"),
    ("strength training", "resistance training"),
    ("lifting weights", "resistance training"),
    ("weight training", "resistance training"),
    ("trouble falling asleep", "difficulty initiating sleep sleep onset latency"),
    ("how quickly", "sleep onset latency"),
    ("time to fall asleep", "sleep onset latency"),
    ("deep sleep", "slow-wave sleep"),
    ("top number", "systolic blood pressure"),
    ("bottom number", "diastolic blood pressure"),
    ("high blood pressure", "hypertension"),
    ("irregular heartbeat", "cardiac arrhythmias atrial fibrillation"),
    ("spine fractures", "vertebral fractures"),
    ("difficulty using the arm", "upper-limb disability"),
    ("arm function", "upper-limb disability"),
    ("vein grafts", "saphenous vein graft"),
    ("kidney stones", "nephrolithiasis"),
    ("blood sugar", "blood glucose HbA1c"),
    ("high-sensitivity c-reactive protein", "hs-CRP"),
    ("bad cholesterol", "LDL cholesterol"),
    ("good cholesterol", "HDL cholesterol"),
    ("heart rate at rest", "resting heart rate"),
    ("premature birth", "preterm birth"),
    ("low birth weight", "low birthweight"),
    ("depressive symptoms", "depression"),
    ("anxiety symptoms", "anxiety"),
)

# Phrases containing "and" that represent a SINGLE compound concept/population/intervention
# rather than two separate outcomes to answer independently.
COMPOUND_AND_PHRASES = (
    "aerobic and strength",
    "aerobic and resistance",
    "strength and aerobic",
    "children and adolescents",
    "overweight and obesity",
    "overweight or obesity",
    "type 2 diabetes and overweight",
    "sleep disorders and later depression",
    "risk for or living with",
    "placebo or no intervention",
    "safety and efficacy",
    "benefits and harms",
    "exercise and comparison",
    "intervention and control",
    "treatment and control",
    "sets and gains",
)

COMPARISON_MARKERS = re.compile(
    r"\b(?:versus|vs\.?|compared\s+(?:with|to)|(?:more|less|better|worse)\s+than|"
    r"in\s+the\s+same\s+way|compare\s+for|or\s+mainly)\b",
    re.I,
)
ASSOCIATION_MARKERS = re.compile(
    r"\b(?:link(?:ed)?|associat(?:ed|ion)|correlat(?:ed|ion)|predict(?:s|ed)?|risk\s+of|both\s+directions)\b",
    re.I,
)
MECHANISM_MARKERS = re.compile(
    r"\b(?:how\s+does|how\s+do|mechanism|why\s+does|why\s+do)\b",
    re.I,
)
EFFECT_MARKERS = re.compile(
    r"\b(?:prevent|reduce|lower|increase|improve|help|affect|lead\s+to|reverse|cure|change|what\s+happened|what\s+did)\b",
    re.I,
)

# Patterns that split genuinely two-part outcome/target clauses.
OUTCOME_SPLIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "... lower LDL cholesterol and reduce disease in the vein grafts ..."
    re.compile(
        r"\b(?P<a>(?:lower|reduce|increase|improve|affect|prevent|change)\s+[^?,.;]{3,55}?)"
        r"\s+and\s+"
        r"(?P<b>(?:lower|reduce|increase|improve|affect|prevent|change)\s+[^?,.;]{3,65})",
        re.I,
    ),
    # "... about X and Y" / "... to X and Y" / "... with X and Y" / "... in X and Y"
    re.compile(
        r"\b(?P<prep>about|to|for|with|on|in)\s+(?P<a>[^?,.;]{3,45}?)\s+and\s+(?P<b>[^?,.;]{3,55}?)(?:\s+(?:in|for|of|than|over|after|during)\b|[?.!]|$)",
        re.I,
    ),
    # "... X versus/vs Y ..."
    re.compile(
        r"(?P<a>[^?,.;]{3,45}?)\s+(?:versus|vs\.?)\s+(?P<b>[^?,.;]{3,45})",
        re.I,
    ),
    # "... X or mainly Y"
    re.compile(
        r"\b(?P<a>(?:bigger|greater|more|less)\s+[^?,.;]{3,40}?)\s+or\s+(?:mainly\s+)?(?P<b>(?:bigger|greater|more|less)\s+[^?,.;]{3,40})",
        re.I,
    ),
    # "... in both directions"
    re.compile(
        r"\blink\s+between\s+(?P<a>[^?,.;]{3,40}?)\s+and\s+(?P<b>[^?,.;]{3,40}?)\s+in\s+both\s+directions\b",
        re.I,
    ),
)

POPULATION_PATTERN = re.compile(
    r"\b(?:in|for)\s+((?:healthy\s+|older\s+|u\.?s\.?\s+|pregnant\s+|undergraduate\s+|very\s+elderly\s+)*"
    r"(?:adults|children(?:\s+and\s+adolescents)?|adolescents|preschoolers|patients|participants|people|individuals|women|men|students)\b"
    r"(?:\s+(?:with|without|who|whose|at\s+risk\s+for|living\s+with)\b[^?,.;]{0,70})?)",
    re.I,
)


class QuestionAnalysis(BaseModel):
    """Structured understanding of the user's question or claim."""

    model_config = ConfigDict(extra="forbid")

    raw_question: str
    is_question: bool
    intent: Literal["comparison", "effect", "association", "mechanism", "factual", "claim_check"]
    population: str | None = None
    sub_questions: list[str] = Field(default_factory=list)
    clinical_expansions: dict[str, str] = Field(default_factory=dict)
    search_queries: list[str] = Field(default_factory=list)
    is_multipart: bool = False


def _detect_intent(text: str, *, is_question: bool) -> Literal[
    "comparison", "effect", "association", "mechanism", "factual", "claim_check"
]:
    if not is_question:
        return "claim_check"
    if COMPARISON_MARKERS.search(text):
        return "comparison"
    if ASSOCIATION_MARKERS.search(text):
        return "association"
    if MECHANISM_MARKERS.search(text):
        return "mechanism"
    if EFFECT_MARKERS.search(text):
        return "effect"
    return "factual"


def _extract_population(text: str) -> str | None:
    match = POPULATION_PATTERN.search(text)
    if not match:
        return None
    cleaned = match.group(1).strip(" ?,.;:")
    return cleaned or None


def _find_clinical_expansions(text: str) -> dict[str, str]:
    lowered = text.casefold()
    found: dict[str, str] = {}
    for lay, clinical in CLINICAL_SYNONYMS:
        if lay in lowered:
            found[lay] = clinical
    return found


def _is_compound_phrase(a: str, b: str, full_text: str) -> bool:
    combined = f"{a.strip()} and {b.strip()}".casefold()
    lowered = full_text.casefold()
    for phrase in COMPOUND_AND_PHRASES:
        if phrase in combined or (phrase in lowered and (a.strip().casefold() in phrase and b.strip().casefold() in phrase)):
            return True
    return False


def _extract_sub_questions(text: str, population: str | None) -> list[str]:
    stripped = text.strip().rstrip("?.! ")
    if not stripped:
        return []

    # Special case: bidirectional link questions ("link between A and B in both directions")
    bidir = OUTCOME_SPLIT_PATTERNS[-1].search(stripped)
    if bidir:
        a = bidir.group("a").strip()
        b = bidir.group("b").strip()
        return [
            f"Does {a} increase the risk of {b}?",
            f"Does {b} increase the risk of {a}?",
        ]

    # Special case: "children and adults" comparative question ("in the same way")
    if re.search(r"\bchildren\s+and\s+adults\b", stripped, re.I) and COMPARISON_MARKERS.search(stripped):
        base = re.sub(r"\bchildren\s+and\s+adults\b", "{group}", stripped, flags=re.I)
        return [base.format(group="children"), base.format(group="adults")]

    # Special case: "How did X and Y compare for Z?"
    comp_pair = re.search(
        r"\bhow\s+did\s+(?P<a>[^?,.;]{2,35}?)\s+and\s+(?P<b>[^?,.;]{2,35}?)\s+compare\s+(?P<rest>[^?.!]+)",
        stripped,
        re.I,
    )
    if comp_pair:
        a, b, rest = comp_pair.group("a").strip(), comp_pair.group("b").strip(), comp_pair.group("rest").strip()
        return [f"{a} {rest}", f"{b} {rest}"]

    # Both attributes in "people whose X and Y were normal" define one subgroup.
    population_start = stripped.casefold().find(population.casefold()) if population else -1
    relative = re.search(r"\bwhose\b", population or "", re.I)
    # General outcome/comparison splits
    for pattern in OUTCOME_SPLIT_PATTERNS[:-1]:
        match = pattern.search(stripped)
        if not match:
            continue
        if relative and population_start >= 0 and relative.start() <= match.end("a") - population_start < len(population):
            continue
        part_a = match.group("a").strip(" ?,.;:")
        part_b = match.group("b").strip(" ?,.;:")
        if not part_a or not part_b or part_a.casefold() == part_b.casefold():
            continue
        if _is_compound_phrase(part_a, part_b, stripped):
            continue
        # Avoid splitting tiny stopword fragments
        if len(part_a.split()) < 1 or len(part_b.split()) < 1:
            continue
        # Re-attach core topic prefix/population so each sub-question is self-contained
        prefix = stripped[:match.start()].strip(" ,;:")
        prep = (match.groupdict().get("prep") or "").strip()
        anchor = f"{prefix} {prep}".strip() if (prefix and len(prefix.split()) <= 14) else prep
        q1 = f"{anchor} {part_a}".strip() if anchor else part_a
        q2 = f"{anchor} {part_b}".strip() if anchor else part_b
        if population and population.casefold() not in q1.casefold():
            q1 = f"{q1} ({population})"
        if population and population.casefold() not in q2.casefold():
            q2 = f"{q2} ({population})"
        if q1.casefold() != q2.casefold():
            return [q1, q2]

    return [text.strip()]


def _build_search_queries(
    raw_question: str,
    sub_questions: list[str],
    expansions: dict[str, str],
) -> list[str]:
    queries: list[str] = [raw_question.strip()]
    if expansions:
        extra_terms = " ".join(dict.fromkeys(expansions.values()))
        expanded = f"{raw_question.strip().rstrip('?.! ')} {extra_terms}".strip()
        if expanded.casefold() != queries[0].casefold():
            queries.append(expanded)
    if len(sub_questions) > 1:
        for sub in sub_questions:
            cleaned = sub.strip()
            if cleaned and cleaned.casefold() not in {q.casefold() for q in queries}:
                queries.append(cleaned)
    return queries[:4]


def analyze_question(claim: str) -> QuestionAnalysis:
    """Parse a user question or claim into structured facets and search queries."""
    cleaned = " ".join(claim.strip().split())
    if not cleaned:
        return QuestionAnalysis(
            raw_question="",
            is_question=False,
            intent="claim_check",
            sub_questions=[],
            search_queries=[],
            is_multipart=False,
        )
    is_question = cleaned.endswith("?") or bool(QUESTION_START.match(cleaned))
    intent = _detect_intent(cleaned, is_question=is_question)
    population = _extract_population(cleaned)
    expansions = _find_clinical_expansions(cleaned)
    sub_questions = _extract_sub_questions(cleaned, population)
    search_queries = _build_search_queries(cleaned, sub_questions, expansions)
    return QuestionAnalysis(
        raw_question=cleaned,
        is_question=is_question,
        intent=intent,
        population=population,
        sub_questions=sub_questions,
        clinical_expansions=expansions,
        search_queries=search_queries,
        is_multipart=len(sub_questions) > 1,
    )
