"""Bind explicit changes in a list of study outcomes to their own units and directions."""

import re
from dataclasses import dataclass
from decimal import Decimal

from .retrieval import SENTENCE_BREAK


UP = {"increased", "increase", "raised", "longer", "prolonged", "lengthened", "higher"}
DOWN = {"decreased", "decrease", "reduced", "reduction", "lowered", "shorter", "shortened", "lower", "cut"}
CHANGE = re.compile(r"\b(" + "|".join(sorted(UP | DOWN)) + r")\b", re.I)
ACTIVE = re.compile(r"\b(increased|raised|prolonged|lengthened|decreased|reduced|lowered|shortened)\s+", re.I)
CLAUSES = re.compile(r"\s*,?\s+with\s+|\s*(?:;|,)\s*|\s+and\s+", re.I)
DURATION = {"second": 1, "sec": 1, "s": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600, "h": 3600}
TIME_UNIT = r"(?:minutes?|mins?|hours?|hrs?|seconds?|secs?|h|s)"
TIME_AMOUNT = rf"\d+(?:[.·]\d+)?\s*{TIME_UNIT}"
AMOUNT = re.compile(
    r"(?<![\w.,+−-])(?P<number>\d+(?:[.·]\d+)?)\s*"
    rf"(?P<unit>{TIME_UNIT}|mm\s?Hg|mg/dL|mmol/L|bpm|mg|kg|g|%|points?)(?!\w)", re.I,
)
ITEM = re.compile(r"(?P<name>[\w -]+?)\s+(?:by|of)\s+(?P<amount>.+)", re.I)
LATENCY = re.compile(r"\b(?:sleep(?:[ -]onset)? latency|(?:the )?time (?:it (?:took|takes) )?to fall asleep)\b", re.I)
SLEEP_TIME = re.compile(r"\b(?:total sleep (?:time|duration)|sleep duration|time spent asleep)\b", re.I)
SLEEP_SPEED = re.compile(r"\b(fall|fell|falls) asleep (faster|sooner|more quickly|more slowly)\b", re.I)
SLEPT_CHANGE = re.compile(
    rf"\b(?P<verb>slept|sleep|sleeps)\s+(?:for\s+)?(?P<amount>{TIME_AMOUNT})\s+"
    r"(?P<direction>less|more|longer)\b(?!\s+(?:often|frequently|deeply))", re.I,
)
LESS_MORE_SLEEP = re.compile(rf"\b(?P<amount>{TIME_AMOUNT})\s+(?P<direction>less|more)\s+sleep\b", re.I)
TIME_TO_SLEEP = re.compile(
    rf"\b(?P<verb>it took|it takes|took|takes|take)\s+(?:(?P<amount>{TIME_AMOUNT})\s+)?"
    r"(?P<direction>longer|less(?: time)?|more time)\s+to fall asleep\b", re.I,
)
NEGATED = re.compile(r"\b(?:not|no|neither|nor|never|without)\b", re.I)
QUALIFIED = re.compile(r"\b(?:not|no|neither|nor|never|without|might|may|could|whether|if)\b", re.I)
GROUP_STOPWORDS = set("a an the of in at by for from among to group arm study subjects participants people patients".split())

# Keys name the owner of an effect estimate: a variability measure or an
# explicitly labelled analysis group. The reference group mentioned elsewhere
# in the sentence does not own the point estimate.
ESTIMATE_LABELS = {
    "SD": r"standard deviation|SD",
    "CV": r"coefficient of variation|CV",
    "ARV": r"average real variability|ARV",
    "VIM": r"variability independent of (?:the )?mean|VIM",
    "women": r"women|female participants|females",
    "men": r"men|male participants|males",
    "children": r"children|pediatric (?:patients|participants)",
    "adults": r"adults|adult (?:patients|participants)",
}
RATIO_KIND = r"(?:RR|HR|OR|relative risk|risk ratio|hazard ratio|odds ratio)"
POINT_ESTIMATE = re.compile(
    r"\b(?P<label>" + "|".join(ESTIMATE_LABELS.values()) + r")\s*[(\[:,]\s*"
    rf"(?P<kind>{RATIO_KIND})\s*(?:[=:]|of)?\s*(?P<value>\d+(?:[.·]\d+)?)\b", re.I,
)
ESTIMATE_CLAUSE = re.compile(rf",(?!(?:\s*(?:the\s+)?{RATIO_KIND})\b)|;|\b(?:and|whereas|versus|vs\.?|while|but)\b", re.I)


def _ratio_kind(text: str) -> str:
    name = text.casefold()
    return {"rr": "risk ratio", "relative risk": "risk ratio", "or": "odds ratio",
            "hr": "hazard ratio"}.get(name, name)


def per_unit_risk(sentence: str) -> tuple[str, str, str] | None:
    """Resolve a per-unit increase only when every reported interval agrees."""
    result = re.match(
        r"(?:The )?(?:hazard ratio|risk ratio|relative risk) for (?P<outcome>[\w -]+?) "
        r"per \d+(?:\.\d+)?\s*[\w/]+(?: \([^()]+\))? higher (?P<exposure>[\w -]+?) was (?P<estimates>.+)",
        " ".join(sentence.split()), re.I,
    )
    if not result:
        return None
    estimates = result["estimates"]
    # Keep intervals attached to their point estimates. A further estimate
    # without bounds, a second exposure, or an interaction needs separate review.
    if re.search(r"\b(?:per|lower|higher|but|except|interaction|whereas|respectively)\b", estimates, re.I):
        return None
    number = r"\d+(?:[.·]\d+)?"
    interval = re.compile(
        rf"({number})\s*\((?:95\s*%\s*CI[: ]*\s*)?({number})\s*[-–]\s*({number})\)", re.I,
    )
    matches = list(interval.finditer(estimates))
    if not matches or matches[0].start() or not re.search(r"95\s*%\s*CI", matches[0][0], re.I):
        return None
    if re.search(r"\d", interval.sub("", estimates)):
        return None
    directions = set()
    for match in matches:
        estimate, low, high = (Decimal(v.replace("·", ".")) for v in match.groups())
        if not 0 < low <= estimate <= high or low <= 1 <= high:
            return None
        directions.add("higher" if low > 1 else "lower")
    if len(directions) != 1:
        return None
    return result["exposure"], result["outcome"], directions.pop()


_DECIMAL = r"\d+(?:\.\d+)?"
_RISK_INTERVAL = re.compile(
    rf"\(RR\s*[:=]?\s*({_DECIMAL}),\s*95\s*%\s*CI\s*:?\s*\[?({_DECIMAL})\s*[-–]\s*"
    rf"({_DECIMAL})\]?,\s*P\s*=\s*(\d*\.\d+|1)\)", re.I,
)


def _bind_risk_interval(passage: str, claim: str) -> tuple[str, str | None]:
    """Check the reported numbers before testing an inconclusive association in words."""
    stats = _RISK_INTERVAL.search(claim)
    if not stats or claim[stats.end():].strip(". "):
        return claim, None
    association = re.fullmatch(
        r"(?P<exposure>[\w-]+(?: [\w-]+){0,3}?)(?P<unit> intake| consumption| use)? was not "
        r"(?:statistically )?significantly associated with (?P<outcome>[\w-]+(?: [\w-]+){0,3}) risk",
        claim[:stats.start()].strip(), re.I,
    )
    if not association:
        return claim, None
    estimate, low, high, p = map(Decimal, stats.groups())
    if not (0 < low <= estimate <= high and low < 1 < high and Decimal("0.05") < p <= 1):
        return claim, "inconsistent_null_estimate"

    # A list can give different intervals to adjoining exposures. Check all
    # four values against the same named item, never the paragraph as a whole.
    exposure = re.escape(association["exposure"])
    owner = re.compile(rf"(?:^|such as |including |, (?:and )?|; ){exposure}(?: intake| consumption| use)?\s*$", re.I)
    found = []
    for sentence in SENTENCE_BREAK.split(passage):
        for effect in _RISK_INTERVAL.finditer(sentence):
            if owner.search(sentence[:effect.start()]):
                found.append((sentence, tuple(map(Decimal, effect.groups()))))
    if not found:
        # Do not apply the list parser to other ways of reporting estimates.
        if not _RISK_INTERVAL.search(passage) or re.search(rf"\b{exposure}\b", passage, re.I):
            return claim, None
        return claim, "risk_interval_unconfirmed"
    if len(found) != 1 or found[0][1] != (estimate, low, high, p):
        return claim, "risk_interval_mismatch"
    sentence = found[0][0]
    outcome = re.escape(association["outcome"])
    endpoint = rf"\b(?:risk of {outcome}|{outcome} risk)\b"
    review_topic = endpoint + r"\s*:\s*(?:a |an )?(?:systematic review|meta-analysis)"
    if not re.search(endpoint, sentence, re.I):
        if re.search(r"\brisk\b", sentence, re.I) or not re.search(review_topic, passage, re.I):
            return claim, "risk_outcome_unconfirmed"
    if not re.search(r"\bneeds? further investigation\b", sentence, re.I):
        return claim, None
    subject = association["exposure"] + (association["unit"] or "")
    return f"The association of {subject} with {association['outcome']} risk needs further investigation.", None


def _estimate_label_mismatch(passage: str, claim: str) -> bool:
    """Check explicit point estimates independently of confidence limits and p-values."""
    labels = {}
    for match in POINT_ESTIMATE.finditer(passage):
        value = Decimal(match["value"].replace("·", "."))
        owner = next(pattern for pattern in ESTIMATE_LABELS.values() if re.fullmatch(pattern, match["label"], re.I))
        labels.setdefault(value, []).append((owner, _ratio_kind(match["kind"])))
    if not labels:
        return False
    observed_owners = {owner for candidates in labels.values() for owner, _ in candidates}
    for clause in ESTIMATE_CLAUSE.split(claim):
        for number in re.finditer(r"(?<![\w.])\d+(?:[.·]\d+)?(?![\w.\d])", clause.rstrip(".")):
            candidates = labels.get(Decimal(number[0].replace("·", ".")))
            if not candidates:
                continue
            explicit = {pattern for pattern in observed_owners
                        if re.search(rf"\b(?:{pattern})\b", clause, re.I)}
            kinds = {_ratio_kind(m[0]) for m in re.finditer(rf"\b{RATIO_KIND}\b", clause, re.I)
                     if m[0] != "or"}
            if not any(explicit == {owner} and (not kinds or kinds == {kind}) for owner, kind in candidates):
                return True
    return False


def _outcome_name(text: str) -> str:
    return LATENCY.sub("sleep onset latency", SLEEP_TIME.sub("total sleep time", text))


def _sleep_speed(match: re.Match) -> str:
    verb = {"fall": "experience", "fell": "experienced", "falls": "experiences"}[match[1].casefold()]
    direction = "longer" if match[2].casefold() == "more slowly" else "shorter"
    return f"{verb} {direction} sleep onset latency"


def _sleep_change(match: re.Match) -> str:
    """Give a plain-language change the same endpoint name as the source for NLI."""
    direction = "reduction" if match["direction"].casefold().startswith("less") else "increase"
    verb = (match.groupdict().get("verb") or "").casefold()
    endpoint = "sleep onset latency" if match.re is TIME_TO_SLEEP else "total sleep time"
    if verb.startswith("it "):
        prefix = "there was " if verb == "it took" else "there is "
    else:
        prefix = {"slept": "had ", "took": "had ", "takes": "has ", "sleeps": "has ",
                  "sleep": "have ", "take": "have ", "": ""}[verb]
    article = "a" if direction == "reduction" else "an"
    quantity = f" of {match['amount']}" if match["amount"] else ""
    return f"{prefix}{article} {direction} in {endpoint}{quantity}"


def _value(match: re.Match) -> tuple[Decimal, str]:
    value = Decimal(match["number"].replace("·", "."))
    unit = match["unit"].casefold().replace(" ", "")
    if unit != "s":
        unit = unit.removesuffix("s")
    return (value * DURATION[unit], "seconds") if unit in DURATION else (value, unit)


@dataclass(frozen=True)
class Measurement:
    name: str
    verb: str
    amount: str
    value: tuple[Decimal, str]


def _measures(sentence: str) -> tuple[str, list[Measurement]]:
    """Read complete outcome-and-amount clauses. Preserve sentences with unparsed qualifiers."""
    first = ACTIVE.search(sentence)
    if not first or not first.start() or QUALIFIED.search(sentence):
        return "", []
    subject = sentence[:first.start()].strip()
    parts = CLAUSES.split(sentence[first.start():].rstrip(".!? "))
    verb = ""
    values = []
    for part in parts:
        part = re.sub(r"^(?:a|an)\s+", "", part, flags=re.I)
        change = CHANGE.match(part)
        if change:
            word = change[0].casefold()
            verb = {"increase": "increased", "decrease": "decreased", "reduction": "reduced"}.get(word, word)
            part = re.sub(r"^\s*(?:in\s+)?", "", part[change.end():], flags=re.I)
        item = ITEM.fullmatch(part)
        if not verb or not item or not (amount := AMOUNT.fullmatch(item["amount"])):
            return "", []
        name = item["name"].strip()
        if CHANGE.search(name):
            return "", []
        values.append(Measurement(name, verb, item["amount"], _value(amount)))
    return subject, values


def bind_outcomes(passage: str, claim: str) -> tuple[str, str, str | None]:
    """Return an outcome-specific NLI premise, hypothesis, and any explicit measurement mismatch."""
    if _estimate_label_mismatch(passage, claim):
        return passage, claim, "estimate_label_mismatch"
    normalized_claim, mismatch = _bind_risk_interval(passage, claim)
    if mismatch or normalized_claim != claim:
        return passage, normalized_claim, mismatch
    sentences = SENTENCE_BREAK.split(passage)
    parsed = [_measures(sentence) for sentence in sentences]
    if not any(len(results) > 1 for _, results in parsed):
        return passage, claim, None
    normalized = TIME_TO_SLEEP.sub(_sleep_change, claim)
    normalized = SLEPT_CHANGE.sub(_sleep_change, normalized)
    normalized = LESS_MORE_SLEEP.sub(_sleep_change, normalized)
    normalized = SLEEP_SPEED.sub(_sleep_speed, _outcome_name(normalized))
    clauses = CLAUSES.split(normalized)
    # For each claimed endpoint record the source sentences that agree or conflict.
    matches_by_claim: dict[tuple[str, str], list[tuple[int, bool]]] = {}
    changed = False
    for index, (subject, results) in enumerate(parsed):
        relevant = []
        for result in results:
            name = _outcome_name(result.name)
            mention = re.compile(r"\b" + re.escape(name) + r"\b", re.I)
            for clause in clauses:
                if not mention.search(clause) or NEGATED.search(clause):
                    continue
                directions = {m[0].casefold() in UP for m in CHANGE.finditer(clause)}
                amounts = list(AMOUNT.finditer(clause))
                if len(directions) != 1 or len(amounts) > 1:
                    continue
                key = (clause, name.casefold())
                same_direction = (result.verb in UP) in directions
                same_amount = not amounts or _value(amounts[0]) == result.value
                matches_by_claim.setdefault(key, []).append((index, same_direction and same_amount))
                relevant.append((result, name))
        if len(relevant) == 1:
            result, name = relevant[0]
            sentences[index] = f"{subject} {result.verb} {name} by {result.amount}."
            changed = True
    supported_indices = set()
    other_arm_indices = set()
    for (clause, _), observations in matches_by_claim.items():
        supported = {index for index, agrees in observations if agrees}
        if not supported:
            return passage, claim, "outcome_measurement_mismatch"
        supported_indices.update(supported)
        conflicts = {index for index, agrees in observations if not agrees}
        if conflicts:
            # A number from a different study arm cannot rescue the named arm's result.
            named = set(re.findall(r"[^\W\d_]+", clause.casefold())) - GROUP_STOPWORDS
            matching_groups = {word for i in supported for word in re.findall(r"\w+", parsed[i][0].casefold())}
            other_groups = {word for i in conflicts for word in re.findall(r"\w+", parsed[i][0].casefold())}
            if named.isdisjoint(matching_groups - other_groups) or named.intersection(other_groups - matching_groups):
                return passage, claim, "ambiguous_outcome_measurement"
            other_arm_indices.update(conflicts)
    if changed:
        excluded = other_arm_indices - supported_indices
        return " ".join(sentence for i, sentence in enumerate(sentences) if i not in excluded), normalized, None
    return passage, claim, None
