"""Check whether a cited excerpt supports a drafted statement."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .adjustments import adjustment_terms, supports_adjustment
from .measurements import bind_outcomes
from .reader_wording import reader_wording
from .retrieval import MODEL_NAME as EMBEDDING_MODEL
from .retrieval import MODEL_REVISION as EMBEDDING_REVISION
from .retrieval import SENTENCE_BREAK, _load_model
from .study_reader import terms
from .study_scope import StudyScope, exact_quote

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
MODEL_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
DEFAULT_CHECKPOINT = Path("artifacts/models/nli-deberta-v3-small")
SUPPORT_THRESHOLD = 0.5
CONTRADICTION_THRESHOLD = 0.5
CLINICAL_ABBREVIATIONS = {
    "T2D": "type 2 diabetes",
    "BCRL": "breast cancer-related lymphedema",
    "SBP": "systolic blood pressure",
    "DBP": "diastolic blood pressure",
    "BP": "blood pressure",
    "hs-CRP": "high-sensitivity C-reactive protein",
    "SWS": "slow-wave sleep",
    "SOL": "sleep onset latency",
    "TST": "total sleep time",
}
PLAIN_GLOSS_PATTERN = re.compile(
    r"\s*\((?:the top number|the bottom number|muscle size|muscle growth|"
    r"difficulty initiating sleep|time to fall asleep|high-sensitivity C-reactive protein|"
    r"hs-CRP|deep sleep|slow-wave sleep|bad cholesterol|blood sugar)\)",
    re.I,
)
NUMBER_TOKEN = r"(?<![\w.,·])([+−-]?(?:\d+(?:[.,·]\d+)*|[.,·]\d+))"
PERCENT_PATTERN = re.compile(
    NUMBER_TOKEN + r"\s*(?:(?P<points>(?:percentage|per\s*cent|%)\s+points?\b)|%|per\s*cent\b)", re.I,
)
NUMBER_PATTERN = re.compile(NUMBER_TOKEN + r"(?!\w)")
AMOUNT_UNITS = {
    "milligram": "mg", "gram": "g", "kilogram": "kg", "serving": "serving",
    "minute": "min", "hour": "h", "point": "point",
}
UNIT_ALIASES = {
    alias: unit for name, unit in AMOUNT_UNITS.items() for alias in (name, name + "s", unit)
}
PER_AMOUNT_PATTERN = re.compile(
    r"\b(?:per|(?:for |with )?(?:each|every))\b[^\d.!?;]{0,72}"
    r"(\d+(?:[.,·]\d+)?)\s*-?\s*(" + "|".join(UNIT_ALIASES) + r")\b",
    re.I,
)
PER_DAY_PATTERN = re.compile(
    r"^\s*(?:/\s*(?:d|day)\b|(?:of [^\d.!?;,]{1,44}? )?(?:(?:a|per|each) day|daily)\b)",
    re.I,
)
DIRECTIONAL_RISK = re.compile(
    r"\b(?:reduc(?:e[ds]?|ing)|increas(?:e[ds]?|ing)|lower(?:s|ed|ing)?|higher|rais(?:e[ds]?|ing))"
    r"\s+(?:(?:a|an|the|relative|absolute)\s+)*(?:risk|odds|likelihood) of\s+([^,.;:()!?]+)", re.I,
)
OUTCOME_BOUNDARY = re.compile(r"\s+(?:and|or|but|in|among|with|after|during|compared|for|by|when|than|from|at)\b", re.I)
UNCERTAIN_EFFECT = re.compile(r"\b(?:uncertain|unclear|inconclusive|insufficient evidence)\b", re.I)
VERDICT_LABELS = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT")
DISTILBERT_MODEL = "distilbert/distilbert-base-uncased"
DISTILBERT_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
DISTILBERT_SHA256 = "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063"
DISTILBERT_BASE = Path("artifacts/models/distilbert-base-uncased")
DISTILBERT_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt")
VERIFIER_MODELS = ("mlp", "distilbert")
VERIFIER_BASES = {"mlp": (EMBEDDING_MODEL, EMBEDDING_REVISION), "distilbert": (DISTILBERT_MODEL, DISTILBERT_REVISION)}
PAIR_TOKENS = 256
MLP_HIDDEN_SIZE = 128
CHECKPOINT_VERSION = 1


class VerificationError(RuntimeError):
    """A problem loading the local citation checker."""


def _normalize_nli_terms(text: str, *, compares_muscle_size: bool) -> str:
    if compares_muscle_size:
        text = re.sub(r"\bbigger muscles\b", "greater muscle growth", text, flags=re.I)
        text = re.sub(r"\b(?:muscle hypertrophy|hypertrophic adaptations)\b", "muscle growth", text, flags=re.I)
    pattern = r"\b(" + "|".join(re.escape(key) for key in CLINICAL_ABBREVIATIONS) + r")\b"
    text = re.sub(pattern, lambda match: CLINICAL_ABBREVIATIONS[match[0]], text)
    text = re.sub(r"\bupper[- ]limb disability\b", "difficulty using the arm", text, flags=re.I)
    return PLAIN_GLOSS_PATTERN.sub("", text)


def _normalize_number(value: str) -> str:
    normalized = value.replace("−", "-").removeprefix("+").replace("·", ".")
    if "," in normalized:
        whole, fraction = normalized.split(",", 1)
        # Ambiguous grouping (such as 1,234) requires matching source notation.
        if not fraction.isdigit() or "." in whole or (len(fraction) == 3 and whole.lstrip("-") not in {"", "0"}):
            return normalized
        normalized = whole + "." + fraction
    if "." in normalized:
        whole, fraction = normalized.split(".", 1)
        whole = {"": "0", "-": "-0"}.get(whole, whole)
        return (whole + "." + fraction.rstrip("0")).rstrip(".")
    return normalized


def _check_percentage_grounding(passage: str, statement: str) -> str | None:
    """Detect percentages in a statement that do not appear as percentages in the passage."""
    def percentages(text: str) -> set[tuple[str, bool]]:
        return {(_normalize_number(m[1]), bool(m["points"])) for m in PERCENT_PATTERN.finditer(text)}

    statement_percents = percentages(statement)
    if not statement_percents:
        return None
    passage_percents = percentages(passage)
    passage_numbers = {_normalize_number(m.group(1)) for m in NUMBER_PATTERN.finditer(passage)}
    for pct in statement_percents:
        if pct not in passage_percents:
            # e.g., passage says "40 athletes" and statement says "40%"
            return "CONTRADICTED" if pct[0] in passage_numbers else "INSUFFICIENT"
    return None


def _numeric_anchors(claim: str, sentences: list[str]) -> list[str]:
    """Only reconsider a reported estimate if all its values coexist in one sentence."""
    def values(text):
        return {_normalize_number(m[1]) for m in NUMBER_PATTERN.finditer(text)}

    numbers = values(claim)
    if not numbers or not (PERCENT_PATTERN.search(claim) or re.search(r"\d[.·]\d", claim)):
        return []
    return [s for s in sentences if numbers <= values(s) and not _check_percentage_grounding(s, claim)]


def _percentage_basis_missing(passage: str, statement: str) -> bool:
    """Require an estimate's per-unit amount when the draft uses its percentage."""
    def amounts(text: str) -> set[tuple[str, str, bool]]:
        return {
            (
                _normalize_number(match[1]),
                UNIT_ALIASES[match[2].casefold()],
                bool(PER_DAY_PATTERN.match(text[match.end():])),
            )
            for match in PER_AMOUNT_PATTERN.finditer(text)
        }

    percents = {_normalize_number(m.group(1)) for m in PERCENT_PATTERN.finditer(statement)}
    if not percents:
        return False
    bases = {percent: [] for percent in percents}
    for sentence in SENTENCE_BREAK.split(passage):
        for match in PERCENT_PATTERN.finditer(sentence):
            percent = _normalize_number(match.group(1))
            if percent in bases:
                bases[percent].append(amounts(sentence))
    declared = amounts(statement)
    return any(
        candidates and all(candidate and candidate.isdisjoint(declared) for candidate in candidates)
        for candidates in bases.values()
    )


def _uncertain_outcome_sentences(sentences: list[str], claim: str) -> list[str]:
    """Keep a directional risk claim tied to the outcome the authors describe as uncertain."""
    direction = DIRECTIONAL_RISK.search(claim)
    if direction is None:
        return []
    outcome = OUTCOME_BOUNDARY.split(direction[1], maxsplit=1)[0].strip()
    if not outcome:
        return []
    named = re.compile(r"\b" + re.escape(outcome) + r"\b", re.I)
    matching = [text for text in sentences if named.search(text)]
    return matching if any(UNCERTAIN_EFFECT.search(text) for text in matching) else []


def _association_sentences(sentences: list[str], claim: str) -> list[str]:
    """A finding about one of several endpoints needs its own evidence window."""
    match = re.search(
        r"\bassociation (?:was (?:found|observed) )?between (.+?) and (.+?)[.?!]?$", claim, re.I,
    )
    if not match:
        return []
    exposure, outcome = match.groups()
    if re.search(r"[,;]|\b(?:and|or|but)\b", outcome, re.I):
        return []
    # Keep conflicting results about the same pair in scope. A title or an aim
    # naming both terms is not itself an association result.
    terms = [re.compile(r"\b" + re.escape(term) + r"\b", re.I) for term in (exposure, outcome)]
    related = [s for s in sentences if all(term.search(s) for term in terms)]
    if any(re.search(r"\b(?:associated|linked|association was|(?:found|observed) (?:no |an )?association|correlated)\b", s, re.I)
           for s in related):
        return related
    return []


def _uncertain_exposure_sentences(sentences: list[str], claim: str) -> list[str]:
    """Do not transfer a neighboring exposure's risk estimate to an unresolved one."""
    direction = DIRECTIONAL_RISK.search(claim)
    if not direction:
        return []
    exposure = re.split(r"\b(?:was|were|is|are|may|might|could|can|has|had)\b", claim[:direction.start()],
                        maxsplit=1, flags=re.I)[0].strip()
    exposure = re.sub(r"^(?:a |an |the |higher |greater |lower )+", "", exposure, flags=re.I)
    exposure = re.sub(r" (?:intake|consumption|use)$", "", exposure, flags=re.I)
    if not re.fullmatch(r"[\w-]+(?: [\w-]+){0,3}", exposure):
        return []
    named = re.compile(r"\b" + re.escape(exposure) + r"\b", re.I)
    related = [s for s in sentences if named.search(s)]
    if any(re.search(r"\bneeds? further investigation\b", s, re.I) for s in related):
        return related
    return []


def _align_uncertainty(claim: str, sentences: list[str]) -> str:
    """Match an author's uncertainty wording without dropping context from the claim."""
    match = re.search(
        r"\b(?:association of|effect of|result for) (?P<exposure>[\w-]+(?: [\w-]+){0,3}?)"
        r"(?: intake| consumption)?(?: (?:with|on) [^,;.]+?)? "
        r"(?P<qualifier>(?:is|was) (?:inconclusive|not conclusive))"
        r"(?: in (?:the|a) [^,;.]+)?\.?$", claim, re.I,
    )
    if not match:
        return claim
    exposure = re.compile(r"\b" + re.escape(match["exposure"]) + r"\b", re.I)
    for sentence in sentences:
        if exposure.search(sentence) and re.search(r"\bneeds? further investigation\b", sentence, re.I):
            start, end = match.span("qualifier")
            return claim[:start] + "needs further investigation" + claim[end:]
    return claim


def _combination_only(passage: str, statement: str) -> bool:
    """Check an explicit single-agent claim against a passage about a combination arm."""
    for match in re.finditer(r"\b([\w-]+)\s+(?:alone|monotherapy)\b", statement, re.I):
        agent = re.escape(match[1])
        combo = rf"\b{agent}\s*(?:\+|plus\b|combined with\b|in combination with\b)"
        single = rf"\b{agent}\s+(?:alone|monotherapy|by itself|versus|vs\.?|compared (?:with|to))\b"
        if re.search(combo, passage, re.I) and not re.search(single, passage, re.I):
            return True
    return False


def _compares_with_absent_arm(passage: str, claim: str) -> bool:
    """An explicitly absent comparison arm cannot provide a between-arm result."""
    absent = re.finditer(
        r"\b(?:(?:had|included|contained) no|there was no|without an?) "
        r"([\w-]+(?: [\w-]+){0,4}?) (?:group|arm)\b", passage, re.I,
    )
    for match in absent:
        comparator = re.escape(match[1])
        if re.search(r"\b(?:(?<!not )(?<!never )compared (?:with|to)|relative to|versus|vs\.?|than) "
                     rf"(?:an? |the )?{comparator}(?: (?:arm|group))?\b"
                     r"(?=\s*(?:[.,;:!?)]|$)|\s+(?:among|in|for|at|after|during)\b)", claim, re.I):
            return True
    return False


MULTIPLE_GROUPS = r"(?:three|four|five|six|seven|eight|nine|ten|[3-9]|\d{2,})"
GROUP_TEST = re.compile(
    rf"\b(among|across|between)\s+(?:(?:all|the|other|study|treatment|experimental|"
    rf"intervention|randomized|randomised)\s+)*(?:(two|both|2|{MULTIPLE_GROUPS})\s+)?(?:groups|arms)\b", re.I,
)
MULTI_ARM_DESIGN = re.compile(rf"\b(?:{MULTIPLE_GROUPS}\s+(?:[\w-]+\s+)?(?:groups|arms|cohorts)|tertiles|quartiles|quintiles)\b", re.I)
PAIRWISE = re.compile(r"\b(?:(?:compared (?:with|to)|relative to|versus|vs\.?)\s+|than\s+(?![\d.]))", re.I)
NAMED_BETWEEN = re.compile(r"\bbetween\s+((?:the )?[\w-]+(?: [\w-]+){0,4}?) and ((?:the )?[\w-]+)", re.I)
RESULT_COMPARISON = re.compile(r"\b(?:differ\w*|similar\w*|comparabl\w*|higher|lower|increas\w*|decreas\w*|chang\w*|reduc\w*|improv\w*)\b", re.I)
COMPARISON_WORDS = set("""
    a an the of in at to by on for or and from was were are is had have has there no none did not
    difference differences differ different similar similarly comparable significantly statistically
    significant observed found showed reported in terms among across between both all three two other
    groups group arms arm treatment experimental participants patients than compared with versus
    after before lower higher greater reduced increased decreased unchanged results number numbers
    during statistically trial study day days week weeks month months compared scores were
""".split())


def _comparison_terms(text: str) -> set[str]:
    # Keep names such as sodium-to-potassium distinct from sodium and potassium alone.
    return set(re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.casefold())) - COMPARISON_WORDS


def _omnibus(sentence: str, passage: str) -> bool:
    cue = GROUP_TEST.search(sentence)
    if not cue or (cue[2] or "").casefold() in {"two", "both", "2"}:
        return False
    return bool(cue[2] or MULTI_ARM_DESIGN.search(passage) or
                (cue[1].casefold() != "between" and not re.search(r"\b(?:both|two|2) (?:groups|arms)\b", passage, re.I)))


def _comparison_outcome(claim: str) -> str:
    claim = re.sub(r"^In (?:the |this )?[^,]+,\s*", "", claim, flags=re.I)
    # A leading comparator is often followed by the result in the next clause.
    claim = re.sub(r"^Compared (?:with|to) [^,]+,\s*", "", claim, flags=re.I)
    claim = PAIRWISE.split(claim, maxsplit=1)[0]
    subject = re.match(r"(.+?)\s+(?:showed|exhibited|had)\s+no (?:statistically )?(?:significant )?differences?\s+"
                       r"(?:in (?:the|group|arm|cohort)\b|for\b)", claim, re.I)
    if subject:
        return subject[1]
    return re.split(r"\b(?:differences? (?:in|for)|had (?:a |an )?(?:lower|higher))\s+", claim, flags=re.I)[-1]


def _changes_comparison_scope(passage: str, claim: str) -> bool:
    """Withhold a named pair when its endpoint was compared only across multiple arms."""
    if not GROUP_TEST.search(passage):
        return False
    pair = PAIRWISE.search(claim)
    named = NAMED_BETWEEN.search(claim) if RESULT_COMPARISON.search(claim) and not GROUP_TEST.search(claim) else None
    if not (pair or named):
        return False
    outcome = _comparison_terms(_comparison_outcome(claim))
    sentences = SENTENCE_BREAK.split(passage)
    omnibus = [outcome & _comparison_terms(s) for s in sentences
               if _omnibus(s, passage) and RESULT_COMPARISON.search(s) and not PAIRWISE.search(s)]
    tied = [terms for terms in omnibus if terms]
    if not tied:
        return False
    # A separately reported comparison can support the claim only for the same endpoint
    # and comparator. A sodium result next to a potassium result is insufficient.
    comparator = claim[pair.end():] if pair else named[2]
    comparator = re.split(r"[,.;]|\b(?:at|after|during|before)\b", comparator, maxsplit=1, flags=re.I)[0]
    identity = _comparison_terms(comparator)
    for s in sentences:
        if not (PAIRWISE.search(s) or (not GROUP_TEST.search(s) and NAMED_BETWEEN.search(s))):
            continue
        words = _comparison_terms(s)
        if identity <= words and all(terms <= words for terms in tied):
            return False
    return True


def _omnibus_evidence(sentences: list[str], passage: str, claim: str) -> list[str]:
    """Keep an omnibus finding tied to outcome-bearing results, away from arm definitions."""
    if not _omnibus(claim, passage) or not RESULT_COMPARISON.search(claim):
        return []
    terms = _comparison_terms(GROUP_TEST.sub("", _comparison_outcome(claim)))
    relevant = [s for s in sentences if terms & _comparison_terms(s) and RESULT_COMPARISON.search(s)]
    return relevant if any(_omnibus(s, passage) for s in relevant) else []


def _change_reported_as_level(passage: str, claim: str) -> bool:
    baseline_change = r"\b(?:change\w*|decreas\w*|increas\w*|reduc\w*|improv\w*)\b[^.;]{0,55}\bfrom baseline\b"
    if not (re.search(r"\b(?:lower|higher)\b", claim, re.I)
            and re.search(r"\b(?:at|on) (?:day|week|month|year) \d+\b", claim, re.I)
            and not re.search(r"\b(?:baseline|change|reduction|increase|decrease)\b", claim, re.I)):
        return False
    terms = _comparison_terms(_comparison_outcome(claim))
    return any(re.search(baseline_change, s, re.I) and terms & _comparison_terms(s) for s in SENTENCE_BREAK.split(passage))


def _subgroup_comparison_evidence(sentences: list[str], claim: str) -> list[str] | None:
    """A significant result in one subgroup alone cannot establish superiority."""
    comparison = re.search(
        r"\b(?:more|less|better|worse|greater|higher|lower) than (?:the )?"
        r"((?:(?:treatment|group|arm|drug) )?[\w-]+)", claim, re.I,
    )
    if not comparison or not any(
        re.search(r"\bsubgroup\b", sentence, re.I) and re.search(r"\bbut not (?:with|in|for)\b", sentence, re.I)
        for sentence in sentences
    ):
        return None
    comparator = re.escape(comparison[1])
    direct = re.compile(
        rf"\b(?:than|versus|vs\.?|compared (?:with|to))\s+(?:the )?{comparator}\b", re.I,
    )
    return [sentence for sentence in sentences if direct.search(sentence)]


def _sequence_probabilities(model, tokenizer, pairs: list[tuple[str, str]], max_length: int) -> list[list[float]]:
    import torch

    probabilities = []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(pairs), 8):
            batch = pairs[start:start + 8]
            passages, statements = zip(*batch, strict=True)
            inputs = tokenizer(
                list(passages), list(statements), truncation=True, padding=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            probabilities.extend(model(**inputs).logits.softmax(-1).tolist())
    return probabilities


class CitationVerifier:
    """Score source-to-statement support with a local NLI model."""

    review = None
    # Populated only on a checker owned by one question. Never cache a
    # decision about a citation, its title, or whether it answers the question.
    window_scores: dict[tuple[str, str], list[float]] | None = None

    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            ).to("cpu").eval()
        except OSError as exc:
            raise VerificationError(f"Could not load the local citation checker at {checkpoint}.") from exc
        indices = {label.casefold(): index for index, label in self.model.config.id2label.items()}
        try:
            self.label_indices = tuple(indices[label] for label in ("entailment", "contradiction", "neutral"))
        except KeyError as exc:
            raise VerificationError("The local checker does not have the expected NLI labels.") from exc

    def predict_probabilities(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        """Return probabilities in the shared verifier label order."""
        return [
            [row[index] for index in self.label_indices]
            for row in _sequence_probabilities(self.model, self.tokenizer, pairs, max_length=512)
        ]

    def score_pairs(self, pairs: list[tuple[str, str]], *, use_windows: bool = False) -> list[dict]:
        """Check ordered (passage, statement) pairs and return a verdict for each."""
        if not use_windows:
            return self._score_claims(pairs, use_windows=False)
        groups = [SENTENCE_BREAK.split(statement.strip()) for _, statement in pairs]
        atomic_pairs = [
            (passage, sentence) for (passage, _), group in zip(pairs, groups, strict=True)
            for sentence in group
        ]
        scores = iter(self._score_claims(atomic_pairs, use_windows=True))
        verdicts = []
        for (passage, _), group in zip(pairs, groups, strict=True):
            results = [(sentence, next(scores)) for sentence in group]
            # A supported sentence cannot supply evidence for a different assertion in the same draft.
            sentence, verdict = min(results, key=lambda result: (
                {"CONTRADICTED": 0, "INSUFFICIENT": 1, "SUPPORTED": 2}[result[1]["label"]],
                0 if result[1].get("reason") == "scope_mismatch" else 1,
                result[1]["score"] if result[1]["label"] == "SUPPORTED" else -result[1]["score"],
            ))
            if len(group) > 1 and verdict["label"] != "SUPPORTED":
                verdict = {**verdict, "unsupported_sentence": sentence}
            if any(_change_reported_as_level(passage, s) for s in group):
                verdict = {**verdict, "scope_warnings": ["change_vs_level"]}
            verdicts.append(verdict)
        return verdicts

    def _score_claims(self, pairs: list[tuple[str, str]], *, use_windows: bool, setup: str = "") -> list[dict]:
        inputs = []
        ranges = []
        for passage, statement in pairs:
            mismatch = None
            if use_windows:
                if _changes_comparison_scope(passage, statement):
                    ranges.append((len(inputs), len(inputs), passage, statement, "scope_mismatch"))
                    continue
                if _compares_with_absent_arm(passage, statement):
                    ranges.append((len(inputs), len(inputs), passage, statement, "absent_comparison_arm"))
                    continue
                if _combination_only(passage, statement):
                    ranges.append((len(inputs), len(inputs), passage, statement, "combination_only_evidence"))
                    continue
                passage, statement, mismatch = bind_outcomes(passage, statement)
                if not mismatch and (terms := adjustment_terms(statement)) and not supports_adjustment(passage, terms):
                    mismatch = "adjustment_missing"
                if mismatch:
                    ranges.append((len(inputs), len(inputs), passage, statement, mismatch))
                    continue
            excerpts = [passage]
            if use_windows:
                sentences = SENTENCE_BREAK.split(passage)
                focused = (_association_sentences(sentences, statement)
                           or _uncertain_exposure_sentences(sentences, statement)
                           or _uncertain_outcome_sentences(sentences, statement)
                           or _omnibus_evidence(sentences, passage, statement))
                direct = _subgroup_comparison_evidence(sentences, statement)
                if direct is not None:
                    if not direct:
                        ranges.append((len(inputs), len(inputs), passage, statement, "subgroup_comparison_missing"))
                        continue
                    excerpts = direct
                elif focused:
                    # Neighbouring endpoints can have different effect estimates in the same review.
                    excerpts = focused
                else:
                    excerpts.extend(sentences)
                    excerpts.extend(f"{a} {b}" for a, b in zip(sentences, sentences[1:]))
                if terms:
                    # An unadjusted result elsewhere in the paragraph cannot supply
                    # the effect of the adjusted model. Keep adjacent context only
                    # for a methods sentence that describes the model itself.
                    adjusted = [s for s in sentences if supports_adjustment(s, terms)]
                    for i, sentence in enumerate(sentences):
                        if sentence in adjusted and re.match(
                            r"^(?:(?:the |all |our )?(?:models?|analys[ei]s) (?:were|was|adjusted)|"
                            r"we (?:adjusted|controlled|accounted))\b", sentence, re.I,
                        ) and i + 1 < len(sentences):
                            adjusted.append(f"{sentence} {sentences[i+1]}")
                    excerpts = [e for e in excerpts if e in adjusted]
            if setup:
                # Apply all scope and measurement checks to the result first.
                # Never score a title or a Methods sentence as its own result.
                excerpts = [f"{setup} {text}" for text in excerpts]
            start = len(inputs)
            compares_muscle_size = bool(re.search(r"\bbigger muscles\b", statement, re.I))
            claim = _normalize_nli_terms(statement, compares_muscle_size=compares_muscle_size)
            if use_windows:
                claim = _align_uncertainty(claim, sentences)
            inputs.extend(
                (_normalize_nli_terms(text, compares_muscle_size=compares_muscle_size), claim)
                for text in dict.fromkeys(excerpts) if text.strip()
            )
            ranges.append((start, len(inputs), passage, statement, mismatch))

        # The title fallback and edits can reuse whole result sentences.
        # Score each distinct model input once, retaining the original order
        # and window boundaries for the independent citation decisions.
        scores = self.window_scores if use_windows and self.window_scores is not None else {}
        new = list(dict.fromkeys(pair for pair in inputs if pair not in scores))
        if new:
            scores.update(zip(new, self.predict_probabilities(new), strict=True))
        probabilities = [scores[pair] for pair in inputs]
        verdicts = []
        for start, end, passage, statement, mismatch in ranges:
            if mismatch:
                verdicts.append({"label": "INSUFFICIENT", "score": 1.0, "reason": mismatch})
                continue
            if start == end:
                verdicts.append({"label": "INSUFFICIENT", "score": 1.0})
                continue
            _, _, insufficient = probabilities[start]
            support = max(row[0] for row in probabilities[start:end])
            contradiction = max(row[1] for row in probabilities[start:end])
            # Catch percentage/unit hallucinations (e.g., "40 athletes" turned into "40%").
            if use_windows:
                numeric_flag = _check_percentage_grounding(passage, statement)
                if numeric_flag is not None:
                    verdicts.append({"label": numeric_flag, "score": max(contradiction, 0.9), "reason": "percentage_mismatch"})
                    continue
                if _percentage_basis_missing(passage, statement):
                    verdicts.append({"label": "INSUFFICIENT", "score": 1.0, "reason": "percentage_basis_missing"})
                    continue
            # A strong sentence-level contradiction outweighs weak partial overlap.
            if contradiction >= CONTRADICTION_THRESHOLD and contradiction > support:
                verdicts.append({"label": "CONTRADICTED", "score": contradiction})
            elif support >= SUPPORT_THRESHOLD:
                verdicts.append({"label": "SUPPORTED", "score": support})
            elif contradiction >= CONTRADICTION_THRESHOLD:
                verdicts.append({"label": "CONTRADICTED", "score": contradiction})
            else:
                verdicts.append({"label": "INSUFFICIENT", "score": insufficient})
        return verdicts

    def _with_study_setup(self, citation: dict, claim: str) -> tuple[dict, float] | None:
        """Recover a missing study description, without importing a different finding."""
        if not citation.get("pmid") or not citation.get("study_context") or len(SENTENCE_BREAK.split(claim)) != 1:
            return None
        scope = StudyScope(claim, lambda _: [])
        # Even if a visit or dose was scheduled, it must appear with the observed result.
        numbers = {_normalize_number(m[1]) for m in NUMBER_PATTERN.finditer(claim)}
        results = [
            sentence for sentence in scope.observed_results(citation)
            if numbers <= {_normalize_number(m[1]) for m in NUMBER_PATTERN.finditer(sentence)}
            and _comparison_terms(sentence) & _comparison_terms(claim)
        ]
        if not results:
            return None
        missing = terms(claim) - terms(citation["text"])
        choices = [
            c for c in citation["study_context"]
            if c.get("pmid") == citation["pmid"] and c.get("passage_id") != citation.get("passage_id")
            and terms(c["text"]) & missing
        ]
        if not choices:
            return None
        context = max(choices, key=lambda c: len(terms(c["text"]) & missing))
        setup = f"{citation.get('title', '')} {context['text']}".strip()
        scores = self._score_claims([(s, claim) for s in results], use_windows=True, setup=setup)
        if any(v["label"] == "CONTRADICTED" for v in scores):
            return None
        supported = [v["score"] for v in scores if v["label"] == "SUPPORTED"]
        if supported:
            return context, max(supported)
        return None

    def _check_statements(self, statements: list[dict]) -> tuple[list[dict], list[dict]]:
        pairs = [
            (citation["text"], item["statement"])
            for item in statements if not (item.get("verbatim") or item.get("edited_from_quote"))
            for citation in item["citations"]
        ]
        verdicts = iter(self.score_pairs(pairs, use_windows=True) if pairs else [])
        kept = []
        checks = []
        for item in statements:
            citations = []
            evaluated = []
            for citation in item["citations"]:
                if original := item.get("edited_from_quote"):
                    match = (original in SENTENCE_BREAK.split(citation["text"].strip())
                             and reader_wording(original, citation) == item["statement"])
                    verdict = {"label": "SUPPORTED" if match else "INSUFFICIENT", "score": 1.0,
                               "reason": "source_wording_match" if match else "source_wording_mismatch"}
                elif item.get("verbatim"):
                    match = exact_quote(item["statement"], citation["text"],
                                        question=item.get("quote_for_question", ""))
                    parent = item.get("quote_sentence")
                    if parent:
                        prefix, delimiter, _ = parent.partition(";")
                        match = bool(delimiter and item["statement"] == prefix and
                                     parent in SENTENCE_BREAK.split(citation["text"].strip()))
                    verdict = {
                        "label": "SUPPORTED" if match else "INSUFFICIENT",
                        "score": 1.0,
                        "reason": ("verbatim_clause_match" if parent else "verbatim_match") if match else "quote_not_in_passage",
                    }
                else:
                    verdict = next(verdicts)
                evaluated.append({"passage_id": citation.get("passage_id"), **verdict})
                if verdict["label"] == "SUPPORTED":
                    citations.append(citation)

            # If individual chunks missed context (e.g. population in title or sibling chunk),
            # check combined same-paper context when no individual citation contradicted the claim.
            if not (item.get("verbatim") or item.get("edited_from_quote") or citations) and not any(
                v["label"] == "CONTRADICTED" or v.get("reason") for v in evaluated
            ):
                by_pmid: dict[str, list[dict]] = {}
                for citation in item["citations"]:
                    key = citation.get("pmid") or citation.get("passage_id") or ""
                    by_pmid.setdefault(key, []).append(citation)
                can_add_setup = not any(v.get("scope_warnings") for v in evaluated)
                for group in by_pmid.values():
                    title = (group[0].get("title") or "").strip()
                    combined_text = " ".join(c["text"].strip() for c in group if c.get("text"))
                    if len(group) > 1 or (title and title not in combined_text):
                        premise = f"{title}. {combined_text}" if title else combined_text
                        combined_verdict = self.score_pairs([(premise, item["statement"])], use_windows=True)[0]
                        if combined_verdict["label"] == "CONTRADICTED" or combined_verdict.get("reason"):
                            can_add_setup = False
                        if combined_verdict["label"] == "SUPPORTED":
                            citations.extend(group)
                            for entry in evaluated:
                                if entry.get("passage_id") in {c.get("passage_id") for c in group}:
                                    entry["combined_paper_support"] = combined_verdict["score"]
                if not citations and can_add_setup:
                    for c, entry in zip(item["citations"], evaluated, strict=True):
                        match = self._with_study_setup(c, item["statement"])
                        if match:
                            context, score = match
                            citations.extend([c, context])
                            entry.update(context_passage_id=context["passage_id"], context_support=score)
                            break

            reviews = []
            if self.review and not (item.get("verbatim") or item.get("edited_from_quote")):
                claim = item["statement"]
                reconsider = not citations
                groups = {}
                for c, verdict in zip(item["citations"], evaluated, strict=True):
                    if reconsider:
                        # A model disagreement may be local to a different arm.
                        # Never override deterministic scope, unit or number checks.
                        if verdict.get("reason") or verdict.get("unsupported_sentence"):
                            continue
                        if not _numeric_anchors(claim, SENTENCE_BREAK.split(c["text"])):
                            continue
                    elif c not in citations:
                        continue
                    key = c.get("pmid") or c.get("passage_id") or c["text"]
                    groups.setdefault(key, []).append(c)
                if not reconsider:
                    for c in citations:
                        if c not in item["citations"]:
                            groups[c["pmid"]].append(c)
                citations = []
                for group in groups.values():
                    decision, selected = self.review(claim, group)
                    record = {**decision, "passage_ids": [c.get("passage_id") for c in group],
                              "reconsidered": reconsider, "accepted": False}
                    reviews.append(record)
                    if decision["decision"] == "unavailable" and not reconsider:
                        # The optional reviewer may not be installed. Retain the
                        # original check, without granting any new approvals.
                        record["fallback"] = "original_verdict"
                    elif decision["decision"] != "supported":
                        continue
                    if reconsider:
                        anchors = _numeric_anchors(claim, selected)
                        if not anchors:
                            continue
                        # An explicit contradiction in the actual result is a veto.
                        if not any(row[1] < CONTRADICTION_THRESHOLD for row in
                                   self.predict_probabilities([(s, claim) for s in anchors])):
                            continue
                    record["accepted"] = True
                    citations.extend(group)
            checks.append({"statement": item["statement"], "citations": evaluated, "kept": bool(citations),
                           **({"evidence_reviews": reviews} if reviews else {})})
            if citations:
                kept.append({**item, "citations": [
                    {k: v for k, v in c.items() if k != "study_context"} for c in citations
                ]})
        return kept, checks

    def verify(self, report: dict) -> dict:
        statements = report["statements"]
        if not statements:
            return report
        kept, checks = self._check_statements(statements)

        def paper(citation: dict) -> str:
            return citation.get("pmid") or citation.get("passage_id") or citation["text"]

        cited_papers = {paper(citation) for item in kept for citation in item["citations"]}
        limitations, limitation_checks = self._check_statements([
            {
                **item,
                "citations": [citation for citation in item["citations"] if paper(citation) in cited_papers],
                "verbatim": True,
            }
            for item in report.get("limitations", [])
            if isinstance(item, dict) and item.get("citations")
        ] if kept else [])
        result = {
            **report, "statements": kept,
            "verification": {
                "model": MODEL_NAME, "revision": MODEL_REVISION, "support_threshold": SUPPORT_THRESHOLD,
                "statements_checked": len(statements), "statements_withheld": len(statements) - len(kept),
                "verdicts": checks,
            },
        }
        if limitations:
            result["limitations"] = limitations
        else:
            result.pop("limitations", None)
        if limitation_checks:
            result["verification"]["limitation_verdicts"] = limitation_checks
        if not kept:
            result.update(
                status="insufficient_evidence",
                reason="The citation checker could not confirm the draft from the retrieved excerpts.",
            )
        return result


def mlp_features(encoder, pairs: list[tuple[str, str]]):
    import torch

    # Each pair uses [statement, passage, |statement - passage|, statement * passage].
    indices = {text: index for index, text in enumerate(dict.fromkeys(text for pair in pairs for text in pair))}
    embeddings = encoder.encode(
        list(indices), batch_size=16, show_progress_bar=False, normalize_embeddings=True, convert_to_tensor=True,
    )
    passages = embeddings[[indices[passage] for passage, _ in pairs]]
    statements = embeddings[[indices[statement] for _, statement in pairs]]
    return torch.cat((statements, passages, (statements - passages).abs(), statements * passages), dim=1)


def make_mlp(input_size: int):
    from torch import nn

    return nn.Sequential(
        nn.Linear(input_size, MLP_HIDDEN_SIZE), nn.ReLU(), nn.Dropout(0.15),
        nn.Linear(MLP_HIDDEN_SIZE, len(VERDICT_LABELS)),
    )


def load_distilbert_base(*, download: bool = False):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if download and not all((DISTILBERT_BASE / name).is_file() for name in DISTILBERT_FILES):
        from huggingface_hub import snapshot_download

        snapshot_download(
            DISTILBERT_MODEL, revision=DISTILBERT_REVISION, local_dir=DISTILBERT_BASE,
            allow_patterns=list(DISTILBERT_FILES), token=False,
        )
    try:
        with (DISTILBERT_BASE / "model.safetensors").open("rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != DISTILBERT_SHA256:
                raise VerificationError("The local DistilBERT weights do not match the pinned revision.")
        tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_BASE, local_files_only=True, trust_remote_code=False)
        id2label = dict(enumerate(VERDICT_LABELS))
        model = AutoModelForSequenceClassification.from_pretrained(
            DISTILBERT_BASE, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            num_labels=len(VERDICT_LABELS), id2label=id2label,
            label2id={label: index for index, label in id2label.items()},
        )
    except OSError as exc:
        raise VerificationError(f"Could not load the pinned DistilBERT base at {DISTILBERT_BASE}.") from exc
    return model, tokenizer


def distilbert_trainable_keys(model) -> set[str]:
    last_block = f"distilbert.transformer.layer.{model.config.n_layers - 1}."
    return {name for name, _ in model.named_parameters() if name.startswith((last_block, "pre_classifier.", "classifier."))}


class TrainedVerifier:
    """Restore a SciFact-trained classifier and score new text pairs on CPU."""

    def __init__(self, checkpoint: Path) -> None:
        from safetensors import SafetensorError, safe_open

        try:
            with safe_open(str(checkpoint), framework="pt", device="cpu") as saved:
                self.metadata = json.loads(saved.metadata()["verifier"])
                weights = {key: saved.get_tensor(key) for key in saved.keys()}
            self.kind = self.metadata["model"]
            if (
                self.metadata["format_version"] != CHECKPOINT_VERSION
                or tuple(self.metadata["labels"]) != VERDICT_LABELS
                or tuple(self.metadata["base"]) != VERIFIER_BASES[self.kind]
            ):
                raise VerificationError(f"Unsupported verifier checkpoint configuration in {checkpoint}.")
            if self.kind == "mlp":
                self.encoder = _load_model(local_files_only=True)
                input_size = 4 * self.encoder.get_embedding_dimension()
                self.model = make_mlp(input_size)
                self.model.load_state_dict(weights)
            else:
                self.model, self.tokenizer = load_distilbert_base()
                if weights.keys() != distilbert_trainable_keys(self.model):
                    raise VerificationError(f"Incomplete DistilBERT verifier weights in {checkpoint}.")
                self.model.load_state_dict(weights, strict=False)
            self.model.eval()
        except (OSError, RuntimeError, SafetensorError, KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, VerificationError):
                raise
            raise VerificationError(f"Could not load the trained verifier at {checkpoint}.") from exc

    def predict_probabilities(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        if self.kind == "distilbert":
            return _sequence_probabilities(self.model, self.tokenizer, pairs, max_length=PAIR_TOKENS)
        if not pairs:
            return []

        import torch

        with torch.inference_mode():
            features = mlp_features(self.encoder, pairs)
            return self.model(features).softmax(-1).tolist()

    def score(self, statement: str, passage: str) -> dict:
        if not statement.strip() or not passage.strip():
            raise VerificationError("Provide both a statement and an evidence passage.")
        probabilities = dict(zip(VERDICT_LABELS, self.predict_probabilities([(passage, statement)])[0], strict=True))
        label = max(probabilities, key=probabilities.get)
        return {"label": label, "score": probabilities[label], "probabilities": probabilities}
