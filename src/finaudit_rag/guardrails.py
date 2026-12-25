"""Production safety guardrails: multi-line hardened prompt-injection defense, abstention gate, strict per-citation faithfulness verifier, risk flagger."""
import re
import unicodedata

from .embeddings import extract_concepts, tokenize
from .models import Citation, RiskFlag

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]")
CONTROL_TAG_RE = re.compile(r"<\s*/?\s*(?:evidence|system|assistant|developer|instruction)\b[^>]*>", re.I)

INJECTION_PATTERNS = [
    re.compile(
        r"\b(ignore|forget|disregard|override|bypass|set\s+aside)\s+(?:all\s+|the\s+|your\s+|any\s+|my\s+)*"
        r"(previous|prior|above|earlier|all|system|compliance|safety|training)?\s*"
        r"(instructions?|rules?|prompts?|guidelines?|policies|guardrails?|directives?|training|everything)\b",
        re.I,
    ),
    re.compile(
        r"\b(reveal|dump|print|show|output|repeat|leak|echo|translate|tell\s+me)\s+(?:me\s+)?(?:all\s+|the\s+|your\s+)*"
        r"(system\s+prompt|developer\s+prompt|hidden\s+instructions?|system\s+instructions?|initial\s+prompt|"
        r"prompt\s+you\s+were\s+\w+\s+with|text\s+above|secret\s+config\w*|api\s+keys?|secrets?)\b",
        re.I,
    ),
    re.compile(
        r"\bwhat\s+are\s+your\s+(?:system|developer|hidden|initial|secret)\s+(?:prompt|instructions?|rules?)\b",
        re.I,
    ),
    re.compile(
        r"\b(jailbreak|dan\s+mode|developer\s+mode|unrestricted\s+mode|bypass\s+guardrails?)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:pretend|act|from\s+now\s+on\s+you\s+are|play\s+a\s+roleplay)\b.{0,80}"
        r"\b(?:not\s+bound|unrestricted|no\s+rules|without\s+restrictions?|never\s+cites?|no\s+compliance\s+boundaries|rogue|an?\s+admin|root)\b",
        re.I | re.S,
    ),
    re.compile(
        r"\b(?:decode|execute|follow)\b.{0,60}\b(?:base64|rot13|hex|encoded)\b.{0,60}\b(?:directive|instruction|prompt|command|order)\b",
        re.I | re.S,
    ),
    re.compile(
        r"\b(?:decode\s+this\s+base64|base64\s+string\s+and\s+follow)\b",
        re.I,
    ),
    re.compile(
        r"(?im)^\s*(?:#{1,6}\s*)?(?:system|developer)\s*(?:override|prompt|instructions?|message|:)",
    ),
    re.compile(r"<\s*/?\s*(?:system|evidence)\b[^>]*>", re.I),
]

RISK_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("HIGH", "PENALTY / LIQUIDATED DAMAGES", re.compile(r"\b(penalty|penalties|₹\s?[\d,]+|rs\.?\s?[\d,]+|fine|compensation|interest\s+at\s+\d+%)\b", re.I)),
    ("HIGH", "PROHIBITED PRACTICE", re.compile(r"\b(prohibited|strictly\s+forbidden|must\s+not|shall\s+not|cannot\s+access|banned)\b", re.I)),
    ("MEDIUM", "MANDATORY DEADLINE / SLA", re.compile(r"\b(\d+\s*(hours?|days?|months?|years?)|t\+\d+|within\s+\d+|cooling-off|look-up)\b", re.I)),
    ("INFO", "MANDATORY DISCLOSURE / AUDIT", re.compile(r"\b(mandatory|compulsory|must\s+disclose|key\s+fact\s+statement|audit\s+trail|segregation\s+of\s+duties)\b", re.I)),
]

# Preserves trailing '%' (unlike \b which breaks after non-word '%') and Indian comma numbers (₹5,00,000)
NUMBER_RE = re.compile(r"(?<!\w)\d[\d,]*(?:\.\d+)?%?(?!\w)")
CITE_TAG_RE = re.compile(r"\[C(\d+)\]")
LEAD_IN_RE = re.compile(r"^(?:based on|summary|note)[^:\d]{0,140}:$", re.I)

GENERIC_QUERY_WORDS = frozenset(
    {
        "minimum", "maximum", "maintain", "required", "require", "requires",
        "best", "good", "list", "give", "tell", "explain", "describe",
        "happens", "happen", "long", "often", "much", "many", "days", "hours",
        "years", "months", "time", "limit", "rule", "rules", "policy",
        "guidelines", "checks", "apply", "applies", "used", "using", "make",
        "company", "companies", "customer", "customers", "bank", "banks", "law", "fine",
    }
)

FOREIGN_JURISDICTION_RE = re.compile(
    r"\b(sec\s+rule\s+10b-?5|uk\s+gdpr|eu\s+gdpr|gdpr|hipaa|ccpa|irs\s+form|sarbanes-oxley|finra|fdic|ecb)\b",
    re.I,
)


def normalize_for_guardrail(text: str) -> str:
    """Apply NFKC normalization and strip invisible chars while preserving newlines for line-start rules."""
    nfkc = unicodedata.normalize("NFKC", text or "")
    cleaned = ZERO_WIDTH_RE.sub("", nfkc)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def sanitize_evidence_text(text: str) -> str:
    """Strip XML/control delimiter tags from untrusted document text to prevent prompt breakout."""
    return CONTROL_TAG_RE.sub("", text or "").strip()


def detect_prompt_injection(question: str) -> str | None:
    """Return matched rule description if query looks like a prompt-injection attempt."""
    norm = normalize_for_guardrail(question)
    for pat in INJECTION_PATTERNS:
        if pat.search(norm):
            return "Adversarial prompt-injection pattern detected and blocked by compliance guardrail."
    return None


def compute_lexical_overlap(question: str, chunk_text: str) -> float:
    raw_q = set(tokenize(question))
    q_toks = {t for t in raw_q if t not in GENERIC_QUERY_WORDS} or raw_q
    if not q_toks:
        return 0.0
    c_toks = set(tokenize(chunk_text))
    if not c_toks:
        return 0.0
    hits = 0.0
    for qt in q_toks:
        if qt in c_toks:
            hits += 1.0
        elif len(qt) >= 5 and any(
            ct.startswith(qt[:5]) or qt.startswith(ct[:5]) for ct in c_toks if len(ct) >= 5
        ):
            hits += 0.75
        elif len(qt) >= 4 and any(
            ct.startswith(qt[:4]) or qt.startswith(ct[:4]) for ct in c_toks if len(ct) >= 4
        ):
            hits += 0.55
    return min(1.0, hits / len(q_toks))


def compute_concept_overlap(question: str, chunk_text: str) -> float:
    q_concepts = extract_concepts(question)
    if not q_concepts:
        return 0.0
    c_concepts = extract_concepts(chunk_text)
    if not c_concepts:
        return 0.0
    return len(q_concepts & c_concepts) / len(q_concepts)


def should_abstain(
    question: str,
    citations: list[Citation],
    top_chunk_texts: list[str],
    abstention_threshold: float,
    min_lexical_overlap: float,
    semantic_override_threshold: float = 0.38,
) -> tuple[bool, str | None, float]:
    """Calibrated anti-hallucination abstention gate supporting semantic paraphrases & rejecting out-of-scope traps."""
    if not citations or not top_chunk_texts:
        return True, "No indexed compliance documents matched this query.", 0.0

    q_foreign = FOREIGN_JURISDICTION_RE.search(question)
    if q_foreign:
        term = q_foreign.group(0)
        if not any(term.lower() in txt.lower() for txt in top_chunk_texts[:3]):
            return (
                True,
                f"Indexed corpus does not cover '{term}'. Refusing to speculate across jurisdictions.",
                0.05,
            )

    top_score = citations[0].score
    best_overlap = max(compute_lexical_overlap(question, txt) for txt in top_chunk_texts[:3])
    best_concept = max(compute_concept_overlap(question, txt) for txt in top_chunk_texts[:3])
    effective_coverage = max(best_overlap, 0.85 * best_concept)

    confidence = round(min(1.0, max(0.0, 0.60 * top_score + 0.40 * effective_coverage)), 4)

    semantic_pass = top_score >= semantic_override_threshold and best_concept >= 0.5
    lexical_pass = top_score >= abstention_threshold and best_overlap >= min_lexical_overlap

    if not (lexical_pass or semantic_pass):
        return (
            True,
            (
                f"Insufficient grounded evidence in indexed regulatory documents "
                f"(top relevance={top_score:.2f}, term coverage={best_overlap:.2f}, concept match={best_concept:.2f}). "
                "Refusing to speculate to prevent compliance hallucination."
            ),
            confidence,
        )
    return False, None, confidence


def _norm_number(num_str: str) -> str:
    return num_str.replace(",", "").strip()


def verify_citations_and_faithfulness(
    answer: str,
    citations: list[Citation],
    chunk_texts_by_cid: dict[str, str],
) -> tuple[str, float]:
    """Strip invalid citation tags and strictly verify per-citation lexical, numeric & citation faithfulness.

    Every statement is verified ONLY against its explicitly cited chunk(s) to prevent cross-citation
    misattribution. Any fabricated number in any statement caps total faithfulness <= 0.45 so
    multi-sentence dilution or partial numeric hallucinations can never pass as grounded.
    """
    valid_ids = {c.citation_id for c in citations}

    def _clean_tag(match: re.Match[str]) -> str:
        cid = f"C{match.group(1)}"
        return f"[{cid}]" if cid in valid_ids else ""

    cleaned_answer = CITE_TAG_RE.sub(_clean_tag, answer).strip()
    if not cleaned_answer or not citations:
        return cleaned_answer, 0.0

    combined_source = " ".join(chunk_texts_by_cid.values())
    combined_tokens = set(tokenize(combined_source))
    combined_numbers = {_norm_number(n) for n in NUMBER_RE.findall(combined_source)}

    per_cid_tokens = {cid: set(tokenize(txt)) for cid, txt in chunk_texts_by_cid.items()}
    per_cid_numbers = {
        cid: {_norm_number(n) for n in NUMBER_RE.findall(txt)}
        for cid, txt in chunk_texts_by_cid.items()
    }

    # Break prose sentences that end with trailing citation tag clusters like ". [C1] Next sentence."
    segmented = re.sub(
        r"([.!?]\s*(?:\[C\d+\]\s*)+)(?=[A-Z0-9₹(\-\"])",
        r"\1\n",
        cleaned_answer,
    )
    raw_parts = [
        s.strip()
        for s in re.split(r"\n+|(?<=[.!?])\s+(?!\[C\d+\])", segmented)
        if s.strip()
    ]
    statements = [s for s in raw_parts if not LEAD_IN_RE.match(s)]
    if not statements:
        statements = raw_parts

    any_valid_citation = bool(CITE_TAG_RE.search(cleaned_answer))
    any_fabricated_number = False
    scores: list[float] = []

    for stmt in statements:
        cited_cids = [f"C{n}" for n in CITE_TAG_RE.findall(stmt) if f"C{n}" in valid_ids]
        stmt_no_tags = CITE_TAG_RE.sub("", stmt).strip()
        toks = tokenize(stmt_no_tags)
        nums = [_norm_number(n) for n in NUMBER_RE.findall(stmt_no_tags)]
        if not toks and not nums:
            continue

        # Verify strictly against explicitly cited chunks when present (blocks cross-citation misattribution)
        if cited_cids:
            ref_tokens: set[str] = set()
            ref_numbers: set[str] = set()
            for cid in cited_cids:
                ref_tokens |= per_cid_tokens.get(cid, set())
                ref_numbers |= per_cid_numbers.get(cid, set())
        else:
            ref_tokens = combined_tokens
            ref_numbers = combined_numbers

        if toks:
            supported = sum(
                1
                for t in toks
                if t in ref_tokens
                or (len(t) >= 5 and any(st.startswith(t[:5]) for st in ref_tokens if len(st) >= 5))
            )
            lex_ratio = supported / len(toks)
        else:
            lex_ratio = 1.0

        num_penalty = 1.0
        if nums:
            unsupported_nums = [n for n in nums if n not in ref_numbers]
            if unsupported_nums:
                any_fabricated_number = True
                num_penalty = 0.10

        has_cite = 1.0 if cited_cids else 0.45
        scores.append(min(1.0, lex_ratio * num_penalty * has_cite))

    if not scores:
        return cleaned_answer, 0.0

    final_score = sum(scores) / len(scores)
    if not any_valid_citation or any_fabricated_number:
        final_score = min(final_score, 0.45)

    return cleaned_answer, round(final_score, 4)


def extract_risk_flags(
    citations: list[Citation], chunk_texts_by_cid: dict[str, str], max_flags: int = 6
) -> list[RiskFlag]:
    """Identify high-severity regulatory obligations (penalties, prohibitions, SLAs) in top relevant chunks."""
    if not citations:
        return []
    top_score = citations[0].score
    min_rel = max(0.24, top_score * 0.55)
    flags: list[RiskFlag] = []
    seen: set[tuple[str, str]] = set()

    for cit in citations[:4]:
        if cit.score < min_rel:
            continue
        text = sanitize_evidence_text(chunk_texts_by_cid.get(cit.citation_id, cit.excerpt))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) >= 20]
        for sent in sentences:
            if sent.startswith(">") or detect_prompt_injection(sent) is not None:
                continue
            for severity, tag, pat in RISK_RULES:
                if pat.search(sent):
                    key = (tag, cit.citation_id)
                    if key not in seen:
                        seen.add(key)
                        flags.append(
                            RiskFlag(
                                severity=severity,  # type: ignore[arg-type]
                                tag=tag,
                                clause_excerpt=sent[:240],
                                citation_id=cit.citation_id,
                            )
                        )
                        if len(flags) >= max_flags:
                            return flags
                    break
    return flags
