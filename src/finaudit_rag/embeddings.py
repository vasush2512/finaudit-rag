"""LangChain-compatible deterministic semantic embedding layer with domain concept expansion.

Note: Uses zero-download signed feature hashing (unigrams + bigrams + char 4-grams +
regulatory concept vectors) implementing `langchain_core.embeddings.Embeddings` for
<5ms latency, deterministic CI, and zero external model download flakiness. Can be swapped
drop-in with neural `Embeddings` (e.g., BGE / Gemini `text-embedding-004`).
"""
import hashlib
import math
import re
from collections.abc import Sequence

import numpy as np
from langchain_core.embeddings import Embeddings

TOKEN_RE = re.compile(r"[a-zA-Z0-9₹%]+(?:[-/.][a-zA-Z0-9]+)*")

STOPWORDS = frozenset(
    {
        "in", "on", "at", "to", "of", "is", "by", "or", "as", "an", "be", "if",
        "it", "no", "up", "do", "so", "we", "he", "me", "us", "my", "am",
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "which", "who", "whom", "when",
        "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
        "other", "some", "such", "only", "own", "same", "than", "too", "very",
        "can", "will", "just", "should", "now", "into", "about", "under", "over",
        "must", "shall", "may", "also", "been", "being", "does", "did", "doing",
        "its", "their", "them", "they", "you", "your", "our", "out", "per",
        "within", "after", "before", "during", "between", "through", "without",
    }
)

# Domain synonym/concept clusters bridging everyday business phrasing <-> statutory terms
DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "kyc_rekyc": ("re-kyc", "periodic kyc", "kyc updation", "refresh customer identity", "high-risk", "low-risk", "medium-risk", "update kyc"),
    "vcip_video": ("v-cip", "video kyc", "video-based", "identity over video", "video call onboarding", "liveness", "deepfake", "geo-coordinates"),
    "pmla_str": ("pmla", "fiu-ind", "suspicious transaction", "str", "ctr", "tipping off", "money laundering", "laundering"),
    "itc_gst": ("input tax credit", "itc", "gstr-2b", "gstr-3b", "gstr-9", "section 16", "supplier payment", "180 days", "reversed"),
    "blocked_itc": ("section 17(5)", "blocked credit", "blocked credits", "food and beverages", "outdoor catering", "office catering", "club membership", "motor vehicles", "passenger transport", "free samples"),
    "einvoice_irn": ("e-invoice", "e-invoicing", "irn", "irp", "5 crore", "qr code", "section 122", "10,000"),
    "kfs_apr": ("key fact statement", "kfs", "annual percentage rate", "apr", "all-in cost", "hidden fees", "penal charges", "loan disclosure"),
    "cooling_off": ("cooling-off", "look-up period", "cancel loan", "exit loan", "exit window", "prepayment penalty", "changed mind"),
    "dla_privacy": ("contact list", "phone contacts", "phonebook", "call logs", "media storage", "mobile phone resources", "biometric", "stored exclusively on servers located within india", "india servers", "data localization"),
    "grievance_ombudsman": ("nodal grievance", "ombudsman", "rb-ios", "complaint", "escalate", "unresolved complaint", "30 days"),
    "upi_reversal": ("failed upi", "upi transaction", "auto-reversal", "t+1", "100 per day", "deducted", "debited", "not credited", "not refunded", "failed payment", "imps"),
    "escrow_pa": ("payment aggregator", "escrow account", "commingling", "mix customer funds", "mix merchant funds", "working capital", "net worth", "tokenisation", "coft", "card-on-file", "merchant settlement"),
    "cyber_certin": ("cert-in", "cybersecurity incident", "cyberattack", "data breach", "ransomware", "6 hours", "ict systems", "security logs", "hacked"),
    "ifc_sod": ("maker-checker", "segregation of duties", "dual authorization", "initiator", "approver", "vendor payout", "25,000", "three-tier", "5,00,000"),
    "edit_log_audit": ("edit log", "edit-log", "audit trail", "mca rule 3", "accounting software", "tamper-evident", "8 financial years", "section 128", "immutable"),
    "decimal_recon": ("decimal", "floating-point", "float", "rounding drift", "three-way reconciliation", "variance", "materiality", "priority-1"),
    "offboarding_uar": ("terminated", "offboarding", "ex-employee", "employee quits", "revoked", "4 hours", "user access review", "uar", "quarterly access"),
    "record_retention": ("retain", "retention", "preserve", "72 months", "6 years", "5 years", "8 financial years", "books of account", "keep records"),
}


def tokenize(text: str) -> list[str]:
    """Tokenize regulatory text preserving section numbers, amounts, and hyphenated codes."""
    raw = TOKEN_RE.findall((text or "").lower())
    return [tok for tok in raw if len(tok) > 1 and tok not in STOPWORDS]


def extract_concepts(text: str) -> set[str]:
    """Extract matched regulatory concept IDs from arbitrary text."""
    lowered = (text or "").lower()
    toks = set(tokenize(lowered))
    matched: set[str] = set()
    for concept, phrases in DOMAIN_SYNONYMS.items():
        for phrase in phrases:
            if " " in phrase:
                if phrase in lowered:
                    matched.add(concept)
                    break
            elif phrase in toks or (len(phrase) >= 5 and phrase in lowered):
                matched.add(concept)
                break
    return matched


def _stable_hash(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return idx, sign


class FinancialSemanticEmbeddings(Embeddings):
    """Deterministic L2-normalized dense embeddings implementing LangChain's Embeddings interface."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = (text or "").lower()
        tokens = tokenize(lowered)
        if not tokens:
            return vec.tolist()

        counts: dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1

        for tok, cnt in counts.items():
            w = 1.0 + math.log(cnt)
            if any(ch.isdigit() for ch in tok):
                w *= 1.3
            idx, sign = _stable_hash(f"u:{tok}", self.dim)
            vec[idx] += sign * w

            if len(tok) >= 4:
                padded = f"<{tok}>"
                for i in range(len(padded) - 3):
                    cg = padded[i : i + 4]
                    c_idx, c_sign = _stable_hash(f"c:{cg}", self.dim)
                    vec[c_idx] += c_sign * (0.24 * w)

        for i in range(len(tokens) - 1):
            bg = f"{tokens[i]}_{tokens[i + 1]}"
            b_idx, b_sign = _stable_hash(f"b:{bg}", self.dim)
            vec[b_idx] += b_sign * 1.2

        # Project matched compliance concepts strongly into orthogonal concept slots
        for concept in extract_concepts(lowered):
            for slot in range(5):
                idx, sign = _stable_hash(f"concept:{concept}:{slot}", self.dim)
                vec[idx] += sign * 2.1

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)
