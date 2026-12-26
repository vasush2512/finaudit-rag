"""Document ingestion & clause-aware recursive chunking with safe PDF parsing and filename sanitization."""
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .guardrails import sanitize_evidence_text

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
CLAUSE_RE = re.compile(
    r"^(?:Section\s+\d+[\w().-]*|Clause\s+\d+[\w().-]*|Rule\s+\d+[\w().-]*|\d+\.\d+\s+[A-Z].+)$"
)
PAGE_MARKER_RE = re.compile(r"^<!--\s*page:\s*(\d+)\s*-->$", re.IGNORECASE)
ALLOWED_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass(frozen=True)
class ParsedDocument:
    doc_id: str
    filename: str
    title: str
    category: str
    jurisdiction: str
    sha256: str
    page_count: int
    chunks: list[Document]


def compute_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal components, null bytes, and hidden leading dots."""
    raw = (filename or "").replace("\x00", "").replace("\\", "/").strip()
    base = Path(raw).name.strip()
    base = base.lstrip(".")
    # Replace control chars or unsafe characters while keeping readable filenames
    cleaned = re.sub(r"[^a-zA-Z0-9._ -]", "_", base).strip()
    if not cleaned or cleaned in {".", ".."} or not Path(cleaned).stem:
        raise ValueError("Invalid filename.")
    return cleaned[:160]


def extract_pages_from_bytes(filename: str, content: bytes) -> list[tuple[int, str]]:
    """Extract (page_number, text) tuples from PDF, Markdown, or plain text with safe error handling."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")

    if ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("Encrypted or password-protected PDFs are not supported.")
            pages: list[tuple[int, str]] = []
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append((idx, text))
        except ValueError:
            raise
        except (PyPdfError, Exception) as exc:
            raise ValueError(f"Invalid or corrupted PDF file: {type(exc).__name__}") from exc

        if not pages:
            raise ValueError("PDF contains no extractable text.")
        return pages

    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Document is empty.")

    pages = []
    cur_page = 1
    buf: list[str] = []
    for line in text.splitlines():
        m = PAGE_MARKER_RE.match(line.strip())
        if m:
            if buf:
                pages.append((cur_page, "\n".join(buf).strip()))
                buf = []
            cur_page = int(m.group(1))
        else:
            buf.append(line)
    if buf:
        pages.append((cur_page, "\n".join(buf).strip()))
    return [(p, t) for p, t in pages if t]


def _infer_title(filename: str, first_page_text: str) -> str:
    for line in first_page_text.splitlines()[:10]:
        s = line.strip()
        m = HEADING_RE.match(s)
        if m:
            return m.group(2).strip()[:120]
        if len(s) >= 8 and not s.startswith(("<!--", ">")):
            return s[:120]
    return Path(filename).stem.replace("_", " ").replace("-", " ").title()


def _infer_category(filename: str, text: str) -> str:
    blob = f"{filename} {text[:800]}".lower()
    if "digital lending" in blob or "lending" in blob or "kfs" in blob:
        return "RBI Digital Lending"
    if "kyc" in blob or "pmla" in blob or "v-cip" in blob:
        return "RBI KYC & AML"
    if "gst" in blob or "gstr" in blob or "e-invoic" in blob or "input tax credit" in blob:
        return "GST & Indirect Tax"
    if "upi" in blob or "payment aggregator" in blob or "escrow" in blob or "npci" in blob:
        return "Payments & UPI"
    if "audit" in blob or "internal financial control" in blob or "segregation of duties" in blob:
        return "Financial Audit & IFC"
    return "General Compliance"


def _split_block(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Sentence-aware recursive splitting keeping regulatory sentences intact."""
    clean = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(clean) <= chunk_size:
        return [clean] if clean else []

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9₹(\[])|\n\n+", clean)
    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > chunk_size:
            if current:
                chunks.append(" ".join(current).strip())
                current, cur_len = [], 0
            step = max(100, chunk_size - chunk_overlap)
            for i in range(0, len(sent), step):
                piece = sent[i : i + chunk_size].strip()
                if piece:
                    chunks.append(piece)
            continue

        add_len = len(sent) + (1 if current else 0)
        if cur_len + add_len > chunk_size and current:
            chunks.append(" ".join(current).strip())
            overlap_sents: list[str] = []
            ov_len = 0
            for prev in reversed(current):
                if ov_len + len(prev) > chunk_overlap and overlap_sents:
                    break
                overlap_sents.insert(0, prev)
                ov_len += len(prev) + 1
            current = overlap_sents + [sent]
            cur_len = sum(len(s) for s in current) + max(0, len(current) - 1)
        else:
            current.append(sent)
            cur_len += add_len

    if current:
        chunks.append(" ".join(current).strip())
    return chunks


def parse_and_chunk(
    filename: str,
    content: bytes,
    chunk_size: int = 650,
    chunk_overlap: int = 120,
    category: str | None = None,
    jurisdiction: str = "India",
) -> ParsedDocument:
    """Parse bytes into clause-aware LangChain Documents with rich compliance metadata."""
    safe_name = sanitize_filename(filename)
    sha = compute_sha256(content)
    doc_id = f"doc_{sha[:12]}"
    pages = extract_pages_from_bytes(safe_name, content)
    title = sanitize_evidence_text(_infer_title(safe_name, pages[0][1])) or Path(safe_name).stem
    resolved_category = (category or "").strip() or _infer_category(safe_name, pages[0][1])
    category_norm = resolved_category.lower()

    lc_chunks: list[Document] = []
    current_section = "Overview"
    chunk_seq = 0

    for page_num, page_text in pages:
        section_blocks: list[tuple[str, list[str]]] = []
        buf: list[str] = []

        for line in page_text.splitlines():
            stripped = line.strip()
            # Skip standalone editorial disclaimer blockquotes so they never pollute retrieval rank #1
            if stripped.startswith(">"):
                continue
            hm = HEADING_RE.match(stripped)
            if hm:
                if buf:
                    section_blocks.append((current_section, buf))
                    buf = []
                current_section = sanitize_evidence_text(hm.group(2).strip()[:100]) or "Overview"
            elif CLAUSE_RE.match(stripped) and len(stripped) <= 110:
                if buf:
                    section_blocks.append((current_section, buf))
                    buf = []
                current_section = sanitize_evidence_text(stripped[:100]) or "Overview"
                buf.append(stripped)
            else:
                buf.append(line)
        if buf:
            section_blocks.append((current_section, buf))

        for sec_title, sec_lines in section_blocks:
            block_text = sanitize_evidence_text("\n".join(sec_lines))
            if not block_text:
                continue
            for piece in _split_block(block_text, chunk_size, chunk_overlap):
                chunk_seq += 1
                chunk_id = f"{doc_id}_c{chunk_seq:03d}"
                enriched = f"[{sec_title}] {piece}" if not piece.startswith(sec_title) else piece
                lc_chunks.append(
                    Document(
                        page_content=enriched,
                        metadata={
                            "chunk_id": chunk_id,
                            "doc_id": doc_id,
                            "doc_title": title,
                            "filename": safe_name,
                            "category": resolved_category,
                            "category_norm": category_norm,
                            "jurisdiction": jurisdiction,
                            "section": sec_title,
                            "page": page_num,
                            "chunk_index": chunk_seq,
                        },
                    )
                )

    if not lc_chunks:
        raise ValueError("No valid text chunks could be extracted from document.")

    return ParsedDocument(
        doc_id=doc_id,
        filename=safe_name,
        title=title,
        category=resolved_category,
        jurisdiction=jurisdiction,
        sha256=sha,
        page_count=len(pages),
        chunks=lc_chunks,
    )
