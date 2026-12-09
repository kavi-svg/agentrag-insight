"""Tokenisation, sentence splitting and sentence-aware chunking."""
import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENT_RE = re.compile(r"(?<=[.!?])\s+")
STOPWORDS = frozenset(
    """a an the and or but if of to in on for with without by from as at is are was were be been being it its this that
    these those which who whom what when where why how do does did can could should would may might will shall not no
    than then so such into about over under between also more most other some any each both their there they them we
    you your our i he she his her""".split()
)


def stem(tok: str) -> str:
    """Tiny suffix stripper (reduces -> reduce, hallucinations -> hallucination)."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_RE.split(text.replace("\n", " ")) if s.strip()]


def chunk_text(text: str, max_words: int = 90, overlap_sentences: int = 1) -> list[str]:
    """Greedy sentence packing with sentence-level overlap so no fact is cut mid-sentence."""
    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    words = 0
    for sent in sentences:
        n = len(sent.split())
        if current and words + n > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            words = sum(len(s.split()) for s in current)
        current.append(sent)
        words += n
    if current:
        tail = " ".join(current)
        if not chunks or tail != chunks[-1]:
            chunks.append(tail)
    return chunks
