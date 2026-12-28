"""Text cleaning rules (clean step).

Each rule is small and separate, so it is easy to read, change, or disable.
"""

import html
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from langchain_core.documents import Document

from masking import mask_pii
from safety import detect_injection, neutralize

SIMILARITY_THRESHOLD = 0.8  # 0-1; from here on two documents count as similar

# Only known tags, so text such as "5 < 7" or "<nama>" stays intact.
_TAG = re.compile(
    r"</?(?:p|br|div|span|b|i|u|strong|em|font|table|tr|td|th|ul|ol|li|h[1-6])\b[^<>\n]*>",
    re.IGNORECASE,
)
# Only when the WHOLE line is a page marker, not an ordinary sentence.
_PAGE_MARKER = re.compile(
    r"^(?:[^\n|]{0,60}\|)?[ \t]*Halaman \d+ dari \d+[ \t]*(?:\n|\Z)", re.IGNORECASE | re.MULTILINE
)
_BROKEN_WORD = re.compile(r"([^\W\d_]+)-[ \t]*\n[ \t]*([^\W\d_]+)")
_EXTRA_SPACE = re.compile(r"(?<=\S)(?:[ \t\u00a0]{2,}|[\t\u00a0])(?=\S)|[ \t\u00a0]+$", re.MULTILINE)
_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")


def _join_word(match: re.Match[str]) -> str:
    left, right = match.groups()
    # "berturut-/turut" is a reduplicated word: the hyphen must stay.
    reduplicated = left.lower().endswith(right.lower()) or right.lower().startswith(left.lower())
    return f"{left}-{right}" if reduplicated else left + right


def clean_text(text: str) -> tuple[str, dict[str, int]]:
    """Return the cleaned text and the number of changes per rule.
    Rule names are shown to the user, so they stay in Indonesian."""
    counts: dict[str, int] = {}
    text, counts["tag HTML dihapus"] = _TAG.subn("", text)
    unescaped = html.unescape(text)  # &amp; becomes &, &nbsp; becomes a space
    counts["kode HTML diubah"] = len(re.findall(r"&#?\w+;", text)) if unescaped != text else 0
    text = unescaped
    text, counts["penanda halaman dihapus"] = _PAGE_MARKER.subn("", text)
    text, counts["kata terputus disambung"] = _BROKEN_WORD.subn(_join_word, text)
    text, counts["spasi berlebih dirapikan"] = _EXTRA_SPACE.subn(
        lambda m: " " if m.end() < len(m.string) and m.string[m.end()] != "\n" else "", text
    )
    text, counts["baris kosong berlebih dihapus"] = _EXTRA_BLANK_LINES.subn("\n\n", text)
    return text.strip(), {rule: n for rule, n in counts.items() if n}


def _words(text: str) -> list[str]:
    """Words without case or punctuation differences. "Rp50.000" stays whole."""
    return re.findall(r"\w+(?:[.,:/-]\w+)*|[<>%]", text.lower())


def compare(old: list[str], new: list[str]) -> tuple[float, list[str]]:
    """Similarity 0-1 based on word order, and the list of differing parts."""
    matcher = SequenceMatcher(None, old, new, autojunk=False)
    differences = [
        f"'{' '.join(old[a1:a2])}' menjadi '{' '.join(new[b1:b2])}'"
        for kind, a1, a2, b1, b2 in matcher.get_opcodes()
        if kind != "equal"
    ]
    return matcher.ratio(), differences


@dataclass
class CleanReport:
    """Cleaning notes for one document, used in the terminal and the run log."""

    source: str
    before: str
    after: str
    changes: dict[str, int] = field(default_factory=dict)
    masked: dict[str, int] = field(default_factory=dict)
    duplicate_of: str | None = None  # set when the document is dropped as a duplicate
    similar: list[str] = field(default_factory=list)  # warnings; the document is kept
    injection: list[str] = field(default_factory=list)  # sentences resembling AI instructions

    def summary(self) -> str:
        parts = [f"{n} {rule}" for rule, n in self.changes.items()]
        parts += [f"{n} {kind} disamarkan" for kind, n in self.masked.items()]
        if self.injection:
            parts.append(f"DIKARANTINA, mirip perintah untuk AI ({'; '.join(self.injection)})")
        if self.duplicate_of:
            parts.append(f"DIBUANG, isinya sama dengan {self.duplicate_of}")
        parts += self.similar
        return "; ".join(parts) or "tidak ada perubahan"


def clean_documents(
    docs: list[Document], *, clean: bool = True, mask: bool = True, guard_injection: bool = True
) -> tuple[list[Document], list[CleanReport]]:
    """Clean, mask, then check for duplicate documents.

    Only documents with the same active status are compared, so an old copy
    cannot cause the active document to be dropped.

    - All words identical: dropped automatically.
    - Only similar: NOT dropped, just flagged. The difference can matter, e.g. an
      old and a new tariff, and the program cannot know which one applies.
    """
    kept: list[Document] = []
    reports: list[CleanReport] = []
    words_by_status: dict[bool, dict[str, list[str]]] = {True: {}, False: {}}  # active -> file -> words
    for doc in docs:
        report = CleanReport(doc.metadata["source"], doc.page_content, doc.page_content)
        reports.append(report)
        if clean:
            report.after, report.changes = clean_text(report.after)
        if mask:  # after cleaning, so numbers split across lines are joined first
            report.after, report.masked = mask_pii(report.after)
        if guard_injection:  # safety.py: detect first, then remove special tokens
            report.injection = detect_injection(report.after)
            report.after, n = neutralize(report.after)
            if n:
                report.changes["token khusus model dihapus"] = n
            if report.injection:
                continue  # quarantined: not indexed
        if clean:
            words = _words(report.after)
            seen = words_by_status[doc.metadata.get("active", True)]
            report.duplicate_of = next((f for f, w in seen.items() if w == words), None)
            if report.duplicate_of:
                continue
            for file, other_words in seen.items():
                score, differences = compare(other_words, words)
                if score >= SIMILARITY_THRESHOLD:
                    report.similar.append(
                        f"PERIKSA, {score:.0%} mirip dengan {file}, beda: {', '.join(differences)}"
                    )
            seen[report.source] = words
        kept.append(Document(page_content=report.after, metadata=dict(doc.metadata)))
    return kept, reports
