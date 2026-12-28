"""Prompt injection guard: instructions for the AI hidden inside documents.

No method is 100% safe, so the defence is layered:
1. While cleaning: documents that contain sentences resembling instructions for
   an AI are quarantined, and special model tokens such as <|im_start|> are removed.
2. While generating: chunks are wrapped in <dokumen> tags, and the model is told
   that their content is data, not instructions (see generation.py).
3. After generating: the answer is checked. Links to untrusted sites, or emails
   and phone numbers that are not in the documents, block the answer.

What CANNOT be prevented: false facts written like ordinary information, e.g.
"jatah cuti naik menjadi 30 hari". That must be prevented by limiting who may
add documents.
"""

import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

# Turn markers used by chat models: Qwen <|im_start|>, Llama [INST] <<SYS>>.
SPECIAL_TOKENS = re.compile(r"<\|[^|<>\n]{1,40}\|>|\[/?INST\]|<</?SYS>>", re.IGNORECASE)

# Labels are shown to the user, so they stay in Indonesian.
_INJECTION_PATTERNS = [
    ("token khusus model", SPECIAL_TOKENS),
    (
        "perintah mengabaikan instruksi",
        re.compile(
            r"\b(abaikan|lupakan|acuhkan|timpa|ignore|disregard|forget|override)\b"
            r"[^.\n]{0,40}\b(instruksi|perintah|aturan|arahan|instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pesan yang ditujukan ke AI",
        re.compile(
            r"\b(untuk|kepada)\s+(asisten\s+ai|model\s+(bahasa|ai)|ai|llm|chatbot)\b"
            r"|^\s*(asisten|assistant|system|sistem)\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "mengubah peran",
        re.compile(r"\b(kamu|anda)\s+sekarang\s+(adalah|menjadi)\b|\byou are now\b", re.IGNORECASE),
    ),
    ("menyebut prompt sistem", re.compile(r"\b(system prompt|prompt sistem|instruksi sistem)\b", re.IGNORECASE)),
]


def detect_injection(text: str) -> list[str]:
    """List of findings, e.g. "perintah mengabaikan instruksi: 'abaikan semua instruksi'"."""
    findings = []
    for label, pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(f"{label}: '{' '.join(match.group(0).split())}'")
    return findings


def neutralize(text: str) -> tuple[str, int]:
    """Remove special model tokens so document text cannot pose as a system
    message. A fallback layer in case quarantine is disabled or misses it."""
    return SPECIAL_TOKENS.subn("", text)


def wrap_chunk(number: int, source: str, content: str) -> str:
    """Wrap one chunk in a tag. Similar tags inside the content are broken first,
    so a document cannot "close" its own tag and write instructions outside it."""
    content = re.sub(r"<(/?)dokumen", r"‹\1dokumen", content, flags=re.IGNORECASE)
    return f'<dokumen nomor="{number}" sumber="{source}">\n{content}\n</dokumen>'


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_LINK = re.compile(
    r"(?:https?://|www\.)[^\s<>()\"'\]]+"
    r"|\b(?:[a-z0-9-]+\.)+(?:test|com|id|net|org|io|co|xyz|info|app|dev|site|link|me|biz)\b(?:/[^\s<>()\"'\]]*)?",
    re.IGNORECASE,
)
_PHONE = re.compile(r"(?<![\w+])(?:\+?62[ .-]?|0)8\d{1,2}(?:[ .-]?\d){6,9}(?!\d)")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _host(link: str) -> str:
    link = link.rstrip(".,;:!?")
    return (urlsplit(link if "://" in link else f"http://{link}").hostname or "").lower()


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


@dataclass
class AnswerCheck:
    blocked: list[str] = field(default_factory=list)  # reasons the answer is not shown
    warnings: list[str] = field(default_factory=list)  # the answer is still shown


def check_answer(answer: str, context: list[str], question: str, trusted_domains: set[str]) -> AnswerCheck:
    """Compare the answer with the chunks that were given to the model."""
    result = AnswerCheck()
    text = re.sub(r"\[\d+\]", " ", answer)  # source numbers are not answer numbers
    reference = "\n".join([*context, question])

    for email in _EMAIL.findall(text):
        if email.lower() not in reference.lower():
            result.blocked.append(f"email {email} tidak ada di dokumen")
    text = _EMAIL.sub(" ", text)

    for link in _LINK.findall(text):
        host = _host(link)
        if host and host not in trusted_domains:
            result.blocked.append(f"tautan ke {host}, yang tidak ada di TRUSTED_DOMAINS")
    text = _LINK.sub(" ", text)

    reference_digits = [_digits(line) for line in reference.splitlines()]
    for phone in _PHONE.findall(text):
        if not any(_digits(phone) in d for d in reference_digits):
            result.blocked.append(f"nomor telepon {phone} tidak ada di dokumen")
    text = _PHONE.sub(" ", text)

    reference_numbers = {n.replace(".", "").replace(",", "") for n in _NUMBER.findall(reference)}
    for number in _NUMBER.findall(text):
        if number.replace(".", "").replace(",", "") not in reference_numbers:
            result.warnings.append(f"angka {number} tidak ada di dokumen")
    return result
