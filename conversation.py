"""Follow-up questions: rewrite them into complete questions before searching.

A question such as "kalau karyawan kontrak?" cannot be searched on its own,
because its topic (leave) is in the previous question. The chat model is asked
to rewrite it as "Berapa jatah cuti karyawan kontrak?", and that complete
question is used in steps 5 and 6.
"""

import re
import time
from dataclasses import dataclass, field

from langchain_ollama import ChatOllama

# The examples deliberately use topics outside the documents, so the model does
# not copy their answers. The prompt stays in Indonesian; it was tested that way.
REWRITE_INSTRUCTIONS = """Tugas Anda menulis ulang pertanyaan terakhir pengguna menjadi pertanyaan lengkap yang bisa dipahami tanpa membaca percakapan sebelumnya.
Lengkapi kata yang dihilangkan atau kata rujukan seperti "itu", "-nya", atau "kalau ..." dengan topik dari percakapan.
Jika pertanyaan sudah lengkap atau membahas topik baru, tulis apa adanya.
Jangan menjawab pertanyaan. Tulis hanya satu kalimat tanya, tanpa penjelasan.

Contoh 1
Percakapan sebelumnya:
Pengguna: Berapa harga tiket kereta ke Bandung?
Asisten: Rp150.000.
Pertanyaan terakhir: bagaimana cara membelinya?
Pertanyaan lengkap: Bagaimana cara membeli tiket kereta ke Bandung?

Contoh 2
Percakapan sebelumnya:
Pengguna: Jam berapa perpustakaan buka?
Asisten: Pukul 08.00 sampai 16.00.
Pertanyaan terakhir: kalau hari Sabtu?
Pertanyaan lengkap: Jam berapa perpustakaan buka pada hari Sabtu?

Contoh 3
Percakapan sebelumnya:
Pengguna: Siapa pengelola gedung?
Asisten: Tim Umum.
Pertanyaan terakhir: Berapa harga sewa ruang rapat?
Pertanyaan lengkap: Berapa harga sewa ruang rapat?"""


@dataclass
class Turn:
    """One question-answer exchange in the conversation."""

    question: str  # as typed by the user
    full_question: str  # after rewriting
    answer: str  # as shown to the user


@dataclass
class RewriteResult:
    original: str
    rewritten: str
    history: list[Turn] = field(default_factory=list)  # what was sent to the model
    seconds: float = 0.0
    note: str = ""  # why it was not rewritten, or why the result was not used


def _shorten(text: str, limit: int = 300) -> str:
    text = " ".join(re.sub(r"\[\d+\]", "", text).split())  # drop source numbers
    return text if len(text) <= limit else text[:limit] + "..."


# Signs that a question refers back to the conversation: words ending in -nya,
# reference words, a conjunction at the start, or a very short question.
_REFERS_BACK = re.compile(
    r"\b\w{2,}nya\b|\b(itu|tersebut|tadi)\b|^\s*(kalau|kalo|bagaimana dengan|lalu|terus|dan|atau|yang)\b",
    re.IGNORECASE,
)


def needs_rewrite(question: str) -> bool:
    """Complete questions are not rewritten, because a small model sometimes
    changes their meaning ("Bagaimana kalau saya lupa kata sandi?" became
    "Bagaimana cara saya lupa kata sandi?")."""
    return bool(_REFERS_BACK.search(question)) or len(re.findall(r"\w+", question)) <= 3


def rewrite_question(model: str, history: list[Turn], question: str, turns: int) -> RewriteResult:
    """Rewrite `question` using the last `turns` turns of `history`."""
    result = RewriteResult(original=question, rewritten=question, history=history[-turns:])
    if not result.history:
        result.note = "pertanyaan pertama, tidak perlu ditulis ulang"
        return result
    if not needs_rewrite(question):
        result.note = "pertanyaan sudah lengkap, tidak ditulis ulang"
        result.history = []
        return result
    lines = []
    for t in result.history:
        lines += [f"Pengguna: {t.full_question}", f"Asisten: {_shorten(t.answer)}"]
    messages = [
        ("system", REWRITE_INSTRUCTIONS),
        ("human", "Percakapan sebelumnya:\n" + "\n".join(lines) + f"\n\nPertanyaan terakhir: {question}\n\nPertanyaan lengkap:"),
    ]
    start = time.perf_counter()
    try:
        output = str(ChatOllama(model=model, reasoning=False).invoke(messages).content)
    except Exception as e:  # Ollama not running: continue with the original question
        result.note = f"gagal menulis ulang ({type(e).__name__}), pertanyaan asli dipakai"
        return result
    result.seconds = time.perf_counter() - start
    # Keep only the first line, without quotes or a label.
    candidate = next((line.strip() for line in output.splitlines() if line.strip()), "")
    candidate = re.sub(r"^(pertanyaan lengkap\s*:\s*)", "", candidate, flags=re.IGNORECASE).strip(" \"'“”")
    # A small model sometimes answers instead. Results that are too long are not used.
    if not candidate or len(candidate) > 3 * len(question) + 150:
        result.note = f"hasil tulis ulang tidak dipakai: {candidate[:80]!r}"
        return result
    result.rewritten = candidate
    return result
