"""RAG practice, steps 1-7: load & clean, chunk, embed, store, retrieve, generate, suggest.

Everything runs locally, without an API key. Step 6 needs Ollama running and
the qwen-rag model (see README).

    uv run main.py                     # sample questions
    uv run main.py "your question"     # your own question
    uv run main.py --chat              # chat mode with follow-up questions

Each question is saved to the history/ folder, with every step in detail.
Code is in English; everything shown to the user stays in Indonesian.
"""

import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# Hide a Windows-only cache warning; it does not affect results.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

import index_store
from cleaning import CleanReport, clean_documents
from conversation import RewriteResult, Turn, rewrite_question
from generation import AnswerResult, generate_answer
from grounding import check_grounding
from masking import mask_pii
from query_correction import CorrectionResult, build_splitter, correct_query, vocabulary
from retrieval import KeywordIndex, ScoredChunk, search
from run_log import write_run_log
from suggestions import SuggestionResult, suggest_questions

# --- Change these values, run again, and compare the results ----------------
SAVE_INDEX = True          # save the result of steps 1b-4 in index/ and reuse it
CLEAN = True               # False = skip cleaning, for comparison
MASK_PII = False           # mask NIK, NPWP, bank accounts, phone numbers, and emails
GUARD_INJECTION = True     # quarantine suspicious documents and check answers (safety.py)
TRUSTED_DOMAINS = {"akun.contoh.test"}  # the only site allowed to appear in answers
GENERATE = True            # False = stop at step 5, without the chat model
CHECK_GROUNDING = True     # the model checks whether the answer is supported by the chunks
GROUNDING_ACTION = "warn"  # "warn" = show the answer with a warning; "block" = hide it
CHAT_MODEL = "qwen-rag"    # created from the Modelfile in this folder
SPELL_DICTIONARY = "id_ID" # Hunspell dictionary guarding corrections; None = no dictionary
SPLIT_MERGED_WORDS = True  # split merged words ("kartuparkir") before typo correction
CORRECT_QUERY = True       # fix abbreviations and typos in the question (query_correction.py)
REWRITE_FOLLOWUPS = True   # chat mode: complete follow-up questions before searching
SUGGEST_QUESTIONS = True   # chat mode: suggest follow-up questions that can be answered
NUM_SUGGESTIONS = 3
HISTORY_TURNS = 3          # number of recent turns used to rewrite a follow-up
ACTIVE_ONLY = True         # False = also search documents marked as no longer in force
CHUNK_SIZE = 300           # maximum length of one chunk, in characters
CHUNK_OVERLAP = 50         # characters that may repeat in the next chunk
SEARCH_MODE = "hybrid"     # "semantic", "keyword", or "hybrid"
TOP_K = 3                  # number of chunks retrieved per question
# This model reads only the first 128 tokens of each chunk. If CHUNK_SIZE is
# too large, the end of a chunk is silently ignored.
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# ------------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
DOCUMENTS_DIR = BASE_DIR / "documents"
HISTORY_DIR = BASE_DIR / "history"
INDEX_DIR = BASE_DIR / "index"
# Code that affects the index content. If any of it changes, the index is rebuilt.
INDEX_CODE_FILES = ["cleaning.py", "masking.py", "safety.py", "index_store.py"]
SAMPLE_QUESTIONS = [
    "Berapa jatah cuti saya setahun?",
    "Saya tidak ingat password, harus bagaimana?",
    "Kapan uang perjalanan dinas saya cair?",
    "Siapa presiden pertama Indonesia?",  # the answer is NOT in the documents
]


class LocalEmbedding(Embeddings):
    """Adapter so LangChain can use a FastEmbed model."""

    def __init__(self, model_name: str) -> None:
        # The first download is about 220 MB; afterwards it is read from this folder.
        self.model = TextEmbedding(model_name, cache_dir=str(BASE_DIR / ".model"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


def header(text: str) -> None:
    print(f"\n=== {text} ===")


def parse_status(text: str, file_name: str) -> tuple[str, bool]:
    """Split the status at the top of a file from its content. No status = active.

    The status is written in the first three lines of the file (Indonesian, for
    document authors):
        ---
        berlaku: tidak
        ---
    """
    match = re.match(r"---[ \t]*\n\s*berlaku[ \t]*:(.*)\n---[ \t]*(?:\n|\Z)", text, re.IGNORECASE)
    if not match:
        return text, True
    value = match.group(1).strip().lower()
    if value not in ("ya", "tidak"):
        sys.exit(f"{file_name}: status harus 'berlaku: ya' atau 'berlaku: tidak', bukan '{value}'.")
    return text[match.end():], value == "ya"


def step_1_load() -> list[Document]:
    """Read each file into a Document: text + metadata (source file, status)."""
    header("1. LOAD: baca dokumen")
    docs = []
    for f in sorted(DOCUMENTS_DIR.glob("*.md")):
        content, active = parse_status(f.read_text(encoding="utf-8-sig"), f.name)
        docs.append(Document(page_content=content, metadata={"source": f.name, "active": active}))
        print(f"{f.name}: {len(content)} karakter{'' if active else ', TIDAK BERLAKU'}")
    return docs


def step_1b_clean(docs: list[Document]) -> tuple[list[Document], list[CleanReport]]:
    """Drop junk text and duplicate documents (cleaning.py), mask data (masking.py)."""
    header("1b. CLEAN: bersihkan dokumen")
    if not CLEAN:
        print("Pembersihan dilewati (CLEAN = False).")
    cleaned, reports = clean_documents(docs, clean=CLEAN, mask=MASK_PII, guard_injection=GUARD_INJECTION)
    for r in reports:
        print(f"{r.source}: {r.summary()}")
    return cleaned, reports


def step_2_chunk(docs: list[Document]) -> list[Document]:
    """Split documents so search finds a passage, not a whole file."""
    header("2. CHUNK: potong dokumen")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    for number, c in enumerate(chunks, 1):
        c.id = f"P{number}"  # short id, easy to trace in the run log
    print(f"{len(docs)} dokumen menjadi {len(chunks)} potongan. Potongan pertama:")
    print(chunks[0].page_content)
    return chunks


def step_3_embed(embedding: Embeddings) -> None:
    """Show that sentences with similar meaning have similar vectors."""
    header("3. EMBED: ubah teks menjadi vektor")
    sentences = ["Saya lupa kata sandi", "Password saya hilang dari ingatan", "Harga hotel mahal"]
    a, b, c = (np.array(v) for v in embedding.embed_documents(sentences))
    print(f"Satu kalimat menjadi {len(a)} angka, misalnya {a[:4].round(3).tolist()} ...")

    def cosine(x: np.ndarray, y: np.ndarray) -> float:
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))

    print(f"{cosine(a, b):.2f}  '{sentences[0]}' dan '{sentences[1]}'")
    print(f"{cosine(a, c):.2f}  '{sentences[0]}' dan '{sentences[2]}'")


def step_4_store(chunks: list[Document], embedding: Embeddings) -> InMemoryVectorStore:
    """Compute the vector of every chunk and keep it in memory."""
    header("4. STORE: simpan vektor")
    store = InMemoryVectorStore(embedding=embedding)
    store.add_documents(chunks)
    print(f"{len(store.store)} vektor dihitung.")
    return store


def index_settings() -> dict[str, object]:
    """Settings that change the index content. TOP_K, SEARCH_MODE, and ACTIVE_ONLY
    are excluded, because they are only used while searching."""
    return {
        "CLEAN": CLEAN,
        "MASK_PII": MASK_PII,
        "GUARD_INJECTION": GUARD_INJECTION,
        "CHUNK_SIZE": CHUNK_SIZE,
        "CHUNK_OVERLAP": CHUNK_OVERLAP,
        "EMBEDDING_MODEL": EMBEDDING_MODEL,
    }


def prepare_index(
    docs: list[Document], embedding: Embeddings
) -> tuple[InMemoryVectorStore, list[Document], list[CleanReport], str]:
    """Use the saved index while it still matches. Otherwise run steps 1b-4 and
    save the result. The code is in index_store.py."""
    fp = index_store.fingerprint(docs, index_settings(), [BASE_DIR / f for f in INDEX_CODE_FILES])
    reasons = ["SAVE_INDEX = False"]
    if SAVE_INDEX:
        start = time.perf_counter()
        stored, reasons = index_store.load(INDEX_DIR, fp, embedding)
        if stored:
            header("1b-4. INDEKS: dimuat dari folder index/")
            print(f"Dibuat {stored.created}, {len(stored.chunks)} potongan, dimuat dalam {time.perf_counter() - start:.2f} dtk.")
            print("Langkah 1b sampai 4 dilewati. Hapus folder index/ untuk memaksa bangun ulang.")
            for r in stored.clean_reports:  # warnings are still shown
                if r.injection or r.similar or r.duplicate_of:
                    print(f"  {r.source}: {r.summary()}")
            return stored.store, stored.chunks, stored.clean_reports, f"dimuat dari index/ (dibuat {stored.created})"
        header("INDEKS: dibangun ulang")
        for reason in reasons:
            print(f"- {reason}")

    start = time.perf_counter()
    cleaned, reports = step_1b_clean(docs)
    chunks = step_2_chunk(cleaned)
    step_3_embed(embedding)
    store = step_4_store(chunks, embedding)
    seconds = time.perf_counter() - start
    if SAVE_INDEX:
        index_store.save(INDEX_DIR, fp, store, reports)
        print(f"Indeks dibangun dalam {seconds:.2f} dtk dan disimpan ke folder index/.")
    return store, chunks, reports, "dibangun ulang: " + "; ".join(reasons)


def _active_filter() -> Callable[[Document], bool] | None:
    return (lambda doc: doc.metadata["active"]) if ACTIVE_ONLY else None


def step_5_retrieve(
    store: InMemoryVectorStore, keyword_index: KeywordIndex, question: str
) -> tuple[list[float], list[ScoredChunk], list[ScoredChunk]]:
    """Find the TOP_K most relevant chunks using SEARCH_MODE. The code is in retrieval.py.

    The active-status filter applies BEFORE the top K are picked, so inactive
    documents do not use up the K slots.
    """
    query_vector = store.embedding.embed_query(question)
    retrieved, ranking = search(store, keyword_index, question, query_vector, SEARCH_MODE, TOP_K, _active_filter())
    for s in retrieved:
        keyword = f"#{s.keyword_rank} {s.keyword:.2f} {s.matched_terms}" if s.keyword_rank else "-"
        content = " ".join(s.doc.page_content.split())
        print(
            f"  [5] {s.final:.4f} (makna #{s.semantic_rank} {s.semantic:.2f} | kata {keyword}) "
            f"[{s.doc.metadata['source']}] {content}"
        )
    if not retrieved:
        print("  [5] Tidak ada potongan yang cocok.")
    return query_vector, retrieved, ranking


def grounding_step(question: str, retrieved: list[ScoredChunk], result: AnswerResult) -> None:
    """Step 6b: check the answer against the chunks (grounding.py). Skipped when there is
    nothing to check: no sources ("Tidak ada di dokumen."), or the answer was blocked."""
    if not CHECK_GROUNDING or result.error or not result.sources or result.original_answer:
        return
    chunks = [(s.doc.metadata["source"], s.doc.page_content) for s in retrieved]
    result.grounding = check_grounding(CHAT_MODEL, question, result.answer, chunks)
    if result.grounding.supported is False and GROUNDING_ACTION == "block":
        result.original_answer = result.answer
        result.answer = "Jawaban tidak bisa dipastikan dari dokumen. Silakan baca sumbernya langsung."


def step_6_generate(question: str, retrieved: list[ScoredChunk]) -> AnswerResult | None:
    """Ask the chat model to answer from the retrieved chunks. The code is in generation.py."""
    if not GENERATE:
        return None
    result = generate_answer(
        CHAT_MODEL, question, [(s.doc, s.final) for s in retrieved], GUARD_INJECTION, TRUSTED_DOMAINS
    )
    if not retrieved:
        print(f"  [6] Dilewati: {result.error}")
        return result
    if result.error:
        print(f"  [6] GAGAL: {result.error}")
        print("      Pastikan Ollama berjalan dan model sudah dibuat: ollama create qwen-rag -f Modelfile")
        return result
    grounding_step(question, retrieved, result)
    print(f"  [6] Jawaban ({result.model}, {result.seconds:.1f} dtk): {' '.join(result.answer.split())}")
    g = result.grounding
    if g and g.supported is False:
        print(f"      PERIKSA: jawaban mungkin tidak didukung dokumen (pemeriksa menjawab {g.raw!r}, {g.seconds:.1f} dtk).")
        if result.original_answer:
            print("      Jawaban asli ada di riwayat. Baca sumbernya langsung.")
    if result.check:
        for reason in result.check.blocked:
            print(f"      DITAHAN: {reason}. Jawaban asli ada di riwayat.")
        for reason in result.check.warnings:
            print(f"      PERINGATAN: {reason}")
    for n, doc, _ in result.sources:
        print(f"      Sumber [{n}] {doc.metadata['source']} ({doc.id})")
    if not result.sources:
        print("      Sumber: -")
    return result


@dataclass
class Session:
    """Everything prepared once and then reused for every question."""

    docs: list[Document]
    embedding: LocalEmbedding
    store: InMemoryVectorStore
    chunks: list[Document]
    clean_reports: list[CleanReport]
    index_source: str
    keyword_index: KeywordIndex
    vocab: set[str]  # every word in the chunks, for typo correction
    is_known: Callable[[str], bool] | None  # words known to the dictionary or tokenizer
    splitter: Callable[[str], str | None] | None  # merged-word splitter (SymSpell)


def word_checker(embedding: LocalEmbedding) -> Callable[[str], bool] | None:
    """Known words are never corrected. Known = in the SPELL_DICTIONARY dictionary,
    or kept whole by the embedding model's tokenizer. If one of them is
    unavailable, the other guard is still used."""
    checks: list[Callable[[str], bool]] = []
    if SPELL_DICTIONARY:
        try:
            from phunspell import Phunspell

            dictionary = Phunspell(SPELL_DICTIONARY)
            checks.append(dictionary.lookup)
        except Exception as e:  # package not installed or dictionary missing
            print(f"Kamus ejaan {SPELL_DICTIONARY} tidak bisa dimuat ({type(e).__name__}); koreksi tanpa kamus.")
    # This attribute is a FastEmbed internal, so it may not exist.
    tokenizer = getattr(getattr(embedding.model, "model", None), "tokenizer", None)
    if tokenizer is not None:
        checks.append(lambda w: len(tokenizer.encode(w, add_special_tokens=False).tokens) == 1)
    if not checks:
        return None
    return lambda w: any(check(w) for check in checks)


def build_session() -> Session:
    """Steps 1-4 plus everything the question pipeline needs."""
    docs = step_1_load()
    embedding = LocalEmbedding(EMBEDDING_MODEL)  # still needed to turn questions into vectors
    store, chunks, reports, index_source = prepare_index(docs, embedding)
    keyword_index = KeywordIndex(chunks)  # fast to build, so it is not saved
    print(f"Indeks kata kunci: {len(keyword_index.idf)} kata unik.")
    texts = [c.page_content for c in chunks]
    splitter = build_splitter(texts) if SPLIT_MERGED_WORDS else None
    if SPLIT_MERGED_WORDS and splitter is None:
        print("Paket symspellpy tidak terpasang; kata menempel tidak dipisah.")
    return Session(
        docs, embedding, store, chunks, reports, index_source, keyword_index,
        vocabulary(texts), word_checker(embedding), splitter,
    )


def is_answerable(session: Session, question: str) -> tuple[bool, str]:
    """Run steps 5 and 6 silently, to test a suggestion candidate."""
    retrieved, _ = search(
        session.store, session.keyword_index, question, session.store.embedding.embed_query(question),
        SEARCH_MODE, TOP_K, _active_filter(),
    )
    result = generate_answer(
        CHAT_MODEL, question, [(s.doc, s.final) for s in retrieved], GUARD_INJECTION, TRUSTED_DOMAINS
    )
    if result.error or not retrieved:
        return False, result.error or "tidak ada potongan yang cocok"
    if result.check and result.check.blocked:
        return False, result.answer
    if not result.sources:
        return False, result.answer  # "Tidak ada di dokumen."
    if CHECK_GROUNDING:  # a suggestion whose answer is not supported would mislead the user
        g = check_grounding(
            CHAT_MODEL, question, result.answer, [(s.doc.metadata["source"], s.doc.page_content) for s in retrieved]
        )
        if g.supported is False:
            return False, f"(tidak didukung dokumen) {result.answer}"
    return True, result.answer


def step_7_suggest(
    session: Session, asked: list[str], retrieved: list[ScoredChunk], answer: AnswerResult | None
) -> SuggestionResult | None:
    """Suggest follow-up questions from the chunks just used. The code is in suggestions.py."""
    if not (SUGGEST_QUESTIONS and GENERATE and answer and not answer.error):
        return None
    result = suggest_questions(
        CHAT_MODEL,
        asked,
        [(s.doc.metadata["source"], s.doc.page_content) for s in retrieved],
        session.embedding,
        lambda q: is_answerable(session, q),
        NUM_SUGGESTIONS,
    )
    if result.error:
        print(f"  [7] Saran gagal: {result.error}")
    elif result.accepted:
        dropped = sum(c.status.startswith("dibuang") for c in result.candidates)
        seconds = result.seconds_generate + result.seconds_test
        print(f"  [7] Saran ({seconds:.1f} dtk, {dropped} calon dibuang). Ketik /1, /2, ...:")
        for n, q in enumerate(result.accepted, 1):
            print(f"      /{n} {q}")
    else:
        print(f"  [7] Tidak ada saran yang lolos penyaring ({len(result.candidates)} calon).")
    return result


def run_settings() -> dict[str, object]:
    """All settings, recorded in every run log."""
    return {
        "SAVE_INDEX": SAVE_INDEX,
        "CLEAN": CLEAN,
        "MASK_PII": MASK_PII,
        "GUARD_INJECTION": GUARD_INJECTION,
        "TRUSTED_DOMAINS": ", ".join(sorted(TRUSTED_DOMAINS)),
        "ACTIVE_ONLY": ACTIVE_ONLY,
        "CHUNK_SIZE": CHUNK_SIZE,
        "CHUNK_OVERLAP": CHUNK_OVERLAP,
        "SEARCH_MODE": SEARCH_MODE,
        "TOP_K": TOP_K,
        "GENERATE": GENERATE,
        "CHAT_MODEL": CHAT_MODEL,
        "CHECK_GROUNDING": CHECK_GROUNDING,
        "GROUNDING_ACTION": GROUNDING_ACTION,
        "CORRECT_QUERY": CORRECT_QUERY,
        "SPELL_DICTIONARY": SPELL_DICTIONARY,
        "SPLIT_MERGED_WORDS": SPLIT_MERGED_WORDS,
        "REWRITE_FOLLOWUPS": REWRITE_FOLLOWUPS,
        "HISTORY_TURNS": HISTORY_TURNS,
        "SUGGEST_QUESTIONS": SUGGEST_QUESTIONS,
        "NUM_SUGGESTIONS": NUM_SUGGESTIONS,
        "EMBEDDING_MODEL": EMBEDDING_MODEL,
    }


def ask(session: Session, question: str, history: list[Turn] | None = None) -> tuple[str, list[str]]:
    """Steps 0 (correction, plus rewriting in chat mode), 5, 6, and 7 (chat mode)
    for one question, then write the run log. Returns the answer and suggestions shown."""
    if MASK_PII:  # the question is also written to the run log
        question, _ = mask_pii(question)
    print(f"\nPertanyaan: {question}")
    correction: CorrectionResult | None = None
    corrected = question
    if CORRECT_QUERY:
        correction = correct_query(question, session.vocab, session.is_known, session.splitter)
        corrected = correction.corrected
        if correction.changes:
            changes = ", ".join(f"{a}→{b}" for a, b, _ in correction.changes)
            print(f"  [0] Dikoreksi: {corrected} ({changes})")
    searched = corrected
    rewrite: RewriteResult | None = None
    if history is not None and REWRITE_FOLLOWUPS and GENERATE:
        rewrite = rewrite_question(CHAT_MODEL, history, corrected, HISTORY_TURNS)
        searched = rewrite.rewritten
        if searched != corrected:
            print(f"  [0] Ditulis ulang ({rewrite.seconds:.1f} dtk): {searched}")
        elif rewrite.note.startswith(("gagal", "hasil")):
            print(f"  [0] {rewrite.note}")
    query_vector, retrieved, ranking = step_5_retrieve(session.store, session.keyword_index, searched)
    answer = step_6_generate(searched, retrieved)
    suggestions: SuggestionResult | None = None
    if history is not None:
        asked = [q for t in history for q in (t.question, t.full_question)] + [question, searched]
        suggestions = step_7_suggest(session, list(dict.fromkeys(asked)), retrieved, answer)
    path = write_run_log(
        folder=HISTORY_DIR,
        question=question,
        settings=run_settings(),
        docs=session.docs,
        clean_reports=session.clean_reports,
        chunks=session.chunks,
        token_counts=[session.embedding.model.token_count([c.page_content]) for c in session.chunks],
        chunk_vectors={id_: item["vector"] for id_, item in session.store.store.items()},
        query_vector=query_vector,
        unique_terms=len(session.keyword_index.idf),
        index_source=session.index_source,
        retrieved=retrieved,
        ranking=ranking,
        answer=answer,
        correction=correction,
        rewrite=rewrite,
        suggestions=suggestions,
    )
    print(f"  Riwayat: {path.relative_to(BASE_DIR)}")
    shown = answer.answer if answer and not answer.error else ""
    if history is not None:
        history.append(Turn(question, searched, shown))
    return shown, suggestions.accepted if suggestions else []


# Chat commands are part of the user interface, so they stay in Indonesian.
CHAT_COMMANDS = {
    "/1, /2, ...": "tanyakan saran pertanyaan nomor itu",
    "/baru": "lupakan percakapan, mulai topik baru",
    "/keluar": "selesai",
    "/bantuan": "tampilkan daftar perintah ini",
}


def chat_mode(session: Session) -> None:
    """Repeated question-answering. Follow-ups are rewritten using the conversation.
    Commands start with a slash, so they cannot be mistaken for questions."""
    header("OBROLAN: ketik pertanyaan, atau /bantuan untuk daftar perintah")
    history: list[Turn] = []
    suggestions: list[str] = []
    while True:
        try:
            line = input("\nAnda: ").strip()
        except EOFError:  # piped input exhausted, or Ctrl+Z
            break
        if not line:
            continue
        if line.startswith("/") and line[1:].isdigit():
            number = int(line[1:])
            if 1 <= number <= len(suggestions):
                line = suggestions[number - 1]
                print(f"  Menanyakan saran /{number}: {line}")
            else:
                print(f"  Tidak ada saran /{number}.")
                continue
        if not line.startswith("/"):
            _, suggestions = ask(session, line, history)
            continue
        command = line.split()[0].lower()
        if command == "/keluar":
            break
        if command == "/baru":
            history.clear()
            suggestions = []
            print("  Percakapan dikosongkan. Pertanyaan berikutnya dianggap topik baru.")
        else:
            if command != "/bantuan":
                print(f"  Perintah {command} tidak dikenal.")
            for name, meaning in CHAT_COMMANDS.items():
                print(f"  {name:12} {meaning}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    chat = args in (["--chat"], ["--obrolan"])  # --obrolan kept for older instructions
    question = "" if chat else " ".join(args).strip()

    session = build_session()
    if chat:
        chat_mode(session)
        return
    header("5-6. RETRIEVE + GENERATE: cari potongan, lalu jawab")
    for q in [question] if question else SAMPLE_QUESTIONS:
        ask(session, q)


if __name__ == "__main__":
    main()
