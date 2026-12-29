"""Write one Markdown file per question, containing every RAG step.

The file content is for the user, so it stays in Indonesian.
"""

import re
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document

from cleaning import CleanReport
from conversation import RewriteResult
from generation import AnswerResult
from query_correction import CorrectionResult
from retrieval import ScoredChunk
from suggestions import SuggestionResult

SCORE_EXPLANATIONS = {
    "semantic": "Skor akhir = kemiripan makna (cosine, -1 sampai 1).",
    "keyword": "Skor akhir = skor kata kunci (BM25). Potongan tanpa kata yang cocok tidak diambil.",
    "hybrid": (
        "Skor akhir = 1/(60 + peringkat makna) + 1/(60 + peringkat kata kunci) (RRF). "
        "Potongan tanpa kata yang cocok hanya mendapat bagian makna."
    ),
}


def _first_numbers(vector: list[float], count: int = 6) -> str:
    return ", ".join(f"{x:.3f}" for x in vector[:count]) + ", ..."


def _yes_no(value: bool) -> str:
    return "ya" if value else "tidak"


def _new_file(folder: Path, time: datetime, question: str) -> Path:
    """File name from time + question; never overwrites an existing file."""
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower())[:50].strip("-") or "pertanyaan"
    base = f"{time:%Y-%m-%d_%H%M%S}_{slug}"
    path, n = folder / f"{base}.md", 2
    while path.exists():
        path, n = folder / f"{base}_{n}.md", n + 1
    return path


def write_run_log(
    folder: Path,
    question: str,
    settings: dict[str, object],
    docs: list[Document],
    clean_reports: list[CleanReport],
    chunks: list[Document],
    token_counts: list[int],
    chunk_vectors: dict[str, list[float]],
    query_vector: list[float],
    unique_terms: int,
    index_source: str,
    retrieved: list[ScoredChunk],  # search result, after filtering
    ranking: list[ScoredChunk],  # ALL chunks, sorted by final score
    answer: AnswerResult | None,  # None when GENERATE = False
    correction: CorrectionResult | None = None,  # None when CORRECT_QUERY = False
    rewrite: RewriteResult | None = None,  # chat mode only
    suggestions: SuggestionResult | None = None,  # chat mode only
) -> Path:
    now = datetime.now()
    out = [f"# {question}", "", f"Waktu: {now:%Y-%m-%d %H:%M:%S}", ""]

    if correction is not None:
        out += ["## 0a. Koreksi pertanyaan", ""]
        if correction.changes:
            out += [f"Hasil: **{correction.corrected}**", "", "| Diketik | Menjadi | Jenis |", "|---|---|---|"]
            out += [f"| {a} | {b} | {kind} |" for a, b, kind in correction.changes]
        else:
            out += ["Tidak ada yang dikoreksi."]
        out += [""]

    if rewrite is not None:
        out += ["## 0. Pertanyaan lanjutan", ""]
        out += [f"- Sebelum ditulis ulang: {rewrite.original}", f"- Dipakai untuk mencari dan menjawab: **{rewrite.rewritten}**"]
        if rewrite.note:
            out += [f"- Catatan: {rewrite.note}"]
        if rewrite.history:
            out += [f"- Waktu menulis ulang: {rewrite.seconds:.2f} detik", "", "Percakapan yang dikirim ke model:", ""]
            for t in rewrite.history:
                out += [f"1. Pengguna: {t.full_question}", f"   Asisten: {' '.join(t.answer.split())[:300]}"]
        out += [""]

    out += ["## Pengaturan", "", "| Nama | Nilai |", "|---|---|"]
    out += [f"| {name} | {value} |" for name, value in settings.items()]

    out += ["", "## 1. Load: dokumen yang dibaca", "", "| File | Karakter | Berlaku |", "|---|---|---|"]
    out += [f"| {d.metadata['source']} | {len(d.page_content)} | {_yes_no(d.metadata['active'])} |" for d in docs]

    out += ["", "## 1b. Clean: dokumen yang dibersihkan", ""]
    out += ["| File | Sebelum | Sesudah | Catatan |", "|---|---|---|---|"]
    out += [f"| {r.source} | {len(r.before)} | {len(r.after)} | {r.summary()} |" for r in clean_reports]
    for r in clean_reports:
        if not (r.changes or r.masked):
            continue
        out += ["", f"### {r.source}", "", "Sebelum:", ""]
        if r.masked:  # never copy sensitive data into the run log
            out += ["(tidak ditampilkan karena berisi data sensitif)"]
        else:
            out += ["~~~~text", r.before.strip("\n"), "~~~~"]
        out += ["", "Sesudah:", "", "~~~~text", r.after, "~~~~"]

    out += ["", f"## 2. Chunk: {len(chunks)} potongan"]
    for c, tokens in zip(chunks, token_counts, strict=True):
        out += ["", f"### {c.id} ({c.metadata['source']}, {len(c.page_content)} karakter, {tokens} token)"]
        out += ["", "~~~~text", c.page_content, "~~~~"]

    out += ["", "## 3. Embed: pertanyaan menjadi vektor", ""]
    out += [f"{len(query_vector)} angka, 6 pertama: `{_first_numbers(query_vector)}`"]

    out += ["", f"## 4. Store: {len(chunk_vectors)} vektor potongan", ""]
    out += [f"Asal indeks: {index_source}.", "", f"Indeks kata kunci: {unique_terms} kata unik.", ""]
    out += ["| Potongan | 6 angka pertama |", "|---|---|"]
    out += [f"| {id_} | `{_first_numbers(v)}` |" for id_, v in chunk_vectors.items()]

    mode = str(settings.get("SEARCH_MODE", "semantic"))
    out += ["", f"## 5. Retrieve: cara {mode}, {len(retrieved)} potongan diambil", ""]
    out += [SCORE_EXPLANATIONS.get(mode, ""), ""]
    out += [
        "| Peringkat | Skor akhir | Makna | Kata kunci | Kata cocok | Potongan | File | Berlaku | Diambil |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    retrieved_ids = {s.doc.id for s in retrieved}
    for i, s in enumerate(ranking, 1):
        keyword = f"#{s.keyword_rank} ({s.keyword:.2f})" if s.keyword_rank else "-"
        out += [
            f"| {i} | {s.final:.4f} | #{s.semantic_rank} ({s.semantic:.3f}) | {keyword} "
            f"| {', '.join(s.matched_terms) or '-'} | {s.doc.id} | {s.doc.metadata['source']} "
            f"| {_yes_no(s.doc.metadata['active'])} | {_yes_no(s.doc.id in retrieved_ids)} |"
        ]
    out += ["", "### Isi potongan yang diambil"]
    for i, s in enumerate(retrieved, 1):
        out += ["", f"{i}. {s.doc.id}, {s.doc.metadata['source']}, skor akhir {s.final:.4f}"]
        out += ["", "~~~~text", s.doc.page_content, "~~~~"]

    out += ["", "## 6. Generate", ""]
    a = answer
    if a is None:
        out += ["Dilewati (GENERATE = False).", ""]
    else:
        out += ["### Jawaban", ""]
        out += [f"**GAGAL:** {a.error}" if a.error else a.answer, ""]
        if not a.error:
            out += ["### Sumber", "", f"Dipilih dari: {a.source_note}.", ""]
            out += [f"- [{n}] {d.metadata['source']} ({d.id})" for n, d, _ in a.sources] or ["- tidak ada"]
            out += ["", "### Detail", "", "| Nama | Nilai |", "|---|---|", f"| Model | {a.model} |"]
            out += [f"| Waktu | {a.seconds:.2f} detik |", f"| Token masuk | {a.input_tokens} |"]
            out += [f"| Token keluar | {a.output_tokens} |", "| Mode berpikir | mati |"]
            out += ["", "Pengaturan model (dari Modelfile):", "", "~~~~text", a.parameters, "~~~~"]
            out += ["", "### Pemeriksaan keamanan jawaban", ""]
            if a.check is None:
                out += ["Dilewati (GUARD_INJECTION = False)."]
            else:
                out += [f"- DITAHAN: {reason}" for reason in a.check.blocked]
                out += [f"- PERINGATAN: {reason}" for reason in a.check.warnings]
                if not (a.check.blocked or a.check.warnings):
                    out += ["Tidak ada temuan."]
            out += ["", "### Pemeriksaan dukungan dokumen", ""]
            g = a.grounding
            if g is None:
                out += ["Dilewati (CHECK_GROUNDING = False, tidak ada sumber, atau jawaban ditahan)."]
            elif g.error:
                out += [f"**GAGAL:** {g.error}"]
            else:
                verdict = {True: "didukung", False: "TIDAK didukung", None: "tidak terbaca"}[g.supported]
                out += [f"Hasil: **{verdict}** (pemeriksa menjawab `{g.raw}`, {g.seconds:.2f} detik)."]
            if a.original_answer:
                out += ["", "Jawaban asli model (tidak ditampilkan di terminal):", "", "~~~~text", a.original_answer, "~~~~"]
        out += ["", "### Pesan yang dikirim ke model"]
        for role, content in a.messages:
            out += ["", f"**{role}**", "", "~~~~text", content, "~~~~"]
        out += [""]

    if suggestions is not None:
        out += ["## 7. Saran pertanyaan", ""]
        if suggestions.error:
            out += [f"**GAGAL:** {suggestions.error}", ""]
        else:
            out += [
                f"Waktu: membuat {suggestions.seconds_generate:.2f} detik, menguji {suggestions.seconds_test:.2f} detik.",
                "",
            ]
            out += ["| Calon | Hasil | Jawaban saat diuji |", "|---|---|---|"]
            for c in suggestions.candidates:
                out += [f"| {c.text} | {c.status} | {' '.join(c.answer.split())[:120] or '-'} |"]
            out += [""]

    folder.mkdir(exist_ok=True)
    path = _new_file(folder, now, question)
    path.write_text("\n".join(out), encoding="utf-8")
    return path
