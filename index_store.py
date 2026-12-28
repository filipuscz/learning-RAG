"""Save the index to the index/ folder so documents are not re-embedded every run.

Index = the result of steps 1b to 4: cleaning reports, chunks, and their vectors.
Before use, the index is checked against a "fingerprint": the content and status
of every document, the settings that affect the index, and the cleaning code. If
anything differs, the index is rebuilt and the reasons are shown.
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from cleaning import CleanReport

VERSION = 2  # bump when the content of the index files changes
VECTOR_FILE = "vectors.json"  # vector + text + metadata of each chunk (LangChain format)
INFO_FILE = "info.json"  # fingerprint, creation time, and cleaning reports


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def fingerprint(docs: list[Document], settings: dict[str, object], code_files: list[Path]) -> dict:
    """Summary of everything that determines the content of the index."""
    return {
        "version": VERSION,
        "settings": {name: str(value) for name, value in settings.items()},
        "documents": {
            d.metadata["source"]: _hash(f"{d.metadata['active']}\n{d.page_content}".encode()) for d in docs
        },
        "code": {f.name: _hash(f.read_bytes()) for f in code_files},
    }


def diff_reasons(old: dict, new: dict) -> list[str]:
    """What changed since the index was built (shown to the user, in Indonesian)."""
    reasons = []
    if old.get("version") != new["version"]:
        reasons.append("format indeks berubah")
    a, b = old.get("settings", {}), new["settings"]
    reasons += [f"pengaturan {n}: {a.get(n)} menjadi {b.get(n)}" for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)]
    a, b = old.get("code", {}), new["code"]
    reasons += [f"kode berubah: {n}" for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)]
    a, b = old.get("documents", {}), new["documents"]
    reasons += [f"dokumen baru: {n}" for n in sorted(set(b) - set(a))]
    reasons += [f"dokumen dihapus: {n}" for n in sorted(set(a) - set(b))]
    reasons += [f"dokumen berubah: {n}" for n in sorted(set(a) & set(b)) if a[n] != b[n]]
    return reasons


@dataclass
class StoredIndex:
    store: InMemoryVectorStore
    chunks: list[Document]
    clean_reports: list[CleanReport]
    created: str


def load(folder: Path, new_fingerprint: dict, embedding: Embeddings) -> tuple[StoredIndex | None, list[str]]:
    """Return (index, []) when it still matches, or (None, reasons to rebuild)."""
    if not (folder / INFO_FILE).exists() or not (folder / VECTOR_FILE).exists():
        return None, ["belum ada indeks tersimpan"]
    try:
        info = json.loads((folder / INFO_FILE).read_text(encoding="utf-8"))
        reasons = diff_reasons(info["fingerprint"], new_fingerprint)
        if reasons:
            return None, reasons
        store = InMemoryVectorStore.load(str(folder / VECTOR_FILE), embedding)
        chunks = sorted(
            (Document(id=v["id"], page_content=v["text"], metadata=v["metadata"]) for v in store.store.values()),
            key=lambda d: int(d.id[1:]),  # P1, P2, ..., P10
        )
        if len(chunks) != info["chunk_count"]:
            return None, ["isi indeks tidak lengkap"]
        reports = [CleanReport(**r) for r in info["clean_reports"]]
        return StoredIndex(store, chunks, reports, info["created"]), []
    except Exception as e:  # file damaged or edited by hand: just rebuild
        return None, [f"indeks tidak bisa dibaca ({type(e).__name__})"]


def save(folder: Path, new_fingerprint: dict, store: InMemoryVectorStore, reports: list[CleanReport]) -> None:
    """Write to temporary files first, so the old index survives an interrupted run."""
    folder.mkdir(exist_ok=True)
    tmp_vectors, tmp_info = folder / f"{VECTOR_FILE}.tmp", folder / f"{INFO_FILE}.tmp"
    store.dump(str(tmp_vectors))
    info = {
        "fingerprint": new_fingerprint,
        "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "chunk_count": len(store.store),
        "clean_reports": [asdict(r) for r in reports],
    }
    tmp_info.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp_vectors, folder / VECTOR_FILE)
    os.replace(tmp_info, folder / INFO_FILE)  # last: info is replaced only once the vectors are complete
