"""Correct the question before searching: abbreviations, merged words, and typos.

1. Abbreviations: a fixed lookup table, e.g. "brp" becomes "berapa".
2. Merged words: an unknown word of at least MIN_SPLIT_LENGTH letters is split
   with SymSpell, e.g. "kartuparkir" becomes "kartu parkir". It is only split, not
   spell-corrected, and accepted only if every part exists in the documents. In
   tests, splitting and correcting at once broke 25 correct words ("metadata"
   became "meja data"), while splitting alone broke none.
3. Typos: a word that is not in the documents is matched to the closest word
   FROM THE DOCUMENT VOCABULARY, e.g. "parkr" becomes "parkir". So a correction
   never introduces a word that is not in the documents.

The limits are deliberately strict, so correct words are not changed:
- a 3-letter word is corrected only if its letters are the same but swapped ("NKI" -> "NIK");
- 4-6 letter words may differ by 1 letter, words of 7 or more letters by 2;
- if two candidates are equally close, the word is left unchanged;
- common words (KNOWN_WORDS) are never changed;
- "known" words are never changed. In main.py a word is known if it is in the
  Indonesian dictionary (Hunspell id_ID, via phunspell) or kept whole by the
  embedding model's tokenizer. Without this guard, correct words that are not in
  the documents get changed: "kotor" becomes "motor", "setengah" becomes "setelah".

Remaining weakness: a typo that happens to be a valid word cannot be detected.
"cuit" (a bird sound) is not corrected to "cuti".
"""

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

# Abbreviations commonly used when typing fast. "ttp" can mean "tetap" or "tutup";
# in HR documents "tetap" is more common ("karyawan tetap").
ABBREVIATIONS = {
    "aja": "saja", "bgmn": "bagaimana", "blm": "belum", "bln": "bulan", "brp": "berapa",
    "bs": "bisa", "dgn": "dengan", "dmn": "di mana", "dr": "dari", "ga": "tidak",
    "gak": "tidak", "gimana": "bagaimana", "gmn": "bagaimana", "hrs": "harus", "jg": "juga",
    "kalo": "kalau", "knp": "kenapa", "kpn": "kapan", "krn": "karena", "krywn": "karyawan",
    "lg": "lagi", "nggak": "tidak", "org": "orang", "pd": "pada", "pw": "kata sandi",
    "rmh": "rumah", "sdh": "sudah", "sm": "sama", "sy": "saya", "tdk": "tidak",
    "tgl": "tanggal", "thn": "tahun", "trs": "terus", "ttp": "tetap", "udah": "sudah",
    "udh": "sudah", "utk": "untuk", "yg": "yang",
}

# Correct words even though they are not in the documents. Without this list,
# "tahu" could be corrected to "tahun", or "mau" to another word.
KNOWN_WORDS = {
    "apa", "apakah", "ada", "aku", "anda", "bagaimana", "berapa", "bisa", "boleh",
    "dan", "dari", "di", "dong", "halo", "hai", "info", "informasi", "ingin", "itu",
    "jelaskan", "kalau", "kami", "kapan", "kasih", "ke", "kenapa", "kita", "mana",
    "mau", "mengapa", "minta", "mohon", "pagi", "saya", "sebutkan", "siang", "siapa",
    "soal", "tahu", "tanya", "tentang", "terima", "tolong", "yang",
}

_WORD = re.compile(r"[^\W\d_]+")  # letters only, no digits
MIN_SPLIT_LENGTH = 8  # shorter words are not tried for splitting


@dataclass
class CorrectionResult:
    original: str
    corrected: str
    changes: list[tuple[str, str, str]] = field(default_factory=list)  # (from, to, kind)


def edit_distance(a: str, b: str, limit: int) -> int:
    """Damerau-Levenshtein distance: letters inserted, deleted, replaced, or swapped
    with a neighbour. Stops early once it exceeds `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        curr = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                curr[j] = min(curr[j], prev2[j - 2] + 1)
        if min(curr) > limit:
            return limit + 1
        prev2, prev = prev, curr
    return prev[-1]


def vocabulary(texts: list[str]) -> set[str]:
    """All words (lowercase) in the indexed chunks."""
    return {w for t in texts for w in _WORD.findall(t.lower())}


def build_splitter(texts: list[str]) -> Callable[[str], str | None] | None:
    """Merged-word splitter built from the document vocabulary and its frequencies.
    Returns None when the symspellpy package is not installed."""
    try:
        from symspellpy import SymSpell
    except ImportError:
        return None
    counts = Counter(w for t in texts for w in _WORD.findall(t.lower()))
    symspell = SymSpell(max_dictionary_edit_distance=0, prefix_length=7)
    for word, n in counts.items():
        symspell.create_dictionary_entry(word, n)

    def split(word: str) -> str | None:
        parts = symspell.word_segmentation(word, max_edit_distance=0).corrected_string.split()
        return " ".join(parts) if len(parts) >= 2 and all(p in counts for p in parts) else None

    return split


def _candidate(word: str, vocab: set[str]) -> str | None:
    if len(word) == 3:
        same = [v for v in vocab if len(v) == 3 and sorted(v) == sorted(word) and edit_distance(word, v, 1) == 1]
        return same[0] if len(same) == 1 else None
    limit = 1 if len(word) <= 6 else 2
    best, best_distance, tie = None, limit + 1, False
    for v in vocab:
        d = edit_distance(word, v, limit)
        if d < best_distance:
            best, best_distance, tie = v, d, False
        elif d == best_distance:
            tie = True
    return None if best is None or tie else best


def _match_case(original: str, replacement: str) -> str:
    """Follow the casing of the original word: NKI -> NIK, Parkr -> Parkir."""
    if len(original) > 1 and original.isupper():
        return replacement.upper()
    return replacement[0].upper() + replacement[1:] if original[0].isupper() else replacement


def correct_query(
    question: str,
    vocab: set[str],
    is_known: Callable[[str], bool] | None = None,
    splitter: Callable[[str], str | None] | None = None,
) -> CorrectionResult:
    """`is_known(word)` returns True for words that are certainly correct.
    `splitter(word)` returns the split word, or None. Change kinds are shown to
    the user, so they stay in Indonesian."""
    result = CorrectionResult(original=question, corrected=question)

    def replace(match: re.Match[str]) -> str:
        original = match.group(0)
        lower = original.lower()
        if lower in ABBREVIATIONS:
            replacement = ABBREVIATIONS[lower]
            result.changes.append((original, replacement, "singkatan"))
            return _match_case(original, replacement)
        if len(lower) < 3 or lower in vocab or lower in KNOWN_WORDS:
            return original
        if is_known is not None and is_known(lower):
            return original
        # From here on the word is unknown. Try splitting first, then typo correction.
        if splitter is not None and len(lower) >= MIN_SPLIT_LENGTH:
            split = splitter(lower)
            if split:
                result.changes.append((original, _match_case(original, split), "kata menempel"))
                return _match_case(original, split)
        replacement = _candidate(lower, vocab)
        if replacement is None:
            return original
        result.changes.append((original, _match_case(original, replacement), "salah ketik"))
        return _match_case(original, replacement)

    result.corrected = _WORD.sub(replace, question)
    return result
