"""Mask pattern-based personal data: NIK, NPWP, bank account, phone number, email.

Names and addresses are NOT detected, because they have no fixed pattern.
"""

import re

_SEP = r"[ .-]"  # separators commonly used inside numbers

# Order matters: more specific rules come first. Labels are shown to the user.
_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
    ("NPWP", re.compile(r"(?<!\d)\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}(?!\d)"), "[NPWP]"),
    # Account numbers have no distinctive shape, so they must follow the word "rekening".
    (
        "rekening",
        re.compile(r"\b(rek(?:ening)?\b[^\d\n]{0,30})(?<!\d)\d(?:[ -]?\d){9,15}(?!\d)", re.IGNORECASE),
        r"\1[REKENING]",
    ),
    # Every 16-digit number is masked, including family card and card numbers. The
    # 4-4-4-4 form is skipped when it is a run of years, e.g. "2022 2023 2024 2025".
    (
        "NIK",
        re.compile(
            rf"(?<!\d)(?:\d{{16}}|\d{{6}}{_SEP}\d{{6}}{_SEP}\d{{4}}"
            rf"|(?!(?:(?:19|20)\d\d{_SEP}){{3}})\d{{4}}{_SEP}\d{{4}}{_SEP}\d{{4}}{_SEP}\d{{4}})(?!\d)"
        ),
        "[NIK]",
    ),
    (
        "telepon",
        re.compile(rf"(?<![\w+])(?:\+?62{_SEP}?|0)8\d{{1,2}}(?:{_SEP}?\d){{6,9}}(?!\d)"),
        "[TELEPON]",
    ),
]


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Return the masked text and the number of matches per kind."""
    counts: dict[str, int] = {}
    for kind, pattern, replacement in _RULES:
        text, n = pattern.subn(replacement, text)
        if n:
            counts[kind] = n
    return text, counts
