"""Cleaner (code): normalize raw values with the pack's cleaning config.

Order: replace literals -> case -> remove patterns -> strip punctuation ->
drop noise words -> collapse spaces. The same function cleans registry rule
values, so a record and a rule are always compared in the same form.
"""
from __future__ import annotations

import re
import unicodedata

from ..contracts import CleanRecord, Record
from ..knowledge import CleaningConfig


def clean_value(text: str, cfg: CleaningConfig) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    for old, new in cfg.replace.items():
        s = s.replace(old, new)
    if cfg.case == "upper":
        s = s.upper()
    elif cfg.case == "lower":
        s = s.lower()
    for pat in cfg.remove_patterns:
        s = re.sub(pat, " ", s, flags=re.IGNORECASE)
    if cfg.strip_punctuation:
        # Unicode categories P* (punctuation) and S* (symbols): covers dashes, curly quotes, etc.
        s = "".join(" " if unicodedata.category(c)[0] in "PS" and c not in cfg.keep_chars else c for c in s)
    # noise terms may be several words ("FOO BAR"); remove longest first, whole words only
    for term in sorted({clean_word(t, cfg) for t in cfg.noise_terms}, key=len, reverse=True):
        s = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", " ", s)
    return " ".join(s.split())


def clean_word(word: str, cfg: CleaningConfig) -> str:
    """Case-fold one configured term the same way values are (for list lookups)."""
    w = unicodedata.normalize("NFKC", word).strip()
    return w.upper() if cfg.case == "upper" else w.lower() if cfg.case == "lower" else w


def clean_records(records: list[Record], cfg: CleaningConfig) -> list[CleanRecord]:
    return [CleanRecord(**r.model_dump(), clean_value=clean_value(r.raw_value, cfg)) for r in records]
