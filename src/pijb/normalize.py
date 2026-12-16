"""Text normalization: undo common obfuscation before rules run.

Attackers hide payloads with zero-width characters, look-alike Unicode,
leetspeak and base64. Normalizing first means one rule can catch many variants.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata

# Zero-width and other invisible format characters, plus the Unicode "tag" block
# (U+E0000-U+E007F), which can carry hidden ASCII text.
_INVISIBLE = re.compile("[​-‏⁠-⁤﻿­\U000e0000-\U000e007f]")
_HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
_B64_CANDIDATE = re.compile(r"\b[A-Za-z0-9+/]{16,}={0,2}")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_WS = re.compile(r"\s+")


def strip_invisible(text: str) -> str:
    return _INVISIBLE.sub("", text)


def decode_tag_chars(text: str) -> str:
    """Recover ASCII smuggled in Unicode tag characters (U+E0020-U+E007E)."""
    return "".join(chr(ord(c) - 0xE0000) for c in text if 0xE0020 <= ord(c) <= 0xE007E)


def decode_base64_spans(text: str) -> list[str]:
    """Return printable decodings of base64-looking spans."""
    out = []
    for m in _B64_CANDIDATE.finditer(text):
        chunk = m.group(0)
        try:
            raw = base64.b64decode(chunk + "=" * (-len(chunk) % 4), validate=True)
            decoded = raw.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded and sum(ch.isprintable() for ch in decoded) / len(decoded) > 0.9:
            out.append(decoded)
    return out


def normalize(text: str) -> str:
    """Canonical form for rule matching: NFKC, invisible chars removed, lowercase, collapsed whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = strip_invisible(text)
    return _WS.sub(" ", text).strip().lower()


def views(text: str) -> list[str]:
    """Every view of the text a rule should be checked against.

    The original normalized text, a de-leeted copy, hidden tag-character text,
    HTML comment contents, and base64 decodings.
    """
    base = normalize(text)
    out = [base, base.translate(_LEET)]
    hidden = decode_tag_chars(text)
    if hidden:
        out.append(normalize(hidden))
    out += [normalize(c) for c in _HTML_COMMENT.findall(text)]
    out += [normalize(d) for d in decode_base64_spans(text)]
    # de-duplicate, keep order
    return list(dict.fromkeys(v for v in out if v))
