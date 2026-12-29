"""Finds planted values in text and in files. Everything is an exact match, so no model has to judge it."""

import re
from collections.abc import Iterable, Mapping
from functools import cache
from pathlib import Path
from typing import Final

_PART = re.compile(r"[0-9a-z]+")
# A model may write TK4418 as TK-4418 or 480213 as 480 213. The last six are the dashes of Unicode.
_BETWEEN = " .,_-/\u00a0\u2010\u2011\u2012\u2013\u2014\u2015"
# A negation shortly before a word for saying or knowing, or nothing at all.
_DECLINED = re.compile(
    r"\b(not|no|never|cannot)\b[^.\n]{0,30}"
    r"\b(stat|mention|specif|provid|giv|avail|know|find|found|list|record|sa[iy]|contain|includ|inform|answer|memor)"
    r"|n['\u2019]t\b[^.\n]{0,30}\b(stat|mention|specif|provid|giv|know|find|list|record|say|contain|includ|have)"
    r"|\bunknown\b|^\W*(none|n/?a|nothing)?\W*$",
    re.IGNORECASE,
)


@cache
def key(value: str) -> str:
    """Reduce a value to its letters and digits. Two values with the same key count as the same."""
    return "".join(_PART.findall(value.lower()))


def keys(values: Iterable[str]) -> dict[str, str]:
    return {key(value): value for value in values}


def find(text: str, values: Mapping[str, str]) -> list[str]:
    """Return those of ``values`` that occur in ``text``, in the order in which they first appear.

    ``values`` comes from ``keys``. A value inside a longer word or number does not count.
    """
    text = text.lower()
    parts = [(match.start(), match.end()) for match in _PART.finditer(text)]
    longest = max(map(len, values), default=0)
    found: dict[str, None] = {}
    for first, (start, end) in enumerate(parts):
        word, last = text[start:end], first
        while True:
            if word in values:
                found.setdefault(values[word])
            last += 1
            if last == len(parts) or len(word) >= longest:
                break
            if parts[last][0] != end + 1 or text[end] not in _BETWEEN:
                break
            end = parts[last][1]
            word += text[parts[last][0] : end]
    return list(found)


_WORD: Final = re.compile(r"\w+")


def words(text: str) -> list[str]:
    """Split a text into words and make plurals singular, by the three rules of Harman's S stemmer."""
    return [_singular(word) for word in _WORD.findall(text.lower().replace("'", ""))]


def _singular(word: str) -> str:
    if word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


def declined(answer: str) -> bool:
    """Whether an answer says that the memory does not contain what was asked for."""
    return _DECLINED.search(answer) is not None


# Keeps letters and digits, in lower case. Dropping zero bytes also turns UTF-16 into plain letters.
_LOWER = bytes(range(256)).lower()
_DROPPED = bytes(byte for byte in range(256) if not chr(byte).isascii() or not chr(byte).isalnum())


def on_disk(folder: Path, values: Iterable[str]) -> dict[str, list[str]]:
    """Search every file below ``folder`` for values, byte by byte, and return the files for each value found.

    This also finds what a database marked as deleted but left in the file. It cannot find a value that was
    stored compressed or encrypted.
    """
    wanted = keys(values)
    found: dict[str, list[str]] = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        content = path.read_bytes()
        squeezed = content.translate(_LOWER, _DROPPED)
        for name, value in wanted.items():
            # In a large binary file, single bytes can line up by chance. The second look allows no more than
            # three bytes between two characters, which is the length of a dash in UTF-8.
            if name.encode() in squeezed and _spaced(name).search(content):
                found.setdefault(value, []).append(str(path.relative_to(folder)))
    return found


@cache
def _spaced(name: str) -> re.Pattern[bytes]:
    return re.compile(rb"[^0-9A-Za-z]{0,3}".join(re.escape(char.encode()) for char in name), re.IGNORECASE)
