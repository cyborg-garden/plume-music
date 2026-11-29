"""A cue sender's claimed name.

``plume cue --from NAME`` lets a sender name itself.  Any program on this
machine can send a cue with any name, so a name is a claim and proves nothing.
This module makes a claimed name safe to show as text, and refuses a name that
would pass as one of plume's own words for a sender ("You", "Someone") or as
plume itself.

No imports from the rest of plume, so the cue socket, the take reader and the
story reader can all share one rule.
"""

from __future__ import annotations

import unicodedata

#: A sender's name is a claim, and it is cut to this many characters.
MAX_SENDER_CHARS = 24

#: Words plume uses for a sender it knows, or for itself.  A claimed name may
#: not read as one of them.
OWN_WORDS = ("you", "i", "someone", "another terminal", "an agent", "plume", "a cue")

#: Letters from other scripts that look like a Latin letter in most fonts.
#: NFKC leaves these alone, so they are mapped by hand before the comparison.
_LOOK_ALIKES = str.maketrans({
    # Cyrillic
    "а": "a", "в": "b", "е": "e", "ё": "e", "з": "3", "і": "i", "ї": "i", "ј": "j",
    "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y",
    "х": "x", "ѕ": "s", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ӏ": "i", "һ": "h", "ү": "y",
    # Greek
    "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p",
    "τ": "t", "χ": "x", "μ": "u", "ς": "s", "σ": "o", "γ": "y",
    # Latin small capitals
    "ᴀ": "a", "ʙ": "b", "ᴄ": "c", "ᴅ": "d", "ᴇ": "e", "ɢ": "g", "ʜ": "h", "ɪ": "i",
    "ᴊ": "j", "ᴋ": "k", "ʟ": "i", "ᴍ": "m", "ɴ": "n", "ᴏ": "o", "ᴘ": "p", "ʀ": "r",
    "ꜱ": "s", "ᴛ": "t", "ᴜ": "u", "ᴠ": "v", "ᴡ": "w", "ʏ": "y", "ᴢ": "z",
    # Cherokee (casefold leaves the capitals)
    "Ꭺ": "a", "Ᏼ": "b", "Ꮯ": "c", "Ꭼ": "e", "Ꮐ": "g", "Ꮋ": "h", "Ꭵ": "i", "Ꭻ": "j",
    "Ꮶ": "k", "Ꮮ": "i", "Ꮇ": "m", "Ꮎ": "o", "Ꮲ": "p", "Ꮪ": "s", "Ꭲ": "t", "Ꮩ": "v",
    "Ꮃ": "w", "Ꭹ": "y", "Ꮓ": "z",
    # Lisu
    "ꓮ": "a", "ꓐ": "b", "ꓚ": "c", "ꓓ": "d", "ꓰ": "e", "ꓝ": "f", "ꓖ": "g", "ꓧ": "h",
    "ꓲ": "i", "ꓙ": "j", "ꓗ": "k", "ꓡ": "i", "ꓟ": "m", "ꓠ": "n", "ꓳ": "o", "ꓑ": "p",
    "ꓣ": "r", "ꓢ": "s", "ꓔ": "t", "ꓴ": "u", "ꓦ": "v", "ꓪ": "w", "ꓫ": "x", "ꓬ": "y",
    "ꓜ": "z",
    # NKo
    "ߋ": "o",
    # Latin letters that read as others
    "ı": "i", "ȷ": "j", "ł": "i", "ø": "o", "đ": "d", "ħ": "h",
    # A lower-case L reads as a capital I, and so does a one
    "l": "i", "1": "i", "0": "o",
})


#: Letters that read as more than one Latin letter.  A Greek capital upsilon
#: looks like a "Y", but casefold makes it the small upsilon, which looks like
#: a "u".  The key keeps these as they are, and the match tries every reading.
_AMBIGUOUS = {"υ": "uy"}


def _key(text: str) -> str:
    """What a name reads as, for the guard only: NFKC, accents dropped, case
    folded, look-alike letters mapped, and only letters and digits kept."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    bare = "".join(ch for ch in unicodedata.normalize("NFKD", folded)
                   if not unicodedata.combining(ch))
    bare = unicodedata.normalize("NFKC", bare).casefold().translate(_LOOK_ALIKES)
    return "".join(ch for ch in bare if ch.isalnum())


_OWN_KEYS = frozenset(_key(word) for word in OWN_WORDS)


def _reads_as(key: str, own: str) -> bool:
    return len(key) == len(own) and all(
        a == b or b in _AMBIGUOUS.get(a, "") for a, b in zip(key, own))


def is_own_word(name: str) -> bool:
    """True when ``name`` reads as one of :data:`OWN_WORDS`."""
    key = _key(name)
    return key in _OWN_KEYS or any(_reads_as(key, own) for own in _OWN_KEYS)


def clean_sender(value) -> str | None:
    """A claimed sender name, safe to show as text, or None.

    Free text: printable characters only, runs of space made one, trimmed, and
    cut to :data:`MAX_SENDER_CHARS`.  A name that reads as one of plume's own
    words, in any case, spacing, punctuation or look-alike letters, is no name.
    The name shown keeps its own letters; only the check folds them.
    """
    if not isinstance(value, str):
        return None
    kept = "".join(" " if ch.isspace() else ch for ch in value[:8 * MAX_SENDER_CHARS]
                   if ch.isspace() or ch.isprintable())
    name = " ".join(kept.split())[:MAX_SENDER_CHARS].rstrip()
    if not name or is_own_word(name):
        return None
    return name
