import re
import unicodedata

_KEEP = {"\n", "\t"}
_INLINE_WS = re.compile(r"[ \t]+")
# Line/paragraph separators become newlines so words cannot be glued together by deleting them.
_SEPARATORS = str.maketrans(dict.fromkeys(map(ord, "\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"), "\n"))
# Default_Ignorable code points that render as nothing but are not Cf, Mn or Me.
_IGNORABLE = {0x115F, 0x1160, 0x3164, 0xFFA0}


def _drop(ch: str) -> bool:
    if ch in _KEEP:
        return False
    # Mn/Me are removed after NFKC, which has already composed ordinary accents.
    # Cs (lone surrogates) cannot be encoded as UTF-8 for SQLite or the Ollama request.
    return unicodedata.category(ch) in ("Cf", "Cc", "Cs", "Mn", "Me") or ord(ch) in _IGNORABLE


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").translate(_SEPARATORS)
    text = "".join(ch for ch in text if not _drop(ch))
    lines = (_INLINE_WS.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(lines).strip()


# Without angle brackets no special token or BEGIN/END delimiter can be spelled.
_ANGLES = str.maketrans({"<": "\u2039", ">": "\u203a"})


def neutralize(text: str) -> str:
    return normalize(text).translate(_ANGLES)
