import re
import unicodedata

_KEEP = {"\n", "\t"}
_INLINE_WS = re.compile(r"[ \t]+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch in _KEEP or unicodedata.category(ch) not in ("Cf", "Cc"))
    lines = (_INLINE_WS.sub(" ", line).strip() for line in text.split("\n"))
    return "\n".join(lines).strip()
