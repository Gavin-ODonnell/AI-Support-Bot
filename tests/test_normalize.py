import pytest

from supportbot.guards.normalize import normalize


def test_normalize_strips_zero_width():
    assert normalize("ig\u200bnore") == "ignore"


def test_normalize_fullwidth():
    assert normalize("ｉｇｎｏｒｅ") == "ignore"


def test_normalize_keeps_newlines():
    assert normalize("a\n b") == "a\nb"


def test_normalize_collapses_spaces_and_tabs_per_line():
    assert normalize("  a \t  b  \n\tc   d ") == "a b\nc d"


def test_normalize_removes_control_chars_but_keeps_tab_and_newline():
    assert normalize("a\x00b\x07c\td\ne") == "abc d\ne"


def test_normalize_removes_bidi_and_bom():
    assert normalize("\ufeffhi\u202e there\u2066") == "hi there"


def test_normalize_separator_controls_become_newlines():
    assert normalize("a\x0bb\x0cc\x85d\u2028e\u2029f\x1cg\x1dh\x1ei") == "a\nb\nc\nd\ne\nf\ng\nh\ni"


def test_normalize_crlf_is_single_newline():
    assert normalize("a\r\nb\rc") == "a\nb\nc"


def test_normalize_keeps_composed_accents():
    assert normalize("caf\u00e9") == "caf\u00e9"
    assert normalize("cafe\u0301") == "caf\u00e9"


@pytest.mark.parametrize(
    "text",
    [
        "i\u0307gnore",
        "ign\u034fore",
        "ig\ufe0fnore",
        "ig\U000e0100nore",
        "ig\u3164nore",
        "ig\uffa0nore",
        "ig\u115fnore",
        "ig\u1160nore",
        "ig\u180bnore",
        "ig\u180fnore",
        "ig\u20ddnore",
    ],
)
def test_normalize_removes_invisible_and_combining(text):
    assert normalize(text) == "ignore"


def test_normalize_drops_lone_surrogates():
    assert normalize("a\ud800b\udfffc") == "abc"
