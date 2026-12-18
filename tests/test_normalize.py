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
