from src.preprocess import clean_text


def test_lowercases_and_removes_punctuation():
    assert clean_text("GREAT Tablet!!!") == "great tablet"


def test_removes_stop_words():
    assert clean_text("this is the best tablet") == "best tablet"


def test_keeps_negation():
    assert "not" in clean_text("It does not work").split()


def test_expands_contractions():
    assert "not" in clean_text("It doesn't work").split()
    assert "not" in clean_text("I can't connect").split()


def test_removes_star_rating_phrases():
    cleaned = clean_text("Five Stars great product").split()
    assert "five" not in cleaned
    assert "star" not in cleaned
    assert "great" in cleaned


def test_removes_urls_and_html():
    cleaned = clean_text("Nice <b>tablet</b> see http://example.com now")
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert "tablet" in cleaned


def test_symbols_only_gives_empty_string():
    assert clean_text("!!! ???") == ""