from src.emoji_utils import emojis_to_words


def test_positive_emoji_becomes_word():
    assert "love" in emojis_to_words("loved it 😍")


def test_negative_emoji_becomes_word():
    assert "terrible" in emojis_to_words("broke in a day 😡")


def test_unknown_emoji_is_removed():
    assert "🦄" not in emojis_to_words("nice 🦄")


def test_plain_text_unchanged():
    assert emojis_to_words("good product").strip() == "good product"