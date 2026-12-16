import emoji

POSITIVE = {
    "😍": "love", "😊": "great", "😀": "great", "😁": "great", "😃": "great",
    "😄": "great", "👍": "good", "❤️": "love", "❤": "love", "💕": "love",
    "🔥": "excellent", "👏": "excellent", "🥰": "love", "😎": "good",
    "🤩": "amazing", "💯": "perfect", "✅": "good", "⭐": "great", "🌟": "great",
    "🙌": "excellent", "😘": "love", "👌": "good",
}
NEUTRAL = {
    "😐": "ok", "😑": "ok", "🤷": "ok", "😶": "ok",
}
NEGATIVE = {
    "😡": "terrible", "😠": "terrible", "👎": "bad", "😞": "disappointed",
    "😢": "disappointed", "😭": "terrible", "🤮": "awful", "💩": "garbage",
    "😤": "annoying", "❌": "bad", "🤬": "awful", "😒": "disappointed",
    "😫": "terrible", "😩": "terrible", "🤢": "awful", "💔": "disappointed",
}

_MAP = {**POSITIVE, **NEUTRAL, **NEGATIVE}


def emojis_to_words(text: str) -> str:
    """Replace known emojis with sentiment words, then drop any other emojis."""
    for ch, word in _MAP.items():
        text = text.replace(ch, f" {word} ")
    return emoji.replace_emoji(text, replace=" ")