import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from src.emoji_utils import emojis_to_words


def _ensure(resource, name):
    """Download an NLTK resource only if it is not already installed."""
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(name, quiet=True)


_ensure('corpora/stopwords', 'stopwords')
_ensure('corpora/wordnet', 'wordnet')

STOP_WORDS = set(stopwords.words('english')) - {'no', 'not', 'nor', 'never'}
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    # Emojis must be converted first: the [^a-z\s] step below would delete them.
    text = emojis_to_words(str(text)).lower().replace('â€™', "'")
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'\b([1-5]|one|two|three|four|five)[\s-]*stars?\b', ' ', text)
    text = re.sub(r"won't", 'will not', text)
    text = re.sub(r"can't", 'can not', text)
    text = re.sub(r"n't", ' not', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return ' '.join(LEMMATIZER.lemmatize(w) for w in text.split()
                    if w not in STOP_WORDS and len(w) > 1)