import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

STOP_WORDS = set(stopwords.words('english')) - {'no', 'not', 'nor', 'never'}
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower().replace('’', "'")
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'\b([1-5]|one|two|three|four|five)[\s-]*stars?\b', ' ', text)
    text = re.sub(r"won't", 'will not', text)
    text = re.sub(r"can't", 'can not', text)
    text = re.sub(r"n't", ' not', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return ' '.join(LEMMATIZER.lemmatize(w) for w in text.split()
                    if w not in STOP_WORDS and len(w) > 1)