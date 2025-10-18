"""Simple text cleaning utilities for OCR outputs."""
import re
import nltk
from nltk.corpus import stopwords

# Ensure NLTK resources are downloaded when module is imported first time.
try:
    _ = stopwords.words('english')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)

def clean_text(text):
    """Lowercase, normalize whitespace, remove non-printable chars."""
    if not isinstance(text, str):
        return ''
    text = text.replace('\r', ' ').replace('\n', ' ')
    # remove non-printable
    text = re.sub(r'[^\x00-\x7F]+',' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def simple_tokenize(text):
    tokens = text.split()
    return tokens