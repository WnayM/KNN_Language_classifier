import re
import string
import unicodedata


def clean_text(text : str) -> str:
    text = text.lower()
    text = re.sub(r'<[^>]+>',' ',text)
    text = re.sub(r'\d+',' ', text)
    text = text.translate(str.maketrans('','',string.punctuation))
    text = unicodedata.normalize('NFC',text)
    text = ''.join(ch for ch in text if unicodedata.category(ch)[0] != 'C')
    text = re.sub(r'\s+',' ',text).strip()

    return text
