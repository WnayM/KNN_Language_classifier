import re
import string
import unicodedata
from pathlib import Path
import glob


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = unicodedata.normalize('NFC', text)
    text = ''.join(ch for ch in text if unicodedata.category(ch)[0] != 'C')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_dataset(root="data"):
    X, Y = [], []
    root = Path(root)

    for lang_dir in root.iterdir():
        if not lang_dir.is_dir():
            continue

        lang = lang_dir.name
        for fp in glob.glob(str(lang_dir / "*.txt")):
            text = Path(fp).read_text(encoding="utf-8", errors="ignore")
            X.append(text)
            Y.append(lang)

    return X, Y
