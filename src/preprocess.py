import re
import pandas as pd
from sklearn.model_selection import train_test_split

_CLEAN_RE = re.compile(r'[^\w\s€$£@./:\-]')
_SPACE_RE = re.compile(r'\s+')


def clean_text(text: str) -> str:
    text = text.lower()
    text = _CLEAN_RE.sub(' ', text)
    text = _SPACE_RE.sub(' ', text).strip()
    return text


def load_and_split(csv_path: str, test_size: float = 0.2, random_state: int = 42):
    """
    Load combined.csv, clean text, binarise labels, stratified split.
    Returns (X_train, X_test, y_train, y_test) where X_* are DataFrames
    with columns [text, text_clean, language].
    """
    df = pd.read_csv(csv_path, encoding='utf-8')
    df['text'] = df['text'].fillna('').astype(str)
    df['text_clean'] = df['text'].apply(clean_text)
    df['label_bin'] = (df['label'] == 'spam').astype(int)

    X = df[['text', 'text_clean', 'language']].copy()
    y = df['label_bin']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test
