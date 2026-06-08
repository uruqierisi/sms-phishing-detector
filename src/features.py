import re
import numpy as np

SUSPICIOUS_TLDS = {'.tk', '.ml', '.xyz', '.gq', '.cf', '.pw', '.top', '.click'}
SUSPICIOUS_DOMAINS = {'bit.ly', 'tinyurl.com', 't.co', 'ow.ly', 'goo.gl', 'is.gd'}

URGENCY_WORDS = {
    # Albanian
    'tani', 'menjëherë', 'menjehere', 'fito', 'fitoni', 'klikoni',
    'urgjent', 'urgjente', 'konfirmoni', 'paguani', 'dergo', 'dergoni',
    'urime', 'felicitim', 'fituar', 'fitues', 'fituat', 'fiuar', 'ftuar',
    'cmim', 'cmimin', 'shorte', 'shortit', 'lotari', 'lotaria', 'lotarine',
    'cmuar', 'terhequr', 'terhiqni', 'thirr',
    # English
    'urgent', 'win', 'winner', 'click', 'verify', 'claim', 'free',
    'immediately', 'now', 'limited', 'expire', 'call', 'prize', 'reward',
    'congratulations', 'selected', 'act', 'hurry',
}

_URL_RE = re.compile(r'https?://|www\.', re.IGNORECASE)
_MONEY_RE = re.compile(r'[€$£]|EUR|USD|GBP|ALL', re.IGNORECASE)


def has_url(text: str) -> int:
    return int(bool(_URL_RE.search(text)))


def has_suspicious_tld(text: str) -> int:
    lower = text.lower()
    if any(tld in lower for tld in SUSPICIOUS_TLDS):
        return 1
    if any(d in lower for d in SUSPICIOUS_DOMAINS):
        return 1
    return 0


def num_digits(text: str) -> int:
    return sum(c.isdigit() for c in text)


def text_length(text: str) -> int:
    return len(text)


def urgency_score(text: str) -> int:
    lower = text.lower()
    return sum(1 for w in URGENCY_WORDS if w in lower)


def has_money_symbol(text: str) -> int:
    return int(bool(_MONEY_RE.search(text)))


def extract_features(text: str) -> np.ndarray:
    """Return a 1-D float array of security features for one message."""
    return np.array([
        has_url(text),
        has_suspicious_tld(text),
        num_digits(text),
        text_length(text),
        urgency_score(text),
        has_money_symbol(text),
    ], dtype=float)


FEATURE_NAMES = [
    'has_url', 'has_suspicious_tld', 'num_digits',
    'text_length', 'urgency_score', 'has_money_symbol',
]


# ── Reusable sklearn transformer (lives here so joblib can find it on load) ──

from sklearn.base import BaseEstimator, TransformerMixin
from scipy.sparse import csr_matrix


class SecurityFeatureExtractor(BaseEstimator, TransformerMixin):
    """Wraps extract_features() as a sparse-returning sklearn transformer."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.array([extract_features(str(t)) for t in X], dtype=float)
        return csr_matrix(arr)
