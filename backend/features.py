import ipaddress
import logging
import math
import re
from urllib.parse import urlparse

import pandas as pd


# ---------------------------------------------------------------------------
# FEATURE_ORDER — expanded from 12 to 18 features.
#
# Root cause of false positives (e.g. nationalgeographic.com → PHISHING):
#   The original 12 features were URL-structure only. The dataset contains
#   many highly discriminative features that were being ignored. Without
#   IsHTTPS, HyphenCount, URLEntropy, etc., a long legitimate URL looks
#   identical to a phishing URL from the model's perspective.
#
# New features added (all computable from URL string alone):
#   IsHTTPS              — Legitimate=0.996, Phishing=0.369  (HUGE)
#   HyphenCount          — Legitimate=0.08,  Phishing=0.62   (HUGE)
#   DotCount             — separates subdomain-heavy phishing URLs
#   URLEntropy           — random-looking phishing URLs have higher entropy
#   CharContinuationRate — phishing URLs break natural character patterns
#   SuspiciousKeywordCount — 'login','secure','verify' etc. in URL
# ---------------------------------------------------------------------------
FEATURE_ORDER = [
    # --- original features (corrected typos) ---
    'URLLength',
    'DomainLength',
    'IsDomainIP',
    'TLDLength',
    'NoOfSubDomain',
    'NoOfLettersInURL',
    'NoOfDigitsInURL',                # was NoOfDegitsInURL (typo fixed)
    'NoOfEqualsInURL',
    'NoOfQMarkInURL',
    'NoOfAmpersandInURL',
    'NoOfOtherSpecialCharsInURL',
    'SpecialCharRatioInURL',          # was SpacialCharRatioInURL (typo fixed)
    # --- new high-discriminative features ---
    'IsHTTPS',
    'HyphenCount',
    'DotCount',
    'URLEntropy',
    'CharContinuationRate',
    'SuspiciousKeywordCount',
]

# Keywords that appear far more in phishing URLs than legitimate ones
_SUSPICIOUS_KEYWORDS = [
    'secure', 'login', 'verify', 'update', 'confirm', 'account',
    'bank', 'paypal', 'password', 'signin', 'billing', 'support',
    'amazon', 'netflix', 'apple', 'microsoft', 'google', 'ebay',
    'wellsfargo', 'chase', 'citibank', 'webscr', 'cmd',
]

PAGE_FEATURE_DEFAULTS = {}


try:
    import requests
    from bs4 import BeautifulSoup
    HAS_REQUESTS = True
except Exception:
    HAS_REQUESTS = False
    requests = None
    BeautifulSoup = None
    logging.warning('requests or bs4 not available')


def _normalize_url(url: str):
    normalized = url if '://' in url else 'http://' + url
    parsed = urlparse(normalized)
    hostname = parsed.hostname or parsed.netloc or parsed.path
    return normalized, parsed, hostname or ''


def normalize_url_input(url: str):
    if not isinstance(url, str):
        raise ValueError('url must be a string')

    candidate = url.strip()
    if not candidate:
        raise ValueError('url is required')

    if any(char.isspace() for char in candidate):
        raise ValueError('url must not contain whitespace')

    normalized, parsed, hostname = _normalize_url(candidate)
    if not hostname:
        raise ValueError('malformed url')

    if not ('.' in hostname or _is_ip_address(hostname) or hostname.lower() == 'localhost'):
        raise ValueError('malformed url')

    if (not re.match(r'^[a-zA-Z0-9.-]+$', hostname)
            and hostname.lower() != 'localhost'
            and not _is_ip_address(hostname)):
        raise ValueError('malformed url')

    return normalized, parsed, hostname


def _is_ip_address(hostname: str) -> int:
    if not hostname:
        return 0
    try:
        ipaddress.ip_address(hostname.strip('[]'))
        return 1
    except ValueError:
        return 0


def _url_entropy(url: str) -> float:
    """Shannon entropy of the URL string."""
    if not url:
        return 0.0
    freq = {}
    for c in url:
        freq[c] = freq.get(c, 0) + 1
    n = len(url)
    return round(-sum((f / n) * math.log2(f / n) for f in freq.values()), 4)


def _char_continuation_rate(url: str) -> float:
    """
    Ratio of positions where the character type (alpha/digit/other)
    continues from the previous character. Higher = more natural/readable.
    Phishing URLs with random-looking strings score lower.
    """
    if len(url) < 2:
        return 1.0
    same = sum(
        1 for i in range(1, len(url))
        if (url[i].isalpha() == url[i - 1].isalpha()
            and url[i].isdigit() == url[i - 1].isdigit())
    )
    return round(same / (len(url) - 1), 4)


def extract_url_features(url: str) -> dict:
    url_full, parsed, hostname = normalize_url_input(url)

    url_len    = len(url_full)
    domain_len = len(hostname)

    if _is_ip_address(hostname):
        tld_len = 0
        no_of_sub = 0
    else:
        parts     = [p for p in hostname.split('.') if p]
        tld_len   = len(parts[-1]) if len(parts) >= 2 else 0
        no_of_sub = max(0, len(parts) - 2)

    letters       = sum(c.isalpha() for c in url_full)
    digits        = sum(c.isdigit() for c in url_full)
    equals        = url_full.count('=')
    qmarks        = url_full.count('?')
    amps          = url_full.count('&')
    other_special = sum(1 for c in url_full
                        if not c.isalnum() and c not in ':/.?&=#%')
    special_ratio = round(other_special / url_len, 4) if url_len else 0.0

    # New features
    is_https   = 1 if parsed.scheme == 'https' else 0
    hyphen_cnt = hostname.count('-')
    dot_cnt    = url_full.count('.')
    entropy    = _url_entropy(url_full)
    cont_rate  = _char_continuation_rate(url_full)
    url_lower  = url_full.lower()
    susp_count = sum(1 for kw in _SUSPICIOUS_KEYWORDS if kw in url_lower)

    return {
        'URLLength':                  url_len,
        'DomainLength':               domain_len,
        'IsDomainIP':                 _is_ip_address(hostname),
        'TLDLength':                  tld_len,
        'NoOfSubDomain':              no_of_sub,
        'NoOfLettersInURL':           letters,
        'NoOfDigitsInURL':            digits,
        'NoOfEqualsInURL':            equals,
        'NoOfQMarkInURL':             qmarks,
        'NoOfAmpersandInURL':         amps,
        'NoOfOtherSpecialCharsInURL': other_special,
        'SpecialCharRatioInURL':      special_ratio,
        # new
        'IsHTTPS':                    is_https,
        'HyphenCount':                hyphen_cnt,
        'DotCount':                   dot_cnt,
        'URLEntropy':                 entropy,
        'CharContinuationRate':       cont_rate,
        'SuspiciousKeywordCount':     susp_count,
    }


def fetch_page_features(url: str) -> dict:
    return {}


def extract_features(url: str, scrape: bool = False) -> dict:
    normalized_url, _, _ = normalize_url_input(url)
    return extract_url_features(normalized_url)


def build_model_vector(features: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [[float(features.get(name, 0)) for name in FEATURE_ORDER]],
        columns=FEATURE_ORDER,
    )