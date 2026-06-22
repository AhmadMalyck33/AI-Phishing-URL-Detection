import pytest

from backend.features import FEATURE_ORDER, extract_features, normalize_url_input


def test_feature_vector_has_27_fields():
    features = extract_features('https://www.google.com')

    assert len(FEATURE_ORDER) == 27
    assert set(FEATURE_ORDER).issubset(features.keys())
    assert features['IsHTTPS'] == 1
    assert features['DomainLength'] > 0


def test_normalize_url_rejects_whitespace():
    with pytest.raises(ValueError):
        normalize_url_input('https://example.com/login here')


def test_normalize_url_accepts_domain_without_scheme():
    normalized, _, hostname = normalize_url_input('google.com')

    assert normalized.startswith('http://')
    assert hostname == 'google.com'
